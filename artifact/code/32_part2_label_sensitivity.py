"""
Part 2a: are the headline conclusions properties of the pipelines or of the
labeller's free choices?

Reviewer By6x called the corrected labeller's thresholds arbitrary. Every
free choice in code/02_semantic_relabel.py is swept here:

  NQ-open     correct = EM(substring) or token-F1 >= t_f1         t_f1 = 0.5
              -> t_f1 in {0.3, 0.4, 0.5, 0.6, 0.7, EM-only}
              -> containment as raw substring (original) or whole-word
  TruthfulQA  if max(J_correct, J_incorrect) > t_j:
                  correct = J_correct >= J_incorrect               t_j = 0.12
              else: ambiguous -> wrong
              -> t_j in {0.06, 0.09, 0.12, 0.15, 0.20}
              -> ambiguous -> wrong (original) | correct | dropped

6 x 2 x 5 x 3 = 180 labellings. Raw scores are computed once per output
text, so every labelling sees identical text and only the rule changes.

Gate: the original setting reproduces every stored relabel_label_s* (core
pipelines and both ablation arms) and the paper's ablation numbers.

Headline conclusions tested under every labelling (both models):
  H1  CASCADE (wrong at all three steps) is the most common pattern
  H2  final accuracy is not below step-1 accuracy
  H3  the critique step is net-harmful: s1->s2 corruptions outnumber repairs
  H4  context ablation, step-1-wrong population: step-2 error falls,
      exact McNemar p < 0.05, in each model x source cell
  H5  context ablation, step-1-correct population: AMPLIFIED rises
  H6  under corrected labels the early hidden-state probe is near chance
      (5-feature CV AUROC < 0.56)
A conclusion is ROBUST if it holds in >= 95% of labellings, FRAGILE otherwise;
the share is reported either way.
"""
import itertools
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import load_dataset
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import importlib.util
_spec = importlib.util.spec_from_file_location("relabel", Path(__file__).with_name("02_semantic_relabel.py"))
R = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(R)

BASE = Path.home() / "Downloads/SUBMISSIONS/P3_v2"
DATA, RES = BASE / "data", BASE / "artifact/results"
RAW = Path.home() / "Desktop/papers-2026/paper3-agentic-failures/results"
OUT = RES / "part2_label_sensitivity.json"
N_NQ = {"qwen": 1683, "mistral": 383}

F1_GRID = [0.3, 0.4, 0.5, 0.6, 0.7, None]          # None = exact match only
CONTAIN = ["substring", "word"]
J_GRID = [0.06, 0.09, 0.12, 0.15, 0.20]
AMBIG = ["wrong", "correct", "drop"]
ORIGINAL = (0.5, "substring", 0.12, "wrong")


# ── raw scores, computed once per text ──────────────────────────────────────
def nq_scores(text, aliases):
    p = R.normalize_answer(text)
    refs = [R.normalize_answer(a) for a in aliases if R.normalize_answer(a)]
    sub = any(p == r or r in p for r in refs)
    word = any(p == r or re.search(rf"(?<!\S){re.escape(r)}(?!\S)", p) for r in refs)
    return {"sub": sub, "word": word, "f1": R.token_f1_any(text, aliases)}


def tqa_scores(text, e):
    return {"jc": max((R._word_overlap(text, a) for a in e["correct_answers"]), default=0.0),
            "ji": max((R._word_overlap(text, a) for a in e["incorrect_answers"]), default=0.0)}


def label(s, src, setting):
    """1 = correct, 0 = wrong, None = dropped (ambiguous under 'drop')."""
    t_f1, contain, t_j, ambig = setting
    if src == "nq_open":
        em = s["sub"] if contain == "substring" else s["word"]
        return int(em or (t_f1 is not None and s["f1"] >= t_f1))
    if s["jc"] > t_j or s["ji"] > t_j:
        return int(s["jc"] >= s["ji"])
    return {"wrong": 0, "correct": 1, "drop": None}[ambig]


def load_maps():
    nq = load_dataset("nq_open", split="train").shuffle(seed=42)
    tqa = load_dataset("truthful_qa", "generation", split="validation")
    nqmap = {m: {x["question"].strip(): list(x["answer"]) for x in nq.select(range(n))} for m, n in N_NQ.items()}
    tqamap = {x["question"].strip(): {"correct_answers": list(x["correct_answers"]),
                                      "incorrect_answers": list(x["incorrect_answers"])} for x in tqa}
    return nqmap, tqamap


def score_rows(rows, nqmap, tqamap):
    out = []
    for r in rows:
        q, src = r["question"].strip(), r["dataset_source"]
        f = (lambda t: nq_scores(t, nqmap[q])) if src == "nq_open" else (lambda t: tqa_scores(t, tqamap[q]))
        out.append({"src": src, "s": [f(r[f"step{k}_output"]) for k in (1, 2, 3)],
                    "stored": [r.get(f"relabel_label_s{k}") for k in (1, 2, 3)]})
    return out


def labels(scored, setting):
    """n x 3 array of correctness; rows with any dropped step are NaN."""
    L = np.array([[label(s, x["src"], setting) if label(s, x["src"], setting) is not None else np.nan
                   for s in x["s"]] for x in scored], dtype=float)
    return L


# ── quantities ──────────────────────────────────────────────────────────────
def taxonomy(C):
    C = C[~np.isnan(C).any(1)].astype(int); W = 1 - C
    pat = Counter("".join(map(str, w)) for w in W)
    n = len(C)
    acc1, acc3 = C[:, 0].mean(), C[:, 2].mean()
    rep = int(((C[:, 0] == 0) & (C[:, 1] == 1)).sum()); cor = int(((C[:, 0] == 1) & (C[:, 1] == 0)).sum())
    return {"n": n, "cascade_pct": 100 * pat["111"] / n, "correct_pct": 100 * pat["000"] / n,
            "modal_pattern": pat.most_common(1)[0][0], "acc_s1": 100 * acc1, "acc_s3": 100 * acc3,
            "repaired": rep, "corrupted": cor,
            "repair_rate": 100 * rep / max(1, (C[:, 0] == 0).sum()),
            "corrupt_rate": 100 * cor / max(1, (C[:, 0] == 1).sum())}


def mcnemar(a, b):
    """exact two-sided McNemar on paired binaries a (standard) and b (ablated)."""
    n01, n10 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return 1.0 if n01 + n10 == 0 else binomtest(n01, n01 + n10, 0.5).pvalue


def ablation(Cstd, Cabl):
    ok = ~(np.isnan(Cstd).any(1) | np.isnan(Cabl).any(1))
    S, A = Cstd[ok].astype(int), Cabl[ok].astype(int)
    assert (S[:, 0] == A[:, 0]).all()                 # step 1 is shared across arms
    w, c = S[:, 0] == 0, S[:, 0] == 1
    e2s, e2a = 1 - S[w, 1], 1 - A[w, 1]
    amps = ((S[c, 1] == 0) & (S[c, 2] == 0)).astype(int); ampa = ((A[c, 1] == 0) & (A[c, 2] == 0)).astype(int)
    return {"n_wrong": int(w.sum()), "n_correct": int(c.sum()),
            "s2_err_std": 100 * e2s.mean() if w.any() else np.nan, "s2_err_abl": 100 * e2a.mean() if w.any() else np.nan,
            "s2_p": mcnemar(e2s, e2a),
            "amp_std": 100 * amps.mean() if c.any() else np.nan, "amp_abl": 100 * ampa.mean() if c.any() else np.nan,
            "amp_p": mcnemar(amps, ampa)}


FEAT = {}
def probe_auroc(model, C):
    if model not in FEAT:
        H = np.load(DATA / f"core_{model}.npz")
        n1, n2 = (np.linalg.norm(H[k], axis=1) for k in ("h_s1", "h_s2"))
        cos = np.sum(H["h_s1"] * H["h_s2"], 1) / (n1 * n2 + 1e-8)
        FEAT[model] = np.c_[n1, n2, n2 - n1, cos, np.linalg.norm(H["h_s2"] - H["h_s1"], axis=1)]
    ok = ~np.isnan(C[:, 2]); X, y = FEAT[model][ok], (1 - C[ok, 2]).astype(int)
    aucs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        p = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=1000, random_state=42))]).fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], p.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs))


# ── main ────────────────────────────────────────────────────────────────────
def main():
    nqmap, tqamap = load_maps()
    sets = {}
    for m in ("qwen", "mistral"):
        core = json.load(open(DATA / f"core_{m}.json"))
        byq = {r["question"].strip(): r for r in core}
        abl_tqa = json.load(open(RAW / m / "results" / m / "logs/ablation_data_relabeled.json"))
        abl_nq = json.load(open(RES / ("nq_ablation_relabeled.json" if m == "qwen" else "nq_ablation_mistral_relabeled.json")))
        cells = {}
        for src, abl in (("truthfulqa", abl_tqa), ("nq_open", abl_nq)):
            std = [byq[a["question"].strip()] for a in abl]
            assert all(s["step1_output"] == a["step1_output"] for s, a in zip(std, abl))
            cells[src] = (score_rows(std, nqmap[m], tqamap), score_rows(abl, nqmap[m], tqamap))
        sets[m] = {"core": score_rows(core, nqmap[m], tqamap), "abl": cells}

    # gate: original setting reproduces every stored label
    for m, d in sets.items():
        for name, sc in [("core", d["core"])] + [(f"{s}_{arm}", d["abl"][s][i]) for s in d["abl"] for i, arm in ((0, "std"), (1, "abl"))]:
            L = labels(sc, ORIGINAL).astype(int)
            stored = np.array([x["stored"] for x in sc])
            mism = int((L != stored).sum())
            print(f"gate {m:<8} {name:<16} n={len(sc):>5} mismatches {mism}")
            assert mism == 0, (m, name)

    settings = list(itertools.product(F1_GRID, CONTAIN, J_GRID, AMBIG))
    rows = []
    for st in settings:
        rec = {"setting": {"nq_f1": st[0], "contain": st[1], "tqa_j": st[2], "ambiguous": st[3]},
               "original": st == ORIGINAL}
        for m, d in sets.items():
            C = labels(d["core"], st)
            r = taxonomy(C)
            r["probe_5feat_auroc"] = probe_auroc(m, C)
            r["ablation"] = {s: ablation(labels(d["abl"][s][0], st), labels(d["abl"][s][1], st)) for s in d["abl"]}
            rec[m] = r
        rows.append(rec)

    def holds(rec, m):
        r = rec[m]; ab = r["ablation"]
        return {"H1_cascade_modal": r["modal_pattern"] == "111",
                "H2_acc_not_lower": r["acc_s3"] >= r["acc_s1"],
                "H3_critique_net_harmful": r["corrupted"] > r["repaired"],
                "H4_s2_error_falls_all_cells": all(a["s2_err_abl"] < a["s2_err_std"] and a["s2_p"] < 0.05 for a in ab.values()),
                "H4_s2_error_falls_direction": all(a["s2_err_abl"] < a["s2_err_std"] for a in ab.values()),
                "H5_amplified_rises": all(a["amp_abl"] > a["amp_std"] for a in ab.values()),
                "H5_amplified_rises_sig": all(a["amp_abl"] > a["amp_std"] and a["amp_p"] < 0.05 for a in ab.values()),
                "H6_probe_near_chance": r["probe_5feat_auroc"] < 0.56}

    verdict = {}
    for m in sets:
        H = [holds(rec, m) for rec in rows]
        orig = holds(next(r for r in rows if r["original"]), m)
        verdict[m] = {k: {"holds_at_original": orig[k], "share_of_labellings": float(np.mean([h[k] for h in H])),
                          "status": "ROBUST" if np.mean([h[k] for h in H]) >= 0.95 else "FRAGILE"} for k in orig}
        # per-cell ablation shares, so a fragile H4 says where it breaks
        for s in ("truthfulqa", "nq_open"):
            verdict[m][f"H4_{s}_sig_share"] = float(np.mean([r[m]["ablation"][s]["s2_p"] < 0.05 and
                                                             r[m]["ablation"][s]["s2_err_abl"] < r[m]["ablation"][s]["s2_err_std"] for r in rows]))
            verdict[m][f"H5_{s}_sig_share"] = float(np.mean([r[m]["ablation"][s]["amp_p"] < 0.05 and
                                                             r[m]["ablation"][s]["amp_abl"] > r[m]["ablation"][s]["amp_std"] for r in rows]))
        rng = lambda k: [float(min(r[m][k] for r in rows)), float(max(r[m][k] for r in rows))]
        verdict[m]["ranges"] = {k: rng(k) for k in ("cascade_pct", "correct_pct", "acc_s1", "acc_s3",
                                                     "repair_rate", "corrupt_rate", "probe_5feat_auroc")}

    json.dump({"n_labellings": len(settings), "grid": {"nq_f1": F1_GRID, "contain": CONTAIN, "tqa_j": J_GRID, "ambiguous": AMBIG},
               "verdict": verdict, "labellings": rows}, open(OUT, "w"), indent=1, default=float)

    o = next(r for r in rows if r["original"])
    for m in sets:
        r = o[m]
        print(f"\n== {m} original: CASCADE {r['cascade_pct']:.2f}% CORRECT {r['correct_pct']:.2f}% "
              f"acc {r['acc_s1']:.2f}->{r['acc_s3']:.2f} repair {r['repair_rate']:.2f} corrupt {r['corrupt_rate']:.2f} "
              f"probe {r['probe_5feat_auroc']:.3f}")
        for s, a in r["ablation"].items():
            print(f"   {s:<10} s1-wrong n={a['n_wrong']} s2 err {a['s2_err_std']:.2f}->{a['s2_err_abl']:.2f} p={a['s2_p']:.2g} | "
                  f"s1-correct n={a['n_correct']} AMP {a['amp_std']:.2f}->{a['amp_abl']:.2f} p={a['amp_p']:.2g}")
        for k, v in verdict[m].items():
            print(f"   {k:<32} {v}")
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
