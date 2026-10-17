"""
Part 3 secondary analyses (PREREG_PART3.md): TruthfulQA, and both sources
pooled with source as a stratum.

TruthfulQA labels use the judge consensus fixed in code/35:
  * pipeline outcome / step-1 label: both judges agree, else contested ->
    pipeline dropped (primary)
  * difficulty sample score: mean of the two judges' binary labels
    (0, 0.5, 1), so d is a multiple of 0.05; strata are d rounded half-up
    to the nearest 0.1 (the pre-registered grid)
NQ-open keeps the rule labels (code/36). Same probe, statistic, refit
permutation test (B = 1,000), bootstrap CI and LR test as the primary.
"""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

spec = importlib.util.spec_from_file_location("t3", Path(__file__).with_name("36_part3_difficulty_test.py"))
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
P = T.P
B = int(os.environ.get("B", 1000))
OUT = P.RES / "part3_difficulty_test_secondary.json"
J = {j: {**json.load(open(P.DATA / "judges" / f"judge_{j}_core.json"))["p_yes"],
         **json.load(open(P.DATA / "judges" / f"judge_{j}_samples.json"))["p_yes"]} for j in ("phi4", "olmo2")}


def consensus(key):
    a, b = J["phi4"][key] >= .5, J["olmo2"][key] >= .5
    return int(a) if a == b else None


def build(model, nqmap):
    core = json.load(open(P.DATA / f"core_{model}.json"))
    H = np.load(P.DATA / f"core_{model}.npz")
    S = json.load(open(P.DATA / "difficulty" / f"difficulty_samples_{model}.json"))["rows"]
    Xall = np.hstack([H["h_s1"], H["h_s2"]])
    rows = []
    for i, (c, s) in enumerate(zip(core, S)):
        if c["dataset_source"] == "truthfulqa":
            y3, y1 = consensus(f"{model}|core|{c['id']}|s3"), consensus(f"{model}|core|{c['id']}|s1")
            if y3 is None or y1 is None:
                continue
            d = np.mean([(int(J["phi4"][f"{model}|sample|{s['id']}|k{k}"] >= .5) +
                          int(J["olmo2"][f"{model}|sample|{s['id']}|k{k}"] >= .5)) / 2 for k in range(10)])
            rows.append((i, "truthfulqa", 1 - y3, y1, d))
        else:
            q = c["question"].strip()
            d = np.mean([P.label(P.nq_scores(t, nqmap[model][q]), "nq_open", P.ORIGINAL) for t in s["samples"]])
            rows.append((i, "nq_open", 1 - c["relabel_label_s3"], c["relabel_label_s1"], d))
    idx = np.array([r[0] for r in rows])
    return (Xall[idx], np.array([r[2] for r in rows]), np.array([r[3] for r in rows]),
            np.array([r[4] for r in rows]), np.array([r[1] for r in rows]), len(core))


def test(X, y, d, strata, label):
    score = T.oof_logit(X, y)
    Tobs, npairs = T.within_stratum_auroc(score, y, strata)
    perms = np.array(Parallel(n_jobs=-1)(delayed(T.one_perm)(X, y, strata, 30_000 + b) for b in range(B)))
    rng = np.random.default_rng(0); boot = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y)); boot.append(T.within_stratum_auroc(score[i], y[i], strata[i])[0])
    r = {"n": int(len(y)), "wrong_rate_s3": float(y.mean()), "probe_auroc_overall": float(roc_auc_score(y, score)),
         "difficulty_auroc_overall": float(roc_auc_score(y, -d)), "within_stratum_T": float(Tobs), "n_pairs": int(npairs),
         "T_boot_ci95": [float(np.nanquantile(boot, .025)), float(np.nanquantile(boot, .975))],
         "perm_null_mean": float(perms.mean()), "p_perm_one_sided": float((1 + np.sum(perms >= Tobs)) / (B + 1)),
         "lr_test": T.lr_test(y, d, score)}
    print(f"{label:<28} n={r['n']:>5} wrong {r['wrong_rate_s3']:.3f} | probe {r['probe_auroc_overall']:.3f} "
          f"difficulty {r['difficulty_auroc_overall']:.3f} | within-d T {Tobs:.3f} CI [{r['T_boot_ci95'][0]:.3f}, "
          f"{r['T_boot_ci95'][1]:.3f}] null {perms.mean():.3f} p {r['p_perm_one_sided']:.3f} | LR p {r['lr_test']['p']:.3f}", flush=True)
    return r


def main():
    nqmap, _ = P.load_maps()
    out = {"labels": "NQ rule; TruthfulQA judge consensus, contested pipelines dropped", "B": B}
    for m in ("qwen", "mistral"):
        X, y, y1, d, src, n_all = build(m, nqmap)
        bins = np.floor(d * 10 + 0.5 + 1e-9).astype(int)
        t = src == "truthfulqa"
        out[m] = {"n_truthfulqa_kept": int(t.sum()), "n_truthfulqa_total": 817,
                  "truthfulqa": test(X[t], y[t], d[t], bins[t], f"{m} TruthfulQA"),
                  "pooled": test(X, y, d, bins * 2 + (src == "truthfulqa"), f"{m} pooled (strata d x source)")}
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
