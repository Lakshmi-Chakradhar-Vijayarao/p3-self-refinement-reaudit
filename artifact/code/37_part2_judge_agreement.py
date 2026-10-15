"""
Part 2c: how far do the two independent judges agree, with each other and
with the rule-based labels; and do the headline conclusions survive when
TruthfulQA is labelled by judge consensus (rule fixed in code/35)?

Consensus: correct if both judges p_yes >= 0.5, wrong if both < 0.5,
contested otherwise. Pipeline-level analyses drop pipelines with any
contested step (primary), and bound with contested -> correct / -> wrong.
Three labellings are compared:
  rule        the original labels (NQ EM/F1, TQA Jaccard)
  hybrid      NQ by rule (Part 2a: robust), TQA by judge consensus   <- new primary
  judges      both sources by judge consensus
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

spec = importlib.util.spec_from_file_location("p2", Path(__file__).with_name("32_part2_label_sensitivity.py"))
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
J = {j: json.load(open(P.DATA / "judges" / f"judge_{j}_core.json"))["p_yes"] for j in ("phi4", "olmo2")}
OUT = P.RES / "part2_judge_agreement.json"


def kappa(a, b):
    return float(cohen_kappa_score(a, b)) if len(set(a) | set(b)) > 1 else float("nan")


def judged(key):
    a, b = int(J["phi4"][key] >= .5), int(J["olmo2"][key] >= .5)
    return a if a == b else None


def build(rows, m, setname, scheme, contested):
    """n x 3 correctness under a scheme; NaN rows = dropped."""
    steps_judged = (1, 2, 3) if setname == "core" else (2, 3)
    C = np.full((len(rows), 3), np.nan)
    for i, r in enumerate(rows):
        for s in (1, 2, 3):
            rule = r[f"relabel_label_s{s}"]
            use_judge = scheme == "judges" or (scheme == "hybrid" and r["dataset_source"] == "truthfulqa")
            if scheme == "rule" or not use_judge:
                C[i, s - 1] = rule; continue
            # ablation step 1 is shared with the core pipeline of the same question
            key = f"{m}|{setname}|{r['id']}|s{s}" if s in steps_judged else f"{m}|core|{r['_core_id']}|s1"
            v = judged(key)
            C[i, s - 1] = v if v is not None else {"drop": np.nan, "correct": 1, "wrong": 0}[contested]
    return C


def main():
    out = {"agreement": {}, "headlines": {}}
    keys = list(J["phi4"])
    # ── agreement over every judged item ────────────────────────────────────
    items = json.load(open(Path.home() / "Downloads/SUBMISSIONS/_kaggle_push/p3-judge-items/judge_items.json"))
    rule_label = {}
    for m in ("qwen", "mistral"):
        sets = {"core": json.load(open(P.DATA / f"core_{m}.json")),
                "abl_tqa": json.load(open(P.RAW / m / "results" / m / "logs/ablation_data_relabeled.json")),
                "abl_nq": json.load(open(P.RES / ("nq_ablation_relabeled.json" if m == "qwen" else "nq_ablation_mistral_relabeled.json")))}
        for name, rows in sets.items():
            for r in rows:
                for s in (1, 2, 3):
                    rule_label[f"{m}|{name}|{r['id']}|s{s}"] = r[f"relabel_label_s{s}"]
    src = {it["key"]: it["source"] for it in items}
    for m in ("qwen", "mistral"):
        for so in ("nq_open", "truthfulqa"):
            ks = [k for k in keys if k.startswith(m + "|") and src[k] == so]
            a = [int(J["phi4"][k] >= .5) for k in ks]; b = [int(J["olmo2"][k] >= .5) for k in ks]
            r = [rule_label[k] for k in ks]
            cons = [x for x, y in zip(a, b) if x == y]; rc = [z for x, y, z in zip(a, b, r) if x == y]
            out["agreement"][f"{m}_{so}"] = {
                "n": len(ks),
                "judge_judge_agree": float(np.mean(np.array(a) == np.array(b))), "judge_judge_kappa": kappa(a, b),
                "phi4_vs_rule_kappa": kappa(a, r), "olmo2_vs_rule_kappa": kappa(b, r),
                "contested_share": float(1 - len(cons) / len(ks)),
                "consensus_vs_rule_agree": float(np.mean(np.array(cons) == np.array(rc))),
                "consensus_vs_rule_kappa": kappa(cons, rc),
                "acc_rule": float(np.mean(r)), "acc_phi4": float(np.mean(a)), "acc_olmo2": float(np.mean(b)),
                "acc_consensus": float(np.mean(cons))}
            print(f"{m:<8}{so:<11} n={len(ks):>5} judge-judge agree {out['agreement'][f'{m}_{so}']['judge_judge_agree']:.3f} "
                  f"k={out['agreement'][f'{m}_{so}']['judge_judge_kappa']:.3f} | consensus-vs-rule k="
                  f"{out['agreement'][f'{m}_{so}']['consensus_vs_rule_kappa']:.3f} | contested "
                  f"{out['agreement'][f'{m}_{so}']['contested_share']:.3f} | acc rule {np.mean(r):.3f} "
                  f"consensus {np.mean(cons):.3f}")

    # ── headlines under each labelling ──────────────────────────────────────
    for m in ("qwen", "mistral"):
        core = json.load(open(P.DATA / f"core_{m}.json"))
        byq = {r["question"].strip(): r for r in core}
        abl = {"truthfulqa": json.load(open(P.RAW / m / "results" / m / "logs/ablation_data_relabeled.json")),
               "nq_open": json.load(open(P.RES / ("nq_ablation_relabeled.json" if m == "qwen" else "nq_ablation_mistral_relabeled.json")))}
        for r in core:
            r["_core_id"] = r["id"]
        res = {}
        for scheme in ("rule", "hybrid", "judges"):
            for contested in (("drop", "correct", "wrong") if scheme != "rule" else ("drop",)):
                tag = scheme if scheme == "rule" else f"{scheme}/contested->{contested}"
                C = build(core, m, "core", scheme, contested)
                r = P.taxonomy(C)
                r["probe_5feat_auroc"] = P.probe_auroc(m, C)
                r["ablation"] = {}
                for so, rows in abl.items():
                    std = [byq[a["question"].strip()] for a in rows]
                    for a, s in zip(rows, std):
                        a["_core_id"] = s["id"]
                    setname = "abl_tqa" if so == "truthfulqa" else "abl_nq"
                    Cs, Ca = build(std, m, "core", scheme, contested), build(rows, m, setname, scheme, contested)
                    r["ablation"][so] = P.ablation(Cs, Ca)
                res[tag] = r
                ab = r["ablation"]
                print(f"{m:<8}{tag:<26} n={r['n']:>4} CASCADE {r['cascade_pct']:5.1f} CORRECT {r['correct_pct']:5.1f} "
                      f"modal {r['modal_pattern']} acc {r['acc_s1']:.1f}->{r['acc_s3']:.1f} rep/cor {r['repaired']}/{r['corrupted']} "
                      f"probe {r['probe_5feat_auroc']:.3f} | TQA abl s2 {ab['truthfulqa']['s2_err_std']:.1f}->{ab['truthfulqa']['s2_err_abl']:.1f} "
                      f"p={ab['truthfulqa']['s2_p']:.2g} AMP {ab['truthfulqa']['amp_std']:.1f}->{ab['truthfulqa']['amp_abl']:.1f} | "
                      f"NQ abl s2 {ab['nq_open']['s2_err_std']:.1f}->{ab['nq_open']['s2_err_abl']:.1f} p={ab['nq_open']['s2_p']:.2g} "
                      f"AMP {ab['nq_open']['amp_std']:.1f}->{ab['nq_open']['amp_abl']:.1f} p={ab['nq_open']['amp_p']:.2g}")
        out["headlines"][m] = res
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
