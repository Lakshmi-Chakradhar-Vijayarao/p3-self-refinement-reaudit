"""
Part 6c: the reference-free monitor gap, re-measured with an independent
monitor (Phi-4) and under corrected labels. Exploratory (TEST_FAMILIES.md):
reported with paired bootstrap CIs, not a confirmatory test.

Oracle  : flag iff step 1 OR step 2 is wrong (needs the gold answer)
Monitor : flag iff Phi-4 calls step 1 OR step 2 SUSPECT (p_suspect >= 0.5)
Target  : step 3 wrong.  Population, rule and target are identical, so the
          only manipulated variable is access to the gold answer.
Labels  : original (as submitted), hybrid (NQ rule + TruthfulQA judge
          consensus), judges (consensus on both); contested pipelines dropped.
"""
import json
from pathlib import Path
import numpy as np
BASE = Path.home() / "Downloads/SUBMISSIONS/P3_v2"
M = json.load(open(BASE / "data/part6/monitor_phi4.json"))["p_suspect"]
J = {j: json.load(open(BASE / f"data/judges/judge_{j}_core.json"))["p_yes"] for j in ("phi4", "olmo2")}
def cons(k):
    a, b = J["phi4"][k] >= .5, J["olmo2"][k] >= .5
    return int(a) if a == b else None
def conf(flag, bad):
    tp, fp = int((flag & bad).sum()), int((flag & ~bad).sum()); fn, tn = int((~flag & bad).sum()), int((~flag & ~bad).sum())
    rec, spec = tp / max(1, tp + fn), tn / max(1, tn + fp)
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "recall": rec, "specificity": spec,
            "precision": tp / max(1, tp + fp), "balanced_accuracy": (rec + spec) / 2}
out = {}
for m in ("qwen", "mistral"):
    core = json.load(open(BASE / f"data/core_{m}.json"))
    for scheme in ("original", "hybrid", "judges"):
        L = []
        for r in core:
            row = []
            for s in (1, 2, 3):
                k = f"{m}|core|{r['id']}|s{s}"
                if scheme == "original" or (scheme == "hybrid" and r["dataset_source"] == "nq_open"):
                    row.append(r[f"relabel_label_s{s}"])
                else:
                    row.append(cons(k))
            L.append(row)
        keep = np.array([None not in row for row in L]); C = np.array([row for row, k in zip(L, keep) if k], dtype=int)
        ids = [r["id"] for r, k in zip(core, keep) if k]
        bad = C[:, 2] == 0; orc = (C[:, 0] == 0) | (C[:, 1] == 0)
        mon = np.array([M[f"{m}|core|{i}|s1"] >= .5 or M[f"{m}|core|{i}|s2"] >= .5 for i in ids])
        o, n = conf(orc, bad), conf(mon, bad)
        rng = np.random.default_rng(0); gaps = []
        for _ in range(10000):
            i = rng.integers(0, len(bad), len(bad))
            gaps.append(conf(orc[i], bad[i])["balanced_accuracy"] - conf(mon[i], bad[i])["balanced_accuracy"])
        missed = ~mon & bad
        persist = (C[:, 0] == 0) & (C[:, 1] == 0) & (C[:, 2] == 0)
        r = {"n": int(len(bad)), "oracle": o, "monitor_phi4": n,
             "gap_balanced_accuracy": o["balanced_accuracy"] - n["balanced_accuracy"],
             "gap_ci95": [float(np.quantile(gaps, .025)), float(np.quantile(gaps, .975))],
             "share_of_misses_that_are_persistent_111": float(persist[missed].mean()) if missed.any() else None}
        out[f"{m}/{scheme}"] = r
        print(f"{m:<8}{scheme:<9} n={r['n']:>4} oracle BA {o['balanced_accuracy']:.3f} (rec {o['recall']:.3f}) | Phi-4 monitor BA "
              f"{n['balanced_accuracy']:.3f} (rec {n['recall']:.3f} prec {n['precision']:.3f}) | gap {r['gap_balanced_accuracy']:.3f} "
              f"CI [{r['gap_ci95'][0]:.3f}, {r['gap_ci95'][1]:.3f}] | misses that are 111: {r['share_of_misses_that_are_persistent_111']:.3f}")
out["submitted_reference"] = {"monitor": "Qwen2.5-3B (judged its own Qwen outputs)", "balanced_accuracy": {"qwen": 0.540, "mistral": 0.535},
                              "gap": {"qwen": 0.375, "mistral": 0.362}}
json.dump(out, open(BASE / "artifact/results/part6_monitor_phi4.json", "w"), indent=1)
