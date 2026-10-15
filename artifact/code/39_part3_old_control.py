"""
Part 3, follow-ups to the pre-registered test (code/36). Not pre-registered;
reported as such.

 (a) Why the submitted control failed. The paper treated "step-1 correct" as
     holding difficulty fixed. If it did, measured difficulty d would not vary
     inside that subset and would not predict step-3 failure there.
 (b) dV5o's question, literally: control for difficulty WITHIN the
     step-1-correct population. Same probe, same within-stratum statistic,
     same refit permutation test (B = 1,000), restricted to that subset.
 (c) The sensitivity variant that gave 0.68 on Qwen stratifies by "share of
     samples agreeing with the greedy step-1 label". For a step-1-correct item
     that share is d; for a step-1-wrong item it is 1 - d. So one stratum
     pools the easiest correct questions with the hardest wrong ones. We show
     how much d still varies inside those strata.
Population: NQ-open (labels robust, Part 2a).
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
OUT = P.RES / "part3_old_control_nq_open.json"


def main():
    nqmap, tqamap = P.load_maps()
    out = {"population": "nq_open", "preregistered": False}
    for m in ("qwen", "mistral"):
        X, y, y1, SC, _ = T.load(m, nqmap, tqamap)
        d = SC.mean(1)
        c = y1 == 1
        r = {}
        # (a) does difficulty still vary, and still predict, inside step-1-correct?
        r["a_d_quantiles_step1_correct"] = [float(q) for q in np.quantile(d[c], [.1, .25, .5, .75, .9])]
        r["a_d_quantiles_step1_wrong"] = [float(q) for q in np.quantile(d[~c], [.1, .25, .5, .75, .9])]
        r["a_d_sd_step1_correct"] = float(d[c].std())
        r["a_difficulty_auroc_within_step1_correct"] = float(roc_auc_score(y[c], -d[c]))
        r["a_n_step1_correct"], r["a_wrong_s3_in_subset"] = int(c.sum()), int(y[c].sum())
        # the probe inside the subset, as the paper ran it (fit on the subset)
        sc_sub = T.oof_logit(X[c], y[c])
        r["a_probe_auroc_within_step1_correct"] = float(roc_auc_score(y[c], sc_sub))
        r["a_probe_vs_d_spearman_in_subset"] = float(__import__("scipy").stats.spearmanr(sc_sub, d[c]).correlation)
        # (b) difficulty-stratified test inside the subset
        strata = np.round(d[c] * 10).astype(int)
        Tobs, npairs = T.within_stratum_auroc(sc_sub, y[c], strata)
        perms = np.array(Parallel(n_jobs=-1)(delayed(T.one_perm)(X[c], y[c], strata, 20_000 + b) for b in range(B)))
        rng = np.random.default_rng(0); boot = []
        for _ in range(2000):
            i = rng.integers(0, c.sum(), c.sum())
            boot.append(T.within_stratum_auroc(sc_sub[i], y[c][i], strata[i])[0])
        r["b_within_stratum_T"] = float(Tobs); r["b_n_pairs"] = int(npairs)
        r["b_T_boot_ci95"] = [float(np.nanquantile(boot, .025)), float(np.nanquantile(boot, .975))]
        r["b_perm_null_mean"] = float(perms.mean())
        r["b_p_perm"] = float((1 + np.sum(perms >= Tobs)) / (B + 1))
        # (c) what the "agree with greedy" strata contain
        agree = (SC == y1[:, None]).mean(1)
        g = np.round(agree * 10).astype(int)
        r["c_d_sd_within_agree_strata_weighted"] = float(np.sqrt(sum((g == k).sum() * d[g == k].var() for k in np.unique(g)) / len(d)))
        r["c_d_sd_within_d_strata_weighted"] = float(np.sqrt(sum((np.round(d * 10) == k).sum() * d[np.round(d * 10) == k].var()
                                                             for k in np.unique(np.round(d * 10))) / len(d)))
        top = g == 10
        r["c_agree10_stratum"] = {"n": int(top.sum()), "share_step1_correct": float(c[top].mean()),
                                  "d_mean_if_step1_correct": float(d[top & c].mean()) if (top & c).any() else None,
                                  "d_mean_if_step1_wrong": float(d[top & ~c].mean()) if (top & ~c).any() else None}
        out[m] = r
        print(f"\n== {m}: step-1-correct n={r['a_n_step1_correct']} (step-3 wrong {r['a_wrong_s3_in_subset']})")
        print(f"  (a) d quantiles inside step-1-correct {np.round(r['a_d_quantiles_step1_correct'], 2)} "
              f"(step-1-wrong {np.round(r['a_d_quantiles_step1_wrong'], 2)}); sd {r['a_d_sd_step1_correct']:.3f}")
        print(f"      difficulty alone predicts step-3 failure INSIDE the subset: AUROC {r['a_difficulty_auroc_within_step1_correct']:.3f}; "
              f"probe {r['a_probe_auroc_within_step1_correct']:.3f}; Spearman(probe, d) {r['a_probe_vs_d_spearman_in_subset']:+.3f}")
        print(f"  (b) within difficulty, inside step-1-correct: T {Tobs:.3f} CI {np.round(r['b_T_boot_ci95'], 3)} "
              f"pairs {npairs} | null mean {perms.mean():.3f} | p {r['b_p_perm']:.3f}")
        print(f"  (c) residual sd of d within strata: agree-with-greedy {r['c_d_sd_within_agree_strata_weighted']:.3f} "
              f"vs d-strata {r['c_d_sd_within_d_strata_weighted']:.3f} | agree=1.0 stratum {r['c_agree10_stratum']}")
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
