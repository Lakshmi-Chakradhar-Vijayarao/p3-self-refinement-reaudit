"""
Part 3: does the full-vector probe predict step-3 failure beyond measured
question difficulty? Implements PREREG_PART3.md (commit 2f97378) exactly.

Difficulty d = share of k = 10 independent step-1 samples (T = 0.7) that are
correct (code/33). Probe = concat(h_s1, h_s2) -> StandardScaler -> PCA(100)
-> logistic (C = 1), 5-fold stratified CV, seed 42; score = out-of-fold
logit. Outcome y = greedy pipeline wrong at step 3.

    POP=nq_open (primary)   python 36_part3_difficulty_test.py
Primary population: NQ-open, labelled by the original rule (Part 2a: robust
across all 180 labellings). TruthfulQA waits for the Part 2b judges.
"""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from joblib import Parallel, delayed
from scipy.stats import chi2
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

spec = importlib.util.spec_from_file_location("p2", Path(__file__).with_name("32_part2_label_sensitivity.py"))
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
POP = os.environ.get("POP", "nq_open")
B = int(os.environ.get("B", 1000))
OUT = P.RES / f"part3_difficulty_test_{POP}.json"


# ── probe, exactly as submitted ─────────────────────────────────────────────
def oof_logit(X, y, seed=42):
    s = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        p = Pipeline([("scaler", StandardScaler()),
                      ("pca", PCA(n_components=min(100, X.shape[1], len(tr) - 2), random_state=seed)),
                      ("clf", LogisticRegression(max_iter=2000, random_state=seed, C=1.0))]).fit(X[tr], y[tr])
        s[te] = p.decision_function(X[te])
    return s


def within_stratum_auroc(score, y, strata):
    """Concordance over (positive, negative) pairs that share a stratum; ties count 1/2."""
    num = den = 0.0
    for g in np.unique(strata):
        m = strata == g
        pos, neg = score[m & (y == 1)], score[m & (y == 0)]
        if len(pos) == 0 or len(neg) == 0:
            continue
        diff = pos[:, None] - neg[None, :]
        num += (diff > 0).sum() + 0.5 * (diff == 0).sum(); den += diff.size
    return num / den if den else np.nan, den


def permute_within(y, strata, rng):
    yp = y.copy()
    for g in np.unique(strata):
        idx = np.where(strata == g)[0]
        yp[idx] = y[rng.permutation(idx)]
    return yp


def one_perm(X, y, strata, seed):
    yp = permute_within(y, strata, np.random.default_rng(seed))
    return within_stratum_auroc(oof_logit(X, yp), yp, strata)[0]


def lr_test(y, d, score):
    base = np.c_[d, d ** 2]
    m0 = sm.Logit(y, sm.add_constant(base)).fit(disp=0)
    m1 = sm.Logit(y, sm.add_constant(np.c_[base, score])).fit(disp=0)
    stat = 2 * (m1.llf - m0.llf)
    return {"lr_stat": float(stat), "p": float(chi2.sf(stat, 1)),
            "probe_coef": float(m1.params[-1]), "probe_se": float(m1.bse[-1])}


# ── data ────────────────────────────────────────────────────────────────────
def load(model, nqmap, tqamap):
    core = json.load(open(P.DATA / f"core_{model}.json"))
    H = np.load(P.DATA / f"core_{model}.npz")
    S = json.load(open(P.DATA / "difficulty" / f"difficulty_samples_{model}.json"))["rows"]
    assert [s["question"] for s in S] == [c["question"] for c in core]
    keep = np.array([c["dataset_source"] == POP for c in core])
    sample_correct = np.array([[P.label(P.nq_scores(t, nqmap[model][c["question"].strip()]), "nq_open", P.ORIGINAL)
                                for t in s["samples"]] for s, c, k in zip(S, core, keep) if k])
    y = np.array([1 - c["relabel_label_s3"] for c, k in zip(core, keep) if k])
    y1 = np.array([c["relabel_label_s1"] for c, k in zip(core, keep) if k])
    X = np.hstack([H["h_s1"], H["h_s2"]])[keep]
    qs = [c["question"].strip() for c, k in zip(core, keep) if k]
    return X, y, y1, sample_correct, qs


def analyse(model, X, y, y1, SC, extra_d=None):
    d = SC.mean(1); strata = np.round(d * 10).astype(int)
    score = oof_logit(X, y)
    T, npairs = within_stratum_auroc(score, y, strata)
    perms = np.array(Parallel(n_jobs=-1)(delayed(one_perm)(X, y, strata, 10_000 + b) for b in range(B)))
    p_perm = (1 + np.sum(perms >= T)) / (B + 1)
    rng = np.random.default_rng(0); boot = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        boot.append(within_stratum_auroc(score[i], y[i], strata[i])[0])
    per_stratum = {}
    for g in np.unique(strata):
        m = strata == g
        if (y[m] == 1).sum() >= 20 and (y[m] == 0).sum() >= 20:
            bs = [roc_auc_score(y[m][i], score[m][i]) for i in (rng.integers(0, m.sum(), m.sum()) for _ in range(2000))
                  if 0 < y[m][i].sum() < len(i)]
            per_stratum[f"d={g / 10:.1f}"] = {"n": int(m.sum()), "n_wrong": int(y[m].sum()),
                                              "auroc": float(roc_auc_score(y[m], score[m])),
                                              "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
    sens = {}
    T5, _ = within_stratum_auroc(score, y, np.round(SC[:, :5].mean(1) * 10).astype(int)); sens["k5_T"] = float(T5)
    agree = (SC == y1[:, None]).mean(1)                    # share of samples whose label matches greedy step 1
    sens["agree_greedy_T"] = float(within_stratum_auroc(score, y, np.round(agree * 10).astype(int))[0])
    if extra_d is not None:
        sens["cross_model_T"] = float(within_stratum_auroc(score[extra_d[0]], y[extra_d[0]], np.round(extra_d[1] * 10).astype(int))[0])
    res = {"n": int(len(y)), "wrong_rate_s3": float(y.mean()),
           "probe_auroc_overall": float(roc_auc_score(y, score)),
           "difficulty_auroc_overall": float(roc_auc_score(y, -d)),
           "d_distribution": {f"{g / 10:.1f}": int((strata == g).sum()) for g in range(11)},
           "within_stratum_auroc_T": float(T), "n_within_stratum_pairs": int(npairs),
           "T_boot_ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
           "perm_B": B, "perm_null_mean": float(perms.mean()), "perm_null_q95": float(np.quantile(perms, .95)),
           "p_perm_one_sided": float(p_perm),
           "lr_test": lr_test(y, d, score),
           "per_stratum": per_stratum,
           "step1_correct_subset_auroc": float(roc_auc_score(y[y1 == 1], score[y1 == 1])) if 0 < y[y1 == 1].sum() < (y1 == 1).sum() else None,
           "sensitivity": sens}
    print(f"\n== {model} {POP} n={len(y)} wrong={y.mean():.3f} | probe AUROC {res['probe_auroc_overall']:.3f} "
          f"| difficulty alone {res['difficulty_auroc_overall']:.3f}")
    print(f"   within-difficulty T = {T:.3f} CI [{res['T_boot_ci95'][0]:.3f}, {res['T_boot_ci95'][1]:.3f}] "
          f"| perm null mean {perms.mean():.3f} q95 {np.quantile(perms, .95):.3f} | p = {p_perm:.4f}")
    print(f"   LR test: {res['lr_test']}")
    print(f"   d distribution: {res['d_distribution']}")
    print(f"   per stratum: {per_stratum}")
    print(f"   sensitivity: {sens}")
    return res


def main():
    nqmap, tqamap = P.load_maps()
    data = {m: load(m, nqmap, tqamap) for m in ("qwen", "mistral")}
    # cross-model difficulty on the shared questions
    dq = {m: dict(zip(data[m][4], data[m][3].mean(1))) for m in data}
    out = {"prereg": "PREREG_PART3.md @ 2f97378", "population": POP}
    for m, other in (("qwen", "mistral"), ("mistral", "qwen")):
        X, y, y1, SC, qs = data[m]
        idx = np.array([i for i, q in enumerate(qs) if q in dq[other]])
        out[m] = analyse(m, X, y, y1, SC, (idx, np.array([dq[other][qs[i]] for i in idx])))
    ps = sorted((out[m]["p_perm_one_sided"], m) for m in ("qwen", "mistral"))
    holm = {ps[0][1]: min(1, 2 * ps[0][0])}; holm[ps[1][1]] = min(1, max(holm[ps[0][1]], ps[1][0]))
    for m in ("qwen", "mistral"):
        out[m]["p_holm"] = holm[m]
        out[m]["verdict"] = ("PROBE ADDS INFORMATION BEYOND DIFFICULTY" if holm[m] < 0.05
                             else "NO EVIDENCE THE PROBE ADDS INFORMATION BEYOND DIFFICULTY")
        print(f"{m}: Holm p = {holm[m]:.4f} -> {out[m]['verdict']}")
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
