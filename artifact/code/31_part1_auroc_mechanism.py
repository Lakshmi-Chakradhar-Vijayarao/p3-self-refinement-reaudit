"""
Part 1: why was the early-detection AUROC above chance under ROUGE-L labels?

The submitted paper explained AUROC 0.61-0.66 under ROUGE labels by class
imbalance ("almost any classifier looks predictive against a near-degenerate,
~98%-positive label"). Two reviewers correctly objected: imbalance does not
inflate AUROC -- a constant classifier scores 0.5 at any prevalence. This
script measures what does.

Hypothesis (stated before running): the probe's features are hidden-state
NORMS, and last-token norms scale with sequence length; ROUGE-L against a short
reference penalises long answers. If both hold, the ROUGE label and the probe
share a common cause -- answer length -- and the probe reads length, not error.

Tests, both models, identical CV to the original (StandardScaler + logistic,
StratifiedKFold(5, shuffle, 42)):
  A. reproduce the original AUROCs under ROUGE and under corrected labels;
  B. length-only baselines (step-1/2/3 character and word counts) under each;
  C. how strongly the norm features track length (Spearman);
  D. the probe after its length component is removed (features residualised
     on length INSIDE each training fold, so nothing leaks);
  E. probe + length together vs length alone (does the probe add anything?).

Labels: ROUGE label_s* uses 1 = WRONG; corrected relabel_label_s* uses
1 = CORRECT. Both are converted to "wrong" through label_wrong() below and
nowhere else.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path.home() / "Downloads/SUBMISSIONS/P3_v2/data"
OUT = Path(__file__).resolve().parent.parent / "results" / "part1_auroc_mechanism.json"


def label_wrong(rows, scheme, step):
    """The only place label conventions are interpreted."""
    if scheme == "rouge":
        return np.array([int(r[f"label_s{step}"]) for r in rows])        # 1 = wrong
    if scheme == "corrected":
        return np.array([1 - int(r[f"relabel_label_s{step}"]) for r in rows])  # 1 = correct
    raise ValueError(scheme)


def features(H):
    n1, n2, n3 = (np.linalg.norm(H[k], axis=1, keepdims=True) for k in ("h_s1", "h_s2", "h_s3"))
    cos12 = np.sum(H["h_s1"] * H["h_s2"], axis=1, keepdims=True) / (n1 * n2 + 1e-8)
    drift = np.linalg.norm(H["h_s2"] - H["h_s1"], axis=1, keepdims=True)
    return {"late_norm_s3": n3,
            "early_3feat": np.hstack([n1, n2, n2 - n1]),
            "early_5feat": np.hstack([n1, n2, n2 - n1, cos12, drift])}


def lengths(rows):
    return np.array([[r[f"step{s}_output_chars"], r[f"step{s}_output_words"]] for r in rows
                     for s in (1,)]).reshape(len(rows), -1)


def all_lengths(rows):
    cols = []
    for s in (1, 2, 3):
        cols.append([r[f"step{s}_output_chars"] for r in rows])
        cols.append([r[f"step{s}_output_words"] for r in rows])
    return np.array(cols, dtype=float).T


def cv_auroc(X, y, L=None, residualise=False):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    aucs = []
    for tr, te in skf.split(X, y):
        Xtr, Xte = X[tr].copy(), X[te].copy()
        if residualise:
            reg = LinearRegression().fit(L[tr], Xtr)          # fit on the training fold only
            Xtr, Xte = Xtr - reg.predict(L[tr]), Xte - reg.predict(L[te])
        pipe = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=1000, random_state=42))])
        pipe.fit(Xtr, y[tr])
        aucs.append(roc_auc_score(y[te], pipe.predict_proba(Xte)[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs))


def main():
    out = {}
    for m in ("qwen", "mistral"):
        rows = json.load(open(DATA / f"core_{m}.json"))
        H = np.load(DATA / f"core_{m}.npz")
        F = features(H)
        L = all_lengths(rows)
        res = {"n": len(rows)}
        print(f"\n===== {m} (n={len(rows)}) =====")
        for scheme in ("rouge", "corrected"):
            y = label_wrong(rows, scheme, 3)
            r = {"wrong_rate_s3": float(y.mean())}
            for name, X in F.items():
                r[f"{name}_auroc"] = cv_auroc(X, y)[0]
            r["length_only_auroc"] = cv_auroc(L, y)[0]
            r["early_5feat_length_residualised_auroc"] = cv_auroc(F["early_5feat"], y, L, residualise=True)[0]
            r["early_5feat_plus_length_auroc"] = cv_auroc(np.hstack([F["early_5feat"], L]), y)[0]
            # does the label itself track length?  (univariate AUROC of step-3 length)
            r["step3_chars_vs_label_auroc"] = float(roc_auc_score(y, L[:, 4]))
            res[scheme] = r
            print(f"  [{scheme:<9}] wrong rate {y.mean():.3f} | 5-feat {r['early_5feat_auroc']:.3f} "
                  f"3-feat {r['early_3feat_auroc']:.3f} late {r['late_norm_s3_auroc']:.3f} | "
                  f"length-only {r['length_only_auroc']:.3f} | 5-feat with length removed "
                  f"{r['early_5feat_length_residualised_auroc']:.3f} | 5-feat+length "
                  f"{r['early_5feat_plus_length_auroc']:.3f} | step-3 chars alone vs label "
                  f"{r['step3_chars_vs_label_auroc']:.3f}")
        # C: how much do the norm features track length?
        rho = {}
        for k, idx in (("norm_s1~chars_s1", (0, 0)), ("norm_s2~chars_s2", (1, 2)), ("norm_s3~chars_s3", (None, 4))):
            col = F["late_norm_s3"][:, 0] if idx[0] is None else F["early_5feat"][:, idx[0]]
            rho[k] = float(stats.spearmanr(col, L[:, idx[1]]).correlation)
        res["norm_length_spearman"] = rho
        print("  norm vs length (Spearman):", {k: round(v, 3) for k, v in rho.items()})
        out[m] = res
    json.dump(out, open(OUT, "w"), indent=2)
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()


# ── E (proper version): does the probe add anything beyond length? ──────────
# Out-of-fold predictions for "length only" and "length + probe" from the same
# folds, repeated over 5 CV seeds; Delta-AUROC with a paired bootstrap over
# pipelines (2,000 resamples) on the seed-averaged out-of-fold scores.
def oof(X, y, seed):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    p = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        pipe = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=1000, random_state=42))])
        pipe.fit(X[tr], y[tr]); p[te] = pipe.predict_proba(X[te])[:, 1]
    return p


def incremental(rows, H, scheme, n_boot=2000):
    y = label_wrong(rows, scheme, 3)
    F = features(H)["early_5feat"]; L = all_lengths(rows)
    pL = np.mean([oof(L, y, s) for s in range(5)], axis=0)
    pLF = np.mean([oof(np.hstack([L, F]), y, s) for s in range(5)], axis=0)
    rng = np.random.default_rng(0)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], pLF[i]) - roc_auc_score(y[i], pL[i]))
    d = np.array(d)
    return {"auroc_length_only": float(roc_auc_score(y, pL)),
            "auroc_length_plus_probe": float(roc_auc_score(y, pLF)),
            "delta": float(roc_auc_score(y, pLF) - roc_auc_score(y, pL)),
            "delta_ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
            "p_delta_le_0": float(np.mean(d <= 0))}


if __name__ == "__main__" and True:
    res = json.load(open(OUT))
    for m in ("qwen", "mistral"):
        rows = json.load(open(DATA / f"core_{m}.json")); H = np.load(DATA / f"core_{m}.npz")
        for scheme in ("rouge", "corrected"):
            r = incremental(rows, H, scheme)
            res[m][scheme]["probe_beyond_length"] = r
            print(f"{m:<8} {scheme:<9} length {r['auroc_length_only']:.3f} -> +probe "
                  f"{r['auroc_length_plus_probe']:.3f} | delta {r['delta']:+.3f} "
                  f"CI [{r['delta_ci95'][0]:+.3f},{r['delta_ci95'][1]:+.3f}] | P(delta<=0) {r['p_delta_le_0']:.3f}")
    res["pilot_note"] = ("The submitted paper's 0.610-0.662 is the March pilot (n=600, "
                         "fail-chain/results/logs/cascade_prediction.json), not these runs.")
    json.dump(res, open(OUT, "w"), indent=2)
