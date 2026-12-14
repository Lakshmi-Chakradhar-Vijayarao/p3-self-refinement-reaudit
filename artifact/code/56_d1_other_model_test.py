"""
D1 (PREREG_PART3.md, Amendment 3): permutation test of the probe within strata
of the OTHER model's measured difficulty, on the NQ-open questions both Qwen2.5
and Mistral answered. Reuses code/36's probe, statistic and loaders unchanged.

    python 56_d1_other_model_test.py
"""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

os.environ.setdefault("POP", "nq_open")
spec = importlib.util.spec_from_file_location("t3", Path(__file__).with_name("36_part3_difficulty_test.py"))
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
P = T.P
B = int(os.environ.get("B", 1000))
OUT = P.RES / "part3_d1_other_model_test.json"


def perm_stat(X, y, shared, strata_b, seed):
    rng = np.random.default_rng(seed)
    yp = y.copy()
    ys = yp[shared]
    for g in np.unique(strata_b):
        idx = np.where(strata_b == g)[0]
        ys[idx] = ys[rng.permutation(idx)]
    yp[shared] = ys
    s = T.oof_logit(X, yp)
    return T.within_stratum_auroc(s[shared], yp[shared], strata_b)[0]


def main():
    nqmap, tqamap = P.load_maps()
    data = {m: T.load(m, nqmap, tqamap) for m in ("qwen", "mistral")}
    dq = {m: dict(zip(data[m][4], data[m][3].mean(1))) for m in data}
    out = {"prereg": "PREREG_PART3.md, Amendment 3", "population": "nq_open, shared questions", "B": B}
    for m, other in (("qwen", "mistral"), ("mistral", "qwen")):
        X, y, y1, SC, qs = data[m]
        shared = np.array([i for i, q in enumerate(qs) if q in dq[other]])
        sb = np.round(np.array([dq[other][qs[i]] for i in shared]) * 10).astype(int)
        sa = np.round(SC[shared].mean(1) * 10).astype(int)
        score = T.oof_logit(X, y)
        Tb, nb = T.within_stratum_auroc(score[shared], y[shared], sb)
        Ta, na = T.within_stratum_auroc(score[shared], y[shared], sa)
        perms = np.array(Parallel(n_jobs=-1)(delayed(perm_stat)(X, y, shared, sb, 50_000 + b) for b in range(B)))
        p = (1 + np.sum(perms >= Tb)) / (B + 1)
        rng = np.random.default_rng(0); bb, ba, bd = [], [], []
        ss, ys_ = score[shared], y[shared]
        for _ in range(2000):
            i = rng.integers(0, len(shared), len(shared))
            tb = T.within_stratum_auroc(ss[i], ys_[i], sb[i])[0]; ta = T.within_stratum_auroc(ss[i], ys_[i], sa[i])[0]
            bb.append(tb); ba.append(ta); bd.append(tb - ta)
        q = lambda v: [float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))]
        out[m] = {"other_model": other, "n_shared": int(len(shared)), "n_wrong_shared": int(y[shared].sum()),
                  "T_b_other_strata": float(Tb), "pairs_b": int(nb), "T_b_ci95": q(bb),
                  "T_a_own_strata": float(Ta), "pairs_a": int(na), "T_a_ci95": q(ba),
                  "diff_b_minus_a": float(Tb - Ta), "diff_ci95": q(bd),
                  "perm_null_mean": float(perms.mean()), "perm_null_q95": float(np.quantile(perms, .95)),
                  "p_perm_one_sided": float(p)}
        print(m, json.dumps(out[m]), flush=True)
    ps = sorted((out[m]["p_perm_one_sided"], m) for m in ("qwen", "mistral"))
    holm = {ps[0][1]: min(1, 2 * ps[0][0])}; holm[ps[1][1]] = min(1, max(holm[ps[0][1]], ps[1][0]))
    for m in ("qwen", "mistral"):
        out[m]["p_holm"] = holm[m]
        lo, hi = out[m]["T_b_ci95"]
        if holm[m] < 0.05:
            v = "PROBE ADDS INFORMATION BEYOND OTHER-MODEL DIFFICULTY"
            if out[m]["diff_ci95"][0] > 0:
                v += "; SAME-MODEL DIFFICULTY ABSORBS SIGNAL OTHER-MODEL DIFFICULTY LEAVES IN"
        else:
            v = "NO EVIDENCE BEYOND OTHER-MODEL DIFFICULTY" + (" (UNDERPOWERED)" if lo < 0.5 < 0.6 < hi else "")
        out[m]["verdict"] = v
        print(f"{m}: Holm p = {holm[m]:.4f} -> {v}")
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
