"""
F1 under judge-consensus labels on NQ-open for Qwen2.5-3B and Mistral-7B
(TEST_FAMILIES.md Amendments 1-2: every confirmatory result is also shown under
judge labels). Same probe, statistic, refit permutation test (B = 1,000) and
bootstrap as code/36. Outcome: step-3 consensus label (contested pipelines
dropped). Difficulty: mean over 10 samples of the two judges' binary labels.
"""
import importlib.util, json, os
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
spec = importlib.util.spec_from_file_location("t3", Path(__file__).with_name("36_part3_difficulty_test.py"))
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
P = T.P
B = int(os.environ.get("B", 1000))
J = {j: {**json.load(open(P.DATA / "judges" / f"judge_{j}_core.json"))["p_yes"],
         **json.load(open(P.DATA / "judges" / f"judge_{j}_nqsamples.json"))["p_yes"]} for j in ("phi4", "olmo2")}
def cons(k):
    a, b = J["phi4"][k] >= .5, J["olmo2"][k] >= .5
    return int(a) if a == b else None
out = {"labels": "NQ-open judge consensus; contested pipelines dropped", "B": B}
for m in ("qwen", "mistral"):
    core = json.load(open(P.DATA / f"core_{m}.json")); H = np.load(P.DATA / f"core_{m}.npz")
    S = json.load(open(P.DATA / "difficulty" / f"difficulty_samples_{m}.json"))["rows"]
    X = np.hstack([H["h_s1"], H["h_s2"]]); idx, y, d = [], [], []
    for i, (c, s) in enumerate(zip(core, S)):
        if c["dataset_source"] != "nq_open": continue
        v = cons(f"{m}|core|{c['id']}|s3")
        if v is None: continue
        idx.append(i); y.append(1 - v)
        d.append(np.mean([(int(J["phi4"][f"{m}|sample|{s['id']}|k{k}"] >= .5) + int(J["olmo2"][f"{m}|sample|{s['id']}|k{k}"] >= .5)) / 2 for k in range(10)]))
    Xk, yk, dk = X[idx], np.array(y), np.array(d)
    strata = np.floor(dk * 10 + 0.5 + 1e-9).astype(int)
    score = T.oof_logit(Xk, yk); Tobs, npairs = T.within_stratum_auroc(score, yk, strata)
    perms = np.array(Parallel(n_jobs=-1)(delayed(T.one_perm)(Xk, yk, strata, 50_000 + b) for b in range(B)))
    rng = np.random.default_rng(0); boot = []
    for _ in range(2000):
        i = rng.integers(0, len(yk), len(yk)); boot.append(T.within_stratum_auroc(score[i], yk[i], strata[i])[0])
    p = float((1 + np.sum(perms >= Tobs)) / (B + 1))
    out[m] = {"n": int(len(yk)), "wrong_rate_s3": float(yk.mean()), "probe_auroc_overall": float(roc_auc_score(yk, score)),
              "difficulty_auroc_overall": float(roc_auc_score(yk, -dk)), "within_stratum_T": float(Tobs), "n_pairs": int(npairs),
              "T_boot_ci95": [float(np.nanquantile(boot, .025)), float(np.nanquantile(boot, .975))],
              "perm_null_mean": float(perms.mean()), "p_perm_one_sided": p, "lr_test": T.lr_test(yk, dk, score)}
    print(f"{m} NQ-open consensus n={len(yk)} | probe {out[m]['probe_auroc_overall']:.3f} difficulty {out[m]['difficulty_auroc_overall']:.3f} | "
          f"within-d T {Tobs:.3f} CI [{out[m]['T_boot_ci95'][0]:.3f}, {out[m]['T_boot_ci95'][1]:.3f}] p {p:.3f} LR p {out[m]['lr_test']['p']:.3f}", flush=True)
ps = sorted((out[m]["p_perm_one_sided"], m) for m in ("qwen", "mistral"))
h0 = min(1, 2 * ps[0][0]); out[ps[0][1]]["p_holm"] = h0; out[ps[1][1]]["p_holm"] = min(1, max(h0, ps[1][0]))
json.dump(out, open(P.RES / "part3_f1_consensus_nq.json", "w"), indent=1)
print({m: round(out[m]["p_holm"], 3) for m in ("qwen", "mistral")})
