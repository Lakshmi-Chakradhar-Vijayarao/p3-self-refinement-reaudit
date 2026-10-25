"""
Part 6a analysis: Qwen3-8B, the third model.

 F1b (pre-registered, PREREG_PART3.md Amendment 1): within-difficulty
     permutation test on NQ-open (n = 683), NQ rule labels, B = 1,000,
     full refit; probe concat(h_s1, h_s2) -> scaler -> PCA-100 -> logistic.
     Also reported under judge-consensus labels (TEST_FAMILIES Amendment 1).
 Descriptive, under rule-hybrid (NQ rule, TruthfulQA judge consensus) and
 judge-consensus labels: taxonomy, accuracy trajectory, critique
 repair/corrupt with exact McNemar (family F3), context ablation on every
 pipeline (exploratory: F2 was fixed at the two original models), and
 judge-judge / judge-rule agreement.
"""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from datasets import load_dataset
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score, roc_auc_score

spec = importlib.util.spec_from_file_location("t3", Path(__file__).with_name("36_part3_difficulty_test.py"))
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
P = T.P
B = int(os.environ.get("B", 1000))
D = P.DATA / "qwen3"
OUT = P.RES / "part6_qwen3.json"
J = {j: json.load(open(P.DATA / "judges" / f"judge_{j}_qwen3.json"))["p_yes"] for j in ("phi4", "olmo2")}


def cons(k):
    a, b = J["phi4"][k] >= .5, J["olmo2"][k] >= .5
    return int(a) if a == b else None


def main():
    rows = json.load(open(D / "qwen3_pipeline.json"))["rows"]
    S = json.load(open(D / "difficulty_samples_qwen3.json"))["rows"]
    H = np.load(D / "qwen3_hidden.npz")
    assert [r["question"] for r in rows] == [s["question"] for s in S]
    nq = load_dataset("google-research-datasets/nq_open", split="train").shuffle(seed=42).select(range(683))
    nqmap = {x["question"].strip(): list(x["answer"]) for x in nq}
    rule = lambda t, q: P.label(P.nq_scores(t, nqmap[q.strip()]), "nq_open", P.ORIGINAL)
    src = np.array([r["dataset_source"] for r in rows])
    out = {"model": "Qwen/Qwen3-8B", "n": len(rows)}

    # ── labels: n x 5 (s1, s2, s3, noctx s2, noctx s3); NaN = contested ─────
    def lab(scheme):
        L = np.full((len(rows), 5), np.nan)
        for i, r in enumerate(rows):
            keys = [f"qwen3|core|{r['id']}|s{s}" for s in (1, 2, 3)] + [f"qwen3|noctx|{r['id']}|s{s}" for s in (2, 3)]
            texts = [r["step1_output"], r["step2_output"], r["step3_output"], r["noctx_step2_output"], r["noctx_step3_output"]]
            for c, (k, t) in enumerate(zip(keys, texts)):
                if r["dataset_source"] == "nq_open" and scheme == "hybrid":
                    L[i, c] = rule(t, r["question"])
                else:
                    v = cons(k); L[i, c] = np.nan if v is None else v
        return L

    labels = {"hybrid": lab("hybrid"), "judges": lab("judges")}

    # ── agreement ──────────────────────────────────────────────────────────
    ag = {}
    for so in ("nq_open", "truthfulqa"):
        ks = [f"qwen3|core|{r['id']}|s{s}" for r in rows if r["dataset_source"] == so for s in (1, 2, 3)]
        a = [int(J["phi4"][k] >= .5) for k in ks]; b = [int(J["olmo2"][k] >= .5) for k in ks]
        ag[so] = {"judge_judge_kappa": float(cohen_kappa_score(a, b)), "contested_share": float(np.mean(np.array(a) != np.array(b)))}
        if so == "nq_open":
            rl = [rule(r[f"step{s}_output"], r["question"]) for r in rows if r["dataset_source"] == so for s in (1, 2, 3)]
            agree = [i for i in range(len(a)) if a[i] == b[i]]
            ag[so]["consensus_vs_rule_kappa"] = float(cohen_kappa_score([a[i] for i in agree], [rl[i] for i in agree]))
    out["agreement"] = ag
    print("agreement", json.dumps(ag))

    # ── descriptive: taxonomy, accuracy, critique, ablation ────────────────
    out["descriptive"] = {}
    for scheme, L in labels.items():
        for so in ("nq_open", "truthfulqa", "all"):
            m = (src == so) if so != "all" else np.ones(len(rows), bool)
            C = L[m][:, :3]; ok = ~np.isnan(C).any(1); C = C[ok].astype(int)
            tax = P.taxonomy(C)
            rep, cor = tax["repaired"], tax["corrupted"]
            tax["critique_mcnemar_p"] = float(binomtest(cor, rep + cor, .5).pvalue) if rep + cor else 1.0
            A = L[m]; okA = ~np.isnan(A).any(1); A = A[okA].astype(int)
            std, abl = A[:, :3], np.c_[A[:, 0], A[:, 3:]]
            tax["ablation"] = P.ablation(std.astype(float), abl.astype(float))
            out["descriptive"][f"{scheme}/{so}"] = tax
            ab = tax["ablation"]
            print(f"{scheme:<7}{so:<11} n={tax['n']:>4} CASCADE {tax['cascade_pct']:5.1f} CORRECT {tax['correct_pct']:5.1f} "
                  f"modal {tax['modal_pattern']} acc {tax['acc_s1']:.1f}->{tax['acc_s3']:.1f} rep/cor {rep}/{cor} "
                  f"(p={tax['critique_mcnemar_p']:.3g}) | abl n={ab['n_wrong']}/{ab['n_correct']} s2err "
                  f"{ab['s2_err_std']:.1f}->{ab['s2_err_abl']:.1f} p={ab['s2_p']:.2g} AMP {ab['amp_std']:.1f}->{ab['amp_abl']:.1f} p={ab['amp_p']:.2g}")

    # ── F1b: pre-registered difficulty test on NQ-open ─────────────────────
    X = np.hstack([H["h_s1"].astype(np.float32), H["h_s2"].astype(np.float32)])
    nqm = src == "nq_open"
    out["F1b"] = {}
    for scheme in ("rule (pre-registered)", "judge consensus (Amendment 1 sensitivity)"):
        if scheme.startswith("rule"):
            y = np.array([1 - rule(r["step3_output"], r["question"]) if r["dataset_source"] == "nq_open" else 0 for r in rows])
            d = np.array([np.mean([rule(t, s["question"]) for t in s["samples"]]) if s["dataset_source"] == "nq_open" else 0.0 for s in S])
            keep = nqm.copy()
        else:
            y3 = np.array([cons(f"qwen3|core|{r['id']}|s3") for r in rows], dtype=object)
            d = np.array([np.mean([(int(J["phi4"][f"qwen3|sample|{s['id']}|k{k}"] >= .5) + int(J["olmo2"][f"qwen3|sample|{s['id']}|k{k}"] >= .5)) / 2
                                   for k in range(10)]) for s in S])
            keep = nqm & np.array([v is not None for v in y3])
            y = np.array([1 - v if v is not None else 0 for v in y3])
        Xk, yk, dk = X[keep], y[keep].astype(int), d[keep]
        strata = np.floor(dk * 10 + 0.5 + 1e-9).astype(int)
        score = T.oof_logit(Xk, yk)
        Tobs, npairs = T.within_stratum_auroc(score, yk, strata)
        perms = np.array(Parallel(n_jobs=-1)(delayed(T.one_perm)(Xk, yk, strata, 40_000 + b) for b in range(B)))
        rng = np.random.default_rng(0); boot = []
        for _ in range(2000):
            i = rng.integers(0, len(yk), len(yk)); boot.append(T.within_stratum_auroc(score[i], yk[i], strata[i])[0])
        p = float((1 + np.sum(perms >= Tobs)) / (B + 1))
        r = {"n": int(len(yk)), "wrong_rate_s3": float(yk.mean()), "probe_auroc_overall": float(roc_auc_score(yk, score)),
             "difficulty_auroc_overall": float(roc_auc_score(yk, -dk)), "within_stratum_T": float(Tobs), "n_pairs": int(npairs),
             "T_boot_ci95": [float(np.nanquantile(boot, .025)), float(np.nanquantile(boot, .975))],
             "perm_null_mean": float(perms.mean()), "p_perm_one_sided": p, "lr_test": T.lr_test(yk, dk, score),
             "verdict": "PROBE ADDS INFORMATION BEYOND DIFFICULTY" if p < 0.05 else "NO EVIDENCE THE PROBE ADDS INFORMATION BEYOND DIFFICULTY"}
        out["F1b"][scheme] = r
        print(f"F1b [{scheme}] n={r['n']} wrong {r['wrong_rate_s3']:.3f} | probe {r['probe_auroc_overall']:.3f} difficulty "
              f"{r['difficulty_auroc_overall']:.3f} | within-d T {Tobs:.3f} CI [{r['T_boot_ci95'][0]:.3f}, {r['T_boot_ci95'][1]:.3f}] "
              f"null {perms.mean():.3f} p {p:.3f} | LR p {r['lr_test']['p']:.3f} -> {r['verdict']}", flush=True)
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
