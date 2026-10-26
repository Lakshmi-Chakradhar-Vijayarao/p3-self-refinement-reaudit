"""
Collect every number the rebuilt paper cites into results/paper_numbers.json,
from the committed result files only. Computes the F2 Holm correction
(context contamination, 8 tests, TEST_FAMILIES.md) under the primary labels
(hybrid: NQ rule, TruthfulQA judge consensus, contested dropped).
The verifier (code/53) checks the paper against this file.
"""
import json
from pathlib import Path
R = Path.home() / "Downloads/SUBMISSIONS/P3_v2/artifact/results"
L = lambda f: json.load(open(R / f))
p1, s2, ja = L("part1_auroc_mechanism.json"), L("part2_label_sensitivity.json"), L("part2_judge_agreement.json")
au, d1, d2 = L("part2_audit_agreement_audit_ai_adjudicator.json"), L("part3_difficulty_test_nq_open.json"), L("part3_difficulty_test_secondary.json")
oc, q3, mo, pr = L("part3_old_control_nq_open.json"), L("part6_qwen3.json"), L("part6_monitor_phi4.json"), L("part6_prompt2.json")
N = {}
for m in ("qwen", "mistral"):
    o = next(r for r in s2["labellings"] if r["original"])[m]
    N[f"{m}.rule.cascade"], N[f"{m}.rule.correct"] = o["cascade_pct"], o["correct_pct"]
    N[f"{m}.rule.acc_s1"], N[f"{m}.rule.acc_s3"] = o["acc_s1"], o["acc_s3"]
    N[f"{m}.p1.length_rouge"] = p1[m]["rouge"]["length_only_auroc"]
    N[f"{m}.p1.probe_rouge"] = p1[m]["rouge"]["early_5feat_auroc"]
    N[f"{m}.p1.probe_corrected"] = p1[m]["corrected"]["early_5feat_auroc"]
    N[f"{m}.p1.delta"] = p1[m]["rouge"]["probe_beyond_length"]["delta"]
    N[f"{m}.p1.delta_ci"] = p1[m]["rouge"]["probe_beyond_length"]["delta_ci95"]
    for so in ("nq_open", "truthfulqa"):
        a = ja["agreement"][f"{m}_{so}"]
        N[f"{m}.{so}.kappa_jj"], N[f"{m}.{so}.kappa_cons_rule"] = a["judge_judge_kappa"], a["consensus_vs_rule_kappa"]
        N[f"{m}.{so}.contested"] = a["contested_share"]
    h = ja["headlines"][m]["hybrid/contested->drop"]
    N[f"{m}.hyb.n"], N[f"{m}.hyb.cascade"], N[f"{m}.hyb.correct"] = h["n"], h["cascade_pct"], h["correct_pct"]
    N[f"{m}.hyb.acc_s1"], N[f"{m}.hyb.acc_s3"] = h["acc_s1"], h["acc_s3"]
    N[f"{m}.hyb.rep"], N[f"{m}.hyb.cor"] = h["repaired"], h["corrupted"]
    N[f"{m}.hyb.ablation"] = h["ablation"]
    N[f"{m}.F1.nq"] = d1[m]
    N[f"{m}.F1.tqa"], N[f"{m}.F1.pooled"] = d2[m]["truthfulqa"], d2[m]["pooled"]
    N[f"{m}.oldctl"] = oc[m]
    for sc in ("original", "hybrid", "judges"):
        N[f"{m}.monitor.{sc}"] = mo[f"{m}/{sc}"]
    N[f"{m}.p2"] = pr[f"hybrid/{m}/all"]
N["qwen3.F1b"], N["qwen3.desc"], N["qwen3.agreement"] = q3["F1b"], q3["descriptive"], q3["agreement"]
N["audit"] = {k: au[k] for k in ("truthfulqa", "nq_open", "all")}
N["F3"] = pr["F3_hybrid"]
N["F1.consensus"] = L("part3_f1_consensus_nq.json")
# F2: 2 models x 2 sources x 2 arms, Holm, hybrid labels
f2 = {}
for m in ("qwen", "mistral"):
    for so in ("truthfulqa", "nq_open"):
        a = N[f"{m}.hyb.ablation"][so]
        f2[f"{m}/{so}/s2err"] = a["s2_p"]; f2[f"{m}/{so}/amplified"] = a["amp_p"]
order = sorted(f2, key=f2.get); holm, run = {}, 0.0
for i, k in enumerate(order):
    run = max(run, min(1.0, (8 - i) * f2[k])); holm[k] = run
N["F2"] = {"p_raw": f2, "p_holm": holm}
json.dump(N, open(R / "paper_numbers.json", "w"), indent=1, default=float)
for k in order: print(f"F2 {k:<28} raw {f2[k]:.4g}  holm {holm[k]:.4g}")
for m in ("qwen", "mistral"):
    for so in ("truthfulqa", "nq_open"):
        a = N[f"{m}.hyb.ablation"][so]
        print(f"{m} {so}: s1-wrong n={a['n_wrong']} s2err {a['s2_err_std']:.1f}->{a['s2_err_abl']:.1f} | s1-correct n={a['n_correct']} AMP {a['amp_std']:.1f}->{a['amp_abl']:.1f}")
print("hyb:", {m: (N[f'{m}.hyb.n'], round(N[f'{m}.hyb.cascade'],2), round(N[f'{m}.hyb.correct'],2), round(N[f'{m}.hyb.acc_s1'],2), round(N[f'{m}.hyb.acc_s3'],2)) for m in ('qwen','mistral')})
