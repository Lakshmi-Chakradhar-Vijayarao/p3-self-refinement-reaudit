"""
Verifier for paper_v2/main.tex: every cited number is checked against the
committed result files (results/paper_numbers.json, built by code/52), and a
set of guards fails if any withdrawn claim or phrasing reappears.

    python 53_verify_paper.py      # exit code 1 on any failure
"""
import json, re, sys
from pathlib import Path
BASE = Path.home() / "Downloads/SUBMISSIONS/P3_v2"
TEX = (BASE / "paper_v2/main.tex").read_text()
FLAT = " ".join(TEX.split())
N = json.load(open(BASE / "artifact/results/paper_numbers.json"))
ok, bad = 0, []


def check(label, text, value, fmt):
    """`text` must appear in the paper, and `value` formatted with `fmt` must equal the number printed in it."""
    global ok
    shown = fmt.format(value)
    if shown not in text:
        bad.append(f"{label}: result gives {shown}, which the cited text does not contain: {text!r}"); return
    if text not in FLAT:
        bad.append(f"{label}: text not found in paper: {text!r}"); return
    ok += 1


def guard(label, pattern, must_absent=True):
    global ok
    hit = re.search(pattern, FLAT, re.I)
    if bool(hit) == must_absent:
        bad.append(f"GUARD {label}: {'found' if hit else 'missing'} /{pattern}/" + (f" -> {hit.group(0)!r}" if hit else ""))
    else:
        ok += 1


q, m = "qwen", "mistral"
# taxonomy and the ROUGE artifact
check("rule cascade qwen", "under the rule labels the figures are $67.04\\%$", N[f"{q}.rule.cascade"], "{:.2f}")
check("rule correct qwen", "$67.04\\%$ and $25.28\\%$", N[f"{q}.rule.correct"], "{:.2f}")
check("rule cascade mistral", "becoming $49.33\\%$", N[f"{m}.rule.cascade"], "{:.2f}")
check("rule correct mistral", "$49.33\\%$ and $38.33\\%$", N[f"{m}.rule.correct"], "{:.2f}")
check("abstract cascade", "falls to $67.04\\%$", N[f"{q}.rule.cascade"], "{:.2f}")
# Part 1: length
check("length qwen", "at AUROC $0.744$ (Qwen)", N[f"{q}.p1.length_rouge"], "{:.3f}")
check("length mistral", "and $0.748$ (Mistral)", N[f"{m}.p1.length_rouge"], "{:.3f}")
check("probe rouge", "scalar probe ($0.590$/$0.618$)", N[f"{q}.p1.probe_rouge"], "{:.3f}")
check("probe rouge m", "($0.590$/$0.618$)", N[f"{m}.p1.probe_rouge"], "{:.3f}")
check("delta qwen", "by $+0.005$", N[f"{q}.p1.delta"], "{:+.3f}")
check("delta ci qwen lo", "[$-0.040$, $+0.048$]", N[f"{q}.p1.delta_ci"][0], "{:.3f}")
check("delta ci qwen hi", "[$-0.040$, $+0.048$]", N[f"{q}.p1.delta_ci"][1], "{:+.3f}")
check("delta mistral", "and $+0.008$ [$-0.002$, $+0.018$]", N[f"{m}.p1.delta"], "{:+.3f}")
check("probe corrected", "($0.514$/$0.513$ for the probe)", N[f"{q}.p1.probe_corrected"], "{:.3f}")
check("probe corrected m", "($0.514$/$0.513$ for the probe)", N[f"{m}.p1.probe_corrected"], "{:.3f}")
# Part 2: agreement
for mm, nq_jj, tq_jj, nq_cr, tq_cr in ((q, "0.77", "0.56", "0.70", "0.26"), (m, "0.75", "0.55", "0.69", "0.37")):
    check(f"{mm} nq jj", f"{nq_jj} & ", N[f"{mm}.nq_open.kappa_jj"], "{:.2f}")
    check(f"{mm} tqa jj", f"{tq_jj} & ", N[f"{mm}.truthfulqa.kappa_jj"], "{:.2f}")
    check(f"{mm} nq cons-rule", f"& {nq_cr} &", N[f"{mm}.nq_open.kappa_cons_rule"], "{:.2f}")
    check(f"{mm} tqa cons-rule", f"& {tq_cr} &", N[f"{mm}.truthfulqa.kappa_cons_rule"], "{:.2f}")
check("qwen3 nq jj", "Qwen3-8B & NQ-open & 0.79", N["qwen3.agreement"]["nq_open"]["judge_judge_kappa"], "{:.2f}")
check("qwen3 tqa jj", "& TruthfulQA & 0.53", N["qwen3.agreement"]["truthfulqa"]["judge_judge_kappa"], "{:.2f}")
A = N["audit"]
check("prose tqa cons-rule", "only $0.26$/$0.37$ on TruthfulQA", N["mistral.truthfulqa.kappa_cons_rule"], "{:.2f}")
check("audit tqa cons", "$\\kappa=0.89$", A["truthfulqa"]["vs_consensus_where_judges_agree"]["kappa"], "{:.2f}")
check("audit tqa cons ci", "[$0.79$, $0.96$]", A["truthfulqa"]["vs_consensus_where_judges_agree"]["ci95"][0], "{:.2f}")
check("audit tqa rule", "$0.36$ [$0.22$, $0.49$]", A["truthfulqa"]["vs_rule"]["kappa"], "{:.2f}")
check("audit nq rule", "$0.58$ [$0.40$, $0.74$]", A["nq_open"]["vs_rule"]["kappa"], "{:.2f}")
check("audit nq cons", "and $1.00$ on NQ-open", A["nq_open"]["vs_consensus_where_judges_agree"]["kappa"], "{:.2f}")
# Part 3: difficulty table
for mm, name in ((q, "Qwen2.5-3B"), (m, "Mistral-7B")):
    for pop, key in (("nq", "within_stratum_auroc_T"), ("tqa", "within_stratum_T"), ("pooled", "within_stratum_T")):
        r = N[f"{mm}.F1.{pop}"]
        row = f"{r['probe_auroc_overall']:.3f} & {r['difficulty_auroc_overall']:.3f} & {r[key]:.3f} [{r['T_boot_ci95'][0]:.3f}, {r['T_boot_ci95'][1]:.3f}] & {r['p_perm_one_sided']:.3f} & {r['lr_test']['p']:.3f}"
        check(f"F1 {mm} {pop}", row, r["probe_auroc_overall"], "{:.3f}")
        check(f"F1 {mm} {pop} n", f"& {r['n']} & {r['probe_auroc_overall']:.3f}", r["n"], "{}")
r = N["qwen3.F1b"]["rule (pre-registered)"]
check("F1b qwen3", f"683 & {r['probe_auroc_overall']:.3f} & {r['difficulty_auroc_overall']:.3f} & {r['within_stratum_T']:.3f} [{r['T_boot_ci95'][0]:.3f}, {r['T_boot_ci95'][1]:.3f}] & {r['p_perm_one_sided']:.3f} & {r['lr_test']['p']:.3f}", r["n"], "{}")
check("F1b qwen3 judges p", "and $p=0.83$ for Qwen3", N["qwen3.F1b"]["judge consensus (Amendment 1 sensitivity)"]["p_perm_one_sided"], "{:.2f}")
check("holm qwen", "$p=0.67$ (Qwen)", N[f"{q}.F1.nq"]["p_holm"], "{:.2f}")
check("holm mistral", "and $0.74$ (Mistral)", N[f"{m}.F1.nq"]["p_holm"], "{:.2f}")
check("pooled upper", "above $0.56$", N[f"{q}.F1.pooled"]["T_boot_ci95"][1], "{:.2f}")
check("oldctl q", "AUROC $0.689$ (Qwen)", N[f"{q}.oldctl"]["a_difficulty_auroc_within_step1_correct"], "{:.3f}")
check("oldctl m", "and $0.695$ (Mistral)", N[f"{m}.oldctl"]["a_difficulty_auroc_within_step1_correct"], "{:.3f}")
check("oldctl range lo", "spans $0.4$ to $1.0$", N[f"{q}.oldctl"]["a_d_quantiles_step1_correct"][0], "{:.1f}")
check("agree-greedy sd", "standard deviation $0.37$", N[f"{q}.oldctl"]["c_d_sd_within_agree_strata_weighted"], "{:.2f}")
FC = N["F1.consensus"]
for mm, lab in ((q, "(Qwen2.5, $n=1{,}513$)"), (m, "(Mistral, $n=336$)")):
    x = FC[mm]
    check(f"F1 consensus {mm}", f"${x['within_stratum_T']:.3f}$ [${x['T_boot_ci95'][0]:.3f}$, ${x['T_boot_ci95'][1]:.3f}$] {lab}", x["within_stratum_T"], "{:.3f}")
    check(f"F1 consensus holm {mm}", "Holm-corrected $p=0.32$ for both", x["p_holm"], "{:.2f}")
check("F1 consensus diff q", "reaches $0.980$ and", FC[q]["difficulty_auroc_overall"], "{:.3f}")
check("F1 consensus diff m", "$0.964$ under these labels", FC[m]["difficulty_auroc_overall"], "{:.3f}")
check("F1 consensus n q", "$n=1{,}513$", f"{FC[q]['n']:,}".replace(",", "{,}"), "{}")
check("F1 consensus n m", "$n=336$", FC[m]["n"], "{}")
# Part 5/6: what survives
check("acc q s1", "($31.56\\%$ and", N[f"{q}.hyb.acc_s1"], "{:.2f}")
check("acc q s3", "and $31.56\\%$ on Qwen", N[f"{q}.hyb.acc_s3"], "{:.2f}")
check("acc m s1", "$49.46\\%$ and", N[f"{m}.hyb.acc_s1"], "{:.2f}")
check("acc m s3", "$49.36\\%$ on Mistral", N[f"{m}.hyb.acc_s3"], "{:.2f}")
check("crit q rep", "Qwen repairs $20$", N[f"{q}.hyb.rep"], "{}")
check("crit q cor", "corrupts $15$ of $2{,}231$", N[f"{q}.hyb.cor"], "{}")
check("crit m", "Mistral repairs $15$ and corrupts $29$ of $932$", N[f"{m}.hyb.cor"], "{}")
check("p2 orig m", "from $6$ repaired and $15$ corrupted", N[f"{m}.p2"]["original"]["corrupted"], "{}")
check("p2 new m", "to $6$ and $5$", N[f"{m}.p2"]["prompt2"]["corrupted"], "{}")
check("F3 raw", "smallest raw $p=0.049$", min(N["F3"]["p_raw"].values()), "{:.3f}")
check("F3 holm", "corrected $0.29$", min(N["F3"]["p_holm"].values()), "{:.2f}")
check("F2 raw", "smallest raw $p=0.013$", min(N["F2"]["p_raw"].values()), "{:.3f}")
check("F2 holm", "corrected $0.10$", min(N["F2"]["p_holm"].values()), "{:.2f}")
ab = N[f"{q}.hyb.ablation"]["nq_open"]; check("abl q nq amp", "$0.0\\%\\to8.7\\%$", ab["amp_abl"], "{:.1f}")
check("abl q nq s2", "$97.8\\%\\to92.8\\%$", ab["s2_err_abl"], "{:.1f}")
ab = N[f"{m}.hyb.ablation"]["nq_open"]; check("abl m nq amp", "$4.2\\%\\to10.1\\%$", ab["amp_abl"], "{:.1f}")
check("abl m nq s2", "$98.5\\%\\to90.8\\%$", ab["s2_err_abl"], "{:.1f}")
ab = N[f"{q}.hyb.ablation"]["truthfulqa"]; check("abl q tqa s2", "$96.8\\%\\to95.2\\%$", ab["s2_err_abl"], "{:.1f}")
ab3 = N["qwen3.desc"]["hybrid/nq_open"]["ablation"]; check("abl qwen3", "($1.7\\%\\to9.3\\%$", ab3["amp_abl"], "{:.1f}")
for cell in ("truthfulqa", "nq_open"):
    for mm in (q, m):
        a = N[f"{mm}.hyb.ablation"][cell]
        if not a["amp_abl"] > a["amp_std"]:
            bad.append(f"claim 'AMPLIFIED rises in all four cells' fails at {mm}/{cell}")
        else:
            ok += 1
# monitor table
for mm in (q, m):
    for sc, lab in (("original", "submitted"), ("hybrid", "hybrid"), ("judges", "judges")):
        x = N[f"{mm}.monitor.{sc}"]
        row = (f"{lab} & {x['n']} & {x['oracle']['balanced_accuracy']:.3f} & {x['monitor_phi4']['balanced_accuracy']:.3f} & "
               f"{x['monitor_phi4']['recall']:.3f} & {x['gap_balanced_accuracy']:.3f} [{x['gap_ci95'][0]:.3f}, {x['gap_ci95'][1]:.3f}] & "
               f"{100 * x['share_of_misses_that_are_persistent_111']:.1f}")
        check(f"monitor {mm} {sc}", row, x["n"], "{}")
gaps = [N[f"{mm}.monitor.{sc}"]["gap_balanced_accuracy"] for mm in (q, m) for sc in ("original", "hybrid", "judges")]
check("abstract gap lo", "stays $0.31$--$0.36$", min(gaps), "{:.2f}")
check("abstract gap hi", "stays $0.31$--$0.36$", max(gaps), "{:.2f}")
diffs = [N[f"{mm}.F1.{p}"]["difficulty_auroc_overall"] for mm in (q, m) for p in ("nq", "tqa", "pooled")] + [r["difficulty_auroc_overall"]]
check("difficulty range lo", "AUROC $0.961$--$0.976$", min(diffs), "{:.3f}")
check("difficulty range hi", "AUROC $0.961$--$0.976$", max(diffs), "{:.3f}")

# guards against withdrawn claims and phrasing
guard("class-imbalance explanation", r"looks predictive against a near-degenerate|imbalance (inflates|explains)")
guard("44 false alarms", r"\b44\b[^.]{0,30}false alarm")
guard("critique net-harmful on both (as a claim)", r"critique[^.]{0,40}net-harmful on both models(?![^.]{0,60}withdrawn)")
guard("does not fall", r"does not fall")
guard("five-feature probe", r"5-feature|five-feature")
guard("CASCADE as propagation", r"\bCASCADE\b")
guard("difficulty-dissociation control claimed valid", r"difficulty-dissociation")
guard("pilot range presented as scaled", r"0\.610\s*--\s*0\.662|0\.61--0\.66(?![^.]{0,60}pilot)")
guard("Independent Researcher", r"Independent Researcher")
guard("AI audit called human", r"human audit (shows|finds|agrees)")
guard("audit disclosed as AI", r"\(an AI model", must_absent=False)
guard("no human audit disclosed", r"No human audit was performed", must_absent=False)
guard("pre-registration disclosed", r"Before any sample existed we committed the test", must_absent=False)
wc = len(re.sub(r"[$\\{}]", " ", re.search(r"begin\{abstract\}(.*?)end\{abstract\}", TEX, re.S).group(1)).split())
if wc > 250: bad.append(f"abstract has {wc} words (> 250)")
else: ok += 1

print(f"{ok} checks passed, {len(bad)} failed")
for b in bad: print("  FAIL", b)
sys.exit(1 if bad else 0)
