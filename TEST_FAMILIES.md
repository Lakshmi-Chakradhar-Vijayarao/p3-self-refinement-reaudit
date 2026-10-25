# Confirmatory test families — fixed before the final tests

Committed 15 Oct 2026, **before** the human audit, the final labels, the third model and the second prompt exist. This answers By6x's point that the submitted paper chose its families after seeing results; the paper says so plainly.

Every p-value in the rebuilt paper belongs to exactly one family below or is labelled **exploratory**. There is no correction claimed for exploratory results.

## Final labels (rule fixed now, applied once the audit is in)
- **NQ-open:** the original rule (EM-substring or token-F1 ≥ 0.5). Part 2a: robust across 180 labellings. Two judges agree with it at κ 0.69–0.70.
- **TruthfulQA:** the judge consensus. Contested items are dropped (primary), with bounds at contested → correct and contested → wrong.
- **Override:** if human–judge κ on TruthfulQA (random audit) is below 0.4, TruthfulQA leaves every confirmatory family and is reported descriptively only.

## Valid procedures only
- **Learned predictors:** permutation tests that refit the whole pipeline inside each permutation (B = 1,000). Mann–Whitney on cross-validated scores is not used.
- **Paired binary outcomes:** exact McNemar (two-sided binomial on discordant pairs).
- **Incremental AUROC:** paired bootstrap over pipelines (2,000 resamples), with CIs reported. A p-value is quoted only where the family needs one.

## Families (Holm–Bonferroni within each, α = 0.05)

**F1 — Does the probe see anything beyond difficulty?** Pre-registered in PREREG_PART3.md @ 2f97378.
- Primary population NQ-open, Qwen and Mistral: 2 tests. Done: neither survives.
- The third model (Part 6) is added as its own pre-registered test, before its data exist.

**F2 — Context contamination (paired McNemar), population by model × source:**
- Step-1-wrong population: step-2 error, standard vs context-free.
- Step-1-correct population: AMPLIFIED rate, standard vs context-free.
- 2 models × 2 sources × 2 arms = 8 tests.

**F3 — Is the critique step net-harmful?** Exact McNemar on step 1 → step 2 correctness, where the discordant pairs are repaired vs corrupted.
- 1 test per model × prompt: 2 now, plus the second prompt and the third model when run, for at most 6.
- The family size is fixed now at 6. Tests not run count as p = 1.

## Descriptive only (no p-values)
Taxonomy rates, accuracy trajectories, robustness shares across labellings, and judge/human agreement (κ with bootstrap CIs).

## Exploratory (labelled in the text)
Everything else, including:
- Part 3 follow-ups (code/39);
- the probe-beyond-length test (Part 1);
- the sensitivity variants;
- per-stratum AUROCs;
- the reference-free monitor comparison (reported with BCa CIs, not as a confirmatory test).

## Amendment 1 (17 Oct 2026): NQ-open labels. Written after the AI-adjudicator audit, before any human audit labels.
**What prompted it.** The blind AI-adjudicator audit (code/46; audit/audit_ai_adjudicator.json; not a human) agrees with the judge consensus on NQ-open at κ = 1.00 (n = 84). It agrees with the NQ rule at only κ = 0.58 [0.40, 0.74].
- The 19 disagreements are systematic, not noise.
- **Rule false positives:** substring "EM" fires on a mention rather than an assertion. Examples: "Florida had the most … California also high"; "7" matched inside "36,319"; "10" matched inside "10–12".
- **Rule false negatives:** paraphrase. Examples: "Noriega removed" vs "Noriega deposed"; "2005 to 2011" vs "2005–2011"; "less than" vs "fewer than".
- Part 2a showed the rule's *conclusions* are insensitive to its thresholds. This shows that insensitivity is not validity.

**Rule, fixed now, before any human labels exist.**
- **If the human audit agrees with the judge consensus more than with the rule on NQ-open** (higher κ, with a point estimate at least 0.10 higher): NQ-open final labels switch to judge consensus, under the same contested-item handling as TruthfulQA.
- **Otherwise:** they stay on the rule.
- **Either way:** both are reported, and every confirmatory result is shown under both.
- **Part 3 primary:** if NQ switches, the F1 test is re-run under consensus labels as a reported deviation, with the original verdict kept alongside. Its difficulty samples then need judging too (20,660 NQ-open samples).

## Amendment 2 (26 Oct 2026): no human audit. Final NQ-open labels.
No human rater was available. The human audit in Amendment 1 is therefore not run, and its condition is not met.
- **Primary labels:** NQ-open stays on the rule, as Amendment 1 specifies for that case.
- **Sensitivity:** every confirmatory result is also reported under judge-consensus labels, as Amendment 1 requires. For F1 on Qwen2.5-3B and Mistral-7B, that needs the 20,660 NQ-open difficulty samples judged (code/54). That run was launched before any of its results existed.
- **The paper must state:** the only blind audit was performed by an AI adjudicator, and no human audit was performed.
- **No result has been changed by this amendment.**
