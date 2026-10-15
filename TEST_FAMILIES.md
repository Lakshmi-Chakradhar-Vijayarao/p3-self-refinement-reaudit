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
