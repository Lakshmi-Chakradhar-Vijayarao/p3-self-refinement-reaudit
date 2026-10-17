# Pre-registration — Part 3: does the probe see anything beyond question difficulty?

Written and committed **before** any difficulty samples were generated. The commit hash and timestamp of this file are the record. Any later change is a new commit and is reported as a deviation.

## The claim under test
The submitted paper ran a full-vector probe: concat(h_s1, h_s2) → StandardScaler → PCA(100) → L2 logistic (C = 1), with 5-fold stratified CV, seed 42. It predicts step-3 wrongness with AUROC 0.617 (Qwen) and 0.566 (Mistral). The paper treated restricting to step-1-correct pipelines as a difficulty control, where it kept 0.58 (Qwen, p = 0.012).

The PCs objected that conditioning on step-1 correctness does not hold difficulty fixed. One greedy answer is a single noisy draw of how hard a question is for the model. This test measures difficulty directly.

## Difficulty measurement
- **Samples:** for every question in each model's pool (Qwen 2,500; Mistral 1,200), draw **k = 10** independent step-1 answers from the same model.
- **Setup:** same fp16 weights, the identical raw STEP1 prompt (no chat template), max_new_tokens = 80.
- **Decoding:** temperature 0.7, top_p 1.0, seed 1234.
- **Separation:** these samples are separate from the greedy pipeline that produced the probe's hidden states and the outcome.
- **Difficulty** d = (number of the 10 samples labelled correct) / 10.
- **Labels for samples:**
  - NQ-open uses the original rule (EM-substring or token-F1 ≥ 0.5). Part 2a showed every NQ-open conclusion is unchanged across all 180 labellings.
  - TruthfulQA uses the Part 2b judge-consensus rule, fixed before it is applied to these samples.

## Outcome and probe
- **Outcome:** y = 1 if the greedy pipeline's step-3 answer is wrong.
- **Probe:** exactly as above. The score is the out-of-fold logit, from 5-fold stratified CV, seed 42.

## Populations
- **Primary:** NQ-open (Qwen n = 1,683; Mistral n = 383). Labels there are robust (Part 2a).
- **Secondary:** TruthfulQA with judge-consensus labels; and both sources pooled with source as a covariate.

## Tests
1. **Primary: stratified permutation test.**
   - Strata: d ∈ {0, 0.1, …, 1.0}, crossed with source for pooled analyses.
   - Statistic T: the within-stratum AUROC of the probe score, computed over pairs (positive, negative) that share a stratum.
   - Null: permute y **within strata**. Each permutation **refits the entire probe** (scaler, PCA, logistic, all 5 folds) on the permuted labels and recomputes T.
   - B = 1,000. One-sided p = (1 + #{T_perm ≥ T_obs}) / (B + 1).
2. **Secondary: likelihood-ratio test.** Compare logistic y ~ d + d² (+ source) against the same model plus the probe's OOF logit. χ² with 1 df, reported with the probe coefficient.
3. **Descriptive:** AUROC within each difficulty stratum with ≥ 20 positives and ≥ 20 negatives, with bootstrap 95% CIs (2,000 resamples).

## Decision rule
- Holm–Bonferroni across the two primary tests (Qwen NQ-open, Mistral NQ-open), α = 0.05.
- **"The probe adds information beyond difficulty"** if a model's primary test survives Holm.
- **"No evidence the probe adds information beyond difficulty"** otherwise. This is reported with the observed T and its bootstrap 95% CI, so the size the data can rule out is stated.
- The submitted paper's step-1-correct result is then reinterpreted in light of this verdict, whatever it is.

## Sensitivity (reported, not decision-bearing)
- Difficulty estimated from k = 5 of the 10 samples (first five).
- Cross-model difficulty: on the 1,200 shared questions, the other model's d.
- Difficulty as the share of samples agreeing with the greedy step-1 answer's label.

## Prior expectation, stated for the record
None of these results are known yet. My expectation is that measured difficulty absorbs most of the signal, because the probe reads h_s1, and step-1 hidden states plausibly encode how well the model knows the answer. The test is set up so either outcome is reportable.

## Amendment 1 — third model (added 17 Oct 2026, before any Qwen3-8B data exist)
**Model:** Qwen/Qwen3-8B, run through the identical protocol (code/41).
- **Pool:** 817 TruthfulQA plus 683 NQ-open.
- **Primary test:** the same within-difficulty permutation test (B = 1,000, full refit) on its NQ-open pipelines (n = 683), labelled by the NQ rule.
- **Family:** F1b, a single test, α = 0.05.
- **Probe:** identical (concat(h_s1, h_s2) → scaler → PCA-100 → logistic). Hidden states are taken at layer 32 of 36.
- **Decision rule:** unchanged.
- **Not changed by this amendment:** nothing already run. The NQ-open verdicts for Qwen2.5 and Mistral (commit 40118e3) stand as reported.
