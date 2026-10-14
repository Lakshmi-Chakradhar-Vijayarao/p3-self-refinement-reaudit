# Paper 3 — rebuild plan

*"Verifiers That Fail Silently and Confirm Themselves"*. Rejected at the NeurIPS 2026 Verify-Agents workshop (scores 7 / 5 / 5 / 3; AC and PCs: reject).

Each part has a **goal**, the **review points it answers**, and a **gate** that must pass before the paper relies on it. The order follows the dependencies: labels first, because every number rests on them.

**Data:** `~/Desktop/papers-2026/paper3-agentic-failures/results/{qwen,mistral}/` holds the full per-pipeline outputs: Qwen 2,500 and Mistral 1,200 pipelines, all three steps, ROUGE and relabelled labels, hidden states, and ablation data.
**Source:** `P3_v2/paper/main.tex` (the submitted version, FINAL_1633; its PDF is byte-identical to the submission).
**Code and summary results:** `P3_v2/artifact/`.

---

## Part 0 — Setup and provenance
- **Goal:** One working copy under version control. Every number in the paper comes from a script and a result file. A verifier checks them, as in P2.
- **Gate:** The verifier reproduces the submitted paper's key numbers from the raw data before anything changes.

## Part 1 — Why was the original AUROC above chance?
- **Answers:** 7JZj, By6x. "Class imbalance does not inflate AUROC."
- **Goal:** Replace the wrong explanation with the measured one. Hypothesis: the ROUGE-L labels track answer length and surface form, so the probe was reading length. Tests:
  - correlation of ROUGE label with answer length;
  - length-only AUROC against the ROUGE labels and against the corrected labels;
  - probe AUROC after removing the length component.
- **Gate:** A numerical explanation of the 0.61–0.66, or an honest "not explained by length" with what does explain it.

## Part 2 — Labels that can bear weight
- **Answers:** By6x (arbitrary thresholds, poor judge agreement, small single-rater audit), ab6F (TruthfulQA labelling shaky).
- **Goal:**
  - a threshold-sensitivity sweep over every free choice in the labeller;
  - at least two independent LLM judges with agreement statistics (Cohen's κ);
  - a larger human audit on a **random** sample, with stated agreement;
  - every downstream result recomputed under each labelling, reported as "robust to labelling" or not.
- **Gate:** Each headline conclusion is marked robust or fragile across labellings.

## Part 3 — Measure question difficulty directly *(the PCs' decisive point)*
- **Answers:** PCs, AC, By6x, dV5o. "Conditioning on step-1 correctness does not hold difficulty fixed."
- **Goal:**
  - sample each question k times (e.g. k = 10, temperature 0.7) on Kaggle;
  - define difficulty as the share answered correctly on those **separate** samples;
  - test whether the probe predicts outcome beyond measured difficulty, three ways: AUROC within difficulty strata, logistic regression (outcome ~ probe + difficulty, likelihood-ratio test), and a permutation test that keeps difficulty fixed.
  - The test is pre-registered before the results are seen.
- **Gate:** A clear, pre-registered verdict: the probe does, or does not, add information beyond difficulty.

## Part 4 — Statistics done right
- **Answers:** 7JZj (the A.2.2 p-value-versus-ΔAUROC comparison), By6x (Mann–Whitney on cross-validated predictions not exact; post-hoc families).
- **Goal:**
  - remove the A.2.2 argument;
  - permutation tests that refit the whole pipeline inside each permutation;
  - multiple-testing families fixed in advance, with Holm across them;
  - check every place repeated splits are used for the P2 re-split trap.
- **Gate:** Every p-value comes from a valid procedure, named in the text.

## Part 5 — Interpret CASCADE correctly
- **Answers:** By6x. Pattern 111 is persistence, not propagation; final accuracy slightly improves.
- **Goal:**
  - rename the mode (for example "persistent error");
  - report the net accuracy trajectory (29.04 → 29.52% Qwen, 44.50 → 46.58% Mistral) and discuss it;
  - keep causal language only where there is an intervention (the context ablation).
- **Gate:** No causal claim without an intervention behind it.

## Part 6 — Scope: independent judge, a newer model, a second prompt
- **Answers:** ab6F, AC, 7JZj, dV5o.
- **Goal:**
  - re-judge the monitor with a judge that is not the model under test;
  - run the pipeline on one newer, stronger model (about 1,000 pipelines, Kaggle);
  - run a second critique prompt on a subset.
- **Gate:** Each headline result marked as holding, or not, beyond the original setup.

## Part 7 — Novelty and related work
- **Answers:** By6x, dV5o (limited novelty; missing self-correction and hidden-state verification work).
- **Goal:** Add the self-correction literature and hidden-state verification work, and position the paper as a **methods lesson**: the same label artifact can manufacture a result *and* the signal that explains it. All citations verified against their publishers.
- **Gate:** Every claimed contribution is distinguished from the closest prior work in one sentence each.

## Part 8 — Consistency and verifier
- **Answers:** By6x (44 vs 20 false alarms; "5-feature" probe with 4 features; "does not fall" vs the Mistral drop).
- **Goal:** Fix all three. Then a P2-style verifier: every number checked against its result file, with guards against each withdrawn phrasing.
- **Gate:** Verifier green; each guard fails on the old text.

## Part 9 — Rewrite
- **Answers:** By6x, AC, ab6F (about 560-word abstract, dense, repeated caveats).
- **Goal:** An abstract of about 200 words, one argument per section, a claim-tier table, a short limitations section, and appendices for detail.
- **Gate:** Abstract ≤ 250 words; no caveat restated more than once.

## Part 10 — Venue and submission
- **Goal:** Choose the venue after Parts 1–3 settle the story. Options: TMLR (one solo slot left in 2026; P1 may need it), early-2027 workshops (ICLR 2027), or TMLR in January 2027 when the quota resets. Then anonymisation, the supplementary archive and the form.
- **Gate:** Venue rules checked against the official page.

---

## Order
1. **0 → 1** on CPU, starting now.
2. **2**, labels, on CPU, plus GPU for the extra judges.
3. **3**, on GPU, started as soon as Part 2 fixes the label rule. The samples are saved, so they can be relabelled later.
4. **4, 5 and 8** on CPU, alongside Part 3.
5. **6** on GPU.
6. **7**, then **9**, then **10**.
