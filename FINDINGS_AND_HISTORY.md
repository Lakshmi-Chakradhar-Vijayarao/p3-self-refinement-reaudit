# Paper 3: everything that happened, and every finding

*Verify-Agents rejection to submission-ready rebuild, 14–27 Oct 2026.*

Every number here comes from a committed result file in `artifact/results/`. The verifier (`artifact/code/53_verify_paper.py`, 107 checks) keeps the paper consistent with those files.

---

## 1. Where it started

**Submitted paper:** "Verifiers That Fail Silently and Confirm Themselves: A Corrected Cascade Taxonomy for Multi-Step LLM Self-Refinement". NeurIPS 2026 Verify-Agents workshop, submission 358.

**The setup:**
- Generate → critique → refine pipelines on Qwen2.5-3B (2,500 runs) and Mistral-7B (1,200 runs), over TruthfulQA and NQ-open.
- An 8-mode taxonomy over each run's three-step correctness pattern.

**What it claimed:**
1. ROUGE-L labels produced a 97.28% "cascade" rate. Corrected labels gave 67.04% (Qwen) and 49.33% (Mistral).
2. A hidden-state "early-warning" signal (AUROC 0.61–0.66) collapsed under corrected labels. The paper explained this as class imbalance.
3. A full-vector probe kept some signal, and restricting to pipelines correct at step 1 (the "difficulty-dissociation" control) showed it was mostly, but not entirely, difficulty.
4. Context ablation: removing a wrong step-1 answer helps; removing a correct one hurts.
5. The critique step is net-harmful on both models.
6. A reference-free monitor falls 0.375/0.362 below the gold-answer oracle.

**Decision: Reject** (scores 7, 5, 5, 3).

| Reviewer | Score | Main points |
|---|---|---|
| 7JZj | 5 | Imbalance doesn't inflate AUROC; the Appendix A.2.2 argument compares incomparable quantities; models are dated |
| By6x | 3 | Arbitrary label thresholds; poor judge agreement; small single-rater audit; wrong AUROC argument; Mann–Whitney not exact; post-hoc test families; invalid difficulty control; CASCADE is persistence, not propagation; three conflicting numbers; limited novelty; 560-word abstract |
| ab6F | 7 | Mistral "collapses to chance" too broad; TruthfulQA labelling shaky; the monitor judged its own outputs |
| dV5o | 5 | Limited novelty; difficulty not controlled within the step-1-correct group; one prompt; small models |
| AC + PCs | Reject | **Decisive point:** restricting to step-1-correct pipelines does not hold question difficulty fixed. Measure difficulty directly |

---

## 2. What was done, in order

A new working copy, `P3_v2/`, was set up under git. Its data cache is built from the raw logs with SHA-1 provenance. Every step below has a script in `artifact/code/` (numbered 30–55) and a result file.

### Part 0: reproduce the submitted numbers
Every headline number was reproduced exactly from the raw data:
- Qwen ROUGE CASCADE 97.28% → corrected 67.04%.
- Mistral 83.33% → 49.33%.

One discrepancy: the submitted "0.610–0.662" came from a 600-run March pilot, not the scaled runs.

### Part 1: why the original probe was above chance (7JZj, By6x)
- **Imbalance can't be the reason:** a constant score has AUROC 0.5 at any class balance.
- **Length is the measured reason:** ROUGE-L penalises long answers, and hidden-state norms track length (Spearman 0.14–0.45).
- Under ROUGE labels, **answer length alone predicts the label at AUROC 0.744 (Qwen) and 0.748 (Mistral)**, above the probe (0.590/0.618).
- Adding the probe to length changes AUROC by +0.005 [−0.040, +0.048] and +0.008 [−0.002, +0.018]: no detectable gain.
- **Finding: the original early-warning signal was answer length.**

### Part 2: labels (By6x, ab6F)
- **2a, sweeping the labeller:** re-scored every output under 180 labellings that vary each free choice of the rule.
  - On NQ-open, every conclusion is identical under every setting.
  - On TruthfulQA, 44.7% (Qwen) and 28.4% (Mistral) of answers overlap neither reference set and were labelled wrong by default. Changing that one default moves TruthfulQA's most common pattern from persistent error to correct.
- **2b–c, two independent judges:** Phi-4 (14B) and OLMo-2-13B, from neither family under test, scored all 12,840 outputs.
  - Judge–judge κ = 0.77/0.75 on NQ-open and 0.56/0.55 on TruthfulQA.
  - Consensus vs rule labels: κ = 0.70/0.69 on NQ-open, but only **0.26/0.37 on TruthfulQA**.
- **2d, blind audit:** 240 random items, labelled blind by an AI adjudicator (disclosed as such; not a human).
  - Agreement with the judge consensus: κ = **0.89** [0.79, 0.96] on TruthfulQA and **1.00** on NQ-open.
  - Agreement with the rule labels: κ = **0.36** on TruthfulQA and **0.58** on NQ-open.
  - The NQ-open rule errors are systematic. Substring matching fires on a mere mention ("Florida… California also high" matches "California"), and paraphrases are missed ("2005 to 2011" vs "2005–2011").
- **Finding: labels can be robust to every threshold and still wrong on about 1 in 5 items. Robustness is not validity.**
- **Human audit:** not performed. No human rater was available, and an AI must not stand in for one. The decision is recorded in TEST_FAMILIES Amendment 2, and the paper states "No human audit was performed".

### Part 3: measure difficulty directly (the PCs' decisive point)
- **Pre-registered before any data existed** (`PREREG_PART3.md`, commit 2f97378): 10 independent step-1 samples per question at temperature 0.7; difficulty = share answered correctly.
- **The test:** probe AUROC within difficulty levels; a permutation test that refits the whole probe 1,000 times; a likelihood-ratio test; Holm correction.
- **Why the old control failed:** inside the step-1-correct subset, difficulty still spans 0.4–1.0. On its own it still predicts failure there at AUROC **0.689 (Qwen) and 0.695 (Mistral)**.
- **Result:**

| Model | Population | Difficulty alone | Probe within difficulty | p |
|---|---|---|---|---|
| Qwen2.5-3B | NQ-open (primary) | 0.974 | 0.526 [0.385, 0.654] | Holm 0.67 |
| Qwen2.5-3B | TruthfulQA | 0.972 | 0.459 [0.296, 0.614] | 0.69 |
| Qwen2.5-3B | pooled | 0.974 | 0.477 [0.392, 0.555] | 0.64 |
| Mistral-7B | NQ-open (primary) | 0.961 | 0.444 [0.294, 0.605] | Holm 0.74 |
| Mistral-7B | TruthfulQA | 0.969 | 0.575 [0.451, 0.684] | 0.16 |
| Mistral-7B | pooled | 0.965 | 0.523 [0.422, 0.611] | 0.34 |
| Qwen3-8B | NQ-open (pre-registered) | 0.976 | 0.551 [0.364, 0.725] | 0.30 |
| **Judge labels** | Qwen2.5 NQ-open | 0.980 | 0.527 [0.368, 0.689] | Holm 0.32 |
| | Mistral NQ-open | 0.964 | 0.610 [0.401, 0.751] | Holm 0.32 |
| | Qwen3 NQ-open | 0.976 | 0.408 [0.296, 0.526] | 0.83 |

- dV5o's question, answered literally: controlling for difficulty *inside* the step-1-correct group shows nothing either (0.38, p = 0.83; 0.65, p = 0.16).
- **Finding: measured difficulty explains the probe's signal on all three models, under both labellings. There is no evidence the probe adds anything beyond it.**

### Part 4: statistics (7JZj, By6x)
- Every p-value now comes from a valid procedure:
  - full-refit permutation tests for learned predictors;
  - exact McNemar for paired outcomes;
  - paired bootstrap for differences.
- **Test families fixed in a dated file before the final tests ran** (`TEST_FAMILIES.md`):
  - **F1:** probe beyond difficulty.
  - **F2:** context contamination, 8 tests.
  - **F3:** critique harm, 6 tests.
- The Appendix A.2.2 argument was removed.

### Part 5: interpretation (By6x)
- Pattern 111 is renamed **persistent error**.
- Accuracy is flat from step 1 to step 3: 31.56 → 31.56% (Qwen) and 49.46 → 49.36% (Mistral).
- Causal language is kept only where an intervention supports it.

### Part 6: scope (7JZj, AC, ab6F, dV5o)
- **A third, newer model:** Qwen3-8B, 1,500 runs through the identical protocol, with difficulty samples and judging (22,500 items). It replicated the pre-registered result.
- **Independent monitor:** the reference-free monitor was re-run with Phi-4 in place of the Qwen model that judged its own outputs.

| Labels | Qwen gap | Mistral gap |
|---|---|---|
| submitted | 0.343 [0.322, 0.365] | 0.339 [0.310, 0.369] |
| hybrid | 0.365 [0.347, 0.384] | 0.359 [0.331, 0.387] |
| judges | 0.314 [0.297, 0.332] | 0.324 [0.295, 0.353] |

  The monitor keeps its precision (0.63–0.88) but its recall falls to 0.34–0.45, and **94–98% of what it misses are persistent errors**.
- **A second critique prompt** on 500 pipelines per model, with the same step-1 answers:
  - Mistral's balance went from 6 repaired / 15 corrupted to **6 / 5**.
  - The critique step changes only 2–5% of answers.

### Parts 7–10: related work, consistency, rewrite, verifier
- **Related work:** six new references (self-correction, hidden-state probes, length bias), each verified against its publisher.
- **Consistency fixes:**
  - "44 false alarms" → the correct 20;
  - "5-feature" → four independent features;
  - "does not fall" removed.
- **Paper rewritten from scratch:** `paper_v2/main.tex`, TMLR format, 8 pages, abstract 240 words, with a claim-and-evidence table.
- **Verifier:** 107 checks. Its guards block every withdrawn claim and fire on the old text.
- **Supplementary:** 51 files, scanned clean of names, project identifiers, local paths and tokens.

---

## 3. The confirmatory verdicts

| Family | Question | Verdict |
|---|---|---|
| F1 | Does the probe predict failure beyond measured difficulty? | **No evidence**: 3 models, both labellings |
| F2 | Does removing step-1 context change later failure? | Direction consistent in every cell; **no test survives Holm** (best: raw p = 0.013, corrected 0.10) |
| F3 | Is the critique step net-harmful? | **Not supported** (best: raw p = 0.049, corrected 0.29) |

---

## 4. What changed from the submitted paper

| Submitted claim | Now |
|---|---|
| Probe signal collapse explained by class imbalance | **Withdrawn.** The signal was answer length |
| Difficulty-dissociation control shows a residual signal | **Withdrawn.** The control doesn't hold difficulty fixed; measured directly, difficulty explains everything |
| Corrected labels are reliable | **Qualified.** Robust on NQ-open thresholds but κ = 0.58 against audit; TruthfulQA word-overlap labels unreliable (κ = 0.36) |
| CASCADE = error propagation | **Reframed** as persistent error; accuracy is flat |
| Critique is net-harmful on both models | **Withdrawn.** It rarely changes answers; Mistral's harm was prompt-specific |
| Context contamination established in all four cells | **Downgraded.** Consistent direction, not significant after the pre-specified correction |
| Monitor gap 0.375/0.362 | **Confirmed and strengthened:** 0.31–0.36 with an independent monitor, under every labelling |
| Two models | **Three models**, including a newer one |

**New title:** "Measured Difficulty, Not Early Warning: A Pre-registered Re-audit of Failure Prediction in LLM Self-Refinement".

**Core contribution:** the audit protocol. Sweep the labeller, validate it with independent judges and a blind audit, measure difficulty directly, and fix the tests before the data that decide them.

---

## 5. Mistakes caught along the way, all fixed

- **The verifier caught two of my own errors:**
  - κ 0.375 reported as 0.38; it is **0.37**;
  - the monitor-gap range reported as 0.31–0.37; it is **0.31–0.36**.

  Both were fixed in the paper and in the resume entry.
- **Two runs needed fixes:**
  - The new Kaggle image needed namespaced dataset IDs, so the first difficulty runs failed. They were re-pushed, and a question-order hash check confirmed identical data.
  - A Qwen3 analysis bug applied the NQ rule to TruthfulQA rows. It was fixed before any result was reported.
- **The auto-push queue failed twice silently:** zsh does not split words in `$var`. About 4.5 hours of idle GPU time were lost; no data was lost.
- **A broad claim was withdrawn mid-rebuild:** "critique harms on Mistral" was first marked robust, then overturned by the second-prompt test. The resume was corrected the same day.

---

## 6. Compute

18 Kaggle GPU runs (T4×2), all complete:
- **Difficulty sampling:** 2 (Qwen2.5, Mistral).
- **Judging:** 10, five sets of two judges. They covered the core outputs, the TruthfulQA difficulty samples, the NQ difficulty samples, Qwen3, and the second-prompt outputs.
- **Qwen3 pipeline and samples:** 2.
- **Monitor:** 1.
- **Second prompt:** 1.
- **P2 population samples** (separate paper): 2.

Roughly 35–40 GPU-session hours.

---

## 7. Where everything is

| What | Path |
|---|---|
| Rebuilt paper and PDF | `P3_v2/paper_v2/main.tex`, `main.pdf` |
| Supplementary (anonymised) | `P3_v2/paper_v2/supplementary_material.zip` |
| All numbers the paper cites | `P3_v2/artifact/results/paper_numbers.json` |
| Verifier | `P3_v2/artifact/code/53_verify_paper.py` |
| Pre-registration, test families | `P3_v2/PREREG_PART3.md`, `P3_v2/TEST_FAMILIES.md` |
| Review-point tracker | `P3_v2/REVIEW_TRACKER.md` |
| Blind audit | `P3_v2/audit/` |
| Resume entries (all 4 papers) | `SUBMISSIONS/RESUME_PROJECTS.md` |

---

## 8. Other work in this stretch

- **P2:** submitted to TMLR on 15 Oct. The TAE camera-ready is live. The LinkedIn post was republished with the population-level numbers.
- **credence-ai:**
  - the README now matches the paper's metric definitions (FCR, EQLR) and the license badge says Apache 2.0;
  - the paper's EQLR range was corrected to 0.41–0.75 per its own table;
  - the "open-weight" counts were corrected (7 open-weight plus Claude Haiku).

  All pushed to GitHub.
- **Security:** an old Kaggle token (`KGAT_a133…`) is in credence-ai's public git history. **It must be expired at kaggle.com → Settings → API.** That is open and only you can do it.

## 9. What's left

1. **You:** expire the old Kaggle token.
2. **P3:** submit to TMLR in January 2027, when the yearly quota resets.
3. **P1:** decide its path, and whether it takes the last 2026 TMLR slot.
