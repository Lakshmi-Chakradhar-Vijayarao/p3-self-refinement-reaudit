# P3 — review tracker

Every point from the Verify-Agents reviews (7JZj, By6x, ab6F, dV5o), the AC and the PCs, plus everything we found ourselves while rebuilding. Updated 15 Oct 2026.

**Priority**
- **P0**: decides whether the paper stands; a reviewer rejects on it.
- **P1**: a named reviewer concern; must be answered in the paper.
- **P2**: presentation and consistency; cheap, but credibility depends on it.

**Status:** ✅ done (result committed) · 🟡 in progress or partly answered · ⬜ to do

## Status, 25 Oct 2026

**Answered, with results committed:** #1–5, #7–28.

**Paper:** `paper_v2/main.tex` (TMLR format, 8 pp, abstract 237 words). The verifier `code/53` passes 98 checks, and each guard fires on the submitted text.

**Open:**
- **#6, human audit (you):** the 60-item overlap set in `audit/audit.html`. It decides the final NQ-open labels under TEST_FAMILIES Amendment 1. If it favours the judges, re-run F1 and F2 under consensus labels; that needs judging the 20,660 NQ-open difficulty samples.
- **#29, hygiene:** anonymise and zip the supplementary; scan it for identifiers and tokens.
- **#30, venue:** TMLR, January 2027, when the quota resets.

**Verdicts:**
- **F1** (probe beyond difficulty): null on all three models.
- **F2** (context contamination): no test survives Holm. Direction is consistent in all cells.
- **F3** (critique harm): not supported.
- **Monitor gap:** 0.31–0.36 under every labelling (exploratory).

---

## A. Reviewer and PC points

| # | Point | Who | Pri | Status | What we have / what's left |
|---|---|---|---|---|---|
| 1 | Conditioning on step-1 correctness doesn't hold difficulty fixed; measure difficulty directly | **PCs**, AC, By6x, dV5o | **P0** | 🟡 | ✅ **Primary (NQ-open) done, pre-registered.** Difficulty = share of 10 independent samples correct. Difficulty alone AUROC 0.974/0.961. Probe within difficulty 0.526/0.444, perm p 0.34/0.74 → *no evidence beyond difficulty*. ⬜ TruthfulQA secondary (needs judge run on 16,340 samples). ⬜ Show *why* the old control failed (difficulty spread inside the step-1-correct subset). |
| 2 | dV5o's question: control difficulty *within* the initially-correct population | dV5o | **P0** | ⬜ | Run the Part 3 test restricted to step-1-correct pipelines (CPU, minutes). Answers the question literally. |
| 3 | Class imbalance doesn't inflate AUROC; explain why the original AUROC was above chance | 7JZj, By6x | **P0** | ✅ | Part 1: ROUGE labels track answer length. Length alone 0.744/0.748; the probe adds +0.005/+0.008 beyond length (CIs include 0). Imbalance argument deleted. |
| 4 | Corrected-label thresholds are arbitrary | By6x | **P0** | ✅ | Part 2a: 180 labellings. NQ-open: every conclusion identical at every threshold. TruthfulQA: 45%/28% of answers "ambiguous" → set by fiat; conclusions flip with that rule. |
| 5 | Judge agreement poor | By6x | **P0** | ✅ | Part 2c: two independent 13–14B judges (Phi-4, OLMo-2), neither Qwen nor Mistral. NQ κ 0.75–0.77 (vs rule 0.69–0.70). TruthfulQA κ 0.55 (vs rule 0.26–0.38). |
| 6 | Human audit small, single-rater, selected cases | By6x | **P0** | ⬜ | Random audit, ~240 outputs, both sources and models (**your ~1 hour**). Rule fixed in advance: human–judge κ < 0.4 on TruthfulQA → TruthfulQA drops out of step-level claims. **Single-rater fix:** a second person labels a 60-item overlap for human–human κ. |
| 7 | Every taxonomy and ablation result rests on unresolved label error | By6x | **P0** | 🟡 | Robustness table across rule / hybrid / judge labels done. ⬜ Final table after the human audit. |
| 8 | Mann–Whitney on CV predictions isn't an exact test of the learned pipeline | By6x | P1 | 🟡 | Part 3 already uses permutations that refit the whole pipeline. ⬜ Replace every remaining Mann–Whitney p (Part 4). |
| 9 | Multiple-testing families chosen post hoc | By6x | P1 | ⬜ | Declare families in a dated file *before* the final tests run; Holm within each. Say plainly that the old families were post hoc. |
| 10 | Appendix A.2.2 compares a p-value's distance to the cutoff with a ΔAUROC | 7JZj | P1 | ⬜ | Delete the argument (Part 4). |
| 11 | CASCADE (111) is persistence, not propagation; accuracy slightly *improves* | By6x | P1 | 🟡 | Under corrected labels accuracy is **flat** (±1pp). ⬜ Rename to "persistent error"; causal language only where the context ablation supports it (Part 5). |
| 12 | Numbers conflict: 44 vs 20 false alarms; "5-feature" probe has 4 independent features; "does not fall" vs Mistral 91.67→85.11 | By6x | P1 | ⬜ | Fix all three (n2−n1 is a linear combination of n1, n2). P2-style verifier with guards on each (Part 8). |
| 13 | Limited novelty; the taxonomy is just the 8 three-bit sequences | By6x, dV5o | P1 | ⬜ | Reframe: the contribution is the **audit protocol** (label sweep, independent judges, measured-difficulty control, pre-registration), not the taxonomy. Say the taxonomy is the trivial enumeration. |
| 14 | Prior work already shows self-correction introduces errors, ROUGE labels mislead, length explains signals; hidden-state verification work missing | By6x, dV5o | P1 | ⬜ | Related work (Part 7): self-correction failures, hidden-state truthfulness probes, length bias in UQ evaluation. One sentence per paper on how ours differs. Citations verified at the publisher (LibKey needs authorising in claude.ai connector settings). |
| 15 | Two small models; newer models exist; separate general lessons from model-specific findings | 7JZj, AC, dV5o, ab6F | P1 | ⬜ | Third model, Qwen3-8B, ~1,000 pipelines + difficulty samples + judges (~10–12 GPU h). Claim-tier table: general vs model-specific. |
| 16 | One critique prompt | AC, dV5o | P1 | ⬜ | Second prompt on 500 pipelines per model; tests whether "critique harms" is the prompt or the model. |
| 17 | Reference-free monitor is one design, one judge; Qwen judged its own outputs | AC, ab6F, dV5o | P1 | ⬜ | Re-run the monitor with Phi-4 (independent, stronger). Scope the conclusion to the monitors tested. ⬜ Recompute the oracle gap under corrected labels (the oracle *is* the labels). |
| 18 | Mistral "collapses to chance" is too broad | ab6F | P1 | 🟡 | Replace with the measured statement and its CI: within-difficulty 0.444 [0.29, 0.61], "no evidence beyond difficulty". |
| 19 | TruthfulQA labelling still shaky | ab6F | P1 | ✅ | Confirmed and quantified (#4, #5). Human audit (#6) decides how much TruthfulQA can carry. |
| 20 | ~560-word abstract; caveats repeated; page-long paragraphs | By6x, AC, ab6F | P1 | ⬜ | Abstract ≤ 250 words; each caveat stated once; one argument per section; detail in appendices (Part 9). |

## B. Found during the rebuild (no reviewer named them, but they'd sink us)

| # | Item | Pri | Status | Action |
|---|---|---|---|---|
| 21 | "0.610–0.662" in the abstract is the n = 600 March pilot, not the scaled runs | P1 | ⬜ | Report scaled numbers (ROUGE 5-feat 0.590/0.618), or drop. |
| 22 | "Critique is net-harmful on both models" | **P0** | 🟡 | Holds on **Mistral only**, in every labelling. Qwen is a wash (20 repaired vs 15 corrupted, hybrid labels). Rewrite. |
| 23 | Contamination ablation: abstract's 15.0/20.6pp are the TruthfulQA cells, which are fragile (p 0.006 → 1.0 by labelling) | **P0** | 🟡 | Survives: removing a *correct* answer hurts (all cells, direction); removing a *wrong* answer helps on Qwen NQ-open. Mistral NQ-open fails under judge labels. Rewrite to what survives. |
| 24 | CASCADE dominance is fragile on Mistral (CORRECT is modal in 3 of 6 judge labellings) | P1 | 🟡 | State per model; don't call it the dominant mode on Mistral. |
| 25 | Length baseline "0.614 vs 0.582" | P2 | ⬜ | Recompute under corrected labels; keep only if it still says something. |
| 26 | Sensitivity variant (strata = agreement with greedy step-1 label) gives within-difficulty 0.68 on Qwen | P1 | ⬜ | Report it, explain why that difficulty definition leaks the greedy outcome, and keep the pre-registered verdict. |
| 27 | Title and TL;DR claim "verifiers that fail silently" — rests on the monitor result (#17) | P1 | ⬜ | New title once #17 is re-run. Working: *"Label Artifacts Manufacture Both the Failure and Its Predictor."* |
| 28 | Every number traceable to a script and result file | P1 | ⬜ | P2-style verifier, plus guards that fail on each withdrawn phrasing. |
| 29 | Byline and submission hygiene | P2 | ⬜ | Byline: name + lakshmichakradhar.v@gmail.com only. Anonymise the artifact; scan for tokens; AI-use statement consistent with P2. |
| 30 | Venue | P1 | ⬜ | TMLR, January 2027 (quota reset); keep the last 2026 slot for P1. Check ICLR 2027 workshop rules for a parallel non-archival version. |

---

## Order of work

1. **Now, CPU:** #2, the old-control explanation in #1, #8–#10, #12, #26.
2. **Now, GPU (needs your go):** TruthfulQA difficulty judging (#1), ~5 h.
3. **You:** human audit (#6), ~1 h, plus a second rater for 60 items if possible.
4. **After the audit:** final robustness table (#7), rewrites #22–#24.
5. **GPU, 22 Oct – 5 Nov:** #15, #16, #17.
6. **Writing, 6 – 25 Nov:** #13, #14, #20, #21, #25, #27.
7. **Dec:** verifier #28, hygiene #29, adversarial pass. Submit January (#30).
