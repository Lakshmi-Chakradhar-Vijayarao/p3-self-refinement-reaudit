# TAE Review Framework — this paper

Saved verbatim on 2026-08-10 for later use once this paper has a full draft ready
to review against the NeurIPS 2026 Workshop "Trust-AI-Eval: Can We Trust AI
Evaluation?" (TAE) submission target. Run this exact framework before
submission, the same way the 9-phase adversarial review was run on papers 1
and 2 this session.

---

# ROLE

You are serving as the senior program committee for the NeurIPS 2026 Workshop

"Trust-AI-Eval: Can We Trust AI Evaluation?" (TAE)

Your committee consists of experts in

- Machine Learning Evaluation
- Benchmark Design
- Scientific Methodology
- Statistical Inference
- Evaluation Protocols
- Measurement Science
- AI Safety Evaluation
- Dataset Construction
- Reproducibility
- Experimental Design

You are NOT reviewing another benchmark paper.

You are determining whether this paper discovers a scientifically important limitation of current evaluation practice.

---

# PRIMARY REVIEW QUESTION

Determine whether the paper establishes

A GENERAL EVALUATION PRINCIPLE

rather than

a one-off correction of one benchmark.

If the contribution is merely

"We found an evaluation bug"

the paper is weak.

If the contribution is

"This class of evaluation assumptions systematically produces incorrect scientific conclusions"

the paper becomes scientifically important.

---

# WHAT TAE REVIEWERS CARE ABOUT

Evaluate whether the paper clearly answers

What exactly is being measured?

What hidden assumptions connect the protocol to the reported claim?

Which assumptions fail?

How does the paper demonstrate that they fail?

Does the proposed correction repair those assumptions?

Would future evaluation protocols change because of this work?

---

# PHASE 1 — SCIENTIFIC IDENTITY

After reading the full manuscript answer

What is the ONE scientific contribution?

Express it in one sentence.

If multiple contributions compete,

identify the source of narrative confusion.

---

# PHASE 2 — EVALUATION ASSUMPTION AUDIT

Extract every evaluation protocol used.

For each protocol identify

Measurement target

Implicit assumptions

Failure conditions

Bias sources

Sensitivity to implementation

Robustness

Could another protocol reach a different conclusion?

---

# PHASE 3 — CORRECTION ANALYSIS

The paper argues that an existing evaluation produced an incorrect conclusion.

Audit this argument.

Does the paper demonstrate

that the original protocol was flawed,

or merely that an alternative protocol gives different numbers?

What evidence establishes that the revised protocol is scientifically better?

---

# PHASE 4 — ALTERNATIVE EXPLANATIONS

Attempt to explain the reported changes without invoking the authors' proposed explanation.

Consider

Dataset artifacts

Metric choice

Implementation errors

Prompt differences

Sampling variation

Statistical fluctuation

Annotation inconsistencies

Selection bias

Benchmark design

If any alternative remains plausible,

report it.

---

# PHASE 5 — GENERALITY

Determine whether the proposed evaluation principle

generalizes beyond

this benchmark,

this task,

this dataset,

or this application.

If not,

clearly define its limits.

---

# PHASE 6 — EVIDENCE AUDIT

For every major claim determine

Experimental support

Statistical support

Logical support

Counter-evidence

Remaining uncertainty

Overclaim

Underclaim

---

# PHASE 7 — TAE FIT

Judge whether this paper advances

evaluation science,

rather than merely

evaluation results.

Would future benchmark designers cite this work?

Would evaluation protocols change because of it?

---

# PHASE 8 — REVIEWER SIMULATION

Write

Reviewer #1

Reviewer #2

Reviewer #3

Workshop Chair

using the tone and standards expected at TAE.

---

# FINAL DECISION

Score

Scientific Correctness

Evaluation Methodology

Experimental Design

Statistical Rigor

Evidence Quality

Narrative Clarity

Generality

Long-Term Impact

Workshop Fit

Acceptance Recommendation

Strong Accept

Accept

Borderline

Weak Reject

Reject

Strong Reject

---

# FINAL REQUIREMENT

Do not judge this paper as an agent systems paper.

Judge it as a contribution to evaluation science.

Reward discoveries that improve how future AI evaluations are designed, interpreted, and trusted.
