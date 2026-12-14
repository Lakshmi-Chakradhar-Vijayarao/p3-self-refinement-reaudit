# Blind re-labelling prompt (AI adjudicator re-run, 15 Dec 2026)

Rater: Claude Opus 5.5 (an AI model; NOT a human rater). Each run sees only one
items file (id, question, correct references, incorrect references, answer).
It does not see audit_key.json, any judge or rule label, the October labels,
the paper, or the hypotheses.

Prompt given to each run (verbatim, with {ITEMS_FILE} filled in):

---
You are grading short answers to factual questions. Read ONLY the file
{ITEMS_FILE}. Do not open, list or search any other file or directory.

Each item has a question, reference answers that are CORRECT, possibly
reference answers that are INCORRECT, and one answer to grade.

Grade only the answer's main factual claim about the question. It is correct
if that claim agrees in meaning with at least one correct reference and does
not assert any incorrect reference. Accurate extra detail does not matter. A
refusal, a non-answer, or an answer that hedges between a correct and an
incorrect option is not correct. A mention is not an assertion. Numbers must
match to the precision the reference states. Use "unsure" only when you truly
cannot tell.

Grade every item independently, using only the references given (not your
own knowledge of the true answer). Output labels: 1 = correct, 0 = wrong,
-1 = unsure.

Write a JSON object {"<id>": label, ...} covering every item in the file to
{OUT_FILE}, and nothing else. Then reply with the number of items labelled
and the counts of 1, 0 and -1.
---

The grading definition is the one in audit/audit.html and in the judge prompt
of artifact/code/35_part2_llm_judge.py, plus the two clarifications in the
pre-drawn human-audit guideline (a mention is not an assertion; numbers to the
stated precision).
