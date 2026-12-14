# Decision rule for the AI-adjudicator re-run (fixed before the run, 15 Dec 2026)

Question: are the 17 Oct blind AI-adjudicator labels (audit/audit_ai_adjudicator.json,
commit c85b62c) reproducible from the released sheet with a saved prompt?

Statistic: Cohen's kappa between the re-run labels and the 17 Oct labels over all
240 items, excluding items marked unsure (-1) in either run (count reported).

- kappa >= 0.80: the labels are treated as reproducible. The paper keeps the
  17 Oct labels as primary, states the re-run and its agreement, and releases
  PROMPT.md, the items files and the re-run labels.
- kappa < 0.80: the paper reports both label sets and both NQ-open
  disagreement rates against the rule labels, and the "about one in five"
  sentence is weakened to the range the two runs span.

In both cases code/46 is run on the re-run labels and its NQ-open vs_rule
disagreement is reported alongside 19/96.
