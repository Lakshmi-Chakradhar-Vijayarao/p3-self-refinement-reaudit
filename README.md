# Measured Difficulty, Not Early Warning

Code, result files and paper source for *Measured Difficulty, Not Early Warning: A Validity Check on Difficulty Baselines for LLM Failure Probes* (preprint, December 2026, [doi:10.5281/zenodo.25217086](https://doi.org/10.5281/zenodo.25217086)).

An apparent early-warning signal for failure in LLM self-refinement was answer length under ROUGE-L labels, and question difficulty under corrected labels. The hidden-state probe adds no evidence of information beyond the model's own measured difficulty on three models (5,200 runs). Difficulty measured from another model's samples does not absorb it.

## Check every number in the paper

```bash
pip install -r artifact/requirements.txt
cd artifact/code
python 52_collect_numbers.py   # rebuilds results/paper_numbers.json from the result files
python 53_verify_paper.py      # checks every cited number in paper_v2/main.tex; exit code 1 on any failure
```

The verifier runs 107 checks, and also fails if a withdrawn claim or phrasing reappears in the paper.

## Layout

| Path | Contents |
|:--|:--|
| `artifact/code/` | Analysis scripts, numbered by stage (30–55), including the collector and the verifier above |
| `artifact/results/` | Every result file the paper reports |
| `data/` | The core per-run cache (Qwen and Mistral) with SHA-1 provenance files |
| `paper_v2/` | Paper source and PDF (current version) |
| `paper/` | The earlier workshop submission ("Cascade Is Real But Overstated") |
| `audit/` | Human label-audit sheet, key and adjudication |
| `PREREG_PART3.md`, `TEST_FAMILIES.md` | Pre-registration and the fixed test families |
| `FINDINGS_AND_HISTORY.md`, `REVIEW_TRACKER.md`, `P3_PLAN.md` | The working record: review history, the rebuild, and how each finding was reached |

Scripts that build judge or sampling inputs for GPU runs (34, 37, 38, 40, 43, 47, 49, 54) write to a local Kaggle staging folder. They aren't needed to check the paper's numbers.

## Earlier version

[agentic-failure-taxonomy](https://github.com/Lakshmi-Chakradhar-Vijayarao/agentic-failure-taxonomy) holds the earlier version of this work. This repository is the current one.

## License

Code: Apache-2.0 (see `LICENSE`). Datasets used in the experiments (TruthfulQA, NQ-open) remain under their own licences.
