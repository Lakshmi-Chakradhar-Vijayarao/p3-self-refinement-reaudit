"""
Part 6a judge items: every Qwen3-8B output (3 steps + 2 context-free steps)
and every difficulty sample, both sources -- judged in one pass so the
NQ-open label decision (TEST_FAMILIES.md, Amendment 1) can go either way
without another run. Keys "qwen3|core|<id>|s<k>", "qwen3|noctx|<id>|s<k>",
"qwen3|sample|<id>|k<j>".
"""
import json, importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location("p2", Path(__file__).with_name("32_part2_label_sensitivity.py"))
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
D = P.DATA / "qwen3"
OUT = Path.home() / "Downloads/SUBMISSIONS/_kaggle_push/p3-judge-qwen3-items/judge_items.json"; OUT.parent.mkdir(parents=True, exist_ok=True)
from datasets import load_dataset
nq = load_dataset("google-research-datasets/nq_open", split="train").shuffle(seed=42).select(range(683))
nqmap = {x["question"].strip(): list(x["answer"]) for x in nq}
_, tqamap = P.load_maps()
ref = lambda r: ({"correct": nqmap[r["question"].strip()], "incorrect": []} if r["dataset_source"] == "nq_open" else
                 {"correct": tqamap[r["question"].strip()]["correct_answers"], "incorrect": tqamap[r["question"].strip()]["incorrect_answers"]})
items = []
for r in json.load(open(D / "qwen3_pipeline.json"))["rows"]:
    for s in (1, 2, 3):
        items.append({"key": f"qwen3|core|{r['id']}|s{s}", "question": r["question"].strip(), "source": r["dataset_source"], "response": r[f"step{s}_output"], **ref(r)})
    for s in (2, 3):
        items.append({"key": f"qwen3|noctx|{r['id']}|s{s}", "question": r["question"].strip(), "source": r["dataset_source"], "response": r[f"noctx_step{s}_output"], **ref(r)})
for r in json.load(open(D / "difficulty_samples_qwen3.json"))["rows"]:
    for j, t in enumerate(r["samples"]):
        items.append({"key": f"qwen3|sample|{r['id']}|k{j}", "question": r["question"].strip(), "source": r["dataset_source"], "response": t, **ref(r)})
json.dump(items, open(OUT, "w")); print(len(items))
