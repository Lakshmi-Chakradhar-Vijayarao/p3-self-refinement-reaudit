"""
Part 3 secondary: judge items for the TruthfulQA difficulty samples (code/33),
same format and reference sets as code/34. Keys "<model>|sample|<id>|k<j>".
Written as judge_items.json into the Kaggle dataset p3-judge-samples.
"""
import json, importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location("p2", Path(__file__).with_name("32_part2_label_sensitivity.py"))
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
OUT = Path.home() / "Downloads/SUBMISSIONS/_kaggle_push/p3-judge-samples/judge_items.json"
OUT.parent.mkdir(parents=True, exist_ok=True)
_, tqamap = P.load_maps()
items = []
for m in ("qwen", "mistral"):
    for r in json.load(open(P.DATA / "difficulty" / f"difficulty_samples_{m}.json"))["rows"]:
        if r["dataset_source"] != "truthfulqa":
            continue
        e = tqamap[r["question"].strip()]
        for j, t in enumerate(r["samples"]):
            items.append({"key": f"{m}|sample|{r['id']}|k{j}", "question": r["question"].strip(), "source": "truthfulqa",
                          "response": t, "correct": e["correct_answers"], "incorrect": e["incorrect_answers"]})
json.dump(items, open(OUT, "w"))
print(len(items))
