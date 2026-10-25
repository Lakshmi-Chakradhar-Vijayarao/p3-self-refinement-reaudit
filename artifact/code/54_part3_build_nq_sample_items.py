"""
Part 3, label sensitivity: judge items for the NQ-open difficulty samples of
Qwen2.5-3B and Mistral-7B (code/33), so the primary F1 test can be shown
under judge-consensus labels as TEST_FAMILIES.md Amendment 1 requires.
Keys "<model>|sample|<id>|k<j>".
"""
import json, importlib.util, os
from pathlib import Path
spec = importlib.util.spec_from_file_location("p2", Path(__file__).with_name("32_part2_label_sensitivity.py"))
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
OUT = Path.home() / "Downloads/SUBMISSIONS/_kaggle_push/p3-judge-nqsamples-items/judge_items.json"; OUT.parent.mkdir(parents=True, exist_ok=True)
nqmap, _ = P.load_maps()
items = []
for m in ("qwen", "mistral"):
    for r in json.load(open(P.DATA / "difficulty" / f"difficulty_samples_{m}.json"))["rows"]:
        if r["dataset_source"] != "nq_open": continue
        q = r["question"].strip()
        for j, t in enumerate(r["samples"]):
            items.append({"key": f"{m}|sample|{r['id']}|k{j}", "question": q, "source": "nq_open", "response": t, "correct": nqmap[m][q], "incorrect": []})
json.dump(items, open(OUT, "w")); print(len(items))
