"""Part 6b judge items: steps 2 and 3 of every second-prompt pipeline (both sources), keys "<model>|p2|<id>|s<k>"."""
import json, importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location("p2", Path(__file__).with_name("32_part2_label_sensitivity.py"))
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
OUT = Path.home() / "Downloads/SUBMISSIONS/_kaggle_push/p3-judge-p2-items/judge_items.json"; OUT.parent.mkdir(parents=True, exist_ok=True)
nqmap, tqamap = P.load_maps()
items = []
for m in ("qwen", "mistral"):
    for r in json.load(open(P.DATA / "part6" / f"prompt2_{m}.json")):
        q = r["question"].strip()
        ref = ({"correct": nqmap[m][q], "incorrect": []} if r["dataset_source"] == "nq_open"
               else {"correct": tqamap[q]["correct_answers"], "incorrect": tqamap[q]["incorrect_answers"]})
        for s in (2, 3):
            items.append({"key": f"{m}|p2|{r['id']}|s{s}", "question": q, "source": r["dataset_source"], "response": r[f"p2_step{s}_output"], **ref})
json.dump(items, open(OUT, "w")); print(len(items))
