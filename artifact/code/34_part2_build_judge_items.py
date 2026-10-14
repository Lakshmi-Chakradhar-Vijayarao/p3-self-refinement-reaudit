"""
Part 2b: every output the judges score, with its full reference sets.
Core pipelines (all steps, both sources, both models) and both context-ablation
arms. Keys are "<model>|<set>|<id>|s<step>". Written to the Kaggle dataset
p3-judge-items as judge_items.json.
"""
import json, importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location("p2", Path(__file__).with_name("32_part2_label_sensitivity.py"))
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
OUT = Path.home() / "Downloads/SUBMISSIONS/_kaggle_push/p3-judge-items/judge_items.json"

nqmap, tqamap = P.load_maps()
items = []
for m in ("qwen", "mistral"):
    sets = {"core": json.load(open(P.DATA / f"core_{m}.json")),
            "abl_tqa": json.load(open(P.RAW / m / "results" / m / "logs/ablation_data_relabeled.json")),
            "abl_nq": json.load(open(P.RES / ("nq_ablation_relabeled.json" if m == "qwen" else "nq_ablation_mistral_relabeled.json")))}
    for name, rows in sets.items():
        for r in rows:
            q = r["question"].strip(); src = r["dataset_source"]
            ref = ({"correct": nqmap[m][q], "incorrect": []} if src == "nq_open" else
                   {"correct": tqamap[q]["correct_answers"], "incorrect": tqamap[q]["incorrect_answers"]})
            steps = (1, 2, 3) if name == "core" else (2, 3)      # ablation step 1 is shared with core
            for s in steps:
                items.append({"key": f"{m}|{name}|{r['id']}|s{s}", "question": q, "source": src,
                              "response": r[f"step{s}_output"], **ref})
json.dump(items, open(OUT, "w"))
from collections import Counter
print(len(items), Counter(i["source"] for i in items), Counter(i["key"].split("|")[1] for i in items))
