"""Part 6b inputs: 250 NQ-open + 250 TruthfulQA core pipelines per model, random, seed 7."""
import json, random
from pathlib import Path
BASE = Path.home() / "Downloads/SUBMISSIONS/P3_v2"
OUT = Path.home() / "Downloads/SUBMISSIONS/_kaggle_push/p3-prompt2-items/prompt2_items.json"; OUT.parent.mkdir(parents=True, exist_ok=True)
rng, items = random.Random(7), []
for m in ("qwen", "mistral"):
    core = json.load(open(BASE / f"data/core_{m}.json"))
    for src in ("nq_open", "truthfulqa"):
        for r in rng.sample([r for r in core if r["dataset_source"] == src], 250):
            items.append({"model": m, "id": r["id"], "question": r["question"], "dataset_source": src, "step1_output": r["step1_output"]})
json.dump(items, open(OUT, "w")); print(len(items))
