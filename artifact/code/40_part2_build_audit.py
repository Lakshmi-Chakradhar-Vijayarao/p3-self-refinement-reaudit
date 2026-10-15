"""
Part 2d: random human audit sheet. 240 core outputs drawn uniformly at random
(seed 2026) within model x source cells: 70 TruthfulQA + 50 NQ-open per model,
any step. The rater sees question, references and answer only -- no labels,
no model, no step. Items 1-60 are the overlap set for a second rater.
Writes audit/audit.html (self-contained, saves progress in the browser,
exports a JSON) and audit/audit_key.json (the hidden mapping; not shown).
"""
import json, random
from pathlib import Path
BASE = Path.home() / "Downloads/SUBMISSIONS/P3_v2"
items = {i["key"]: i for i in json.load(open(Path.home() / "Downloads/SUBMISSIONS/_kaggle_push/p3-judge-items/judge_items.json"))}
rng = random.Random(2026)
pick = []
for m in ("qwen", "mistral"):
    for src, n in (("truthfulqa", 70), ("nq_open", 50)):
        pool = sorted(k for k, v in items.items() if k.startswith(f"{m}|core|") and v["source"] == src)
        pick += rng.sample(pool, n)
rng.shuffle(pick)
key = {f"A{i + 1:03d}": k for i, k in enumerate(pick)}
json.dump(key, open(BASE / "audit/audit_key.json", "w"), indent=1)
data = [{"id": a, "q": items[k]["question"], "c": items[k]["correct"][:12], "x": items[k]["incorrect"][:12],
         "r": items[k]["response"]} for a, k in key.items()]
html = open(BASE / "audit/template.html").read().replace("/*DATA*/[]", json.dumps(data))
open(BASE / "audit/audit.html", "w").write(html)
print(len(data), "items ->", BASE / "audit/audit.html")
