"""
Part 2d: agreement of the audit labels with the two judges, their consensus,
and the rule labels, by source. Unsure (-1) items are excluded and counted.
Run once per audit file (AI adjudicator now; human raters when they exist).
    python 46_part2_audit_agreement.py audit/audit_ai_adjudicator.json
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import cohen_kappa_score

BASE = Path.home() / "Downloads/SUBMISSIONS/P3_v2"
src = Path(sys.argv[1]); A = json.load(open(BASE / src))
key = json.load(open(BASE / "audit/audit_key.json"))
J = {j: json.load(open(BASE / f"data/judges/judge_{j}_core.json"))["p_yes"] for j in ("phi4", "olmo2")}
rule = {}
for m in ("qwen", "mistral"):
    for r in json.load(open(BASE / f"data/core_{m}.json")):
        for s in (1, 2, 3):
            rule[f"{m}|core|{r['id']}|s{s}"] = (r[f"relabel_label_s{s}"], r["dataset_source"])
rng = np.random.default_rng(0)
def kap(a, b):
    a, b = np.array(a), np.array(b); k = cohen_kappa_score(a, b)
    bs = [cohen_kappa_score(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(2000)) if len(set(a[i]) | set(b[i])) > 1]
    return {"kappa": float(k), "ci95": [float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975))], "agree": float(np.mean(a == b)), "n": int(len(a))}
out = {"rater": A["rater"], "file": str(src)}
for so in ("truthfulqa", "nq_open", "all"):
    ids = [a for a, k in key.items() if (so == "all" or rule[k][1] == so) and A["labels"][a] != -1]
    h = [A["labels"][a] for a in ids]
    p = [int(J["phi4"][key[a]] >= .5) for a in ids]; o = [int(J["olmo2"][key[a]] >= .5) for a in ids]
    r = [rule[key[a]][0] for a in ids]
    agreed = [i for i, (x, y) in enumerate(zip(p, o)) if x == y]
    out[so] = {"n_unsure_excluded": sum(A["labels"][a] == -1 for a, k in key.items() if so == "all" or rule[k][1] == so),
               "vs_phi4": kap(h, p), "vs_olmo2": kap(h, o), "vs_rule": kap(h, r),
               "vs_consensus_where_judges_agree": kap([h[i] for i in agreed], [p[i] for i in agreed]),
               "judge_contested_share": 1 - len(agreed) / len(ids),
               "rater_acc": float(np.mean(h)), "rule_acc": float(np.mean(r))}
    print(f"{so:<11} n={len(ids):>3} (unsure {out[so]['n_unsure_excluded']}) | k vs phi4 {out[so]['vs_phi4']['kappa']:.2f} "
          f"olmo2 {out[so]['vs_olmo2']['kappa']:.2f} consensus {out[so]['vs_consensus_where_judges_agree']['kappa']:.2f} "
          f"{np.round(out[so]['vs_consensus_where_judges_agree']['ci95'], 2)} (n={out[so]['vs_consensus_where_judges_agree']['n']}) "
          f"rule {out[so]['vs_rule']['kappa']:.2f} {np.round(out[so]['vs_rule']['ci95'], 2)} | acc rater {out[so]['rater_acc']:.2f} rule {out[so]['rule_acc']:.2f}")
json.dump(out, open(BASE / "artifact/results" / f"part2_audit_agreement_{src.stem}.json", "w"), indent=1)
