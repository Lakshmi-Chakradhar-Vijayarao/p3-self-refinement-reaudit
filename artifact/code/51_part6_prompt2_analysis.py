"""
Part 6b analysis: is "critique is net-harmful" a property of the prompt or
the model? Same 500 pipelines per model and the SAME step-1 answers; only the
critique prompt differs. Family F3 (TEST_FAMILIES.md): exact McNemar on
step 1 -> step 2 correctness (discordant pairs = repaired vs corrupted),
Holm over the fixed family of 6 (untested slots count as p = 1).
Labels: hybrid (NQ rule, TruthfulQA judge consensus) and judges (consensus
on both); pipelines with a contested step are dropped.
"""
import importlib.util, json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
spec = importlib.util.spec_from_file_location("p2", Path(__file__).with_name("32_part2_label_sensitivity.py"))
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
J = {j: {**json.load(open(P.DATA / "judges" / f"judge_{j}_core.json"))["p_yes"],
         **json.load(open(P.DATA / "judges" / f"judge_{j}_p2.json"))["p_yes"]} for j in ("phi4", "olmo2")}
Q3 = json.load(open(P.RES / "part6_qwen3.json"))
nqmap, _ = P.load_maps()
def cons(k):
    a, b = J["phi4"][k] >= .5, J["olmo2"][k] >= .5
    return int(a) if a == b else None
def rule(t, m, q): return P.label(P.nq_scores(t, nqmap[m][q.strip()]), "nq_open", P.ORIGINAL)
def mcnemar(rep, cor): return float(binomtest(cor, rep + cor, .5).pvalue) if rep + cor else 1.0
out, fam = {}, {}
for scheme in ("hybrid", "judges"):
    for m in ("qwen", "mistral"):
        core = {r["id"]: r for r in json.load(open(P.DATA / f"core_{m}.json"))}
        p2 = json.load(open(P.DATA / "part6" / f"prompt2_{m}.json"))
        for so in ("nq_open", "truthfulqa", "all"):
            res = {"original": [0, 0, 0], "prompt2": [0, 0, 0]}          # repaired, corrupted, n
            for r in p2:
                if so != "all" and r["dataset_source"] != so: continue
                c = core[r["id"]]
                use_rule = scheme == "hybrid" and r["dataset_source"] == "nq_open"
                if use_rule:
                    s1, o2, n2 = c["relabel_label_s1"], c["relabel_label_s2"], rule(r["p2_step2_output"], m, r["question"])
                else:
                    s1, o2, n2 = cons(f"{m}|core|{r['id']}|s1"), cons(f"{m}|core|{r['id']}|s2"), cons(f"{m}|p2|{r['id']}|s2")
                if None in (s1, o2, n2): continue
                for arm, s2 in (("original", o2), ("prompt2", n2)):
                    res[arm][0] += int(s1 == 0 and s2 == 1); res[arm][1] += int(s1 == 1 and s2 == 0); res[arm][2] += 1
            row = {arm: {"repaired": v[0], "corrupted": v[1], "n": v[2], "net": v[0] - v[1], "mcnemar_p": mcnemar(v[0], v[1])} for arm, v in res.items()}
            out[f"{scheme}/{m}/{so}"] = row
            if so == "all": fam[f"{scheme}/{m}"] = row["prompt2"]["mcnemar_p"]
            print(f"{scheme:<7}{m:<8}{so:<11} original rep/cor {row['original']['repaired']}/{row['original']['corrupted']} "
                  f"(p={row['original']['mcnemar_p']:.3g}) | prompt2 rep/cor {row['prompt2']['repaired']}/{row['prompt2']['corrupted']} "
                  f"(p={row['prompt2']['mcnemar_p']:.3g}) n={row['prompt2']['n']}")
# F3 family under the hybrid labels: original prompt (full data, both models), prompt 2 (both models), Qwen3 (original prompt)
R = json.load(open(P.RES / "part2_judge_agreement.json"))["headlines"]
f3 = {"orig_qwen": mcnemar(R["qwen"]["hybrid/contested->drop"]["repaired"], R["qwen"]["hybrid/contested->drop"]["corrupted"]),
      "orig_mistral": mcnemar(R["mistral"]["hybrid/contested->drop"]["repaired"], R["mistral"]["hybrid/contested->drop"]["corrupted"]),
      "p2_qwen": fam["hybrid/qwen"], "p2_mistral": fam["hybrid/mistral"],
      "orig_qwen3": Q3["descriptive"]["hybrid/all"]["critique_mcnemar_p"], "unused_slot": 1.0}
order = sorted(f3, key=f3.get); holm, run = {}, 0.0
for i, k in enumerate(order):
    run = max(run, min(1.0, (6 - i) * f3[k])); holm[k] = run
out["F3_hybrid"] = {"p_raw": f3, "p_holm": holm}
print("F3 (hybrid labels):", {k: (round(f3[k], 4), round(holm[k], 4)) for k in order})
json.dump(out, open(P.RES / "part6_prompt2.json", "w"), indent=1)
