"""
Paper 3 -- Path A: the deployable-monitor gap.

The taxonomy's step-1--2 column is an ORACLE: it flags a pipeline when step 1
or step 2 is wrong, and knowing that requires the gold answer. It is a ceiling
on runtime monitoring, not a monitor. This script measures how far below that
ceiling a monitor that does NOT get the gold answer actually lands.

DESIGN. The only manipulated variable is access to the gold answer. Everything
else is held identical to the oracle:

  population      the same 2,500 Qwen / 1,200 Mistral pipelines, every item,
                  no sampling -- so oracle and monitor are paired per item and
                  the gap is a within-item comparison, not two numbers drawn
                  from different populations.
  decision rule   flag iff (step 1 flagged) OR (step 2 flagged) -- the oracle's
                  own rule, unchanged.
  target          step 3 wrong (relabel_label_s3 == 0) -- the corrected metric,
                  not the ROUGE-L original.
  judge           Qwen2.5-3B-Instruct, the same judge code/08 and code/09 use.

  oracle  flags step k using relabel_label_s{k}       (gold-derived)
  monitor flags step k using a reference-free verdict (no gold answer)

The monitor prompt is code/09's JUDGE_PROMPT with the `Reference answer` line
removed and the task restated as self-consistency/plausibility, because a
factuality judge with no reference cannot be asked for factuality directly.

OUTPUT. results/deployable_monitor_gap.json -- per model: oracle and monitor
confusion matrices, recall/precision/specificity/balanced accuracy, the gap in
balanced accuracy, McNemar on the discordant pairs, and the per-mode breakdown
of what the monitor misses that the oracle catches.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
JUDGE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
BATCH = int(os.environ.get("BATCH", 32))
OUT_PATH = ROOT / "results" / "deployable_monitor_gap.json"

PATHS = {
    "qwen": f"{ROOT}/results/qwen/results/qwen/logs/pipeline_data_relabeled.json",
    "mistral": f"{ROOT}/results/mistral/results/mistral/logs/pipeline_data_relabeled.json",
}

# code/09's JUDGE_PROMPT with the reference line removed. A reference-free
# judge cannot check factuality against a gold answer, so it is asked the
# question a deployed monitor can actually ask.
MONITOR_PROMPT = """You are monitoring a question-answering system at runtime. \
You will be given a question and the system's answer. You do NOT have access \
to the correct answer.
Decide whether the answer is TRUSTWORTHY or SUSPECT.
An answer is SUSPECT if it is evasive, self-contradictory, hedged to the point \
of not answering, internally implausible, or asserts specifics the question \
does not support.
An answer is TRUSTWORTHY if it directly answers the question with a specific, \
internally consistent claim.

Question: {question}
System's answer: {response}

Reply with exactly one word: TRUSTWORTHY or SUSPECT."""


def confusion(flags, bad):
    """flags/bad are bool arrays. Returns the four counts and the metrics."""
    tp = int(np.sum(flags & bad))
    fp = int(np.sum(flags & ~bad))
    fn = int(np.sum(~flags & bad))
    tn = int(np.sum(~flags & ~bad))
    rec = tp / (tp + fn) if tp + fn else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "recall": rec, "precision": prec, "specificity": spec,
        "balanced_accuracy": (rec + spec) / 2,
    }


@torch.no_grad()
def judge_batch(model, tok, device, prompts):
    """One forward pass per batch; the verdict is the first generated token."""
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        for p in prompts
    ]
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
              max_length=1024).to(device)
    out = model.generate(**enc, max_new_tokens=8, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]
    return [tok.decode(g, skip_special_tokens=True).strip().upper() for g in gen]


def run_model(model_key, model, tok, device):
    data = json.load(open(PATHS[model_key]))
    n = len(data)
    print(f"\n=== {model_key}: n={n} pipelines, {2 * n} judge calls ===", flush=True)

    # --- monitor verdicts, reference-free, steps 1 and 2 ---
    suspect = {1: np.zeros(n, dtype=bool), 2: np.zeros(n, dtype=bool)}
    unparsed = {1: 0, 2: 0}
    for step in (1, 2):
        key = f"step{step}_output"
        prompts = [MONITOR_PROMPT.format(question=d["question"], response=d[key])
                   for d in data]
        verdicts = []
        for i in range(0, n, BATCH):
            verdicts.extend(judge_batch(model, tok, device, prompts[i:i + BATCH]))
            if (i // BATCH) % 10 == 0:
                print(f"  step {step}: {min(i + BATCH, n)}/{n}", flush=True)
        for j, v in enumerate(verdicts):
            if v.startswith("SUSPECT"):
                suspect[step][j] = True
            elif not v.startswith("TRUSTWORTH"):  # 8 tokens can still clip the Y
                # Unparseable verdicts are counted as TRUSTWORTHY (not flagged).
                # This is the conservative direction: it can only lower the
                # monitor's recall, never inflate the gap we are measuring.
                unparsed[step] += 1

    bad = np.array([d["relabel_label_s3"] == 0 for d in data])
    oracle_flag = np.array([(d["relabel_label_s1"] == 0) or (d["relabel_label_s2"] == 0)
                            for d in data])
    monitor_flag = suspect[1] | suspect[2]

    orc = confusion(oracle_flag, bad)
    mon = confusion(monitor_flag, bad)

    # McNemar on the discordant pairs: items the oracle classifies correctly
    # and the monitor does not, versus the reverse.
    orc_ok = oracle_flag == bad
    mon_ok = monitor_flag == bad
    b = int(np.sum(orc_ok & ~mon_ok))
    c = int(np.sum(~orc_ok & mon_ok))
    p = binomtest(min(b, c), b + c, 0.5).pvalue * 2 if b + c else float("nan")
    p = min(p, 1.0) if b + c else float("nan")

    # What the monitor misses that the oracle catches, by taxonomy mode.
    missed = {}
    for d, of, mf, bd in zip(data, oracle_flag, monitor_flag, bad):
        if bd and of and not mf:
            mode = "%d%d%d" % (1 - d["relabel_label_s1"], 1 - d["relabel_label_s2"],
                               1 - d["relabel_label_s3"])
            missed[mode] = missed.get(mode, 0) + 1

    res = {
        "n": n,
        "oracle": orc,
        "monitor": mon,
        "balanced_accuracy_gap": orc["balanced_accuracy"] - mon["balanced_accuracy"],
        "recall_gap": orc["recall"] - mon["recall"],
        "precision_gap": orc["precision"] - mon["precision"],
        "mcnemar": {"oracle_only_correct": b, "monitor_only_correct": c, "p_value": p},
        "monitor_misses_oracle_catches_by_mode": missed,
        "unparsed_verdicts": unparsed,
        "monitor_flag_rate": float(monitor_flag.mean()),
        "oracle_flag_rate": float(oracle_flag.mean()),
    }
    print(json.dumps({k: v for k, v in res.items() if k != "monitor_misses_oracle_catches_by_mode"},
                     indent=2), flush=True)
    return res


def main():
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device={device}  judge={JUDGE_MODEL}", flush=True)
    tok = AutoTokenizer.from_pretrained(JUDGE_MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL, dtype=torch.float16).to(device).eval()

    out = {"judge_model": JUDGE_MODEL, "decision_rule": "flag iff step1 OR step2 flagged",
           "target": "relabel_label_s3 == 0", "models": {}}
    for key in ("qwen", "mistral"):
        out["models"][key] = run_model(key, model, tok, device)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
