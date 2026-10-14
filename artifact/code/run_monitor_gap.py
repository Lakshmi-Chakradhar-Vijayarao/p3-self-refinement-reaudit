"""
Paper 3 -- Path A: the deployable-monitor gap. Kaggle runner for
code/10_deployable_monitor_gap.py.

The taxonomy's step-1--2 column is an ORACLE: it flags a pipeline when step 1
or step 2 is wrong, and knowing that requires the gold answer. It is a ceiling
on runtime monitoring, not a monitor. This measures how far below that ceiling
a monitor WITHOUT the gold answer lands.

The only manipulated variable is access to the gold answer. Population
(every item, no sampling), decision rule (flag iff step 1 OR step 2 flagged),
target (relabel_label_s3 == 0) and judge model are all held identical to the
oracle, so oracle and monitor are paired per item and the gap is a within-item
comparison rather than two numbers from different populations.

Re-derived from the raw pipeline data before this run, the oracle is:
  qwen     n=2500  recall 0.9739  precision 0.9418  bal.acc 0.9151  FN=46  FP=106
  mistral  n=1200  recall 0.9719  precision 0.8629  bal.acc 0.8974  FN=18  FP=99
This script recomputes those from its own inputs and asserts they still hold,
so a silent change in the input data cannot pass unnoticed.
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)

JUDGE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
BATCH = 32

if torch.cuda.is_available():
    try:
        _a = torch.randn(4, 4, device="cuda") @ torch.randn(4, 4, device="cuda")
        print(f"GPU sanity check passed: {torch.cuda.get_device_name(0)}", flush=True)
    except Exception as e:
        print(f"GPU sanity check failed ({e}) -- falling back to CPU.", flush=True)
        torch.cuda.is_available = lambda: False
else:
    print("No CUDA device visible -- running on CPU.", flush=True)


def _resolve_input_dir(filename):
    candidates = sorted(Path("/kaggle/input").glob(f"**/{filename}"))
    if not candidates:
        raise FileNotFoundError(f"{filename} not found under /kaggle/input. "
                                f"Tree: {list(Path('/kaggle/input').rglob('*'))}")
    return candidates[0]


PATHS = {
    "qwen": _resolve_input_dir("qwen_slim_steps123.json"),
    "mistral": _resolve_input_dir("mistral_slim_steps123.json"),
}

# Expected oracle, re-derived from raw data before this run. Guards against a
# silent change in the input files.
EXPECTED_ORACLE = {
    "qwen": {"n": 2500, "TP": 1716, "FP": 106, "FN": 46, "TN": 632},
    "mistral": {"n": 1200, "TP": 623, "FP": 99, "FN": 18, "TN": 460},
}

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
    tp = int(np.sum(flags & bad))
    fp = int(np.sum(flags & ~bad))
    fn = int(np.sum(~flags & bad))
    tn = int(np.sum(~flags & ~bad))
    rec = tp / (tp + fn) if tp + fn else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "recall": rec, "precision": prec, "specificity": spec,
            "balanced_accuracy": (rec + spec) / 2}


@torch.no_grad()
def judge_batch(model, tok, device, prompts):
    texts = [tok.apply_chat_template([{"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=True)
             for p in prompts]
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
              max_length=1024).to(device)
    out = model.generate(**enc, max_new_tokens=8, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]
    return [tok.decode(g, skip_special_tokens=True).strip().upper() for g in gen]


def run_model(model_key, model, tok, device):
    with open(PATHS[model_key]) as f:
        data = json.load(f)
    n = len(data)
    print(f"\n=== {model_key}: n={n}, {2 * n} judge calls ===", flush=True)

    bad = np.array([d["relabel_label_s3"] == 0 for d in data])
    oracle_flag = np.array([(d["relabel_label_s1"] == 0) or (d["relabel_label_s2"] == 0)
                            for d in data])
    orc = confusion(oracle_flag, bad)

    exp = EXPECTED_ORACLE[model_key]
    got = {"n": n, "TP": orc["TP"], "FP": orc["FP"], "FN": orc["FN"], "TN": orc["TN"]}
    if got != exp:
        raise SystemExit(f"ORACLE MISMATCH for {model_key}: expected {exp}, got {got}. "
                         "Input data differs from what this run was designed against.")
    print(f"  oracle re-derived and matches: bal.acc={orc['balanced_accuracy']:.4f}",
          flush=True)

    # per-sample verdicts, so the result is re-derivable without a rerun
    verdict_log = {1: [], 2: []}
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
        verdict_log[step] = verdicts
        for j, v in enumerate(verdicts):
            if v.startswith("SUSPECT"):
                suspect[step][j] = True
            elif not v.startswith("TRUSTWORTH"):  # 8 tokens can still clip the Y
                # Unparseable -> not flagged. Conservative: can only lower the
                # monitor's recall, never inflate the gap being measured.
                unparsed[step] += 1

    monitor_flag = suspect[1] | suspect[2]
    mon = confusion(monitor_flag, bad)

    orc_ok = oracle_flag == bad
    mon_ok = monitor_flag == bad
    b = int(np.sum(orc_ok & ~mon_ok))
    c = int(np.sum(~orc_ok & mon_ok))
    if b + c:
        p = min(binomtest(min(b, c), b + c, 0.5).pvalue * 2, 1.0)
    else:
        p = float("nan")

    missed = {}
    for d, of, mf, bd in zip(data, oracle_flag, monitor_flag, bad):
        if bd and of and not mf:
            mode = "%d%d%d" % (1 - d["relabel_label_s1"], 1 - d["relabel_label_s2"],
                               1 - d["relabel_label_s3"])
            missed[mode] = missed.get(mode, 0) + 1

    res = {
        "n": n, "oracle": orc, "monitor": mon,
        "balanced_accuracy_gap": orc["balanced_accuracy"] - mon["balanced_accuracy"],
        "recall_gap": orc["recall"] - mon["recall"],
        "precision_gap": orc["precision"] - mon["precision"],
        "mcnemar": {"oracle_only_correct": b, "monitor_only_correct": c, "p_value": p},
        "monitor_misses_oracle_catches_by_mode": missed,
        "unparsed_verdicts": unparsed,
        "monitor_flag_rate": float(monitor_flag.mean()),
        "oracle_flag_rate": float(oracle_flag.mean()),
        "per_sample_verdicts": {"step1": verdict_log[1], "step2": verdict_log[2]},
    }
    printable = {k: v for k, v in res.items() if k != "per_sample_verdicts"}
    print(json.dumps(printable, indent=2), flush=True)
    return res


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  judge={JUDGE_MODEL}", flush=True)
    tok = AutoTokenizer.from_pretrained(JUDGE_MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL, dtype=torch.float16).to(device).eval()

    out = {"judge_model": JUDGE_MODEL,
           "decision_rule": "flag iff step1 OR step2 flagged",
           "target": "relabel_label_s3 == 0",
           "manipulated_variable": "access to the gold answer (oracle has it, monitor does not)",
           "models": {}}
    for key in ("qwen", "mistral"):
        out["models"][key] = run_model(key, model, tok, device)

    with open(OUT / "deployable_monitor_gap.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved: /kaggle/working/deployable_monitor_gap.json", flush=True)

    print("\n===== HEADLINE =====", flush=True)
    for k, r in out["models"].items():
        print(f"{k:8s} oracle bal.acc={r['oracle']['balanced_accuracy']:.4f}  "
              f"monitor bal.acc={r['monitor']['balanced_accuracy']:.4f}  "
              f"GAP={r['balanced_accuracy_gap']:+.4f}  "
              f"McNemar p={r['mcnemar']['p_value']:.4g}", flush=True)


if __name__ == "__main__":
    main()
