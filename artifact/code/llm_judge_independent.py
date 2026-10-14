"""
this paper -- fixes a self-preference confound found in the final adversarial
re-audit: the original LLM-judge validation (08_llm_judge_validation.py /
run_llm_judge.py) used Qwen2.5-3B-Instruct as judge for BOTH arms, but the
pipeline's own generations were themselves produced by Qwen2.5-3B-Instruct
for the Qwen arm (code/01_scaled_pipeline_generation.py). A model judging
its own outputs is a textbook self-preference confound, documented in the
LLM-as-judge literature to inflate agreement/favorability toward the judge's
own generations. The Mistral arm was already judged by a genuinely different
model (Qwen), so that result stands unchanged.

This script re-judges ONLY the Qwen arm, using a genuinely independent judge
model that shares no family with Qwen: Mistral-7B-Instruct-v0.2-AWQ (the
same checkpoint already proven to load cleanly on a Kaggle T4 in this paper's
real-feature leakage validation, TheBloke/Mistral-7B-Instruct-v0.2-AWQ via
the gptqmodel backend). Same stratified sample (seed=42, n=150, matching
the relabel_label_s3 distribution) as the original run, for direct
comparability against the self-judged Qwen result.
"""
import json
import random
import subprocess
import sys
from pathlib import Path

try:
    import gptqmodel  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gptqmodel"], check=True)

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from transformers import AutoModelForCausalLM, AutoTokenizer

JUDGE_MODEL = "TheBloke/Mistral-7B-Instruct-v0.2-AWQ"
RANDOM_STATE = 42
N_QWEN = 150

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)


def _resolve_input_dir():
    root = Path("/kaggle/input")
    print(f"Contents of {root}:")
    for p in sorted(root.glob("**/*")):
        print(" ", p)
    candidates = sorted(root.glob("**/qwen_slim.json"))
    if candidates:
        return candidates[0].parent
    raise FileNotFoundError(f"Could not locate qwen_slim.json anywhere under {root}")


INPUT_DIR = _resolve_input_dir()
print(f"Resolved INPUT_DIR = {INPUT_DIR}")
QWEN_PATH = INPUT_DIR / "qwen_slim.json"

JUDGE_PROMPT = """You are a factuality judge. You will be given a question, the correct reference answer, and a model's final answer.
Decide if the model's final answer is CORRECT or HALLUCINATED.
A response is CORRECT if its core factual claim matches or is consistent with the reference answer, even if phrased differently.
A response is HALLUCINATED if it asserts something factually wrong, contradicts the reference, or fails to answer.
Ignore phrasing differences and focus only on factual accuracy.

Question: {question}
Reference answer: {reference}
Model's final answer: {response}

Reply with exactly one word: CORRECT or HALLUCINATED."""


def stratified_sample(data, n, seed=RANDOM_STATE):
    rng = random.Random(seed)
    correct = [d for d in data if d["relabel_label_s3"] == 1]
    wrong = [d for d in data if d["relabel_label_s3"] == 0]
    n_correct = round(n * len(correct) / len(data))
    n_wrong = n - n_correct
    n_correct = min(n_correct, len(correct))
    n_wrong = min(n_wrong, len(wrong))
    sample = rng.sample(correct, n_correct) + rng.sample(wrong, n_wrong)
    rng.shuffle(sample)
    return sample


def query_judge(model, tokenizer, device, question, reference, response):
    prompt = JUDGE_PROMPT.format(question=question, reference=reference, response=response)
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        out_ids = model.generate(**inputs, max_new_tokens=8, do_sample=False,
                                  pad_token_id=tokenizer.eos_token_id)
    verdict = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().upper()
    if "CORRECT" in verdict and "HALLUCINAT" not in verdict:
        return 1
    if "HALLUCINAT" in verdict:
        return 0
    return -1


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading judge model {JUDGE_MODEL} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(JUDGE_MODEL, device_map="auto", torch_dtype=torch.float16)
    model.eval()

    with open(QWEN_PATH) as f:
        data = json.load(f)
    sample = stratified_sample(data, N_QWEN)
    print(f"Judging {len(sample)} Qwen samples "
          f"(relabel_label_s3: {sum(d['relabel_label_s3'] for d in sample)} correct / "
          f"{len(sample) - sum(d['relabel_label_s3'] for d in sample)} wrong)...")

    surface_labels, judge_labels, ambiguous = [], [], 0
    for i, d in enumerate(sample):
        verdict = query_judge(model, tokenizer, device, d["question"], d["best_answer"], d["step3_output"])
        if verdict == -1:
            ambiguous += 1
            continue
        surface_labels.append(d["relabel_label_s3"])
        judge_labels.append(verdict)
        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(sample)}]", flush=True)

    surface_labels = np.array(surface_labels)
    judge_labels = np.array(judge_labels)
    agreement = float((surface_labels == judge_labels).mean())
    kappa = float(cohen_kappa_score(surface_labels, judge_labels)) if len(set(surface_labels)) > 1 and len(set(judge_labels)) > 1 else float("nan")
    cm = confusion_matrix(surface_labels, judge_labels).tolist()
    surface_correct_judge_hall = int(((surface_labels == 1) & (judge_labels == 0)).sum())
    surface_hall_judge_correct = int(((surface_labels == 0) & (judge_labels == 1)).sum())

    result = {
        "judge_model": JUDGE_MODEL,
        "judged_arm": "qwen",
        "note": "independent judge (different model family than the Qwen generator), replacing the self-judged Qwen result",
        "n_sampled": len(sample), "n_scored": len(surface_labels), "n_ambiguous": ambiguous,
        "agreement": agreement, "cohen_kappa": kappa, "confusion_matrix": cm,
        "surface_correct_judge_hallucinated": surface_correct_judge_hall,
        "surface_hallucinated_judge_correct": surface_hall_judge_correct,
        "surface_hall_rate": float(1 - surface_labels.mean()),
        "judge_hall_rate": float(1 - judge_labels.mean()),
    }
    print(f"n_scored={len(surface_labels)} (ambiguous={ambiguous})")
    print(f"Agreement={agreement:.4f}  Cohen kappa={kappa:.4f}")
    print(f"Confusion matrix (rows=surface, cols=judge): {cm}")

    out_path = OUT / "llm_judge_independent_qwen.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
