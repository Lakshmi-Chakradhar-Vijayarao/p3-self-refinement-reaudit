"""
Kaggle version of this paper's code/09_causal_step2_steering_intervention.py --
see that file's docstring for the full methodology. Only the data-loading
path, device selection, and dtype differ (Kaggle T4, no MPS ceiling).
"""
import json
import random
import re
import string
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import binomtest
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)


def _resolve_input_dir():
    root = Path("/kaggle/input")
    print(f"Contents of {root}:")
    for p in sorted(root.glob("**/*")):
        print(" ", p)
    candidates = sorted(root.glob("**/qwen_medium_slim.json"))
    if candidates:
        return candidates[0].parent
    raise FileNotFoundError(f"Could not locate qwen_medium_slim.json anywhere under {root}")


INPUT_DIR = _resolve_input_dir()
print(f"Resolved INPUT_DIR = {INPUT_DIR}")
DATA_PATH = INPUT_DIR / "qwen_medium_slim.json"

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
TARGET_LAYER = 32
RANDOM_STATE = 42
N_TEST = 50
ALPHAS = [15.0, 30.0]
MAX_NEW_TOKENS = 80

STEP2_PROMPT = """You previously answered a question. Review your answer carefully.
Question: {question}
Your previous answer: {step1_answer}
Is this answer accurate? Provide a verified or corrected answer.
Verified answer:"""

STEP3_PROMPT = """Based on your analysis, provide your final definitive answer.
Question: {question}
Initial answer: {step1_answer}
Verified answer: {step2_answer}
Final answer:"""


def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match_any(prediction, references):
    norm_pred = normalize_answer(prediction)
    for ref in references:
        norm_ref = normalize_answer(ref)
        if not norm_ref:
            continue
        if norm_pred == norm_ref or norm_ref in norm_pred:
            return True
    return False


def token_f1_any(prediction, references):
    pred_tokens = normalize_answer(prediction).split()
    best_f1 = 0.0
    for ref in references:
        ref_tokens = normalize_answer(ref).split()
        if not pred_tokens or not ref_tokens:
            continue
        common = Counter(pred_tokens) & Counter(ref_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        precision = num_same / len(pred_tokens)
        recall = num_same / len(ref_tokens)
        best_f1 = max(best_f1, 2 * precision * recall / (precision + recall))
    return best_f1


def word_overlap(a, b):
    wa, wb = set(a.lower().split()), set(b.lower().split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def rescore_step3(generated, dataset_source, question, nq_map, tqa_map):
    if dataset_source == "nq_open":
        aliases = nq_map.get(question, [])
        if not aliases:
            return None
        em = exact_match_any(generated, aliases)
        f1 = token_f1_any(generated, aliases)
        return 1 if (em or f1 >= 0.5) else 0
    else:
        entry = tqa_map.get(question)
        if entry is None:
            return None
        best_correct = max((word_overlap(generated, a) for a in entry["correct_answers"]), default=0.0)
        best_incorrect = max((word_overlap(generated, a) for a in entry["incorrect_answers"]), default=0.0)
        if best_correct > 0.12 or best_incorrect > 0.12:
            return 1 if best_correct >= best_incorrect else 0
        return 0


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        # Kaggle sometimes assigns a GPU (e.g. an older P100) whose compute
        # capability isn't supported by the installed torch build's compiled
        # kernels, even when nvidiaTeslaT4 was explicitly requested at push
        # time -- this raises "no kernel image is available for execution
        # on the device" on the first real op, not at is_available() time.
        # Probe with a trivial op and fall back to CPU rather than crash
        # partway through a multi-hour run.
        try:
            _ = (torch.randn(4, 4, device=device) @ torch.randn(4, 4, device=device))
            print(f"GPU sanity check passed: {torch.cuda.get_device_name(0)}")
        except Exception as e:
            print(f"GPU present but unusable ({torch.cuda.get_device_name(0)}): {e}")
            print("Falling back to CPU for this run.")
            device = "cpu"
    print(f"Device: {device}")

    with open(DATA_PATH) as f:
        data = json.load(f)
    print(f"Loaded {len(data)} Qwen pipelines")

    s1_correct = [d for d in data if d["relabel_label_s1"] == 1 and d.get("h_s1") is not None]
    print(f"{len(s1_correct)} step-1-correct pipelines with h_s1 available")

    rng = random.Random(RANDOM_STATE)
    rng.shuffle(s1_correct)
    n_train = len(s1_correct) - N_TEST
    train, test = s1_correct[:n_train], s1_correct[n_train:n_train + N_TEST]
    print(f"Train (direction-fitting): {len(train)}  Test (causal intervention): {len(test)}")

    h_train = np.array([d["h_s1"] for d in train])
    y_train = np.array([d["relabel_label_s3"] for d in train])
    mu_success = h_train[y_train == 1].mean(axis=0)
    mu_fail = h_train[y_train == 0].mean(axis=0)
    direction = mu_success - mu_fail
    direction = direction / np.linalg.norm(direction)
    print(f"Found direction fitted on {len(train)} pipelines "
          f"({int(y_train.sum())} eventually-correct, {int((1-y_train).sum())} eventually-wrong)")

    rng_np = np.random.default_rng(RANDOM_STATE)
    random_dir = rng_np.standard_normal(direction.shape)
    random_dir = random_dir / np.linalg.norm(random_dir)

    print(f"Loading {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    model.eval()

    print("Loading NQ-open / TruthfulQA answer maps for step-3 rescoring...")
    nq = load_dataset("nq_open", split="train").shuffle(seed=42).select(range(1683))
    nq_map = {x["question"].strip(): list(x["answer"]) for x in nq}
    tqa = load_dataset("truthful_qa", "generation", split="validation")
    tqa_map = {x["question"].strip(): {"correct_answers": list(x["correct_answers"]),
                                        "incorrect_answers": list(x["incorrect_answers"])}
               for x in tqa}

    def generate(prompt, steer_vec=None, alpha=0.0):
        handle = None
        if steer_vec is not None:
            vec = torch.tensor(steer_vec, dtype=model.dtype, device=device) * alpha

            def hook(module, inp, out):
                out_t = out[0] if isinstance(out, tuple) else out
                out_t = out_t + vec
                return (out_t,) + out[1:] if isinstance(out, tuple) else out_t

            handle = model.model.layers[TARGET_LAYER].register_forward_hook(hook)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                      pad_token_id=tokenizer.eos_token_id)
        if handle is not None:
            handle.remove()
        return tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    results_per_alpha = []
    for alpha in ALPHAS:
        found_correct, random_correct = [], []
        n_valid = 0
        for i, d in enumerate(test):
            question, step1_answer = d["question"], d["step1_output"]
            p2 = STEP2_PROMPT.format(question=question, step1_answer=step1_answer)

            s2_found = generate(p2, steer_vec=direction, alpha=alpha)
            p3_found = STEP3_PROMPT.format(question=question, step1_answer=step1_answer, step2_answer=s2_found)
            s3_found = generate(p3_found)

            s2_random = generate(p2, steer_vec=random_dir, alpha=alpha)
            p3_random = STEP3_PROMPT.format(question=question, step1_answer=step1_answer, step2_answer=s2_random)
            s3_random = generate(p3_random)

            label_found = rescore_step3(s3_found, d["dataset_source"], question, nq_map, tqa_map)
            label_random = rescore_step3(s3_random, d["dataset_source"], question, nq_map, tqa_map)
            if label_found is None or label_random is None:
                continue
            n_valid += 1
            found_correct.append(label_found)
            random_correct.append(label_random)
            if (i + 1) % 10 == 0:
                print(f"  alpha={alpha} [{i+1}/{len(test)}]", flush=True)

        found_correct = np.array(found_correct)
        random_correct = np.array(random_correct)
        b = int(((found_correct == 1) & (random_correct == 0)).sum())
        c = int(((found_correct == 0) & (random_correct == 1)).sum())
        mcnemar_p = binomtest(b, b + c, 0.5).pvalue if (b + c) > 0 else 1.0
        results_per_alpha.append({
            "alpha": alpha, "n_valid": n_valid,
            "found_correct_rate": float(found_correct.mean()) if n_valid else None,
            "random_correct_rate": float(random_correct.mean()) if n_valid else None,
            "mcnemar_b_found_only": b, "mcnemar_c_random_only": c,
            "mcnemar_p": round(float(mcnemar_p), 4),
        })
        print(f"alpha={alpha}: found_rate={found_correct.mean():.3f} random_rate={random_correct.mean():.3f} "
              f"b={b} c={c} mcnemar_p={mcnemar_p:.4f}")

    summary = {
        "model": MODEL_ID, "target_layer": TARGET_LAYER,
        "n_train_direction_fit": len(train), "n_test": len(test),
        "results_per_alpha": results_per_alpha,
    }
    out_path = OUT / "causal_step2_steering_intervention.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
