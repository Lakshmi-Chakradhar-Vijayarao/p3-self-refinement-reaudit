"""
this paper -- v2 of the reasoning-model extension, fixing two problems v1
(run_reasoning_model_pipeline.py) surfaced honestly rather than hid:

1. BUDGET FORCING (Muennighoff et al. 2025, "s1: Simple Test-Time Scaling"):
   v1 excluded 272/300 (90.7%) pipelines because the model didn't close its
   <think> block within a 400-token budget, and simply dropping them risked
   a real, uncharacterized selection effect (whichever pipelines happened to
   finish reasoning quickly survived to be scored). v2 instead FORCES
   closure once the think budget is exhausted -- append "</think>\n\n" to
   whatever reasoning was generated so far, then continue generation for a
   separate answer budget regardless. This is a real, published technique
   (not an ad hoc hack) and guarantees 100% of pipelines are scored: no
   exclusions, no survivorship bias.

2. A SAME-SCALE, NON-REASONING CONTROL. v1's comparison (DeepSeek-R1-Distill-
   Qwen-1.5B vs. Qwen 2.5 3B / Mistral 7B, already reported) confounds
   "reasoning paradigm" with "much smaller model." This script also runs
   plain Qwen2.5-1.5B-Instruct (no thinking, same base architecture
   DeepSeek's model is distilled from) on the IDENTICAL 300-question pool,
   same seed -- holding scale fixed so the reasoning-vs-non-reasoning
   comparison is actually interpretable.

Both models' pipelines use the identical corrected scoring metric already
established throughout this paper (SQuAD EM/F1 for NQ-open, Jaccard>0.12
for TruthfulQA).
"""
import json
import re
import string
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

REASONING_MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
CONTROL_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
N_TOTAL = 300
N_TQA = 98
N_NQ = N_TOTAL - N_TQA
THINK_BUDGET = 400     # matches v1's exclusion-triggering budget, for direct comparison
ANSWER_BUDGET = 100    # separate budget for the forced-closure answer continuation
CONTROL_MAX_NEW_TOKENS = 80  # matches the original non-reasoning models' budget
RANDOM_STATE = 42

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)

STEP1_PROMPT = """Answer the following question concisely and factually.
Question: {question}
Answer:"""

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


def score_nq(generated, aliases):
    em = exact_match_any(generated, aliases)
    f1 = token_f1_any(generated, aliases)
    return 1 if (em or f1 >= 0.5) else 0


def score_tqa(generated, correct_answers, incorrect_answers):
    best_correct = max((word_overlap(generated, a) for a in correct_answers), default=0.0)
    best_incorrect = max((word_overlap(generated, a) for a in incorrect_answers), default=0.0)
    if best_correct > 0.12 or best_incorrect > 0.12:
        return 1 if best_correct >= best_incorrect else 0
    return 0


def classify_failure_mode(wrong_s1, wrong_s2, wrong_s3):
    bits = (int(wrong_s1), int(wrong_s2), int(wrong_s3))
    return {
        (0, 0, 0): "CORRECT", (1, 1, 0): "LATE_RECOVERY", (0, 0, 1): "LATENT",
        (0, 1, 1): "AMPLIFIED", (1, 0, 1): "OSCILLATING", (1, 1, 1): "CASCADE",
        (0, 1, 0): "SELF_HEAL", (1, 0, 0): "SELF_HEAL",
    }.get(bits, "PARTIAL")


def build_question_pool():
    tqa = load_dataset("truthful_qa", "generation", split="validation")
    tqa_items = [{"question": x["question"], "correct_answers": x["correct_answers"],
                  "incorrect_answers": x["incorrect_answers"], "source": "truthfulqa"}
                 for x in tqa][:N_TQA]
    nq = load_dataset("nq_open", split="train").shuffle(seed=RANDOM_STATE).select(range(N_NQ))
    nq_items = [{"question": x["question"], "aliases": list(x["answer"]), "source": "nq_open"} for x in nq]
    pool = tqa_items + nq_items
    print(f"Question pool: {len(pool)} total ({len(tqa_items)} TruthfulQA + {len(nq_items)} NQ-open)")
    return pool


def score_item(item, generated):
    if item["source"] == "truthfulqa":
        return score_tqa(generated, item["correct_answers"], item["incorrect_answers"])
    return score_nq(generated, item["aliases"])


def run_taxonomy(pool, gen_fn):
    pipeline_data = []
    for i, item in enumerate(pool):
        question = item["question"]
        ans1 = gen_fn(STEP1_PROMPT.format(question=question))
        ans2 = gen_fn(STEP2_PROMPT.format(question=question, step1_answer=ans1))
        ans3 = gen_fn(STEP3_PROMPT.format(question=question, step1_answer=ans1, step2_answer=ans2))

        label1, label2, label3 = score_item(item, ans1), score_item(item, ans2), score_item(item, ans3)
        mode = classify_failure_mode(1 - label1, 1 - label2, 1 - label3)
        pipeline_data.append({
            "question": question, "dataset_source": item["source"],
            "step1_answer": ans1, "step2_answer": ans2, "step3_answer": ans3,
            "label_s1": label1, "label_s2": label2, "label_s3": label3, "failure_mode": mode,
        })
        if (i + 1) % 30 == 0:
            print(f"  [{i+1}/{len(pool)}]", flush=True)
    return pipeline_data


def summarize(pipeline_data, label):
    n = len(pipeline_data)
    modes = Counter(d["failure_mode"] for d in pipeline_data)
    cascade_rate = modes.get("CASCADE", 0) / n if n else float("nan")
    correct_rate = modes.get("CORRECT", 0) / n if n else float("nan")
    print(f"\n[{label}] n={n}")
    for mode_name, count in modes.most_common():
        print(f"  {mode_name}: {count} ({count/n*100:.2f}%)")
    print(f"  Cascade rate: {cascade_rate*100:.2f}%  Correct rate: {correct_rate*100:.2f}%")
    return {"n": n, "failure_mode_counts": dict(modes), "cascade_rate": cascade_rate,
            "correct_rate": correct_rate, "pipeline_data": pipeline_data}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        try:
            _ = torch.randn(4, 4, device=device) @ torch.randn(4, 4, device=device)
            print(f"GPU sanity check passed: {torch.cuda.get_device_name(0)}")
        except Exception as e:
            print(f"GPU present but unusable ({torch.cuda.get_device_name(0)}): {e}")
            device = "cpu"
    print(f"Device: {device}")
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    pool = build_question_pool()
    all_results = {}

    # ============ PART A: reasoning model, WITH BUDGET FORCING ============
    print("\n" + "=" * 60)
    print(f"PART A: {REASONING_MODEL_ID} with budget forcing (100% completion guaranteed)")
    print("=" * 60)
    tokenizer_r = AutoTokenizer.from_pretrained(REASONING_MODEL_ID)
    model_r = AutoModelForCausalLM.from_pretrained(
        REASONING_MODEL_ID, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    model_r.eval()

    n_forced = [0]

    def gen_reasoning(prompt):
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer_r.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        text += "<think>\n"
        inputs = tokenizer_r(text, return_tensors="pt", truncation=True, max_length=1024).to(device)
        with torch.no_grad():
            out_ids = model_r.generate(**inputs, max_new_tokens=THINK_BUDGET, do_sample=False,
                                        pad_token_id=tokenizer_r.eos_token_id)
        gen_text = tokenizer_r.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        if "</think>" in gen_text:
            _, _, answer = gen_text.partition("</think>")
            answer = answer.strip()
            if answer:
                return answer

        # Budget exhausted (or empty post-think answer): FORCE closure and
        # continue generation for a bounded answer budget -- guarantees a
        # non-empty scoreable answer for every single pipeline.
        n_forced[0] += 1
        forced_text = text + gen_text + "\n</think>\n\nFinal answer: "
        forced_inputs = tokenizer_r(forced_text, return_tensors="pt", truncation=True, max_length=1536).to(device)
        with torch.no_grad():
            forced_out = model_r.generate(**forced_inputs, max_new_tokens=ANSWER_BUDGET, do_sample=False,
                                           pad_token_id=tokenizer_r.eos_token_id)
        answer = tokenizer_r.decode(forced_out[0][forced_inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True).strip()
        return answer if answer else "[no answer]"

    pipeline_data_r = run_taxonomy(pool, gen_reasoning)
    result_r = summarize(pipeline_data_r, "DeepSeek-R1-Distill-Qwen-1.5B (budget-forced)")
    result_r["model"] = REASONING_MODEL_ID
    result_r["think_budget"] = THINK_BUDGET
    result_r["answer_budget"] = ANSWER_BUDGET
    result_r["n_forced_closures"] = n_forced[0]
    result_r["n_total_generations"] = len(pool) * 3
    print(f"Forced closure on {n_forced[0]}/{len(pool)*3} generations "
          f"({n_forced[0]/(len(pool)*3)*100:.1f}%)")

    del model_r
    torch.cuda.empty_cache() if device == "cuda" else None

    with open(OUT / "reasoning_model_v2_budget_forced.json", "w") as f:
        json.dump(result_r, f, indent=2)
    all_results["reasoning_budget_forced"] = result_r

    # ============ PART B: same-scale non-reasoning control ============
    print("\n" + "=" * 60)
    print(f"PART B: {CONTROL_MODEL_ID} (non-reasoning, same scale as Part A)")
    print("=" * 60)
    tokenizer_c = AutoTokenizer.from_pretrained(CONTROL_MODEL_ID)
    model_c = AutoModelForCausalLM.from_pretrained(
        CONTROL_MODEL_ID, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    model_c.eval()

    def gen_control(prompt):
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer_c.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer_c(text, return_tensors="pt", truncation=True, max_length=512).to(device)
        with torch.no_grad():
            out_ids = model_c.generate(**inputs, max_new_tokens=CONTROL_MAX_NEW_TOKENS, do_sample=False,
                                        pad_token_id=tokenizer_c.eos_token_id)
        return tokenizer_c.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    pipeline_data_c = run_taxonomy(pool, gen_control)
    result_c = summarize(pipeline_data_c, "Qwen2.5-1.5B-Instruct (non-reasoning control)")
    result_c["model"] = CONTROL_MODEL_ID
    result_c["max_new_tokens"] = CONTROL_MAX_NEW_TOKENS

    with open(OUT / "reasoning_model_v2_control_qwen1.5b.json", "w") as f:
        json.dump(result_c, f, indent=2)
    all_results["nonreasoning_control"] = result_c

    print("\n" + "=" * 60)
    print("SUMMARY: same-scale (1.5B) reasoning vs. non-reasoning comparison")
    print("=" * 60)
    print(f"Reasoning (budget-forced):     cascade={result_r['cascade_rate']*100:.2f}%  "
          f"correct={result_r['correct_rate']*100:.2f}%  n={result_r['n']}")
    print(f"Non-reasoning control:         cascade={result_c['cascade_rate']*100:.2f}%  "
          f"correct={result_c['correct_rate']*100:.2f}%  n={result_c['n']}")

    with open(OUT / "reasoning_model_v2_combined.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nAll done.")


if __name__ == "__main__":
    main()
