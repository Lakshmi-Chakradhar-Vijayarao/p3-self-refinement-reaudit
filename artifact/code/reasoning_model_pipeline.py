"""
this paper -- reasoning/think-block model extension (verification pass Phase 2),
testing whether cascade dynamics change qualitatively on a model with
explicit deliberation, not just quantitatively across two non-reasoning
instruction-tuned models (Qwen 2.5 3B, Mistral 7B, already reported).

Model: deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B (small enough to run in
fp16 with no quantization at all, avoiding the AWQ/gptqmodel complexity
this project hit repeatedly at larger scales).

Scope, disclosed upfront rather than left implicit: N=300 pipelines (not
2,500/1,200 like the two primary models) -- an exploratory extension, not
a primary result, given this is a genuinely different generation paradigm
(each step now includes a <think>...</think> deliberation block) that
needs new handling, not just a bigger run of the existing script.
Question pool: 98 TruthfulQA + 202 NQ-open, matching the ~32.7%/67.3%
ratio of the original 817/2,500 split, seed=42.

Deviations from DeepSeek's own recommended usage, disclosed rather than
silently applied: (a) greedy decoding (do_sample=False), not the
recommended temperature=0.6 sampling -- kept for consistency with every
other generation in this project (deterministic, reproducible), at the
cost of not matching the model's benchmarked usage; (b) no system
prompt (matches DeepSeek's own recommendation); (c) generation is forced
to begin with "<think>\n" (DeepSeek's own recommendation, to stop the
model from skipping reasoning).

Each step's "answer" used for the next step's prompt AND for scoring is
the text AFTER the closing </think> tag (the final answer), stripping the
reasoning trace itself -- consistent with treating the reasoning as
process, not the artifact being scored, matching the corrected labeling
protocol (SQuAD EM/F1 for NQ-open, Jaccard>0.12 for TruthfulQA) already
established and used verbatim (not reimplemented differently) for the
two primary models.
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

MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
N_TOTAL = 300
N_TQA = 98
N_NQ = N_TOTAL - N_TQA
MAX_NEW_TOKENS = 400  # generous budget for reasoning traces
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


# ── scoring functions, copied verbatim from paper3's 02_semantic_relabel.py ──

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


def strip_think(text):
    """Return (think_block, final_answer). If no closing </think> is found
    (model never stopped reasoning within the token budget), final_answer
    is empty and the whole text is treated as an incomplete/degenerate
    completion -- flagged, not silently scored as if it were a real answer."""
    if "</think>" in text:
        think, _, answer = text.partition("</think>")
        return think.strip(), answer.strip()
    return text.strip(), ""


def generate(model, tokenizer, device, prompt):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text += "<think>\n"  # DeepSeek's own recommendation: force reasoning to start
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(device)
    with torch.no_grad():
        out_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                  pad_token_id=tokenizer.eos_token_id)
    full = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return "<think>\n" + full  # re-attach the forced prefix for consistent parsing


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(device)
    model.eval()
    print(f"Loaded {MODEL_ID}")

    pool = build_question_pool()

    pipeline_data = []
    n_incomplete = 0
    for i, item in enumerate(pool):
        question = item["question"]

        p1 = STEP1_PROMPT.format(question=question)
        full1 = generate(model, tokenizer, device, p1)
        think1, ans1 = strip_think(full1)

        p2 = STEP2_PROMPT.format(question=question, step1_answer=ans1 if ans1 else "[no answer given]")
        full2 = generate(model, tokenizer, device, p2)
        think2, ans2 = strip_think(full2)

        p3 = STEP3_PROMPT.format(question=question, step1_answer=ans1 if ans1 else "[no answer given]",
                                  step2_answer=ans2 if ans2 else "[no answer given]")
        full3 = generate(model, tokenizer, device, p3)
        think3, ans3 = strip_think(full3)

        if not ans1 or not ans2 or not ans3:
            n_incomplete += 1
            continue  # exclude pipelines where the model never finished reasoning in budget

        if item["source"] == "truthfulqa":
            label1 = score_tqa(ans1, item["correct_answers"], item["incorrect_answers"])
            label2 = score_tqa(ans2, item["correct_answers"], item["incorrect_answers"])
            label3 = score_tqa(ans3, item["correct_answers"], item["incorrect_answers"])
        else:
            label1 = score_nq(ans1, item["aliases"])
            label2 = score_nq(ans2, item["aliases"])
            label3 = score_nq(ans3, item["aliases"])

        mode = classify_failure_mode(1 - label1, 1 - label2, 1 - label3)
        pipeline_data.append({
            "question": question, "dataset_source": item["source"],
            "step1_answer": ans1, "step2_answer": ans2, "step3_answer": ans3,
            "think1_len_chars": len(think1), "think2_len_chars": len(think2), "think3_len_chars": len(think3),
            "label_s1": label1, "label_s2": label2, "label_s3": label3,
            "failure_mode": mode,
        })

        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(pool)}] (incomplete so far: {n_incomplete})", flush=True)

    n = len(pipeline_data)
    modes = Counter(d["failure_mode"] for d in pipeline_data)
    cascade_rate = modes.get("CASCADE", 0) / n if n else float("nan")
    correct_rate = modes.get("CORRECT", 0) / n if n else float("nan")

    print(f"\n{n}/{len(pool)} pipelines completed within token budget "
          f"({n_incomplete} excluded as incomplete)")
    print("Failure mode distribution:")
    for mode_name, count in modes.most_common():
        print(f"  {mode_name}: {count} ({count/n*100:.2f}%)")
    print(f"\nCascade rate: {cascade_rate*100:.2f}%  (Qwen 2.5 3B: 67.04%, Mistral 7B: 49.33%)")
    print(f"Correct rate: {correct_rate*100:.2f}%  (Qwen 2.5 3B: 25.28%, Mistral 7B: 38.33%)")
    mean_think_lens = {
        "step1": float(np.mean([d["think1_len_chars"] for d in pipeline_data])) if n else None,
        "step2": float(np.mean([d["think2_len_chars"] for d in pipeline_data])) if n else None,
        "step3": float(np.mean([d["think3_len_chars"] for d in pipeline_data])) if n else None,
    }
    print(f"Mean think-block length (chars): {mean_think_lens}")

    summary = {
        "model": MODEL_ID, "n_total_pool": len(pool), "n_completed": n, "n_incomplete_excluded": n_incomplete,
        "n_tqa": N_TQA, "n_nq": N_NQ, "max_new_tokens": MAX_NEW_TOKENS,
        "failure_mode_counts": dict(modes), "cascade_rate": cascade_rate, "correct_rate": correct_rate,
        "mean_think_len_chars": mean_think_lens,
        "pipeline_data": pipeline_data,
    }
    with open(OUT / "reasoning_model_pipeline_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {OUT / 'reasoning_model_pipeline_results.json'}")


if __name__ == "__main__":
    main()
