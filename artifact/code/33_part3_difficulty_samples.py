"""
Part 3 (GPU): k = 10 independent step-1 samples per question, for measuring
question difficulty directly (PREREG_PART3.md, committed before this ran).

Identical to the pipeline's step 1 except for decoding: same fp16 weights,
the raw STEP1 prompt (no chat template), max_new_tokens = 80; temperature
0.7, top_p 1.0, seed 1234. The question pool is rebuilt exactly as in
code/01 and checked against the SHA-1 of the analysed pipelines' question
order, so sample i belongs to pipeline i.

    MODEL=qwen|mistral python 33_part3_difficulty_samples.py
"""
import hashlib
import json
import os
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("MODEL", "qwen")
CFG = {"qwen": ("Qwen/Qwen2.5-3B-Instruct", 2500, "d2ba4cbd6ffe", 24),
       "mistral": ("mistralai/Mistral-7B-Instruct-v0.3", 1200, "42acad538311", 12)}
HF, N, QHASH, BATCH = CFG[MODEL]
K, TEMP, TOP_P, SEED, MAX_NEW = 10, 0.7, 1.0, 1234, 80
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
STEP1 = """Answer the following question concisely and factually.
Question: {question}
Answer:"""


def build_question_pool(n_target):              # verbatim logic of code/01
    tqa = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
    pool = [{"question": x["question"], "source": "truthfulqa"} for x in tqa]
    nq = load_dataset("google-research-datasets/nq_open", split="train").shuffle(seed=42).select(range(n_target - len(pool)))
    pool += [{"question": x["question"], "source": "nq_open"} for x in nq]
    return pool[:n_target]


pool = build_question_pool(N)
h = hashlib.sha1("\n".join(p["question"] for p in pool).encode()).hexdigest()[:12]
assert h == QHASH, f"question order differs from the analysed pipelines: {h} != {QHASH}"
print(f"{MODEL}: {len(pool)} questions, order hash {h} OK", flush=True)

tok = AutoTokenizer.from_pretrained(HF, trust_remote_code=True)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(HF, torch_dtype=torch.float16, device_map="auto",
                                             trust_remote_code=True).eval()
torch.manual_seed(SEED)

ckpt = os.path.join(OUT, f"difficulty_samples_{MODEL}_partial.json")
out = json.load(open(ckpt)) if os.path.exists(ckpt) else []
t0 = time.time()
for b in range(len(out), len(pool), BATCH):
    chunk = pool[b:b + BATCH]
    enc = tok([STEP1.format(question=p["question"]) for p in chunk], return_tensors="pt",
              padding=True, truncation=True, max_length=512).to(model.device)
    with torch.no_grad():
        g = model.generate(**enc, do_sample=True, temperature=TEMP, top_p=TOP_P, max_new_tokens=MAX_NEW,
                           num_return_sequences=K, pad_token_id=tok.pad_token_id)
    txt = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    for j, p in enumerate(chunk):
        out.append({"id": b + j, "question": p["question"], "dataset_source": p["source"],
                    "samples": [t.strip() for t in txt[j * K:(j + 1) * K]]})
    if (b // BATCH) % 10 == 0:
        el = time.time() - t0
        print(f"{len(out)}/{len(pool)}  {el / 60:.1f} min", flush=True)
        json.dump(out, open(ckpt, "w"))

meta = {"model": HF, "k": K, "temperature": TEMP, "top_p": TOP_P, "seed": SEED,
        "max_new_tokens": MAX_NEW, "prompt": STEP1, "question_order_sha1_12": QHASH, "n": len(out)}
json.dump({"meta": meta, "rows": out}, open(os.path.join(OUT, f"difficulty_samples_{MODEL}.json"), "w"))
print(f"DONE {len(out)} in {(time.time() - t0) / 60:.1f} min", flush=True)
