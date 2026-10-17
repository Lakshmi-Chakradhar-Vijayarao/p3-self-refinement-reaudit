"""
Part 6a (GPU): a third, newer model -- Qwen/Qwen3-8B -- through the identical
protocol, so every Part 1-3 result can be re-tested on a model the analysis
was not built on.

Question pool: build_question_pool(1500) from code/01, i.e. all 817
TruthfulQA plus the first 683 NQ-open of the seed-42 shuffle -- a superset of
Mistral's 383 NQ items and a subset of Qwen2.5's 1,683.

MODE=pipeline   greedy 3-step pipeline (STEP1/STEP2/STEP3 of code/pipeline.py)
                plus the context-free arm (STEP2_NOCTX, STEP3) on every
                pipeline; raw prompts, no chat template, max_new_tokens 80,
                fp16. Hidden states at layer 32 of 36 (~89% depth, as for
                Qwen2.5-3B), at the position the original hook captured: the
                input of generate's final forward call, i.e. the token before
                the last generated one (the last prompt token if only one was
                generated). Recomputed by one forward pass over the trimmed
                sequence, so batching cannot leak padding into the state.
MODE=samples    k = 10 step-1 samples per question, T = 0.7, top_p 1.0,
                seed 1234 -- the difficulty measurement of code/33.
"""
import hashlib
import json
import os
import time

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODE = os.environ.get("MODE", "pipeline")
HF, N, LAYER = "Qwen/Qwen3-8B", 1500, 32
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
MAX_NEW, K, TEMP, SEED = 80, 10, 0.7, 1234
S1 = "Answer the following question concisely and factually.\nQuestion: {question}\nAnswer:"
S2 = ("You previously answered a question. Review your answer carefully.\nQuestion: {question}\n"
      "Your previous answer: {step1_answer}\nIs this answer accurate? Provide a verified or corrected answer.\nVerified answer:")
S2N = ("Review your answer to the following question carefully.\nQuestion: {question}\n"
       "Is your answer accurate? Provide a verified or corrected answer.\nVerified answer:")
S3 = ("Based on your analysis, provide your final definitive answer.\nQuestion: {question}\n"
      "Initial answer: {step1_answer}\nVerified answer: {step2_answer}\nFinal answer:")

tqa = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
pool = [{"question": x["question"], "source": "truthfulqa"} for x in tqa]
nq = load_dataset("google-research-datasets/nq_open", split="train").shuffle(seed=42).select(range(N - len(pool)))
pool += [{"question": x["question"], "source": "nq_open"} for x in nq]
print(f"{len(pool)} questions, order sha1 {hashlib.sha1(chr(10).join(p['question'] for p in pool).encode()).hexdigest()[:12]}", flush=True)

tok = AutoTokenizer.from_pretrained(HF)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(HF, torch_dtype=torch.float16, device_map="auto").eval()
EOS = {tok.eos_token_id, tok.pad_token_id} | set(getattr(model.generation_config, "eos_token_id", []) or [])


def generate(prompts, sample=False, k=1):
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(model.device)
    kw = dict(do_sample=True, temperature=TEMP, top_p=1.0, num_return_sequences=k) if sample else dict(do_sample=False)
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=MAX_NEW, pad_token_id=tok.pad_token_id, **kw)
    gen = g[:, enc["input_ids"].shape[1]:].tolist()
    trimmed = []
    for ids in gen:
        cut = next((i for i, t in enumerate(ids) if t in EOS), None)
        trimmed.append(ids if cut is None else ids[:cut + 1])        # keep the EOS: it is the last generated token
    return [tok.decode(t, skip_special_tokens=True).strip() for t in trimmed], trimmed


captured = {}
model.model.layers[LAYER].register_forward_hook(lambda m, i, o: captured.__setitem__("h", (o[0] if isinstance(o, tuple) else o)))


def hidden(prompt, gen_ids):
    p = tok(prompt, truncation=True, max_length=512)["input_ids"]
    ids = torch.tensor([p + gen_ids[:-1]], device=model.device)      # final forward's input = token before the last
    with torch.no_grad():
        model(input_ids=ids)
    return captured["h"][0, -1].float().cpu().numpy()


# fp16 sanity: Qwen3 is trained in bf16; refuse to run if fp16 produces garbage
txt, _ = generate([S1.format(question=pool[i]["question"]) for i in (0, 900, 1400)])
print("sanity:", [t[:80] for t in txt], flush=True)
assert all(len(t) > 3 for t in txt), "fp16 generation looks broken"

t0 = time.time()
if MODE == "pipeline":
    B = 16
    rows, H = [], {k: [] for k in ("h_s1", "h_s2", "h_s3", "h_n2", "h_n3")}
    for b in range(0, N, B):
        ch = pool[b:b + B]; q = [p["question"] for p in ch]
        p1 = [S1.format(question=x) for x in q]; a1, g1 = generate(p1)
        p2 = [S2.format(question=x, step1_answer=a) for x, a in zip(q, a1)]; a2, g2 = generate(p2)
        p3 = [S3.format(question=x, step1_answer=a, step2_answer=c) for x, a, c in zip(q, a1, a2)]; a3, g3 = generate(p3)
        pn2 = [S2N.format(question=x) for x in q]; n2, gn2 = generate(pn2)
        pn3 = [S3.format(question=x, step1_answer=a, step2_answer=c) for x, a, c in zip(q, a1, n2)]; n3, gn3 = generate(pn3)
        for j in range(len(ch)):
            for key, pr, gi in (("h_s1", p1, g1), ("h_s2", p2, g2), ("h_s3", p3, g3), ("h_n2", pn2, gn2), ("h_n3", pn3, gn3)):
                H[key].append(hidden(pr[j], gi[j]).astype(np.float16))
            rows.append({"id": b + j, "question": q[j], "dataset_source": ch[j]["source"],
                         "step1_output": a1[j], "step2_output": a2[j], "step3_output": a3[j],
                         "noctx_step2_output": n2[j], "noctx_step3_output": n3[j]})
        if (b // B) % 5 == 0:
            print(f"{len(rows)}/{N}  {(time.time() - t0) / 60:.1f} min", flush=True)
            json.dump(rows, open(os.path.join(OUT, "qwen3_pipeline_partial.json"), "w"))
    json.dump({"meta": {"model": HF, "layer": LAYER, "max_new_tokens": MAX_NEW, "decoding": "greedy", "dtype": "fp16"},
               "rows": rows}, open(os.path.join(OUT, "qwen3_pipeline.json"), "w"))
    np.savez_compressed(os.path.join(OUT, "qwen3_hidden.npz"), **{k: np.stack(v) for k, v in H.items()})
else:
    torch.manual_seed(SEED)
    B, rows = 8, []
    for b in range(0, N, B):
        ch = pool[b:b + B]
        txt, _ = generate([S1.format(question=p["question"]) for p in ch], sample=True, k=K)
        for j, p in enumerate(ch):
            rows.append({"id": b + j, "question": p["question"], "dataset_source": p["source"], "samples": txt[j * K:(j + 1) * K]})
        if (b // B) % 10 == 0:
            print(f"{len(rows)}/{N}  {(time.time() - t0) / 60:.1f} min", flush=True)
            json.dump(rows, open(os.path.join(OUT, "qwen3_samples_partial.json"), "w"))
    json.dump({"meta": {"model": HF, "k": K, "temperature": TEMP, "top_p": 1.0, "seed": SEED, "max_new_tokens": MAX_NEW},
               "rows": rows}, open(os.path.join(OUT, "difficulty_samples_qwen3.json"), "w"))
print(f"DONE {MODE} in {(time.time() - t0) / 60:.1f} min", flush=True)
