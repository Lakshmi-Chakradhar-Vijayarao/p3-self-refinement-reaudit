"""
Part 6b (GPU): does "critique harms" belong to the prompt or to the model?
500 pipelines per original model (250 NQ-open + 250 TruthfulQA, random,
seed 7; built by code/43 into prompt2_items.json). Step 1 is the SAME greedy
step-1 answer as the analysed pipeline (reused, not regenerated), so any
change is attributable to the critique prompt. Step 2 uses a differently
worded critique; step 3 is the original STEP3. Raw prompts, greedy,
max_new_tokens 80, fp16 -- identical to code/01 otherwise.
"""
import glob, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = os.environ.get("OUT_DIR", "/kaggle/working")
ITEMS = json.load(open(sorted(glob.glob("/kaggle/input/**/prompt2_items.json", recursive=True))[0]))
HF = {"qwen": "Qwen/Qwen2.5-3B-Instruct", "mistral": "mistralai/Mistral-7B-Instruct-v0.3"}
S2B = ("Check the answer below for factual errors.\nQuestion: {question}\nProposed answer: {step1_answer}\n"
       "If the proposed answer is correct, restate it. If it is wrong, state the correct answer instead.\nChecked answer:")
S3 = ("Based on your analysis, provide your final definitive answer.\nQuestion: {question}\n"
      "Initial answer: {step1_answer}\nVerified answer: {step2_answer}\nFinal answer:")

def run(m):
    tok = AutoTokenizer.from_pretrained(HF[m]); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(HF[m], torch_dtype=torch.float16, device_map="auto").eval()
    def gen(ps):
        enc = tok(ps, return_tensors="pt", padding=True, truncation=True, max_length=512).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=80, do_sample=False, pad_token_id=tok.pad_token_id)
        return [t.strip() for t in tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    rows, t0 = [], time.time()
    its = [i for i in ITEMS if i["model"] == m]
    for b in range(0, len(its), 16):
        ch = its[b:b + 16]
        a2 = gen([S2B.format(question=i["question"], step1_answer=i["step1_output"]) for i in ch])
        a3 = gen([S3.format(question=i["question"], step1_answer=i["step1_output"], step2_answer=c) for i, c in zip(ch, a2)])
        rows += [{**i, "p2_step2_output": c, "p2_step3_output": d} for i, c, d in zip(ch, a2, a3)]
        print(f"{m} {len(rows)}/{len(its)} {(time.time() - t0) / 60:.1f} min", flush=True)
    json.dump(rows, open(os.path.join(OUT, f"prompt2_{m}.json"), "w"))
    del model; torch.cuda.empty_cache()

for m in ("qwen", "mistral"):
    run(m)
print("DONE", flush=True)
