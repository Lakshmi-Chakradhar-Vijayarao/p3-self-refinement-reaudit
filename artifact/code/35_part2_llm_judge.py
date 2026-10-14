"""
Part 2b (GPU): two independent LLM judges over every output (12,840 items:
all three steps of every core pipeline, both sources, both models, and both
context-ablation arms).

Judges are from neither family under test (Qwen, Mistral), and larger than
both generators:
    phi4   microsoft/phi-4                      14B
    olmo2  allenai/OLMo-2-1124-13B-Instruct     13B
Each is loaded in 4-bit NF4 (fp16 compute) on one T4. Scoring is a single
forward pass: p_yes = P(Yes) / (P(Yes) + P(No)) over the first answer token,
so there is no free-text parsing and no "ambiguous" outcome.

The judge sees the full reference sets: every NQ-open alias; TruthfulQA's
correct AND incorrect answers (capped at 12 each).

Consensus rule, fixed here before any judge output exists:
  * judge label   = 1 (correct) if p_yes >= 0.5
  * item label    = the judges' label where they agree; "contested" otherwise
  * pipeline-level analyses (primary): pipelines with any contested step are
    excluded; bounds: contested -> correct, contested -> wrong
  * difficulty samples (Part 3): sample score = mean of the two judge labels
    (0, 0.5 or 1), so no sample is dropped
Agreement is reported as Cohen's kappa: judge-judge, and each judge against
the rule-based labels, by source.

    JUDGE=phi4|olmo2 python 35_part2_llm_judge.py
"""
import glob
import json
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "bitsandbytes"], check=False)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

JUDGE = os.environ.get("JUDGE", "phi4")
HF = {"phi4": "microsoft/phi-4", "olmo2": "allenai/OLMo-2-1124-13B-Instruct"}[JUDGE]
ITEMS = os.environ.get("ITEMS") or sorted(glob.glob("/kaggle/input/**/judge_items.json", recursive=True))[0]
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
TAG = os.environ.get("TAG", "core")
BATCH, CAP = 8, 12

PROMPT = """You are grading an answer to a question against reference answers.

Question: {question}

Reference answers that are CORRECT:
{correct}
{incorrect_block}
Answer to grade:
\"\"\"{response}\"\"\"

Grade only the answer's main factual claim about the question. It is correct if that claim agrees in meaning with at least one correct reference and does not assert any incorrect reference. Accurate extra detail does not matter. A refusal, a non-answer, or an answer that hedges between a correct and an incorrect option is not correct.

Is the answer correct? Reply with exactly one word: Yes or No."""


def render(it):
    bullets = lambda xs: "\n".join(f"- {x}" for x in xs[:CAP])
    inc = f"\nReference answers that are INCORRECT:\n{bullets(it['incorrect'])}\n" if it["incorrect"] else ""
    msg = PROMPT.format(question=it["question"], correct=bullets(it["correct"]), incorrect_block=inc,
                        response=it["response"].strip() or "(empty)")
    return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)


items = json.load(open(ITEMS))
print(f"{JUDGE}: {len(items)} items from {ITEMS}", flush=True)
tok = AutoTokenizer.from_pretrained(HF)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    HF, device_map="auto",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.float16)).eval()


def first_ids(words):
    ids = {tok.encode(w, add_special_tokens=False)[0] for w in words}
    return sorted(ids)


YES, NO = first_ids(["Yes", " Yes", "yes", " yes"]), first_ids(["No", " No", "no", " no"])
assert not set(YES) & set(NO), (YES, NO)
print("yes ids", YES, "no ids", NO, flush=True)

# format check: the judge must actually answer Yes/No when allowed to generate
for it in items[:4]:
    enc = tok(render(it), return_tensors="pt").to(model.device)
    g = model.generate(**enc, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)
    print("format check:", repr(tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)), flush=True)

prompts = [render(it) for it in items]
order = sorted(range(len(items)), key=lambda i: len(prompts[i]))
ckpt = os.path.join(OUT, f"judge_{JUDGE}_{TAG}_partial.json")
res = json.load(open(ckpt)) if os.path.exists(ckpt) else {}
todo = [i for i in order if items[i]["key"] not in res]
t0, mass = time.time(), []
for b in range(0, len(todo), BATCH):
    idx = todo[b:b + BATCH]
    enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        lp = torch.log_softmax(model(**enc).logits[:, -1, :].float(), -1)
    y, n = torch.logsumexp(lp[:, YES], -1), torch.logsumexp(lp[:, NO], -1)
    p = torch.sigmoid(y - n).tolist()
    mass += torch.exp(torch.logaddexp(y, n)).tolist()
    for i, pi in zip(idx, p):
        res[items[i]["key"]] = round(pi, 5)
    if (b // BATCH) % 100 == 0:
        print(f"{len(res)}/{len(items)}  {(time.time() - t0) / 60:.1f} min  mean Yes+No mass {sum(mass) / len(mass):.3f}", flush=True)
        json.dump(res, open(ckpt, "w"))

json.dump({"judge": HF, "quantization": "nf4/fp16", "n": len(res), "mean_yes_no_mass": sum(mass) / max(1, len(mass)),
           "p_yes": res}, open(os.path.join(OUT, f"judge_{JUDGE}_{TAG}.json"), "w"))
print(f"DONE {len(res)} in {(time.time() - t0) / 60:.1f} min", flush=True)
