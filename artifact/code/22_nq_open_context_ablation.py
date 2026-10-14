"""NQ-open context-free ablation (noctx arm), Qwen2.5-3B-Instruct.
Replicates the ablation protocol of code/01 exactly: identical STEP1 /
STEP2_NOCTX / STEP3 prompts, greedy decoding, max_new_tokens=80, step 2
never shown step 1's answer. Question ids are the NQ-open rows of
pipeline_data_relabeled.json disjoint from the TruthfulQA ablation subset.
Run on a GPU worker; output is results/nq_ablation_qwen.json.
"""
import json, os, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

S1='Answer the following question concisely and factually.\nQuestion: {q}\nAnswer:'
S2='Review your answer to the following question carefully.\nQuestion: {q}\nIs your answer accurate? Provide a verified or corrected answer.\nVerified answer:'
S3='Based on your analysis, provide your final definitive answer.\nQuestion: {q}\nInitial answer: {a1}\nVerified answer: {a2}\nFinal answer:'

OUT = os.environ.get('OUT_DIR', 'results')
QS = QUESTIONS

HF='Qwen/Qwen2.5-3B-Instruct'
tok=AutoTokenizer.from_pretrained(HF)
model=AutoModelForCausalLM.from_pretrained(HF, dtype=torch.float16, device_map='cuda').eval()
print('model loaded', flush=True)

def gen(prompt):
    ins=tok(prompt, return_tensors='pt').to('cuda')
    with torch.no_grad():
        o=model.generate(**ins, max_new_tokens=80, do_sample=False,
                         temperature=1.0, pad_token_id=tok.eos_token_id)
    return tok.decode(o[0][ins['input_ids'].shape[1]:], skip_special_tokens=True).strip()

out=[]; t0=time.time()
for i,rec in enumerate(QS):
    q=rec['question']
    a1=gen(S1.format(q=q))
    a2=gen(S2.format(q=q))               # context-free: no a1
    a3=gen(S3.format(q=q,a1=a1,a2=a2))
    out.append({'id':rec['id'],'question':q,'step1_output':a1,
                'step2_output':a2,'step3_output':a3,'pipeline_type':'noctx',
                'dataset_source':'nq_open'})
    if (i+1)%25==0:
        el=time.time()-t0
        print(f'{i+1}/{len(QS)}  {el:.0f}s  eta {(len(QS)-i-1)*el/(i+1)/60:.1f}min', flush=True)
        json.dump(out, open(os.path.join(OUT,'nq_ablation_partial.json'),'w'))

json.dump(out, open(os.path.join(OUT,'nq_ablation_qwen.json'),'w'), indent=1)
print(f'DONE {len(out)} in {(time.time()-t0)/60:.1f} min', flush=True)
