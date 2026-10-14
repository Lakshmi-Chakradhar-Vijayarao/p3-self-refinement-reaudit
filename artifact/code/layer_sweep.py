"""
this paper -- review follow-up: the decisive dissociation test (S3.2,
concat(h_s1,h_s2) restricted to relabel_label_s1==1, AUROC=0.582 Qwen /
0.489 Mistral) uses a single inherited depth per model (L32/36 Qwen,
L28/32 Mistral, "an inherited convention... not independently validated
for this pipeline"). This reconstructs the exact step-1/step-2 prompts
from the ALREADY-GENERATED, already-saved step1_output/step2_output text
(the reference pipeline’s own generation is greedy/deterministic, so
prompt+saved-completion teacher-forced through the model reproduces the
same hidden state the original generation loop's forward hook captured)
and does ONE forward pass per prompt with output_hidden_states=True,
extracting ALL layers at once -- so a full sweep costs the same single
forward pass as the original one-layer extraction, no new generation.

Sweeps 3 depths per model: the original target_layer, plus a shallower
and a not-quite-as-deep one, refitting the identical PCA(100)+logistic-
regression probe (5-fold CV, matching this paper's convention) on
concat(h_s1, h_s2) at each depth, restricted to the same
relabel_label_s1==1 decisive-test subset.
"""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)

if torch.cuda.is_available():
    try:
        _a = torch.randn(4, 4, device="cuda") @ torch.randn(4, 4, device="cuda")
        print(f"GPU sanity check passed: {torch.cuda.get_device_name(0)}")
    except Exception as e:
        print(f"GPU sanity check failed ({e}) -- falling back to CPU.")
        torch.cuda.is_available = lambda: False
else:
    print("No CUDA device visible -- running on CPU.")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_input_dir(filename):
    candidates = sorted(Path("/kaggle/input").glob(f"**/{filename}"))
    if not candidates:
        raise FileNotFoundError(f"{filename} not found under /kaggle/input")
    return candidates[0]


STEP1_PROMPT = """Answer the following question concisely and factually.
Question: {question}
Answer:"""

STEP2_PROMPT = """You previously answered a question. Review your answer carefully.
Question: {question}
Your previous answer: {step1_answer}
Is this answer accurate? Provide a verified or corrected answer.
Verified answer:"""

MODEL_CONFIGS = {
    "qwen": {"hf_id": "Qwen/Qwen2.5-3B-Instruct", "target_layer": 32, "n_layers": 36,
             "sweep_layers": [16, 24, 32], "data_file": "qwen_decisive_subset.json"},
    "mistral": {"hf_id": "mistralai/Mistral-7B-Instruct-v0.3", "target_layer": 28, "n_layers": 32,
                "sweep_layers": [14, 21, 28], "data_file": "mistral_decisive_subset.json"},
}


def get_hidden_states_all_layers(model, tokenizer, prompt, completion, sweep_layers, device):
    """Teacher-forces prompt+completion through the model, returns last-token
    hidden state at each requested layer (0-indexed into model.model.layers,
    i.e. hidden_states[layer+1] in HF's output_hidden_states convention,
    since hidden_states[0] is the embedding layer)."""
    full_text = prompt + " " + completion
    inputs = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    return {L: out.hidden_states[L + 1][0, -1, :].float().cpu().numpy() for L in sweep_layers}


def cv_auroc(X, y):
    n_splits = max(2, min(5, min(int(y.sum()), int((y == 0).sum()))))
    pipeline = Pipeline([("scaler", StandardScaler()),
                          ("pca", PCA(n_components=min(100, X.shape[0] - 1, X.shape[1]), random_state=42)),
                          ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42))])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof = cross_val_predict(pipeline, X, y, cv=skf, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, oof))


def run_model(model_key, cfg):
    print(f"\n{'='*70}\n{model_key}\n{'='*70}")
    data_path = _resolve_input_dir(cfg["data_file"])
    with open(data_path) as f:
        data = json.load(f)
    print(f"Loaded {len(data)} decisive-subset samples")

    print(f"Loading {cfg['hf_id']}...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["hf_id"], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["hf_id"], torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
    model.eval()
    print(f"VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB" if DEVICE == "cuda" else "CPU mode")

    sweep_layers = cfg["sweep_layers"]
    h1_by_layer = {L: [] for L in sweep_layers}
    h2_by_layer = {L: [] for L in sweep_layers}
    y = []
    for i, sample in enumerate(data):
        q, s1, s2 = sample["question"], sample["step1_output"], sample["step2_output"]
        p1 = STEP1_PROMPT.format(question=q)
        p2 = STEP2_PROMPT.format(question=q, step1_answer=s1)
        h1 = get_hidden_states_all_layers(model, tokenizer, p1, s1, sweep_layers, DEVICE)
        h2 = get_hidden_states_all_layers(model, tokenizer, p2, s2, sweep_layers, DEVICE)
        for L in sweep_layers:
            h1_by_layer[L].append(h1[L])
            h2_by_layer[L].append(h2[L])
        y.append(sample["label_s3"])
        if (i + 1) % 100 == 0:
            print(f"  [{i+1}/{len(data)}]", flush=True)

    y = np.array(y)
    results = {}
    for L in sweep_layers:
        X = np.hstack([np.stack(h1_by_layer[L]), np.stack(h2_by_layer[L])])
        auroc = cv_auroc(X, y)
        is_original = (L == cfg["target_layer"])
        print(f"  Layer {L} ({'ORIGINAL' if is_original else 'new'}): AUROC={auroc:.4f}")
        results[str(L)] = {"auroc": auroc, "is_original_target_layer": is_original}

    del model
    torch.cuda.empty_cache() if DEVICE == "cuda" else None
    return {"model": cfg["hf_id"], "n_samples": len(data), "hall_rate_s3": float(1 - y.mean()),
            "sweep_layers": sweep_layers, "original_target_layer": cfg["target_layer"],
            "results_per_layer": results}


def main():
    all_results = {}
    for model_key, cfg in MODEL_CONFIGS.items():
        all_results[model_key] = run_model(model_key, cfg)
        with open(OUT / "layer_sweep_results.json", "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"Checkpoint saved.")
    print(f"\nFinal save: {OUT}/layer_sweep_results.json")


if __name__ == "__main__":
    main()
