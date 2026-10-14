"""
Part 0: build one compact cache per model from the raw pipeline logs.

    python3 30_build_core_cache.py

Reads the full Kaggle outputs (pipeline_data_relabeled.json, 278-316 MB) once,
records every field the rebuild needs, and writes
    P3_v2/data/core_<model>.json   text, labels, lengths (one row per pipeline)
    P3_v2/data/core_<model>.npz    hidden-state arrays, row-aligned
with the source path and its SHA-1 in core_<model>_provenance.json.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

RAW = Path.home() / "Desktop/papers-2026/paper3-agentic-failures/results"
OUT = Path.home() / "Downloads/SUBMISSIONS/P3_v2/data"


def sha1(p, chunk=1 << 22):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


for model in ("qwen", "mistral"):
    src = RAW / model / "results" / model / "logs" / "pipeline_data_relabeled.json"
    rows = json.load(open(src))
    keys = sorted({k for r in rows for k in r})
    vec_keys = [k for k in keys if k.startswith("h_")]
    txt_keys = [k for k in keys if k not in vec_keys]
    print(f"{model}: {len(rows)} pipelines | vector fields {vec_keys} | other fields {txt_keys}")
    core = [{k: r.get(k) for k in txt_keys} for r in rows]
    for r, c in zip(rows, core):
        for s in ("step1_output", "step2_output", "step3_output"):
            if isinstance(r.get(s), str):
                c[f"{s}_chars"] = len(r[s]); c[f"{s}_words"] = len(r[s].split())
    arrays = {}
    for k in vec_keys:
        vals = [r.get(k) for r in rows]
        if all(v is not None for v in vals):
            arrays[k] = np.asarray(vals, dtype=np.float32)
    np.savez_compressed(OUT / f"core_{model}.npz", **arrays)
    json.dump(core, open(OUT / f"core_{model}.json", "w"))
    json.dump({"source": str(src), "sha1": sha1(src), "n": len(rows),
               "vector_fields": {k: list(v.shape) for k, v in arrays.items()},
               "fields": txt_keys}, open(OUT / f"core_{model}_provenance.json", "w"), indent=2)
    print("   arrays:", {k: v.shape for k, v in arrays.items()})
    del rows, core, arrays
