"""Local bge-reranker-v2-m3 and Qwen3-Embedding-8B scoring utilities with explicit timing and cost accounting."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
TORCH_PYTHON = REPO_ROOT / "experiments" / "semstats-semceb-sf1000" / ".venv" / "bin" / "python"
RERANKER_PATH = "/srv/models/reranker/BAAI/bge-reranker-v2-m3"
EMBED_ENDPOINT = "http://127.0.0.1:8002/v1/embeddings"

# Calibrated GPU-second to equivalent weighted token conversion rate:
# Measured on A800 80GB: Qwen3.5-9B processes ~18,000 weighted tokens / wall-second at concurrency=32.
# We bill reranker/embedding GPU-seconds at 18,000 equiv C_tok / GPU-second (never free!).
EQUIV_CTOK_PER_GPU_SEC = 18000.0

_WORKER_SCRIPT = r'''
import json, sys, time
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

in_path, out_path, model_path = sys.argv[1], sys.argv[2], sys.argv[3]
data = json.load(open(in_path))
pairs = data["pairs"]
batch_size = int(data.get("batch_size", 64))

t0 = time.perf_counter()
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path, torch_dtype=torch.bfloat16 if device=="cuda" else torch.float32).to(device)
model.eval()
load_s = time.perf_counter() - t0

t1 = time.perf_counter()
scores = []
with torch.no_grad():
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i+batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        logits = model(**enc, return_dict=True).logits.view(-1).float().cpu().tolist()
        scores.extend(logits)
infer_s = time.perf_counter() - t1

json.dump({"scores": scores, "load_s": load_s, "infer_s": infer_s, "device": device}, open(out_path, "w"))
'''


def score_bge_reranker(
    pairs: list[tuple[str, str]],
    batch_size: int = 64,
    cuda_device: str = "2",
) -> dict[str, Any]:
    """Score (query, document) pairs using local bge-reranker-v2-m3 on GPU 2."""
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "in.json"
        out_p = Path(td) / "out.json"
        sc_p = Path(td) / "worker.py"
        sc_p.write_text(_WORKER_SCRIPT)
        in_p.write_text(json.dumps({"pairs": [[a, b] for a, b in pairs], "batch_size": batch_size}))
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = cuda_device
        subprocess.run(
            [str(TORCH_PYTHON), str(sc_p), str(in_p), str(out_p), RERANKER_PATH],
            check=True,
            env=env,
        )
        res = json.loads(out_p.read_text())
    scores = np.array(res["scores"], dtype=np.float64)
    probs = 1.0 / (1.0 + np.exp(-scores))
    infer_s = float(res["infer_s"])
    equiv_c_tok = infer_s * EQUIV_CTOK_PER_GPU_SEC
    return {
        "logits": scores,
        "probs": probs,
        "load_s": float(res["load_s"]),
        "infer_s": infer_s,
        "equiv_c_tok_total": equiv_c_tok,
        "equiv_c_tok_per_item": equiv_c_tok / max(1, len(pairs)),
    }


def embed_texts_qwen3(texts: list[str], batch_size: int = 64) -> tuple[np.ndarray, float, float]:
    """Call local vllm-qwen3-embed (port 8002) and return L2-normalized embeddings, wall_s, and equiv_c_tok."""
    t0 = time.perf_counter()
    vecs = []
    with httpx.Client(timeout=120.0, trust_env=False) as client:
        for i in range(0, len(texts), batch_size):
            batch = [t[:4000] if t else " " for t in texts[i : i + batch_size]]
            r = client.post(EMBED_ENDPOINT, json={"model": "qwen3-embedding-8b", "input": batch})
            r.raise_for_status()
            data = r.json()["data"]
            data.sort(key=lambda x: x["index"])
            for item in data:
                vecs.append(item["embedding"])
    wall_s = time.perf_counter() - t0
    arr = np.array(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr = arr / np.maximum(norms, 1e-12)
    return arr, wall_s, wall_s * EQUIV_CTOK_PER_GPU_SEC
