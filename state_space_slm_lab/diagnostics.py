from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
import json
import os
import time
import math
import numpy as np

def now_unix() -> float:
    return float(time.time())

def atomic_write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)
    return path

def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, sort_keys=True) + "\n")

def eta_days(sec_per_step: float, remaining_steps: int) -> float:
    return sec_per_step * remaining_steps / 86400.0

def tokens_per_step(micro_batch_size: int, seq_len: int, grad_accum_steps: int, world_size: int) -> int:
    return micro_batch_size * seq_len * grad_accum_steps * world_size

def safe_float(x):
    try:
        return float(x)
    except Exception:
        return None

def tensor_stats(x):
    import torch
    if x is None:
        return {}
    with torch.no_grad():
        xf = x.detach().float()
        return {
            "mean": float(xf.mean().cpu()),
            "std": float(xf.std().cpu()),
            "min": float(xf.min().cpu()),
            "max": float(xf.max().cpu()),
            "norm": float(xf.norm().cpu()),
        }

def grad_global_norm(parameters) -> float:
    import torch
    total = torch.zeros([], device="cuda" if torch.cuda.is_available() else "cpu")
    for p in parameters:
        if p.grad is not None:
            total += p.grad.detach().float().pow(2).sum()
    return float(torch.sqrt(total).cpu())

def param_global_norm(parameters) -> float:
    import torch
    total = torch.zeros([], device="cuda" if torch.cuda.is_available() else "cpu")
    for p in parameters:
        total += p.detach().float().pow(2).sum()
    return float(torch.sqrt(total).cpu())

def cuda_memory_report() -> dict[str, float]:
    import torch
    if not torch.cuda.is_available():
        return {
            "cuda_memory_allocated_gb": 0.0,
            "cuda_memory_reserved_gb": 0.0,
        }
    return {
        "cuda_memory_allocated_gb": torch.cuda.memory_allocated() / 1024**3,
        "cuda_memory_reserved_gb": torch.cuda.memory_reserved() / 1024**3,
    }

def summarize_layer_diagnostics(layer_diags: list[dict[str, Any]]) -> dict[str, float]:
    out = {}

    def mean_key(key):
        vals = [d[key] for d in layer_diags if key in d and isinstance(d[key], (int, float))]
        return float(np.mean(vals)) if vals else None

    def max_key(key):
        vals = [d[key] for d in layer_diags if key in d and isinstance(d[key], (int, float))]
        return float(np.max(vals)) if vals else None

    out["ssm_state_norm_mean"] = mean_key("ssm_state_norm")
    out["ssm_state_norm_max"] = max_key("ssm_state_norm")
    out["ssm_state_drift_mean"] = mean_key("ssm_state_drift")
    out["graph_entropy_mean"] = mean_key("graph_entropy")
    out["graph_context_norm"] = mean_key("graph_context_norm")
    out["graph_top_score"] = mean_key("graph_top_score")
    out["router_entropy_mean"] = mean_key("router_entropy")
    out["router_aux_loss"] = mean_key("router_aux_loss")
    out["expert_usage_min"] = mean_key("expert_usage_min")
    out["expert_usage_max"] = mean_key("expert_usage_max")
    out["layer_output_norm_mean"] = mean_key("layer_output_norm")

    return {k: v for k, v in out.items() if v is not None}
