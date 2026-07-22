from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist

from .config import StateSpaceModelConfig, TrainConfig, StageConfig, GraphUpdateConfig
from .model import StateSpaceSLM
from .diagnostics import (
    append_jsonl,
    atomic_write_json,
    tokens_per_step,
    eta_days,
    cuda_memory_report,
    grad_global_norm,
    param_global_norm,
    summarize_layer_diagnostics,
)
from .graph_memory import DynamicGraphMemory

def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def load_token_array(path: str | Path):
    arr = np.load(Path(path), mmap_mode="r")
    if arr.ndim != 1:
        raise ValueError(f"Expected flat token array, got {arr.shape}")
    return arr

def sample_lm_batch(tokens, batch_size, seq_len, device):
    max_start = len(tokens) - seq_len - 1
    starts = np.random.randint(0, max_start, size=batch_size)
    x_np = np.stack([tokens[s:s+seq_len] for s in starts]).astype(np.int64)
    y_np = np.stack([tokens[s+1:s+seq_len+1] for s in starts]).astype(np.int64)
    return torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)

def init_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        return True, rank, world_size, local_rank, device
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return False, 0, 1, 0, device

def cosine_lr(step, cfg: TrainConfig):
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / max(cfg.warmup_steps, 1)
    progress = (step - cfg.warmup_steps) / max(cfg.max_steps - cfg.warmup_steps, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return cfg.learning_rate * (cfg.min_lr_scale + (1.0 - cfg.min_lr_scale) * cosine)

@torch.no_grad()
def evaluate(model, val_tokens, cfg: TrainConfig, device, rank: int):
    model.eval()
    losses = []
    for _ in range(cfg.eval_batches):
        x, y = sample_lm_batch(val_tokens, cfg.micro_batch_size, cfg.seq_len, device)
        out = model(x, targets=y, capture_diagnostics=False)
        losses.append(float(out["lm_loss"].detach().cpu()))
    model.train()
    return sum(losses) / max(len(losses), 1)

def save_checkpoint(path, model, optimizer, step, cfg, extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "train_cfg": asdict(cfg),
        "extra": extra,
    }
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)

def load_checkpoint(path, model, optimizer, device):
    payload = torch.load(path, map_location=device)
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    return int(payload["step"]), payload.get("extra", {})

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=str, required=True)
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()

    bundle_path = Path(args.bundle)
    bundle = load_json(bundle_path)

    model_cfg = StateSpaceModelConfig(**bundle["model_cfg"])
    train_cfg = TrainConfig(**bundle["train_cfg"])
    stage_cfg = StageConfig(**bundle["stage_cfg"])
    graph_cfg = GraphUpdateConfig(**bundle["graph_update_cfg"])

    distributed, rank, world_size, local_rank, device = init_distributed()

    random.seed(train_cfg.seed + rank)
    np.random.seed(train_cfg.seed + rank)
    torch.manual_seed(train_cfg.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_cfg.seed + rank)

    run_root = Path(bundle["run_root"])
    ckpt_dir = run_root / "checkpoints" / train_cfg.run_name / stage_cfg.name
    log_dir = run_root / "logs" / train_cfg.run_name / stage_cfg.name
    diag_dir = run_root / "diagnostics" / train_cfg.run_name / stage_cfg.name
    graph_dir = run_root / "graph_state" / train_cfg.run_name / stage_cfg.name

    for p in [ckpt_dir, log_dir, diag_dir, graph_dir]:
        p.mkdir(parents=True, exist_ok=True)

    log_path = log_dir / f"train_rank{rank}.jsonl"

    train_tokens = load_token_array(stage_cfg.train_tokens_path)
    val_tokens = load_token_array(stage_cfg.val_tokens_path)

    model = StateSpaceSLM(model_cfg).to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        betas=(train_cfg.beta1, train_cfg.beta2),
        weight_decay=train_cfg.weight_decay,
    )

    graph_memory = DynamicGraphMemory(graph_cfg)

    start_step = 0
    latest_ckpt = ckpt_dir / "checkpoint_latest.pt"

    resume_path = Path(args.resume) if args.resume else latest_ckpt
    if resume_path.exists():
        start_step, extra = load_checkpoint(resume_path, model, optimizer, device)
        if rank == 0:
            print(f"Resumed from {resume_path} at step {start_step}")

    total_tokens_per_step = tokens_per_step(
        train_cfg.micro_batch_size,
        train_cfg.seq_len,
        train_cfg.grad_accum_steps,
        world_size,
    )

    last_log_time = time.perf_counter()
    running_loss = []

    for step in range(start_step + 1, train_cfg.max_steps + 1):
        step_start = time.perf_counter()

        lr = cosine_lr(step, train_cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)

        accum_loss = 0.0
        layer_diag_last = []

        for micro in range(train_cfg.grad_accum_steps):
            x, y = sample_lm_batch(
                train_tokens,
                train_cfg.micro_batch_size,
                train_cfg.seq_len,
                device,
            )

            capture_diag = (micro == train_cfg.grad_accum_steps - 1) and (step % train_cfg.log_interval == 0)

            out = model(x, targets=y, capture_diagnostics=capture_diag)
            loss = out["loss"] / train_cfg.grad_accum_steps
            loss.backward()

            accum_loss += float(loss.detach().cpu()) * train_cfg.grad_accum_steps
            if capture_diag:
                layer_diag_last = out.get("diagnostics", [])

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()

        if not torch.isfinite(torch.tensor(accum_loss)):
            raise RuntimeError(f"Non-finite loss at step {step}: {accum_loss}")

        step_end = time.perf_counter()
        sec_per_step = step_end - step_start
        tokens_per_sec = total_tokens_per_step / max(sec_per_step, 1e-9)

        running_loss.append(accum_loss)

        should_eval = step % train_cfg.eval_interval == 0
        should_log = step % train_cfg.log_interval == 0
        should_save = step % train_cfg.save_interval == 0 or step in train_cfg.milestone_save_steps or step == train_cfg.max_steps

        val_loss = None
        if should_eval:
            val_loss = evaluate(model, val_tokens, train_cfg, device, rank)

        if should_log or should_eval or should_save:
            layer_summary = summarize_layer_diagnostics(layer_diag_last)
            graph_stats = graph_memory.stats()

            record = {
                "step": step,
                "train_loss": accum_loss,
                "running_loss_mean": sum(running_loss[-100:]) / max(len(running_loss[-100:]), 1),
                "val_loss": val_loss,
                "learning_rate": lr,
                "grad_norm": float(grad_norm.detach().cpu()) if hasattr(grad_norm, "detach") else float(grad_norm),
                "param_norm": param_global_norm(model.parameters()) if step % (train_cfg.log_interval * 10) == 0 else None,
                "sec_per_step": sec_per_step,
                "tokens_per_sec": tokens_per_sec,
                "eta_days_remaining": eta_days(sec_per_step, train_cfg.max_steps - step),
                "total_tokens_seen_b": step * total_tokens_per_step / 1e9,
                **cuda_memory_report(),
                **layer_summary,
                "graph_num_nodes": graph_stats["num_nodes"],
                "graph_num_edges": graph_stats["num_edges"],
                "graph_density": graph_stats["density"],
                "graph_write_accept_rate": graph_stats["write_accept_rate"],
                "graph_pruned_edges": graph_stats["pruned_edges_total"],
            }

            if rank == 0:
                append_jsonl(log_path, record)
                print(json.dumps(record, sort_keys=True))

        if should_save and rank == 0:
            save_start = time.perf_counter()

            latest_path = ckpt_dir / "checkpoint_latest.pt"
            save_checkpoint(
                latest_path,
                model,
                optimizer,
                step,
                train_cfg,
                extra={"bundle": str(bundle_path), "stage": stage_cfg.name},
            )

            if step in train_cfg.milestone_save_steps or step == train_cfg.max_steps:
                milestone_path = ckpt_dir / f"checkpoint_step_{step:06d}.pt"
                shutil_copy = False
                # Save a separate immutable checkpoint.
                save_checkpoint(
                    milestone_path,
                    model,
                    optimizer,
                    step,
                    train_cfg,
                    extra={"bundle": str(bundle_path), "stage": stage_cfg.name, "milestone": True},
                )

                manifest = {
                    "step": step,
                    "checkpoint": str(milestone_path),
                    "latest": str(latest_path),
                    "bundle": str(bundle_path),
                    "stage": stage_cfg.name,
                    "created_at": time.time(),
                    "eval_required": train_cfg.eval_every_checkpoint,
                }
                atomic_write_json(diag_dir / f"checkpoint_step_{step:06d}_manifest.json", manifest)

            graph_memory.decay_edges()
            graph_memory.prune_edges()
            graph_memory.save(graph_dir / "graph_memory_latest.json")

            save_s = time.perf_counter() - save_start
            append_jsonl(log_path, {"step": step, "checkpoint_save_s": save_s})

    if rank == 0:
        print("Training complete.")

    if distributed:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
