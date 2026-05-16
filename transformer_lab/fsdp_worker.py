from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    FullStateDictConfig,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from .modeling import ModelConfig, ResearchTransformer, TransformerBlock
from .training import (
    TrainConfig,
    StageConfig,
    cosine_with_warmup,
    load_token_array,
    sample_lm_batch,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Notebook-friendly FSDP worker for the refactored transformer stack."
    )
    parser.add_argument("--bundle", required=True, help="Path to a launch bundle JSON written by the notebook.")
    return parser.parse_args()


def setup_distributed() -> tuple[int, int, int]:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
    else:
        dist.init_process_group("gloo")
    return dist.get_rank(), dist.get_world_size(), local_rank


def cleanup() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def get_device(local_rank: int) -> torch.device:
    return torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")


def capture_rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_cpu_rng_state": torch.random.get_rng_state(),
    }
    if device.type == "cuda":
        state["torch_cuda_rng_state"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng_state(state: dict[str, Any], device: torch.device) -> None:
    if not state:
        return

    if "python_random_state" in state:
        random.setstate(state["python_random_state"])
    if "numpy_random_state" in state:
        np.random.set_state(state["numpy_random_state"])
    if "torch_cpu_rng_state" in state:
        torch.random.set_rng_state(state["torch_cpu_rng_state"])
    if device.type == "cuda" and "torch_cuda_rng_state" in state:
        torch.cuda.set_rng_state(state["torch_cuda_rng_state"], device=device)


def atomic_append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def build_run_dir(train_cfg: TrainConfig, stage_cfg: StageConfig) -> Path:
    run_dir = Path("artifacts_transformer") / train_cfg.run_name / stage_cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def load_checkpoint_if_available(
    *,
    ckpt_path: Path,
    model: FSDP,
    optimizer: torch.optim.Optimizer,
    bundle: dict[str, Any],
    rank: int,
    device: torch.device,
) -> tuple[int, dict[str, Any] | None]:
    """
    Returns:
        resume_step: next step to run
        checkpoint_payload: loaded checkpoint payload or None
    """
    if not ckpt_path.exists():
        if rank == 0:
            print("No checkpoint found. Starting from scratch.")
        return 0, None

    if rank == 0:
        print(f"Found checkpoint: {ckpt_path}")
        print("Loading checkpoint for resume...")

    ckpt = torch.load(ckpt_path, map_location="cpu")

    model_state_dict = ckpt.get("model_state_dict")
    optimizer_state_dict = ckpt.get("optimizer_state_dict")
    saved_step = int(ckpt.get("step", 0))

    if model_state_dict is None:
        raise RuntimeError(f"Checkpoint exists but has no model_state_dict: {ckpt_path}")

    with FSDP.state_dict_type(
        model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
    ):
        model.load_state_dict(model_state_dict)

    if optimizer_state_dict is not None:
        optimizer.load_state_dict(optimizer_state_dict)
        if rank == 0:
            print("Loaded optimizer state.")
    else:
        if rank == 0:
            print("No optimizer state found in checkpoint. Resuming with fresh optimizer state.")

    rng_state = ckpt.get("rng_state")
    if rng_state is not None:
        restore_rng_state(rng_state, device)
        if rank == 0:
            print("Restored RNG state.")
    else:
        if rank == 0:
            print("No RNG state found in checkpoint.")

    resume_step = saved_step + 1
    if rank == 0:
        print(f"Resuming from step {resume_step}")

    return resume_step, ckpt


def save_checkpoint(
    *,
    ckpt_path: Path,
    model: FSDP,
    optimizer: torch.optim.Optimizer,
    bundle: dict[str, Any],
    step: int,
    device: torch.device,
    rank: int,
) -> None:
    barrier()

    with FSDP.state_dict_type(
        model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
    ):
        model_state = model.state_dict()

    if rank == 0:
        payload = {
            "model_state_dict": model_state,
            "optimizer_state_dict": optimizer.state_dict(),
            "model_cfg": bundle["model_cfg"],
            "train_cfg": bundle["train_cfg"],
            "stage_cfg": bundle["stage_cfg"],
            "step": int(step),
            "rng_state": capture_rng_state(device),
            "saved_at_unix": time.time(),
        }
        torch.save(payload, ckpt_path)

    barrier()


def main() -> None:
    args = parse_args()
    bundle = json.loads(Path(args.bundle).read_text(encoding="utf-8"))
    model_cfg = ModelConfig(**bundle["model_cfg"])
    train_cfg = TrainConfig(**bundle["train_cfg"])
    stage_cfg = StageConfig(**bundle["stage_cfg"])

    rank, world_size, local_rank = setup_distributed()
    device = get_device(local_rank)
    set_seed(train_cfg.seed + rank)

    try:
        if stage_cfg.stage_type not in {"pretrain", "adapt"}:
            if rank == 0:
                print(
                    f"Stage type {stage_cfg.stage_type!r} is not distributed in this worker yet; "
                    "notebook-local path should be used instead."
                )
            return

        if not stage_cfg.train_tokens_path or not stage_cfg.val_tokens_path:
            raise RuntimeError(f"Stage {stage_cfg.name} is missing train/val token paths.")

        train_tokens = load_token_array(stage_cfg.train_tokens_path)
        val_tokens = load_token_array(stage_cfg.val_tokens_path)

        model = ResearchTransformer(model_cfg)

        if train_cfg.activation_checkpointing:
            wrapper = lambda module: checkpoint_wrapper(
                module,
                checkpoint_impl=CheckpointImpl.NO_REENTRANT,
            )
            apply_activation_checkpointing(
                model,
                checkpoint_wrapper_fn=wrapper,
                check_fn=lambda submodule: isinstance(submodule, TransformerBlock),
            )

        auto_wrap_policy = lambda module, recurse, nonwrapped_numel: transformer_auto_wrap_policy(
            module,
            recurse,
            nonwrapped_numel,
            transformer_layer_cls={TransformerBlock},
        )

        use_bf16 = bool(train_cfg.use_bf16 and torch.cuda.is_available())
        mp = MixedPrecision(
            param_dtype=torch.bfloat16 if use_bf16 else torch.float32,
            reduce_dtype=torch.bfloat16 if use_bf16 else torch.float32,
            buffer_dtype=torch.bfloat16 if use_bf16 else torch.float32,
        )

        model = FSDP(
            model.to(device),
            auto_wrap_policy=auto_wrap_policy,
            mixed_precision=mp,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            device_id=device if device.type == "cuda" else None,
            use_orig_params=True,
            forward_prefetch=True,
            limit_all_gathers=True,
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=stage_cfg.learning_rate,
            weight_decay=train_cfg.weight_decay,
            betas=(train_cfg.beta1, train_cfg.beta2),
        )

        run_dir = build_run_dir(train_cfg, stage_cfg)
        metrics_path = run_dir / "metrics.jsonl"
        ckpt_path = run_dir / "checkpoint_latest.pt"

        resume_step, _ = load_checkpoint_if_available(
            ckpt_path=ckpt_path,
            model=model,
            optimizer=optimizer,
            bundle=bundle,
            rank=rank,
            device=device,
        )

        if rank == 0 and resume_step == 0 and metrics_path.exists():
            metrics_path.unlink()

        if rank == 0:
            if resume_step == 0:
                print(f"Starting stage={stage_cfg.name} on world_size={world_size}")
            else:
                print(
                    f"Continuing stage={stage_cfg.name} on world_size={world_size} "
                    f"from step={resume_step}"
                )

        def append_metric(record: dict[str, Any]) -> None:
            if rank != 0:
                return
            atomic_append_jsonl(metrics_path, record)

        def evaluate() -> float:
            losses = []
            model.eval()
            with torch.no_grad():
                for _ in range(train_cfg.eval_batches):
                    x, y = sample_lm_batch(
                        val_tokens,
                        stage_cfg.micro_batch_size,
                        stage_cfg.seq_len,
                        device,
                    )
                    out = model(x, targets=y, capture_diagnostics=True)
                    losses.append(out["loss"].detach())

            loss_tensor = torch.stack(losses).mean()
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            model.train()
            return float((loss_tensor / world_size).item())

        # Use resume-relative timer so tokens/sec remains meaningful after resume.
        start_time = time.time()
        start_step_for_rate = resume_step

        for step in range(resume_step, stage_cfg.max_steps):
            lr = cosine_with_warmup(
                step,
                stage_cfg.max_steps,
                stage_cfg.learning_rate,
                stage_cfg.min_lr_scale,
                stage_cfg.warmup_steps,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)

            total_loss = 0.0
            last_diag: dict[str, Any] = {}

            for _ in range(stage_cfg.grad_accum_steps):
                x, y = sample_lm_batch(
                    train_tokens,
                    stage_cfg.micro_batch_size,
                    stage_cfg.seq_len,
                    device,
                )
                out = model(x, targets=y, capture_diagnostics=True)
                loss = (out["loss"] + out["aux_loss"]) / stage_cfg.grad_accum_steps
                loss.backward()
                total_loss += float(loss.detach().item())
                last_diag = out["diagnostics"][-1] if out["diagnostics"] else {}

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip).item()
            )
            optimizer.step()

            val_loss = None
            if step % stage_cfg.eval_interval == 0:
                val_loss = evaluate()

            if step % train_cfg.log_interval == 0:
                elapsed = max(time.time() - start_time, 1e-6)
                steps_completed_this_session = (step - start_step_for_rate + 1)
                tokens_seen_this_session = (
                    steps_completed_this_session
                    * stage_cfg.micro_batch_size
                    * stage_cfg.seq_len
                    * stage_cfg.grad_accum_steps
                    * world_size
                )

                record = {
                    "step": int(step),
                    "stage": stage_cfg.name,
                    "train_loss": float(total_loss),
                    "val_loss": None if val_loss is None else float(val_loss),
                    "grad_norm": float(grad_norm),
                    "lr": float(lr),
                    "tokens_per_sec": float(tokens_seen_this_session / elapsed),
                    "max_memory_gib": float(torch.cuda.max_memory_reserved(device) / 1024**3)
                    if device.type == "cuda"
                    else 0.0,
                    **{key: value for key, value in last_diag.items() if isinstance(value, float)},
                }
                append_metric(record)
                if rank == 0:
                    print(record)

            if step > 0 and step % stage_cfg.save_interval == 0:
                save_checkpoint(
                    ckpt_path=ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    bundle=bundle,
                    step=step,
                    device=device,
                    rank=rank,
                )

        # Final checkpoint at the end.
        final_step = max(stage_cfg.max_steps - 1, 0)
        save_checkpoint(
            ckpt_path=ckpt_path,
            model=model,
            optimizer=optimizer,
            bundle=bundle,
            step=final_step,
            device=device,
            rank=rank,
        )

        if rank == 0:
            print(f"Finished stage={stage_cfg.name}")

    finally:
        cleanup()


if __name__ == "__main__":
    main()