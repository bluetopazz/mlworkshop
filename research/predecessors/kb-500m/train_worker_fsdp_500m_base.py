
import os
import gc
import json
import math
import time
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    MixedPrecision,
    StateDictType,
    FullStateDictConfig,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
    CheckpointImpl,
    apply_activation_checkpointing,
)
from functools import partial

from kb_modeling_500m import ModelConfig, KBDecoderTransformer, TransformerBlock

TRAIN_TOKENS_PATH = r"/home/b/bl/bluetopazzz/artifacts_500m_kb/data/phase_tokens/base_train_tokens.npy"
VAL_TOKENS_PATH   = r"/home/b/bl/bluetopazzz/artifacts_500m_kb/data/phase_tokens/base_val_tokens.npy"
RUN_DIR           = Path(r"/home/b/bl/bluetopazzz/artifacts_500m_kb/runs/kb_500m_fsdp_base")
RUN_DIR.mkdir(parents=True, exist_ok=True)

METRICS_PATH      = RUN_DIR / "metrics.jsonl"
LATEST_CKPT_PATH  = RUN_DIR / "checkpoint_latest.pt"
STATE_JSON_PATH   = RUN_DIR / "run_state.json"

MODEL_CFG_DICT = {'vocab_size': 16000, 'block_size': 1024, 'd_model': 1408, 'n_heads': 22, 'n_layers': 20, 'mlp_ratio': 4, 'dropout': 0.1, 'bias': False, 'tie_weights': True}
TRAIN_CFG_DICT = {'seed': 42, 'use_bf16': True, 'grad_clip': 1.0, 'weight_decay': 0.1, 'micro_batch_size': 1, 'grad_accum_steps': 8, 'learning_rate': 0.0003, 'min_lr_scale': 0.1, 'warmup_steps': 100, 'max_steps': 5000, 'log_interval': 1, 'eval_interval': 50, 'eval_batches': 10, 'save_interval': 100, 'qual_eval_interval': 200, 'qual_max_new_tokens': 48, 'qual_temperature': 0.7, 'qual_top_k': 40, 'num_data_workers': 2, 'activation_checkpointing': True, 'phase_name': 'base', 'run_name': 'kb_500m_fsdp_base', 'init_from_checkpoint': None, 'eval_prompt_groups': {'generic': ['The future of science depends on', 'In a well-designed system,', 'History shows that'], 'technical': ['An attention head can', 'Distributed training requires', 'The KV cache stores'], 'domain': ['Africa can', 'A just society requires', 'Sustainable infrastructure depends on']}}

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def setup_distributed():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    return rank, world_size, local_rank

def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()

def get_lr(step, cfg):
    if step < cfg["warmup_steps"]:
        return cfg["learning_rate"] * (step + 1) / max(1, cfg["warmup_steps"])

    progress = (step - cfg["warmup_steps"]) / max(1, (cfg["max_steps"] - cfg["warmup_steps"]))
    progress = min(max(progress, 0.0), 1.0)

    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = cfg["learning_rate"] * cfg["min_lr_scale"]
    return min_lr + cosine * (cfg["learning_rate"] - min_lr)

def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def load_tokens(path):
    arr = np.load(path, mmap_mode="r")
    if len(arr) <= MODEL_CFG_DICT["block_size"] + 1:
        raise RuntimeError(f"Token stream too short in {path} for block_size.")
    return arr

def sample_batch(tokens, batch_size, block_size, device):
    max_start = len(tokens) - block_size - 1
    starts = np.random.randint(0, max_start, size=batch_size)

    x = np.stack([tokens[s:s+block_size] for s in starts]).astype(np.int64)
    y = np.stack([tokens[s+1:s+block_size+1] for s in starts]).astype(np.int64)

    x = torch.from_numpy(x).to(device, non_blocking=True)
    y = torch.from_numpy(y).to(device, non_blocking=True)
    return x, y

def evaluate(model, val_tokens, device, rank, world_size):
    model.eval()
    losses = []

    with torch.no_grad():
        for _ in range(TRAIN_CFG_DICT["eval_batches"]):
            x, y = sample_batch(
                val_tokens,
                TRAIN_CFG_DICT["micro_batch_size"],
                MODEL_CFG_DICT["block_size"],
                device,
            )
            _, loss = model(x, y)
            losses.append(loss.detach())

    loss_tensor = torch.stack(losses).mean()
    dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
    loss_tensor = loss_tensor / world_size

    model.train()
    return float(loss_tensor.item())

def get_grad_norm(model):
    total_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_sq += p.grad.detach().pow(2).sum().item()
    return math.sqrt(total_sq)

def apply_activation_ckpt(model):
    if not TRAIN_CFG_DICT["activation_checkpointing"]:
        return

    def check_fn(submodule):
        return isinstance(submodule, TransformerBlock)

    wrapper = lambda m: checkpoint_wrapper(
        m,
        checkpoint_impl=CheckpointImpl.NO_REENTRANT
    )

    apply_activation_checkpointing(
        model,
        checkpoint_wrapper_fn=wrapper,
        check_fn=check_fn,
    )

def save_checkpoint(model, optimizer, step, rank, local_rank):
    dist.barrier(device_ids=[local_rank])

    state_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, state_cfg):
        model_state = model.state_dict()

    full_optim_state = FSDP.full_optim_state_dict(model, optimizer)

    if rank == 0:
        ckpt = {
            "model_state_dict": model_state,
            "optimizer_state_dict": full_optim_state,
            "step": step,
            "model_cfg": MODEL_CFG_DICT,
            "train_cfg": TRAIN_CFG_DICT,
        }
        torch.save(ckpt, LATEST_CKPT_PATH)

        with open(STATE_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump({
                "latest_checkpoint": str(LATEST_CKPT_PATH),
                "last_completed_step": step,
                "phase_name": TRAIN_CFG_DICT["phase_name"],
                "timestamp": time.time(),
            }, f, indent=2)

    dist.barrier(device_ids=[local_rank])

def load_model_state_only(model, ckpt_path, local_rank):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    with FSDP.state_dict_type(
        model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=False),
    ):
        model.load_state_dict(ckpt["model_state_dict"])
    dist.barrier(device_ids=[local_rank])
    return ckpt

def maybe_initialize_or_resume(model, optimizer, rank, local_rank):
    start_step = 0

    if LATEST_CKPT_PATH.exists():
        ckpt = load_model_state_only(model, LATEST_CKPT_PATH, local_rank)

        full_osd = ckpt["optimizer_state_dict"] if rank == 0 else None
        sharded_osd = FSDP.scatter_full_optim_state_dict(full_osd, model)
        optimizer.load_state_dict(sharded_osd)

        start_step = int(ckpt.get("step", 0)) + 1
        if rank == 0:
            print(f"[resume] Loaded model + optimizer checkpoint from step {start_step - 1}")
        return start_step

    init_ckpt = TRAIN_CFG_DICT.get("init_from_checkpoint", None)
    if init_ckpt is not None and str(init_ckpt).strip():
        init_ckpt_path = Path(init_ckpt)
        if init_ckpt_path.exists():
            _ = load_model_state_only(model, init_ckpt_path, local_rank)
            if rank == 0:
                print(f"[init] Loaded model weights from {init_ckpt_path}")
                print("[init] Starting new phase with fresh optimizer state at step 0.")
        else:
            if rank == 0:
                print(f"[init-warning] init_from_checkpoint not found: {init_ckpt_path}")

    return start_step

def main():
    rank, world_size, local_rank = setup_distributed()

    cfg = ModelConfig(**MODEL_CFG_DICT)
    train_cfg = TRAIN_CFG_DICT
    device = torch.device("cuda", local_rank)

    set_seed(train_cfg["seed"] + rank)

    if rank == 0:
        print("Starting 3-GPU FSDP training worker")
        print("Run dir:", RUN_DIR)
        print("Phase:", train_cfg["phase_name"])
        print("Visible CUDA device for this rank:", local_rank)

    train_tokens = load_tokens(TRAIN_TOKENS_PATH)
    val_tokens = load_tokens(VAL_TOKENS_PATH)

    model = KBDecoderTransformer(cfg)
    apply_activation_ckpt(model)

    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16 if train_cfg["use_bf16"] else torch.float32,
        reduce_dtype=torch.bfloat16 if train_cfg["use_bf16"] else torch.float32,
        buffer_dtype=torch.bfloat16 if train_cfg["use_bf16"] else torch.float32,
    )

    auto_wrap_policy = partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={TransformerBlock},
    )

    model = FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mp_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        device_id=torch.cuda.current_device(),
        forward_prefetch=True,
        limit_all_gathers=True,
        use_orig_params=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
        betas=(0.9, 0.95),
    )

    start_step = maybe_initialize_or_resume(model, optimizer, rank, local_rank)

    model.train()
    start_wall = time.time()

    for step in range(start_step, train_cfg["max_steps"]):
        lr = get_lr(step, train_cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        for _ in range(train_cfg["grad_accum_steps"]):
            x, y = sample_batch(
                train_tokens,
                train_cfg["micro_batch_size"],
                cfg.block_size,
                device,
            )

            _, loss = model(x, y)
            loss = loss / train_cfg["grad_accum_steps"]
            loss.backward()
            total_loss += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
        grad_norm = get_grad_norm(model)
        optimizer.step()

        train_loss = total_loss

        do_log = (step % train_cfg["log_interval"] == 0)
        do_eval = (step % train_cfg["eval_interval"] == 0)
        do_save = (step % train_cfg["save_interval"] == 0 and step > start_step)

        val_loss = None
        if do_eval:
            val_loss = evaluate(model, val_tokens, device, rank, world_size)

        if do_log:
            train_loss_tensor = torch.tensor([train_loss], device=device)
            grad_norm_tensor = torch.tensor([grad_norm], device=device)

            dist.all_reduce(train_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(grad_norm_tensor, op=dist.ReduceOp.SUM)

            train_loss_tensor = train_loss_tensor / world_size
            grad_norm_tensor = grad_norm_tensor / world_size

            max_alloc = torch.cuda.max_memory_allocated(device) / 1024**3
            max_reserved = torch.cuda.max_memory_reserved(device) / 1024**3

            if rank == 0:
                elapsed = time.time() - start_wall
                toks = (step - start_step + 1) * train_cfg["micro_batch_size"] * cfg.block_size * world_size * train_cfg["grad_accum_steps"]
                toks_per_sec = toks / max(elapsed, 1e-6)

                record = {
                    "step": step,
                    "phase_name": train_cfg["phase_name"],
                    "train_loss": float(train_loss_tensor.item()),
                    "val_loss": float(val_loss) if val_loss is not None else None,
                    "grad_norm": float(grad_norm_tensor.item()),
                    "lr": float(lr),
                    "tokens_per_sec": float(toks_per_sec),
                    "rank0_max_alloc_gib": float(max_alloc),
                    "rank0_max_reserved_gib": float(max_reserved),
                    "timestamp": time.time(),
                }
                append_jsonl(METRICS_PATH, record)

                print(
                    f"[step={step}] "
                    f"train={record['train_loss']:.4f} "
                    f"val={record['val_loss'] if record['val_loss'] is not None else 'NA'} "
                    f"grad={record['grad_norm']:.4f} "
                    f"lr={record['lr']:.6e} "
                    f"tok/s={record['tokens_per_sec']:.1f} "
                    f"alloc_gib={record['rank0_max_alloc_gib']:.2f} "
                    f"reserved_gib={record['rank0_max_reserved_gib']:.2f}"
                )

        if do_save:
            save_checkpoint(model, optimizer, step, rank, local_rank)

    save_checkpoint(model, optimizer, train_cfg["max_steps"] - 1, rank, local_rank)

    if rank == 0:
        print("Training finished successfully.")

    cleanup()
    gc.collect()

if __name__ == "__main__":
    main()
