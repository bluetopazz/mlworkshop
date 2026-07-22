from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    import sentencepiece as spm
except Exception:
    spm = None

from .config import StateSpaceModelConfig, TrainConfig, StageConfig, EvalConfig
from .model import StateSpaceSLM
from .diagnostics import atomic_write_json, summarize_layer_diagnostics, cuda_memory_report
from .statebench import load_statebench, score_text_output, summarize_statebench


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_token_array(path):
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


def load_tokenizer_from_bundle(bundle):
    token_manifest_path = bundle.get("token_manifest_path", "")

    if not token_manifest_path:
        return None

    if spm is None:
        return None

    manifest = load_json(Path(token_manifest_path))
    model_path = Path(manifest["tokenizer"]["model_path"])

    if not model_path.exists():
        return None

    tok = spm.SentencePieceProcessor()
    tok.load(str(model_path))
    return tok


@torch.no_grad()
def evaluate_loss(model, val_tokens, train_cfg, eval_cfg, device):
    model.eval()

    losses = []
    diag_last = []

    for i in range(eval_cfg.max_eval_batches):
        x, y = sample_lm_batch(
            val_tokens,
            train_cfg.micro_batch_size,
            train_cfg.seq_len,
            device,
        )

        out = model(x, targets=y, capture_diagnostics=(i == 0))
        losses.append(float(out["lm_loss"].detach().cpu()))

        if i == 0:
            diag_last = out.get("diagnostics", [])

    return sum(losses) / max(len(losses), 1), diag_last


@torch.no_grad()
def generate_text(
    model,
    tokenizer,
    prompt: str,
    device,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int = 50,
):
    if tokenizer is None:
        return "[tokenizer unavailable]"

    model.eval()

    ids = tokenizer.encode(prompt, out_type=int)

    if tokenizer.bos_id() >= 0:
        ids = [tokenizer.bos_id()] + ids

    for _ in range(max_new_tokens):
        ctx = ids[-model.cfg.max_seq_len:]

        x = torch.tensor([ctx], dtype=torch.long, device=device)

        out = model(x, targets=None, capture_diagnostics=False)
        logits = out["logits"][:, -1, :]

        if temperature <= 0:
            next_id = int(torch.argmax(logits, dim=-1).item())
        else:
            logits = logits / max(temperature, 1e-6)

            if top_k is not None and top_k > 0:
                vals, idx = torch.topk(logits, k=min(top_k, logits.shape[-1]), dim=-1)
                masked = torch.full_like(logits, float("-inf"))
                masked.scatter_(dim=-1, index=idx, src=vals)
                logits = masked

            probs = F.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())

        ids.append(next_id)

        if tokenizer.eos_id() >= 0 and next_id == tokenizer.eos_id():
            break

    return tokenizer.decode(ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--statebench", type=str, default="")
    parser.add_argument("--generation_prompts", type=str, default="")
    parser.add_argument("--out", type=str, required=True)

    args = parser.parse_args()

    bundle = load_json(Path(args.bundle))

    model_cfg = StateSpaceModelConfig(**bundle["model_cfg"])
    train_cfg = TrainConfig(**bundle["train_cfg"])
    stage_cfg = StageConfig(**bundle["stage_cfg"])
    eval_cfg = EvalConfig(**bundle["eval_cfg"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = load_tokenizer_from_bundle(bundle)

    ckpt = torch.load(args.checkpoint, map_location=device)

    model = StateSpaceSLM(model_cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    val_tokens = load_token_array(stage_cfg.val_tokens_path)

    start = time.perf_counter()

    val_loss, layer_diags = evaluate_loss(model, val_tokens, train_cfg, eval_cfg, device)

    elapsed = time.perf_counter() - start

    report = {
        "checkpoint": args.checkpoint,
        "step": int(ckpt.get("step", -1)),
        "val_loss": val_loss,
        "eval_s": elapsed,
        "layer_diagnostics": summarize_layer_diagnostics(layer_diags),
        "memory": cuda_memory_report(),
        "created_at": time.time(),
    }

    if args.statebench:
        items = load_statebench(args.statebench)
        results = []

        for item in items:
            output = generate_text(
                model,
                tokenizer,
                item["prompt"],
                device,
                max_new_tokens=eval_cfg.max_new_tokens,
                temperature=0.0,
                top_k=eval_cfg.top_k,
            )

            results.append(score_text_output(output, item))

        report["statebench"] = {
            "results": results,
            "summary": summarize_statebench(results),
        }

    if args.generation_prompts:
        prompts = load_json(Path(args.generation_prompts))
        generations = []

        for p in prompts:
            generations.append({
                "prompt": p,
                "output": generate_text(
                    model,
                    tokenizer,
                    p,
                    device,
                    max_new_tokens=eval_cfg.max_new_tokens,
                    temperature=eval_cfg.temperature,
                    top_k=eval_cfg.top_k,
                ),
            })

        report["generations"] = generations

    atomic_write_json(Path(args.out), report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
