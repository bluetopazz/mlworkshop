from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from mlworkshop_intel.model_artifacts import build_model_artifact_summary, resolve_runtime_artifacts
from transformer_lab.modeling import ModelConfig, ResearchTransformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a bounded smoke test against the local base model checkpoint.")
    parser.add_argument("--repo-root", default=".", help="ML Workshop repository root.")
    parser.add_argument(
        "--checkpoint",
        default="artifacts_transformer/small_frontier_dense/base_pretrain/checkpoint_latest.pt",
        help="Checkpoint path relative to repo root.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--write", default=None, help="Optional JSON report path.")
    return parser.parse_args()


def _tokenizer_status(repo_root: Path) -> tuple[str, list[str]]:
    summary = build_model_artifact_summary(repo_root, inspect_tensors=False, include_sha=False)
    artifact = summary.artifacts[0]
    return artifact.tokenizer_status, artifact.tokenizer_candidates


def _load_sentencepiece_processor(model_path: Path):
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor()
    processor.load(str(model_path))
    return processor


def run_smoke_test(repo_root: Path, checkpoint_path: Path, batch_size: int, seq_len: int) -> dict[str, Any]:
    started = time.time()
    runtime = resolve_runtime_artifacts(repo_root)
    report: dict[str, Any] = {
        "status": "unknown",
        "started_at_unix": started,
        "checkpoint_path": str(checkpoint_path.relative_to(repo_root) if checkpoint_path.is_relative_to(repo_root) else checkpoint_path),
        "resolved_tokenizer_model_path": str(runtime["tokenizer_model_path"].relative_to(repo_root) if runtime["tokenizer_model_path"] and runtime["tokenizer_model_path"].is_relative_to(repo_root) else runtime["tokenizer_model_path"]) if runtime["tokenizer_model_path"] else None,
        "resolved_tokenizer_vocab_path": str(runtime["tokenizer_vocab_path"].relative_to(repo_root) if runtime["tokenizer_vocab_path"] and runtime["tokenizer_vocab_path"].is_relative_to(repo_root) else runtime["tokenizer_vocab_path"]) if runtime["tokenizer_vocab_path"] else None,
        "resolved_tokenizer_metadata_path": str(runtime["tokenizer_metadata_path"].relative_to(repo_root) if runtime["tokenizer_metadata_path"] and runtime["tokenizer_metadata_path"].is_relative_to(repo_root) else runtime["tokenizer_metadata_path"]) if runtime["tokenizer_metadata_path"] else None,
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "warnings": [],
        "errors": [],
        "tests": {},
    }

    if not checkpoint_path.exists():
        report["status"] = "failed"
        report["errors"].append("Checkpoint file is missing.")
        return report

    tokenizer_status, tokenizer_candidates = _tokenizer_status(repo_root)
    report["tokenizer_status"] = tokenizer_status
    report["tokenizer_candidates"] = tokenizer_candidates
    if tokenizer_status != "present":
        report["warnings"].append("Text prompt encoding/decoding is blocked until the exact SentencePiece tokenizer is imported.")

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(ckpt, dict):
        report["status"] = "failed"
        report["errors"].append(f"Checkpoint is {type(ckpt).__name__}, expected dict.")
        return report

    model_cfg_payload = ckpt.get("model_cfg")
    state_dict = ckpt.get("model_state_dict")
    if not isinstance(model_cfg_payload, dict):
        report["status"] = "failed"
        report["errors"].append("Checkpoint is missing model_cfg.")
        return report
    if not isinstance(state_dict, dict):
        report["status"] = "failed"
        report["errors"].append("Checkpoint is missing model_state_dict.")
        return report

    cfg = ModelConfig(**model_cfg_payload)
    report["model_cfg"] = model_cfg_payload
    report["checkpoint_step"] = ckpt.get("step")
    report["state_dict_key_count"] = len(state_dict)

    model = ResearchTransformer(cfg)
    load_result = model.load_state_dict(state_dict, strict=True)
    model.eval()

    generator = torch.Generator(device="cpu")
    generator.manual_seed(42)
    sample_seq_len = max(2, min(int(seq_len), int(cfg.max_seq_len), 32))
    sample_batch_size = max(1, min(int(batch_size), 2))
    input_ids = torch.randint(
        low=0,
        high=int(cfg.vocab_size),
        size=(sample_batch_size, sample_seq_len),
        generator=generator,
        dtype=torch.long,
    )

    with torch.no_grad():
        out = model(input_ids, targets=input_ids, capture_diagnostics=True)
        loss = out["loss"]
        logits = out["logits"]

    tests = {
        "strict_state_dict_load": {
            "ok": True,
            "missing_keys": list(load_result.missing_keys),
            "unexpected_keys": list(load_result.unexpected_keys),
        },
        "random_token_forward": {
            "ok": True,
            "input_shape": list(input_ids.shape),
            "logits_shape": list(logits.shape),
            "loss": float(loss.item()) if loss is not None else None,
            "diagnostic_layers": len(out.get("diagnostics", [])),
        },
        "text_prompt_eval": {
            "ok": tokenizer_status == "present",
            "status": "blocked" if tokenizer_status != "present" else "ready",
            "reason": None if tokenizer_status == "present" else "Exact SentencePiece tokenizer is missing.",
        },
    }
    tokenizer_model_path = runtime["tokenizer_model_path"]
    if tokenizer_status == "present" and tokenizer_model_path is not None and tokenizer_model_path.exists():
        try:
            processor = _load_sentencepiece_processor(tokenizer_model_path)
            prompt = "The scientist opened the notebook and"
            token_ids = list(processor.encode(prompt, out_type=int))
            decoded = str(processor.decode(token_ids))
            vocab_size = int(processor.get_piece_size())
            tests["tokenizer_encode_decode"] = {
                "ok": bool(token_ids) and bool(decoded.strip()),
                "token_count": len(token_ids),
                "decoded_preview": decoded[:160],
                "vocab_size": vocab_size,
                "bos_id": int(processor.bos_id()),
                "eos_id": int(processor.eos_id()),
                "pad_id": int(processor.pad_id()),
                "unk_id": int(processor.unk_id()),
                "matches_model_vocab": vocab_size == int(cfg.vocab_size),
            }
            tests["text_prompt_eval"] = {
                "ok": vocab_size == int(cfg.vocab_size) and bool(decoded.strip()),
                "status": "ready" if vocab_size == int(cfg.vocab_size) else "blocked",
                "reason": None if vocab_size == int(cfg.vocab_size) else "Tokenizer vocab size does not match model embeddings.",
            }
        except Exception as exc:
            report["warnings"].append(f"Tokenizer smoke test could not run: {exc}")
    report["tests"] = tests
    report["status"] = "passed" if not report["errors"] else "failed"
    report["finished_at_unix"] = time.time()
    report["duration_seconds"] = round(report["finished_at_unix"] - started, 3)
    return report


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    checkpoint_path = (repo_root / args.checkpoint).resolve()
    report = run_smoke_test(repo_root, checkpoint_path, args.batch_size, args.seq_len)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.write:
        output = Path(args.write)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
