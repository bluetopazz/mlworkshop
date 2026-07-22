from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlworkshop_intel.eval_snapshot import (  # noqa: E402
    SmokeEvalArtifact,
    compute_readiness,
    default_runtime_message,
    eval_runs_root,
    write_smoke_eval_artifact,
)
from mlworkshop_intel.model_artifacts import build_model_artifact_summary  # noqa: E402
from mlworkshop_intel.model_eval import (  # noqa: E402
    DEFAULT_CLOZE_TESTS,
    DEFAULT_SENTENCE_PROMPTS,
    generate_text,
    next_token,
    run_cloze_test,
    run_sentence_suite,
    runtime_status,
)
from scripts.test_base_model_checkpoint import run_smoke_test  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a bounded Slurm-ready model eval smoke suite and persist JSON artifacts.")
    parser.add_argument("--repo-root", default=".", help="ML Workshop repository root.")
    parser.add_argument("--next-token-prompt", default="Paris is the capital of")
    parser.add_argument("--next-token-expected", default="France")
    parser.add_argument("--generation-prompt", default="The scientist opened the notebook and")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--save-jsonl", action="store_true", help="Also append live eval records to artifacts/eval_runs/model_eval_results.jsonl.")
    return parser.parse_args()


def _slurm_log_path(repo_root: Path, job_id: str | None) -> str | None:
    if not job_id:
        return None
    candidate = repo_root / "logs" / f"mlworkshop_eval_smoke-{job_id}.out"
    return str(candidate.relative_to(repo_root)) if candidate.exists() else candidate.as_posix()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    config = {
        "top_k": int(args.top_k),
        "temperature": float(args.temperature),
        "max_new_tokens": int(args.max_new_tokens),
    }
    status = runtime_status(repo_root)
    smoke_test = run_smoke_test(
        repo_root,
        checkpoint_path=(repo_root / "artifacts_transformer" / "small_frontier_dense" / "base_pretrain" / "checkpoint_latest.pt").resolve(),
        batch_size=1,
        seq_len=8,
    )
    next_token_result = next_token(
        repo_root,
        args.next_token_prompt,
        config,
        expected=args.next_token_expected,
        save=bool(args.save_jsonl),
        notes="slurm smoke eval next-token",
    )
    generation_result = generate_text(
        repo_root,
        args.generation_prompt,
        config,
        save=bool(args.save_jsonl),
        notes="slurm smoke eval generation",
    )
    cloze_result = run_cloze_test(repo_root, DEFAULT_CLOZE_TESTS[:3], config, save=bool(args.save_jsonl))
    sentence_result = run_sentence_suite(repo_root, DEFAULT_SENTENCE_PROMPTS[:3], config, save=bool(args.save_jsonl))
    summary = build_model_artifact_summary(repo_root, inspect_tensors=True, include_sha=False)
    artifact = summary.artifacts[0]
    job_id = os.environ.get("SLURM_JOB_ID")
    node = os.environ.get("SLURMD_NODENAME") or os.environ.get("HOSTNAME") or os.uname().nodename
    readiness = compute_readiness(
        status_result=status,
        smoke_test=smoke_test,
        generation=generation_result,
        next_token=next_token_result,
    )
    eval_root = eval_runs_root(repo_root)
    saved_results_path = eval_root / "model_eval_results.jsonl"
    smoke_artifact = SmokeEvalArtifact(
        schema_version="mlworkshop.smoke_eval.v1",
        generated_at=datetime.now(timezone.utc).isoformat(),
        source="slurm_smoke_eval",
        job={
            "job_id": job_id,
            "node": node,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "slurm_log_path": _slurm_log_path(repo_root, job_id),
            "command": "python scripts/run_model_eval_smoke.py",
        },
        model={
            "checkpoint_path": artifact.path,
            "checkpoint_size_bytes": artifact.size_bytes,
            "checkpoint_step": smoke_test.get("checkpoint_step") or artifact.step,
            "checkpoint_sha256": artifact.sha256,
            "tokenizer_model_path": artifact.tokenizer_model_path,
            "tokenizer_vocab_path": artifact.tokenizer_vocab_path,
            "tokenizer_metadata_path": artifact.tokenizer_metadata_path,
            "config_bundle_path": artifact.config_bundle_path,
            "tokenizer_vocab_size": artifact.tokenizer_vocab_size,
            "tokenizer_special_tokens": artifact.tokenizer_special_tokens,
            "model_cfg": artifact.model_cfg,
            "train_cfg": artifact.train_cfg,
            "stage_cfg": artifact.stage_cfg,
        },
        runtime={
            "status": status.get("status"),
            "readiness": readiness,
            "live_runtime": "slurm_gpu",
            "torch_version": _torch_version(),
            "cuda_available": _torch_cuda_available(),
            "cuda_device_count": _torch_cuda_device_count(),
            "sentencepiece_version": _sentencepiece_version(),
            "runtime_note": status.get("runtime_note"),
            "live_inference_ready": True,
            "slurm_required_message": default_runtime_message(),
        },
        smoke_test=smoke_test,
        status_result=status,
        next_token=next_token_result,
        generation=generation_result,
        cloze=cloze_result,
        sentence_suite=sentence_result,
        saved_results_path=str(saved_results_path.relative_to(repo_root)) if saved_results_path.exists() else None,
        warnings=[
            *([str(item) for item in status.get("warnings", [])] if isinstance(status.get("warnings"), list) else []),
            *([str(item) for item in summary.warnings] if summary.warnings else []),
        ],
        errors=[
            *([str(item) for item in status.get("errors", [])] if isinstance(status.get("errors"), list) else []),
        ],
    )
    output_paths = write_smoke_eval_artifact(repo_root, smoke_artifact, latest=True)
    print(json.dumps({**smoke_artifact.to_dict(), "output_paths": output_paths}, indent=2, sort_keys=True))


def _torch_version() -> str | None:
    try:
        import torch
    except Exception:
        return None
    return str(torch.__version__)


def _torch_cuda_available() -> bool | None:
    try:
        import torch
    except Exception:
        return None
    return bool(torch.cuda.is_available())


def _torch_cuda_device_count() -> int | None:
    try:
        import torch
    except Exception:
        return None
    return int(torch.cuda.device_count())


def _sentencepiece_version() -> str | None:
    try:
        import sentencepiece as spm
    except Exception:
        return None
    return str(getattr(spm, "__version__", "unknown"))


if __name__ == "__main__":
    main()
