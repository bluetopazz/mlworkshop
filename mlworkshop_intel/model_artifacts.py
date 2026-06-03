from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal


TokenizerStatus = Literal["present", "missing", "unknown"]
EvalStatus = Literal["ready", "blocked", "not_run", "completed", "unknown"]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class ModelArtifact:
    id: str
    stream_id: str
    run_name: str
    stage: str
    path: str
    exists: bool
    size_bytes: int | None
    sha256: str | None
    is_lfs_pointer: bool
    checkpoint_keys: list[str] = field(default_factory=list)
    step: int | None = None
    model_cfg: dict[str, Any] | None = None
    train_cfg: dict[str, Any] | None = None
    stage_cfg: dict[str, Any] | None = None
    optimizer_state_present: bool = False
    rng_state_present: bool = False
    tokenizer_status: TokenizerStatus = "unknown"
    tokenizer_candidates: list[str] = field(default_factory=list)
    eval_status: EvalStatus = "unknown"
    eval_report_path: str | None = None
    metadata: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class ModelArtifactSummary:
    generated_at: str
    artifact_root: str
    artifacts: list[ModelArtifact]
    warnings: list[str]
    safety: dict[str, bool | str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_lfs_pointer(path: Path) -> bool:
    if not path.exists() or path.stat().st_size > 1024:
        return False
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except UnicodeDecodeError:
        return False
    return text.startswith("version https://git-lfs.github.com/spec/v1")


def sha256_file(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _load_metadata(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def discover_tokenizer_candidates(artifact_root: Path) -> list[Path]:
    candidates: list[Path] = []
    for pattern in ("**/*.model", "**/*.vocab", "**/tokenizer_manifest.json", "**/*tokenizer*.json"):
        candidates.extend(path for path in artifact_root.glob(pattern) if path.is_file())
    return sorted(set(candidates))


def latest_eval_report(repo_root: Path, run_name: str, stage: str) -> Path | None:
    eval_dir = repo_root / "artifacts_transformer" / "evals" / run_name / stage
    if not eval_dir.exists():
        return None
    reports = sorted(eval_dir.glob("*report*.json"), key=lambda item: item.stat().st_mtime)
    return reports[-1] if reports else None


def inspect_checkpoint(path: Path) -> dict[str, Any]:
    import torch

    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        return {
            "checkpoint_keys": [],
            "errors": [f"Checkpoint is {type(checkpoint).__name__}, expected dict."],
        }

    model_state = checkpoint.get("model_state_dict")
    optimizer_state = checkpoint.get("optimizer_state_dict")
    return {
        "checkpoint_keys": sorted(str(key) for key in checkpoint.keys()),
        "step": int(checkpoint["step"]) if isinstance(checkpoint.get("step"), int) else None,
        "model_cfg": checkpoint.get("model_cfg") if isinstance(checkpoint.get("model_cfg"), dict) else None,
        "train_cfg": checkpoint.get("train_cfg") if isinstance(checkpoint.get("train_cfg"), dict) else None,
        "stage_cfg": checkpoint.get("stage_cfg") if isinstance(checkpoint.get("stage_cfg"), dict) else None,
        "optimizer_state_present": optimizer_state is not None,
        "rng_state_present": checkpoint.get("rng_state") is not None,
        "model_state_key_count": len(model_state) if isinstance(model_state, dict) else 0,
        "errors": [] if isinstance(model_state, dict) else ["Missing model_state_dict."],
    }


def summarize_base_checkpoint(
    repo_root: Path | str,
    *,
    inspect_tensors: bool = True,
    include_sha: bool = True,
) -> ModelArtifact:
    repo_root = Path(repo_root).resolve()
    artifact_root = repo_root / "artifacts_transformer"
    run_name = "small_frontier_dense"
    stage = "base_pretrain"
    checkpoint_path = artifact_root / run_name / stage / "checkpoint_latest.pt"
    metadata_path = checkpoint_path.with_name("model_metadata.json")
    warnings: list[str] = []
    errors: list[str] = []

    tokenizer_candidates = discover_tokenizer_candidates(artifact_root)
    tokenizer_status: TokenizerStatus = "present" if any(path.suffix == ".model" for path in tokenizer_candidates) else "missing"
    if tokenizer_status == "missing":
        warnings.append("Exact SentencePiece tokenizer artifact is not present; text prompt eval/generation is blocked.")

    exists = checkpoint_path.exists()
    size_bytes = checkpoint_path.stat().st_size if exists else None
    pointer = is_lfs_pointer(checkpoint_path) if exists else False
    sha = sha256_file(checkpoint_path) if exists and include_sha and not pointer else None

    checkpoint_data: dict[str, Any] = {}
    if not exists:
        errors.append("Checkpoint file is missing.")
    elif pointer:
        errors.append("Checkpoint file is still a Git LFS pointer.")
    elif inspect_tensors:
        try:
            checkpoint_data = inspect_checkpoint(checkpoint_path)
            errors.extend(checkpoint_data.get("errors", []))
        except Exception as exc:
            errors.append(f"Could not inspect checkpoint: {exc}")

    eval_report = latest_eval_report(repo_root, run_name, stage)
    eval_status: EvalStatus
    if eval_report:
        eval_status = "completed"
    elif errors:
        eval_status = "blocked"
    elif tokenizer_status == "missing":
        eval_status = "blocked"
    else:
        eval_status = "ready"

    return ModelArtifact(
        id=f"{run_name}/{stage}/checkpoint_latest",
        stream_id="transformer_systems",
        run_name=run_name,
        stage=stage,
        path=_relative(checkpoint_path, repo_root),
        exists=exists,
        size_bytes=size_bytes,
        sha256=sha,
        is_lfs_pointer=pointer,
        checkpoint_keys=checkpoint_data.get("checkpoint_keys", []),
        step=checkpoint_data.get("step"),
        model_cfg=checkpoint_data.get("model_cfg"),
        train_cfg=checkpoint_data.get("train_cfg"),
        stage_cfg=checkpoint_data.get("stage_cfg"),
        optimizer_state_present=bool(checkpoint_data.get("optimizer_state_present", False)),
        rng_state_present=bool(checkpoint_data.get("rng_state_present", False)),
        tokenizer_status=tokenizer_status,
        tokenizer_candidates=[_relative(path, repo_root) for path in tokenizer_candidates],
        eval_status=eval_status,
        eval_report_path=_relative(eval_report, repo_root) if eval_report else None,
        metadata=_load_metadata(metadata_path),
        warnings=warnings,
        errors=errors,
    )


def build_model_artifact_summary(
    repo_root: Path | str,
    *,
    inspect_tensors: bool = True,
    include_sha: bool = True,
) -> ModelArtifactSummary:
    repo_root = Path(repo_root).resolve()
    artifact_root = repo_root / "artifacts_transformer"
    artifacts = [
        summarize_base_checkpoint(
            repo_root,
            inspect_tensors=inspect_tensors,
            include_sha=include_sha,
        )
    ]
    warnings = [warning for artifact in artifacts for warning in artifact.warnings]
    return ModelArtifactSummary(
        generated_at=utc_now().isoformat(),
        artifact_root=_relative(artifact_root, repo_root),
        artifacts=artifacts,
        warnings=warnings,
        safety={
            "manual_checkpoint_import": True,
            "remote_job_control_disabled": True,
            "frontend_checkpoint_upload_disabled": True,
            "arbitrary_serving_disabled": True,
            "text_generation_requires_tokenizer": True,
            "mode": "local artifact inspection and bounded smoke tests only",
        },
    )


def summary_to_json(summary: ModelArtifactSummary) -> str:
    return json.dumps(summary.to_dict(), indent=2, sort_keys=True)
