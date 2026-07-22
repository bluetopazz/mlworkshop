from __future__ import annotations

import os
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
    tokenizer_model_path: str | None = None
    tokenizer_vocab_path: str | None = None
    tokenizer_metadata_path: str | None = None
    tokenizer_vocab_size: int | None = None
    tokenizer_special_tokens: dict[str, int] | None = None
    tokenizer_candidates: list[str] = field(default_factory=list)
    eval_status: EvalStatus = "unknown"
    eval_report_path: str | None = None
    config_bundle_path: str | None = None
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


def _json_dict(path: Path) -> dict[str, Any] | None:
    payload = _load_metadata(path)
    return payload if isinstance(payload, dict) else None


def _resolve_path(repo_root: Path, value: str | Path | None) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (repo_root / path).resolve()
    return path


def _first_path(repo_root: Path, values: list[str | Path | None]) -> Path | None:
    for value in values:
        resolved = _resolve_path(repo_root, value)
        if resolved is not None:
            return resolved
    return None


def _env_value(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def discover_tokenizer_candidates(artifact_root: Path) -> list[Path]:
    candidates: list[Path] = []
    for pattern in ("**/*.model", "**/*.vocab", "**/tokenizer_manifest.json", "**/*tokenizer*.json"):
        candidates.extend(path for path in artifact_root.glob(pattern) if path.is_file())
    return sorted(set(candidates))


def resolve_runtime_artifacts(repo_root: Path | str) -> dict[str, Any]:
    repo_root = Path(repo_root).resolve()
    artifact_root = repo_root / "artifacts_transformer"
    tokenizer_candidates = discover_tokenizer_candidates(artifact_root)
    discovered_model_candidates = [path for path in tokenizer_candidates if path.suffix == ".model"]
    discovered_vocab_candidates = [path for path in tokenizer_candidates if path.suffix == ".vocab"]
    token_manifest_path = _first_path(
        repo_root,
        [
            _env_value("TOKENIZER_METADATA_PATH", "MLWORKSHOP_TOKENIZER_METADATA_PATH"),
            "artifacts_transformer/manifests/token_manifest.json",
        ],
    )
    bundle_path = _first_path(
        repo_root,
        [
            _env_value("MODEL_BUNDLE_PATH", "MLWORKSHOP_MODEL_BUNDLE_PATH"),
            "artifacts_transformer/launch/dense_base_bundle.json",
        ],
    )
    token_manifest = _json_dict(token_manifest_path) if token_manifest_path is not None else None
    bundle = _json_dict(bundle_path) if bundle_path is not None else None
    token_manifest_tokenizer = token_manifest.get("tokenizer") if isinstance(token_manifest, dict) else None

    checkpoint_path = _first_path(
        repo_root,
        [
            _env_value("MODEL_CHECKPOINT_PATH", "MLWORKSHOP_MODEL_CHECKPOINT_PATH"),
            "artifacts_transformer/small_frontier_dense/base_pretrain/checkpoint_latest.pt",
        ],
    )
    tokenizer_model_path = _first_path(
        repo_root,
        [
            _env_value("TOKENIZER_MODEL_PATH", "MLWORKSHOP_TOKENIZER_MODEL_PATH"),
            token_manifest_tokenizer.get("model_path") if isinstance(token_manifest_tokenizer, dict) else None,
            "artifacts_transformer/tokenizer/spm_32000.model",
        ],
    )
    if tokenizer_model_path is not None and not tokenizer_model_path.exists() and len(discovered_model_candidates) == 1:
        tokenizer_model_path = discovered_model_candidates[0]
    tokenizer_vocab_path = _first_path(
        repo_root,
        [
            _env_value("TOKENIZER_VOCAB_PATH", "MLWORKSHOP_TOKENIZER_VOCAB_PATH"),
            str(Path(tokenizer_model_path).with_suffix(".vocab")) if tokenizer_model_path is not None else None,
            "artifacts_transformer/tokenizer/spm_32000.vocab",
        ],
    )
    if tokenizer_vocab_path is not None and not tokenizer_vocab_path.exists() and len(discovered_vocab_candidates) == 1:
        tokenizer_vocab_path = discovered_vocab_candidates[0]
    run_name = "small_frontier_dense"
    stage = "base_pretrain"
    if checkpoint_path is not None:
        try:
            rel_parts = checkpoint_path.relative_to(artifact_root).parts
            if len(rel_parts) >= 3:
                run_name = rel_parts[0]
                stage = rel_parts[1]
        except ValueError:
            pass

    tokenizer_special_tokens = None
    tokenizer_vocab_size = None
    if isinstance(token_manifest_tokenizer, dict):
        tokenizer_special_tokens = {
            key: int(token_manifest_tokenizer[key])
            for key in ("pad_id", "bos_id", "eos_id", "unk_id")
            if isinstance(token_manifest_tokenizer.get(key), int)
        } or None
        if isinstance(token_manifest_tokenizer.get("vocab_size"), int):
            tokenizer_vocab_size = int(token_manifest_tokenizer["vocab_size"])

    return {
        "repo_root": repo_root,
        "artifact_root": artifact_root,
        "run_name": run_name,
        "stage": stage,
        "checkpoint_path": checkpoint_path,
        "tokenizer_model_path": tokenizer_model_path,
        "tokenizer_vocab_path": tokenizer_vocab_path,
        "tokenizer_metadata_path": token_manifest_path,
        "config_bundle_path": bundle_path,
        "tokenizer_manifest": token_manifest,
        "bundle": bundle,
        "tokenizer_vocab_size": tokenizer_vocab_size,
        "tokenizer_special_tokens": tokenizer_special_tokens,
    }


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
    runtime = resolve_runtime_artifacts(repo_root)
    artifact_root = runtime["artifact_root"]
    run_name = runtime["run_name"]
    stage = runtime["stage"]
    checkpoint_path = runtime["checkpoint_path"]
    if checkpoint_path is None:
        checkpoint_path = artifact_root / run_name / stage / "checkpoint_latest.pt"
    tokenizer_model_path = runtime["tokenizer_model_path"]
    tokenizer_vocab_path = runtime["tokenizer_vocab_path"]
    tokenizer_metadata_path = runtime["tokenizer_metadata_path"]
    config_bundle_path = runtime["config_bundle_path"]
    metadata_path = checkpoint_path.with_name("model_metadata.json")
    warnings: list[str] = []
    errors: list[str] = []

    tokenizer_candidates = discover_tokenizer_candidates(artifact_root)
    tokenizer_status: TokenizerStatus = "present" if tokenizer_model_path is not None and tokenizer_model_path.exists() else "missing"
    if tokenizer_status == "missing":
        warnings.append("Exact SentencePiece tokenizer artifact is not present at the resolved path; text prompt eval/generation is blocked.")
    if tokenizer_vocab_path is not None and not tokenizer_vocab_path.exists():
        warnings.append("Tokenizer vocab file is missing at the resolved path.")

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
    elif not inspect_tensors:
        eval_status = "not_run"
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
        tokenizer_model_path=_relative(tokenizer_model_path, repo_root) if tokenizer_model_path is not None else None,
        tokenizer_vocab_path=_relative(tokenizer_vocab_path, repo_root) if tokenizer_vocab_path is not None else None,
        tokenizer_metadata_path=_relative(tokenizer_metadata_path, repo_root) if tokenizer_metadata_path is not None else None,
        tokenizer_vocab_size=runtime["tokenizer_vocab_size"],
        tokenizer_special_tokens=runtime["tokenizer_special_tokens"],
        tokenizer_candidates=[_relative(path, repo_root) for path in tokenizer_candidates],
        eval_status=eval_status,
        eval_report_path=_relative(eval_report, repo_root) if eval_report else None,
        config_bundle_path=_relative(config_bundle_path, repo_root) if config_bundle_path is not None else None,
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
