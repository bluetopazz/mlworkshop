from __future__ import annotations

from pathlib import Path
from typing import Any

from .model_artifacts import build_model_artifact_summary


def build_registry(repo_root: Path | str) -> dict[str, Any]:
    repo_root = Path(repo_root).resolve()
    summary = build_model_artifact_summary(repo_root, inspect_tensors=False, include_sha=False)
    artifact = summary.artifacts[0]
    return {
        "active_model_id": artifact.id,
        "entries": [
            {
                "id": artifact.id,
                "status": "available",
                "checkpoint_path": artifact.path,
                "tokenizer_path": artifact.tokenizer_model_path,
                "config_path": artifact.config_bundle_path,
                "step": artifact.step,
                "server_compatible": bool(artifact.exists and artifact.tokenizer_status == "present"),
            },
            {
                "id": "future_sft",
                "status": "planned",
                "checkpoint_path": None,
                "tokenizer_path": artifact.tokenizer_model_path,
                "config_path": artifact.config_bundle_path,
                "step": None,
                "server_compatible": False,
            },
        ],
    }
