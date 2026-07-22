from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..experiment_registry import list_experiments
from ..physics_registry import list_physics_datasets, list_physics_experiments
from ..slurm_templates import TEMPLATES


def _repo_root(repo_root: Path | str) -> Path:
    return Path(repo_root).resolve()


def _schema_source_root(repo_root: Path) -> Path:
    if (repo_root / "turbulence_gravity_cooling.yaml").exists() and (repo_root / "MHD_64.yaml").exists():
        return repo_root
    return Path(__file__).resolve().parents[2]


def state_space_root(repo_root: Path | str) -> Path:
    return _repo_root(repo_root) / "artifacts" / "state_space"


def build_sspm_decomposition() -> dict[str, dict[str, object]]:
    return {
        "transformer_eval": {
            "state_space_strength": "strong",
            "tensorizable": True,
            "gpu_accelerable": "strong",
            "storage_model": "jsonl_plus_tensor_artifacts",
            "recommended_transition_model": "batched_eval_reducer",
            "priority": "high",
        },
        "planning_eval": {
            "state_space_strength": "strong",
            "tensorizable": "partial",
            "gpu_accelerable": "likely",
            "storage_model": "jsonl_episode_traces",
            "recommended_transition_model": "policy_episode_trace",
            "priority": "high",
        },
        "hpc_orchestration": {
            "state_space_strength": "strong",
            "tensorizable": "reducer_form",
            "gpu_accelerable": "moderate",
            "storage_model": "indexed_job_session_tables",
            "recommended_transition_model": "event_reducer",
            "priority": "high",
        },
        "physics_rollouts": {
            "state_space_strength": "already_strong",
            "tensorizable": True,
            "gpu_accelerable": "strong",
            "storage_model": "npy_plus_manifest",
            "recommended_transition_model": "tensor_rollout",
            "priority": "high",
        },
        "physics_comparisons": {
            "state_space_strength": "strong",
            "tensorizable": True,
            "gpu_accelerable": "strong",
            "storage_model": "comparison_tensor_store",
            "recommended_transition_model": "comparison_reducer",
            "priority": "high",
        },
        "ledger": {
            "state_space_strength": "moderate",
            "tensorizable": "partial",
            "gpu_accelerable": "weak",
            "storage_model": "jsonl_or_duckdb_index",
            "recommended_transition_model": "append_only_event_log",
            "priority": "medium",
        },
        "research_notes": {
            "state_space_strength": "weak",
            "tensorizable": False,
            "gpu_accelerable": "none",
            "storage_model": "document_store",
            "recommended_transition_model": "append_only_notes",
            "priority": "low",
        },
        "ui_projections": {
            "state_space_strength": "moderate",
            "tensorizable": "partial",
            "gpu_accelerable": "low",
            "storage_model": "derived_selector_cache",
            "recommended_transition_model": "projection_selector",
            "priority": "medium",
        },
    }


def build_registry_artifact(repo_root: Path | str) -> dict[str, Any]:
    repo_root = _repo_root(repo_root)
    schema_root = _schema_source_root(repo_root)
    payload = {
        "generated_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "canonical_source": "python_state_space_registry",
        "domains": ["transformer", "physics_ai", "hpc", "ledger", "planning", "global"],
        "experiments": list_experiments(),
        "physics_experiments": list_physics_experiments(),
        "slurm_templates": [
            {
                "id": template.id,
                "script_path": template.script_path,
                "category": template.category,
                "experiment_id": template.experiment_id,
            }
            for template in TEMPLATES
        ],
        "physics_datasets": list_physics_datasets(schema_root),
        "model_slots": [
            {"id": "transformer-model-server", "domain": "transformer", "service": "model_eval"},
            {"id": "start-physics-server", "domain": "physics_ai", "service": "physics_ai"},
        ],
        "known_services": [
            {"id": "transformer-model-server", "domain": "transformer", "runtime_state_file": "artifacts/runtime/runtime_state.json"},
            {"id": "start-physics-server", "domain": "physics_ai", "runtime_state_file": "artifacts/runtime/physics_runtime_state.json"},
        ],
        "sspm_decomposition": build_sspm_decomposition(),
    }
    return payload


def write_registry_artifact(repo_root: Path | str) -> Path:
    repo_root = _repo_root(repo_root)
    root = state_space_root(repo_root)
    root.mkdir(parents=True, exist_ok=True)
    payload = build_registry_artifact(repo_root)
    path = root / "registry.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (root / "sspm_decomposition.json").write_text(json.dumps(payload["sspm_decomposition"], indent=2), encoding="utf-8")
    return path
