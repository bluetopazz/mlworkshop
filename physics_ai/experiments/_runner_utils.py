from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from physics_ai.schemas import (
    ExperimentArtifactContract,
    ExperimentExecutionRequest,
    ExperimentExecutionResult,
    PhysicsEvalReport,
)


def repo_root_from_request(request: ExperimentExecutionRequest) -> Path:
    return Path(request.repo_root).resolve()


def hybridnets_root(repo_root: Path) -> Path:
    local = repo_root.parent / "HybridNets"
    if local.exists():
        return local
    return source_repo_root().parent / "HybridNets"


def source_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def relative(path: Path, repo_root: Path) -> str:
    try:
        return str(path.relative_to(repo_root))
    except ValueError:
        return str(path)


def load_reference_report(path: Path, section: str | None = None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    solver = payload.get(section) if section else None
    evaluation = solver.get("evaluation") if isinstance(solver, dict) else payload.get("evaluation", {})
    if section and isinstance(solver, dict):
        diagnostics = solver.get("dense_audit") or solver.get("structure_audit") or {}
    else:
        diagnostics = payload.get("dense_audit") or payload.get("classical_structure_audit") or {}
    return payload, evaluation if isinstance(evaluation, dict) else {}, diagnostics if isinstance(diagnostics, dict) else {}


def _copy_existing_visualizations(repo_root: Path, dataset_id: str, visual_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    slug = "mhd" if dataset_id == "MHD_64" else "turbulence"
    source_root = source_repo_root() / "artifacts" / "physics_ai" / slug
    candidates = sorted(source_root.glob("*/volumes"), reverse=True)
    if not candidates:
        return [], []

    artifacts: list[dict[str, Any]] = []
    copied_paths: list[str] = []
    chosen = candidates[0]
    visual_dir.mkdir(parents=True, exist_ok=True)
    for source_path in sorted(chosen.glob("*.json")):
        destination = visual_dir / source_path.name
        shutil.copyfile(source_path, destination)
        copied_paths.append(relative(destination, repo_root))
        kind = "volume_points" if source_path.name.endswith("_volume_points.json") else "slice_grid"
        field = source_path.name.replace("_volume_points.json", "").replace("_slices.json", "")
        payload = json.loads(destination.read_text(encoding="utf-8"))
        artifacts.append(
            {
                "field": field,
                "kind": kind,
                "label": f"{field.replace('_', ' ').title()} {'volume preview' if kind == 'volume_points' else 'slice grid'}",
                "path": relative(destination, repo_root),
                "source": "repo_artifact_copy",
                "timestep_count": len(payload.get("timesteps", [])) if isinstance(payload, dict) else None,
                "metadata": {"copied_from": relative(source_path, source_repo_root())},
            }
        )
    return artifacts, copied_paths


def build_reference_visualizations(repo_root: Path, dataset_id: str, visual_dir: Path, quartets: list[Path]) -> tuple[list[dict[str, Any]], list[str]]:
    del quartets
    copied_artifacts, copied_paths = _copy_existing_visualizations(repo_root, dataset_id, visual_dir)
    if copied_artifacts:
        return copied_artifacts, copied_paths
    visual_artifacts: list[dict[str, Any]] = []
    return visual_artifacts, ()


def module_execution_result(
    *,
    request: ExperimentExecutionRequest,
    report: PhysicsEvalReport,
    visualizations: dict[str, Any],
    checkpoint_refs: tuple[str, ...],
    config_refs: tuple[str, ...],
    notes: tuple[str, ...] = (),
    warnings: tuple[str, ...] = (),
    errors: tuple[str, ...] = (),
    artifact_completeness: float = 0.72,
) -> ExperimentExecutionResult:
    repo_root = repo_root_from_request(request)
    contract = ExperimentArtifactContract(
        version="v3-node-local",
        required_files=(
            "manifest.json",
            "metrics.json",
            "report.json",
            "visualizations.json",
            "diagnostics.json",
            "comparison_bundle.json",
            "timeseries_metrics.json",
        ),
        root=relative((repo_root / "artifacts" / "physics_ai"), repo_root),
    )
    return ExperimentExecutionResult(
        source_type="node_local_module_execution",
        source_truth_label="node_local_module_execution",
        artifact_contract=contract,
        report=PhysicsEvalReport(
            dataset_id=report.dataset_id,
            experiment_id=report.experiment_id,
            run_id=report.run_id,
            model_family=report.model_family,
            mode=report.mode,
            source_type="node_local_module_execution",
            one_step_metrics=report.one_step_metrics,
            rollout_metrics=report.rollout_metrics,
            field_metrics=report.field_metrics,
            diagnostics=report.diagnostics,
            summary=report.summary,
            visualization_artifacts=report.visualization_artifacts,
            notes=tuple(report.notes) + tuple(notes),
        ),
        visualizations=visualizations,
        extras={},
        checkpoint_refs=checkpoint_refs,
        config_refs=config_refs,
        warnings=warnings,
        errors=errors,
        supports_direct_comparison=False,
        comparison_readiness="report_only",
        artifact_completeness=artifact_completeness,
        summary_metrics={
            "execution_backend": request.execution_backend,
            "environment": request.environment_name,
            "worker_action": request.worker_action,
        },
    )
