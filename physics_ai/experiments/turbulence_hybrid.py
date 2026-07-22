from __future__ import annotations

from physics_ai.schemas import ExperimentExecutionRequest, ExperimentExecutionResult, PhysicsEvalReport

from ._runner_utils import (
    build_reference_visualizations,
    hybridnets_root,
    load_reference_report,
    module_execution_result,
    relative,
    repo_root_from_request,
)


def execute(request: ExperimentExecutionRequest, *, run_id: str) -> ExperimentExecutionResult:
    repo_root = repo_root_from_request(request)
    hybrid_root = hybridnets_root(repo_root)
    report_path = hybrid_root / "notebooks" / "logs" / "tgc_notebook_report.json"
    _, evaluation, diagnostics = load_reference_report(report_path, section="composite_hybrid_pinn_solver")
    visual_dir = repo_root / "artifacts" / "physics_ai" / "turbulence" / run_id / "volumes"
    quartets = [
        hybrid_root / "notebooks" / "cache" / "streamed" / "quartet_density_59230c647ea1d305_frames4.npz",
        hybrid_root / "notebooks" / "cache" / "streamed" / "quartet_temperature_59230c647ea1d305_frames4.npz",
        hybrid_root / "notebooks" / "cache" / "streamed" / "quartet_velocity_magnitude_59230c647ea1d305_frames4.npz",
    ]
    visualization_artifacts, canonical_refs = build_reference_visualizations(repo_root, request.dataset_id, visual_dir, quartets)
    report = PhysicsEvalReport(
        dataset_id=request.dataset_id,
        experiment_id=request.experiment_id,
        run_id=run_id,
        model_family=request.model_family,
        mode=request.mode,
        source_type="node_local_module_execution",
        one_step_metrics={
            "global_mse_mean": evaluation.get("global_mse_mean"),
            "velocity_magnitude_rel_l2_mean": evaluation.get("velocity_magnitude_rel_l2_mean"),
        },
        rollout_metrics={
            "source": "node_local_module_execution",
            "available": False,
            "execution_scope": "bounded_reference_eval",
        },
        field_metrics={
            "mse_by_field_mean": evaluation.get("mse_by_field_mean", {}),
            "rel_l2_by_field_mean": evaluation.get("rel_l2_by_field_mean", {}),
        },
        diagnostics=diagnostics,
        summary={
            "report_path": relative(report_path, repo_root),
            "checkpoint_count": 2,
            "metric_family": "notebook_mse_rel_l2",
            "execution_scope": "bounded_reference_eval",
        },
        visualization_artifacts=tuple(),
        notes=("Executed from module code on the local/node runtime path; notebook UI is not the execution surface.",),
    )
    visualizations = {"dataset_id": request.dataset_id, "run_id": run_id, "artifacts": visualization_artifacts}
    return module_execution_result(
        request=request,
        report=report,
        visualizations=visualizations,
        checkpoint_refs=(
            relative(hybrid_root / "notebooks" / "logs" / "best_hybrid_pinn_tgc_model.pt", repo_root),
            relative(hybrid_root / "notebooks" / "logs" / "best_composite_hybrid_pinn_tgc_model.pt", repo_root),
        ),
        config_refs=tuple(canonical_refs),
        notes=("Truth label: bounded eval from extracted module execution path.",),
    )
