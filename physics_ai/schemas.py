from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


PhysicsMode = Literal["baseline_classical", "physical_ai_hybrid", "well_baseline"]
ExecutionBackend = Literal["interactive_manual", "batch_slurm", "managed_worker", "persistent_service"]
PhysicsSourceType = Literal["node_local_module_execution", "reference_import", "published_benchmark_reference"]
PhysicsRunStatus = Literal[
    "queued",
    "preparing_artifacts",
    "running",
    "evaluating",
    "comparison_ready",
    "report_only",
    "failed",
    "stopped",
]


@dataclass(frozen=True)
class PhysicsDatasetSchema:
    dataset_id: str
    dimensionality: int
    spatial_resolution: tuple[int, ...]
    boundary_conditions: tuple[str, ...]
    scalar_fields: tuple[str, ...]
    vector_fields: tuple[str, ...]
    derived_fields: tuple[str, ...]
    constant_scalars: tuple[str, ...]
    grid_type: str
    n_files: int
    total_trajectories: int
    steps_per_trajectory: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PhysicsExperimentDefinition:
    id: str
    name: str
    dataset_id: str
    family: str
    mode: PhysicsMode
    launch_mode: Literal["batch_slurm", "managed_worker", "persistent_service"]
    worker_action: str
    template_id: str
    resource_profile: dict[str, Any]
    resource_presets: dict[str, dict[str, Any]]
    config_schema: dict[str, Any]
    artifact_root: str
    supports_comparison_ready: bool = False
    supports_volume_view: bool = False
    supports_rollout_curves: bool = False
    metric_family: str = "unknown"
    artifact_contract_version: str = "v1"
    notebook_path: str | None = None
    notes: str | None = None
    launch_modes: tuple[ExecutionBackend, ...] = ("managed_worker", "batch_slurm")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PhysicsVisualizationArtifact:
    field: str
    kind: Literal["slice_grid", "volume_points", "chart", "table"]
    label: str
    path: str
    source: str
    timestep_count: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExperimentArtifactContract:
    version: str
    required_files: tuple[str, ...]
    root: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExperimentExecutionRequest:
    experiment_id: str
    dataset_id: str
    model_family: str
    mode: PhysicsMode
    execution_backend: ExecutionBackend
    resource_preset: str
    resources: dict[str, Any]
    template_id: str
    worker_action: str
    repo_root: str
    launch_config: dict[str, Any]
    environment_name: str
    job_id: str | None = None
    session_id: str | None = None
    worker_id: str | None = None
    node: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExperimentExecutionResult:
    source_type: PhysicsSourceType
    source_truth_label: str
    artifact_contract: ExperimentArtifactContract
    report: "PhysicsEvalReport"
    visualizations: dict[str, Any]
    extras: dict[str, Any]
    checkpoint_refs: tuple[str, ...] = ()
    config_refs: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    supports_direct_comparison: bool = False
    comparison_readiness: Literal["comparison_ready", "report_only"] = "report_only"
    artifact_completeness: float = 0.0
    summary_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["report"] = self.report.to_dict()
        payload["artifact_contract"] = self.artifact_contract.to_dict()
        return payload


@dataclass(frozen=True)
class PhysicsEvalReport:
    dataset_id: str
    experiment_id: str
    run_id: str
    model_family: str
    mode: PhysicsMode
    source_type: PhysicsSourceType
    one_step_metrics: dict[str, Any]
    rollout_metrics: dict[str, Any]
    field_metrics: dict[str, Any]
    diagnostics: dict[str, Any]
    summary: dict[str, Any]
    visualization_artifacts: tuple[PhysicsVisualizationArtifact, ...]
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["visualization_artifacts"] = [item.to_dict() for item in self.visualization_artifacts]
        return payload


@dataclass(frozen=True)
class PhysicsRunManifest:
    run_id: str
    experiment_id: str
    dataset_id: str
    model_family: str
    mode: PhysicsMode
    status: PhysicsRunStatus
    launch_mode: Literal["batch_slurm", "managed_worker", "persistent_service"]
    execution_backend: ExecutionBackend
    source_type: PhysicsSourceType
    source_truth_label: str
    job_id: str | None
    session_id: str | None
    worker_id: str | None
    created_at: str
    updated_at: str
    comparison_readiness: Literal["comparison_ready", "report_only"]
    artifact_completeness: float
    supports_direct_comparison: bool
    metric_family: str
    hpc_resources: dict[str, Any]
    diagnostics_summary: dict[str, Any]
    launch_config: dict[str, Any]
    checkpoint_refs: tuple[str, ...]
    config_refs: tuple[str, ...]
    artifact_paths: dict[str, str]
    template_id: str | None = None
    node: str | None = None
    worker_url: str | None = None
    environment_name: str | None = None
    artifact_contract_version: str = "v1"
    execution_metadata: dict[str, Any] = field(default_factory=dict)
    logs: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    comparison_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
