from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from physics_ai.datasets.mhd import get_mhd_dataset_schema
from physics_ai.datasets.turbulence import get_turbulence_dataset_schema
from physics_ai.schemas import PhysicsDatasetSchema, PhysicsExperimentDefinition


EXTERNAL_WELL_BENCHMARKS = {
    "MHD_64": {
        "fno": {"test_vrmse": 0.3605, "rollout_6_12": 1.24, "rollout_13_30": 1.61},
        "tfno": {"test_vrmse": 0.3561, "rollout_6_12": 1.25, "rollout_13_30": 1.81},
        "unet": {"test_vrmse": 0.1798, "rollout_6_12": 1.65, "rollout_13_30": 4.66},
        "cnext_unet": {"test_vrmse": 0.1633, "rollout_6_12": 1.30, "rollout_13_30": 2.23},
    },
    "turbulence_gravity_cooling": {
        "fno": {"test_vrmse": 0.2429, "rollout_6_12": 3.55, "rollout_13_30": 5.63},
        "tfno": {"test_vrmse": 0.2673, "rollout_6_12": 4.49, "rollout_13_30": 6.95},
        "unet": {"test_vrmse": 0.6753, "rollout_6_12": 7.14, "rollout_13_30": 4.15},
        "cnext_unet": {"test_vrmse": 0.2096, "rollout_6_12": 1.30, "rollout_13_30": 2.09},
    },
}


def list_physics_datasets(repo_root: Path | str) -> list[dict[str, object]]:
    repo_root = Path(repo_root)
    datasets: tuple[PhysicsDatasetSchema, ...] = (
        get_turbulence_dataset_schema(repo_root),
        get_mhd_dataset_schema(repo_root),
    )
    return [dataset.to_dict() for dataset in datasets]


def _resource_profile(gpu_count: int, memory_gb: int, cpus: int, time_limit: str) -> dict[str, object]:
    return {
        "gpu_count": gpu_count,
        "memory_gb": memory_gb,
        "cpus": cpus,
        "time_limit": time_limit,
        "environment": "torch-gpu",
    }


def _resource_presets(default_gpu_count: int, default_memory_gb: int, default_cpus: int, default_time_limit: str) -> dict[str, dict[str, object]]:
    return {
        "quick_debug": _resource_profile(1, min(default_memory_gb, 16), max(2, min(default_cpus, 4)), "00:20:00"),
        "research_standard": _resource_profile(default_gpu_count, default_memory_gb, default_cpus, default_time_limit),
        "heavy_training": _resource_profile(max(default_gpu_count, 2), max(default_memory_gb, 32), max(default_cpus, 8), "12:00:00"),
        "multi_gpu": _resource_profile(max(default_gpu_count, 2), max(default_memory_gb, 48), max(default_cpus, 12), "16:00:00"),
    }


def list_physics_experiments() -> list[dict[str, object]]:
    definitions = [
        PhysicsExperimentDefinition(
            id="start-physics-server",
            name="Physics Control Service",
            dataset_id="multi",
            family="physics_runtime",
            mode="baseline_classical",
            launch_mode="persistent_service",
            launch_modes=("persistent_service", "managed_worker", "batch_slurm"),
            worker_action="serve-physics-ai",
            template_id="start-physics-worker",
            resource_profile=_resource_profile(1, 24, 4, "08:00:00"),
            resource_presets=_resource_presets(1, 24, 4, "08:00:00"),
            config_schema={"type": "object", "properties": {"port": {"type": "integer"}}},
            artifact_root="artifacts/runtime",
            supports_comparison_ready=False,
            supports_volume_view=False,
            supports_rollout_curves=False,
            metric_family="runtime",
            artifact_contract_version="v3-node-local",
            notebook_path=None,
            notes="Persistent FastAPI service for bounded physics experiment orchestration on the compute-node environment.",
        ),
        PhysicsExperimentDefinition(
            id="run-turbulence-baseline",
            name="Turbulence Baseline Forecaster",
            dataset_id="turbulence_gravity_cooling",
            family="notebook_classical",
            mode="baseline_classical",
            launch_mode="managed_worker",
            launch_modes=("managed_worker", "batch_slurm"),
            worker_action="run-turbulence-baseline",
            template_id="run-turbulence-baseline",
            resource_profile=_resource_profile(1, 24, 4, "01:00:00"),
            resource_presets=_resource_presets(1, 24, 4, "01:00:00"),
            config_schema={"type": "object", "properties": {}},
            artifact_root="artifacts/physics_ai/turbulence",
            supports_comparison_ready=False,
            supports_volume_view=True,
            supports_rollout_curves=False,
            metric_family="notebook_mse_rel_l2",
            artifact_contract_version="v3-node-local",
            notebook_path="turbulence.ipynb",
            notes="Module-backed bounded evaluation path executed from Physics-AI code, not from the notebook host.",
        ),
        PhysicsExperimentDefinition(
            id="run-turbulence-hybrid",
            name="Turbulence Physical-AI Hybrid",
            dataset_id="turbulence_gravity_cooling",
            family="physics_ai_hybrid",
            mode="physical_ai_hybrid",
            launch_mode="managed_worker",
            launch_modes=("managed_worker", "batch_slurm"),
            worker_action="run-turbulence-hybrid",
            template_id="run-turbulence-hybrid",
            resource_profile=_resource_profile(1, 24, 4, "01:00:00"),
            resource_presets=_resource_presets(1, 24, 4, "01:00:00"),
            config_schema={"type": "object", "properties": {}},
            artifact_root="artifacts/physics_ai/turbulence",
            supports_comparison_ready=False,
            supports_volume_view=True,
            supports_rollout_curves=False,
            metric_family="notebook_mse_rel_l2",
            artifact_contract_version="v3-node-local",
            notebook_path="turbulence.ipynb",
            notes="Module-backed bounded evaluation path executed from Physics-AI code, not from the notebook host.",
        ),
        PhysicsExperimentDefinition(
            id="run-mhd-baseline",
            name="MHD Baseline Forecaster",
            dataset_id="MHD_64",
            family="notebook_classical",
            mode="baseline_classical",
            launch_mode="managed_worker",
            launch_modes=("managed_worker", "batch_slurm"),
            worker_action="run-mhd-baseline",
            template_id="run-mhd-baseline",
            resource_profile=_resource_profile(1, 24, 4, "01:00:00"),
            resource_presets=_resource_presets(1, 24, 4, "01:00:00"),
            config_schema={"type": "object", "properties": {}},
            artifact_root="artifacts/physics_ai/mhd",
            supports_comparison_ready=False,
            supports_volume_view=True,
            supports_rollout_curves=False,
            metric_family="notebook_mse_rel_l2",
            artifact_contract_version="v3-node-local",
            notebook_path="MHD_64.ipynb",
            notes="Module-backed bounded evaluation path executed from Physics-AI code, not from the notebook host.",
        ),
        PhysicsExperimentDefinition(
            id="run-mhd-hybrid",
            name="MHD Physical-AI Hybrid",
            dataset_id="MHD_64",
            family="physics_ai_hybrid",
            mode="physical_ai_hybrid",
            launch_mode="managed_worker",
            launch_modes=("managed_worker", "batch_slurm"),
            worker_action="run-mhd-hybrid",
            template_id="run-mhd-hybrid",
            resource_profile=_resource_profile(1, 24, 4, "01:00:00"),
            resource_presets=_resource_presets(1, 24, 4, "01:00:00"),
            config_schema={"type": "object", "properties": {}},
            artifact_root="artifacts/physics_ai/mhd",
            supports_comparison_ready=False,
            supports_volume_view=True,
            supports_rollout_curves=False,
            metric_family="notebook_mse_rel_l2",
            artifact_contract_version="v3-node-local",
            notebook_path="MHD_64.ipynb",
            notes="Module-backed bounded evaluation path executed from Physics-AI code, not from the notebook host.",
        ),
    ]
    for dataset_id in ("MHD_64", "turbulence_gravity_cooling"):
        for baseline_id, label in (
            ("fno", "FNO"),
            ("tfno", "TFNO"),
            ("unet", "U-Net"),
            ("cnext_unet", "ConvNext U-Net"),
        ):
            definitions.append(
                PhysicsExperimentDefinition(
                    id=f"run-{dataset_id.lower().replace('_', '-')}-{baseline_id}",
                    name=f"{dataset_id} {label} Published Baseline",
                    dataset_id=dataset_id,
                    family="external_well_baseline",
                    mode="well_baseline",
                    launch_mode="managed_worker",
                    worker_action=f"import-{dataset_id}-{baseline_id}",
                    template_id=f"run-well-{baseline_id if baseline_id != 'cnext_unet' else 'unet'}-baseline",
                    resource_profile=_resource_profile(1, 16, 2, "00:20:00"),
                    resource_presets=_resource_presets(1, 16, 2, "00:20:00"),
                    config_schema={"type": "object", "properties": {}},
                    artifact_root=f"artifacts/physics_ai/{'mhd' if dataset_id == 'MHD_64' else 'turbulence'}",
                    supports_comparison_ready=False,
                    supports_volume_view=False,
                    supports_rollout_curves=True,
                    metric_family="published_vrmse",
                    artifact_contract_version="v2",
                    notebook_path=None,
                    notes="Imported from published The Well benchmark tables; metric family is VRMSE, not notebook MSE.",
                )
            )
    return [asdict(definition) for definition in definitions]


def get_physics_experiment(experiment_id: str) -> dict[str, object] | None:
    return next((item for item in list_physics_experiments() if item["id"] == experiment_id), None)
