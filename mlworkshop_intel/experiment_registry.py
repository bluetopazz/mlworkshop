from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal


LaunchMode = Literal["interactive_manual", "batch_slurm", "managed_worker", "persistent_service"]


@dataclass(frozen=True)
class ExperimentDefinition:
    id: str
    name: str
    domain: str
    type: str
    launch_modes: tuple[LaunchMode, ...]
    template_ids: tuple[str, ...]
    frontend_page: str
    related_notebook: str | None
    artifacts: tuple[str, ...]
    worker_action: str | None = None
    notes: str | None = None


EXPERIMENTS: tuple[ExperimentDefinition, ...] = (
    ExperimentDefinition(
        id="interactive-transformer-session",
        name="Interactive Transformer Session",
        domain="transformer",
        type="interactive_session",
        launch_modes=("interactive_manual",),
        template_ids=("interactive-gpu-session",),
        frontend_page="/hpc",
        related_notebook="posttrain_eval.ipynb",
        artifacts=(),
        notes="Manual `srun --pty` shell for bounded interactive GPU work.",
    ),
    ExperimentDefinition(
        id="transformer-model-server",
        name="Transformer Model Server",
        domain="transformer",
        type="runtime",
        launch_modes=("managed_worker", "persistent_service", "batch_slurm"),
        template_ids=("start-model-server",),
        frontend_page="/transformer",
        related_notebook="posttrain_eval.ipynb",
        artifacts=("artifacts/runtime/runtime_state.json", "artifacts/runtime/server_url.txt"),
        worker_action="serve-model-eval",
        notes="Persistent GPU-backed inference harness.",
    ),
    ExperimentDefinition(
        id="transformer-eval-smoke",
        name="Transformer Eval Smoke Suite",
        domain="transformer",
        type="evaluation",
        launch_modes=("batch_slurm",),
        template_ids=("run-eval-suite",),
        frontend_page="/transformer",
        related_notebook="posttrain_eval.ipynb",
        artifacts=("artifacts/eval_runs/latest_smoke_eval.json",),
    ),
    ExperimentDefinition(
        id="transformer-cloze-benchmark",
        name="Transformer Cloze Benchmark",
        domain="transformer",
        type="evaluation",
        launch_modes=("batch_slurm",),
        template_ids=("run-cloze-benchmark",),
        frontend_page="/transformer",
        related_notebook="posttrain_eval.ipynb",
        artifacts=("artifacts/eval_runs/cloze/",),
    ),
    ExperimentDefinition(
        id="transformer-sentence-benchmark",
        name="Transformer Sentence Benchmark",
        domain="transformer",
        type="evaluation",
        launch_modes=("batch_slurm",),
        template_ids=("run-sentence-benchmark",),
        frontend_page="/transformer",
        related_notebook="posttrain_eval.ipynb",
        artifacts=("artifacts/eval_runs/sentence_suite/",),
    ),
    ExperimentDefinition(
        id="transformer-checkpoint-smoke",
        name="Transformer Checkpoint Smoke Test",
        domain="transformer",
        type="evaluation",
        launch_modes=("batch_slurm",),
        template_ids=("run-checkpoint-smoke",),
        frontend_page="/transformer",
        related_notebook="posttrain_eval.ipynb",
        artifacts=("logs/checkpoint_smoke-<jobid>.out",),
    ),
    ExperimentDefinition(
        id="transformer-posttraining-placeholder",
        name="Transformer Post-Training Placeholder",
        domain="transformer",
        type="training_placeholder",
        launch_modes=("batch_slurm",),
        template_ids=("run-posttraining-placeholder",),
        frontend_page="/transformer",
        related_notebook="posttrain_eval.ipynb",
        artifacts=("artifacts/training_runs/posttrain_placeholder_<jobid>.json",),
    ),
    ExperimentDefinition(
        id="transformer-training-placeholder",
        name="Transformer Training Placeholder",
        domain="transformer",
        type="training_placeholder",
        launch_modes=("batch_slurm",),
        template_ids=("run-training-placeholder",),
        frontend_page="/transformer",
        related_notebook="transformer.ipynb",
        artifacts=("artifacts/training_runs/training_placeholder_<jobid>.json",),
    ),
    ExperimentDefinition(
        id="start-physics-server",
        name="Physics Control Service",
        domain="physics_ai",
        type="runtime",
        launch_modes=("persistent_service", "managed_worker", "batch_slurm"),
        template_ids=("start-physics-worker",),
        frontend_page="/physics-ai",
        related_notebook=None,
        artifacts=("artifacts/runtime/physics_runtime_state.json",),
        worker_action="serve-physics-ai",
        notes="Persistent bounded control service for approved physics experiment runs.",
    ),
    ExperimentDefinition(
        id="run-turbulence-baseline",
        name="Turbulence Baseline Forecaster",
        domain="physics_ai",
        type="experiment",
        launch_modes=("managed_worker", "batch_slurm"),
        template_ids=("run-turbulence-baseline",),
        frontend_page="/physics-ai",
        related_notebook="turbulence.ipynb",
        artifacts=("artifacts/physics_ai/turbulence/",),
        worker_action="run-turbulence-baseline",
        notes="Module-backed node-local execution path with a bounded artifact contract.",
    ),
    ExperimentDefinition(
        id="run-turbulence-hybrid",
        name="Turbulence Physical-AI Hybrid",
        domain="physics_ai",
        type="experiment",
        launch_modes=("managed_worker", "batch_slurm"),
        template_ids=("run-turbulence-hybrid",),
        frontend_page="/physics-ai",
        related_notebook="turbulence.ipynb",
        artifacts=("artifacts/physics_ai/turbulence/",),
        worker_action="run-turbulence-hybrid",
        notes="Module-backed node-local execution path with a bounded artifact contract.",
    ),
    ExperimentDefinition(
        id="run-mhd-baseline",
        name="MHD Baseline Forecaster",
        domain="physics_ai",
        type="experiment",
        launch_modes=("managed_worker", "batch_slurm"),
        template_ids=("run-mhd-baseline",),
        frontend_page="/physics-ai",
        related_notebook="MHD_64.ipynb",
        artifacts=("artifacts/physics_ai/mhd/",),
        worker_action="run-mhd-baseline",
        notes="Module-backed node-local execution path with a bounded artifact contract.",
    ),
    ExperimentDefinition(
        id="run-mhd-hybrid",
        name="MHD Physical-AI Hybrid",
        domain="physics_ai",
        type="experiment",
        launch_modes=("managed_worker", "batch_slurm"),
        template_ids=("run-mhd-hybrid",),
        frontend_page="/physics-ai",
        related_notebook="MHD_64.ipynb",
        artifacts=("artifacts/physics_ai/mhd/",),
        worker_action="run-mhd-hybrid",
        notes="Module-backed node-local execution path with a bounded artifact contract.",
    ),
    ExperimentDefinition(
        id="run-mhd-64-fno",
        name="MHD FNO Published Baseline",
        domain="physics_ai",
        type="benchmark_reference",
        launch_modes=("managed_worker", "batch_slurm"),
        template_ids=("run-well-fno-baseline",),
        frontend_page="/physics-ai",
        related_notebook=None,
        artifacts=("artifacts/physics_ai/mhd/",),
        worker_action="import-MHD_64-fno",
    ),
    ExperimentDefinition(
        id="run-mhd-64-tfno",
        name="MHD TFNO Published Baseline",
        domain="physics_ai",
        type="benchmark_reference",
        launch_modes=("managed_worker", "batch_slurm"),
        template_ids=("run-well-tfno-baseline",),
        frontend_page="/physics-ai",
        related_notebook=None,
        artifacts=("artifacts/physics_ai/mhd/",),
        worker_action="import-MHD_64-tfno",
    ),
    ExperimentDefinition(
        id="run-mhd-64-unet",
        name="MHD U-Net Published Baseline",
        domain="physics_ai",
        type="benchmark_reference",
        launch_modes=("managed_worker", "batch_slurm"),
        template_ids=("run-well-unet-baseline",),
        frontend_page="/physics-ai",
        related_notebook=None,
        artifacts=("artifacts/physics_ai/mhd/",),
        worker_action="import-MHD_64-unet",
    ),
    ExperimentDefinition(
        id="run-mhd-64-cnext_unet",
        name="MHD ConvNext U-Net Published Baseline",
        domain="physics_ai",
        type="benchmark_reference",
        launch_modes=("managed_worker", "batch_slurm"),
        template_ids=("run-well-unet-baseline",),
        frontend_page="/physics-ai",
        related_notebook=None,
        artifacts=("artifacts/physics_ai/mhd/",),
        worker_action="import-MHD_64-cnext_unet",
    ),
    ExperimentDefinition(
        id="run-turbulence-gravity-cooling-fno",
        name="Turbulence FNO Published Baseline",
        domain="physics_ai",
        type="benchmark_reference",
        launch_modes=("managed_worker", "batch_slurm"),
        template_ids=("run-well-fno-baseline",),
        frontend_page="/physics-ai",
        related_notebook=None,
        artifacts=("artifacts/physics_ai/turbulence/",),
        worker_action="import-turbulence_gravity_cooling-fno",
    ),
    ExperimentDefinition(
        id="run-turbulence-gravity-cooling-tfno",
        name="Turbulence TFNO Published Baseline",
        domain="physics_ai",
        type="benchmark_reference",
        launch_modes=("managed_worker", "batch_slurm"),
        template_ids=("run-well-tfno-baseline",),
        frontend_page="/physics-ai",
        related_notebook=None,
        artifacts=("artifacts/physics_ai/turbulence/",),
        worker_action="import-turbulence_gravity_cooling-tfno",
    ),
    ExperimentDefinition(
        id="run-turbulence-gravity-cooling-unet",
        name="Turbulence U-Net Published Baseline",
        domain="physics_ai",
        type="benchmark_reference",
        launch_modes=("managed_worker", "batch_slurm"),
        template_ids=("run-well-unet-baseline",),
        frontend_page="/physics-ai",
        related_notebook=None,
        artifacts=("artifacts/physics_ai/turbulence/",),
        worker_action="import-turbulence_gravity_cooling-unet",
    ),
    ExperimentDefinition(
        id="run-turbulence-gravity-cooling-cnext_unet",
        name="Turbulence ConvNext U-Net Published Baseline",
        domain="physics_ai",
        type="benchmark_reference",
        launch_modes=("managed_worker", "batch_slurm"),
        template_ids=("run-well-unet-baseline",),
        frontend_page="/physics-ai",
        related_notebook=None,
        artifacts=("artifacts/physics_ai/turbulence/",),
        worker_action="import-turbulence_gravity_cooling-cnext_unet",
    ),
)


def list_experiments() -> list[dict[str, object]]:
    return [asdict(experiment) for experiment in EXPERIMENTS]


def get_experiment(experiment_id: str) -> dict[str, object] | None:
    experiment = next((item for item in EXPERIMENTS if item.id == experiment_id), None)
    return asdict(experiment) if experiment else None


def template_to_experiment_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for experiment in EXPERIMENTS:
        for template_id in experiment.template_ids:
            mapping[template_id] = experiment.id
    return mapping
