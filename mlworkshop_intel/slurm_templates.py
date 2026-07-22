from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class SlurmTemplate:
    id: str
    script_path: str
    category: str
    experiment_id: str | None = None


TEMPLATES = [
    SlurmTemplate("interactive-gpu-session", "", "interactive", "interactive-transformer-session"),
    SlurmTemplate("start-model-server", "scripts/start_model_server.slurm", "runtime", "transformer-model-server"),
    SlurmTemplate("start-physics-worker", "scripts/start_physics_worker.slurm", "runtime", "start-physics-server"),
    SlurmTemplate("run-eval-suite", "scripts/mlworkshop_eval_smoke.slurm", "evaluation", "transformer-eval-smoke"),
    SlurmTemplate("run-cloze-benchmark", "scripts/run_cloze_benchmark.slurm", "evaluation", "transformer-cloze-benchmark"),
    SlurmTemplate("run-sentence-benchmark", "scripts/run_sentence_benchmark.slurm", "evaluation", "transformer-sentence-benchmark"),
    SlurmTemplate("run-checkpoint-smoke", "scripts/run_checkpoint_smoke.slurm", "evaluation", "transformer-checkpoint-smoke"),
    SlurmTemplate("run-posttraining-placeholder", "scripts/posttrain_placeholder.slurm", "training", "transformer-posttraining-placeholder"),
    SlurmTemplate("run-training-placeholder", "scripts/training_placeholder.slurm", "training", "transformer-training-placeholder"),
    SlurmTemplate("run-turbulence-baseline", "scripts/run_turbulence_baseline.slurm", "training", "run-turbulence-baseline"),
    SlurmTemplate("run-turbulence-hybrid", "scripts/run_turbulence_hybrid.slurm", "training", "run-turbulence-hybrid"),
    SlurmTemplate("run-mhd-baseline", "scripts/run_mhd_baseline.slurm", "training", "run-mhd-baseline"),
    SlurmTemplate("run-mhd-hybrid", "scripts/run_mhd_hybrid.slurm", "training", "run-mhd-hybrid"),
    SlurmTemplate("run-well-fno-baseline", "scripts/start_physics_worker.slurm", "evaluation", None),
    SlurmTemplate("run-well-tfno-baseline", "scripts/start_physics_worker.slurm", "evaluation", None),
    SlurmTemplate("run-well-unet-baseline", "scripts/start_physics_worker.slurm", "evaluation", None),
]


def render_template(repo_root: Path | str, template_id: str) -> str:
    repo_root = Path(repo_root).resolve()
    template = next((item for item in TEMPLATES if item.id == template_id), None)
    if template is None:
        raise KeyError(template_id)
    if not template.script_path:
        raise ValueError(f"Template {template_id} does not have a script path.")
    path = repo_root / template.script_path
    return path.read_text(encoding="utf-8")
