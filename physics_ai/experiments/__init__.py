from __future__ import annotations

from typing import Callable

from physics_ai.schemas import ExperimentExecutionRequest, ExperimentExecutionResult

from .catalog import EXPERIMENT_FAMILIES
from . import mhd_baseline, mhd_hybrid, turbulence_baseline, turbulence_hybrid


ExperimentExecutor = Callable[[ExperimentExecutionRequest], ExperimentExecutionResult]


def execute_experiment(request: ExperimentExecutionRequest, *, run_id: str) -> ExperimentExecutionResult:
    executors = {
        "run-turbulence-baseline": turbulence_baseline.execute,
        "run-turbulence-hybrid": turbulence_hybrid.execute,
        "run-mhd-baseline": mhd_baseline.execute,
        "run-mhd-hybrid": mhd_hybrid.execute,
    }
    executor = executors.get(request.experiment_id)
    if executor is None:
        raise KeyError(f"Unsupported module-backed experiment: {request.experiment_id}")
    return executor(request, run_id=run_id)


__all__ = ["EXPERIMENT_FAMILIES", "execute_experiment"]
