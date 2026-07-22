from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from mlworkshop_intel.physics_runtime import create_comparison, get_comparison, get_run, get_status_summary, launch_run, render_launch_config


app = FastAPI(title="ML Workshop Physics-AI Service", version="0.1.0")


class LaunchRequest(BaseModel):
    experiment_id: str
    resource_preset: str = "research_standard"
    experiment_mode: str | None = None
    resource_overrides: dict[str, object] | None = None


class ComparisonRequest(BaseModel):
    dataset_id: str
    primary_run_id: str
    secondary_run_id: str
    tertiary_run_id: str | None = None


def _run_experiment(experiment_id: str, request: LaunchRequest | None = None) -> dict[str, object]:
    resource_preset = request.resource_preset if request else "research_standard"
    resource_overrides = request.resource_overrides if request else None
    experiment_mode = request.experiment_mode if request else None
    return {
        "ok": True,
        "preview": render_launch_config(
            experiment_id,
            resource_preset=resource_preset,
            resource_overrides=resource_overrides,
            experiment_mode=experiment_mode,
            launch_mode="managed_worker",
        ),
        "result": launch_run(
            experiment_id,
            resource_preset=resource_preset,
            resource_overrides=resource_overrides,
            experiment_mode=experiment_mode,
            launch_mode="managed_worker",
        ),
    }


@app.get("/health")
def health() -> dict[str, object]:
    status = get_status_summary()
    return {"ok": True, "runtime": status["runtime"]}


@app.get("/status")
def status() -> dict[str, object]:
    return {"ok": True, "result": get_status_summary()}


@app.get("/experiments")
def experiments() -> dict[str, object]:
    return {"ok": True, "result": get_status_summary()["experiments"]}


@app.get("/runs")
def runs() -> dict[str, object]:
    return {"ok": True, "result": get_status_summary()["runs"]}


@app.get("/runs/{run_id}")
def run_detail(run_id: str) -> dict[str, object]:
    payload = get_run(run_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return {"ok": True, "result": payload}


@app.get("/runs/{run_id}/artifacts")
def run_artifacts(run_id: str) -> dict[str, object]:
    payload = get_run(run_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return {"ok": True, "result": payload["manifest"]["artifact_paths"]}


@app.get("/artifacts")
def artifacts() -> dict[str, object]:
    return {
        "ok": True,
        "result": {
            run["run_id"]: run.get("artifact_paths", {})
            for run in get_status_summary()["runs"]
        },
    }


@app.get("/runs/{run_id}/visualizations")
def run_visualizations(run_id: str) -> dict[str, object]:
    payload = get_run(run_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return {"ok": True, "result": payload["visualizations"]}


@app.post("/runs")
def create_run(request: LaunchRequest) -> dict[str, object]:
    return _run_experiment(request.experiment_id, request)


@app.post("/run-turbulence-baseline")
def run_turbulence_baseline(request: LaunchRequest | None = None) -> dict[str, object]:
    return _run_experiment("run-turbulence-baseline", request)


@app.post("/run-turbulence-hybrid")
def run_turbulence_hybrid(request: LaunchRequest | None = None) -> dict[str, object]:
    return _run_experiment("run-turbulence-hybrid", request)


@app.post("/run-mhd-baseline")
def run_mhd_baseline(request: LaunchRequest | None = None) -> dict[str, object]:
    return _run_experiment("run-mhd-baseline", request)


@app.post("/run-mhd-hybrid")
def run_mhd_hybrid(request: LaunchRequest | None = None) -> dict[str, object]:
    return _run_experiment("run-mhd-hybrid", request)


@app.post("/stop-run")
def stop_run() -> dict[str, object]:
    return {"ok": True, "result": {"stopped": False, "reason": "Cancellation is not implemented for bounded filesystem-only runs."}}


@app.post("/comparisons")
def create_comparison_route(request: ComparisonRequest) -> dict[str, object]:
    return {
        "ok": True,
        "result": create_comparison(
            request.dataset_id,
            request.primary_run_id,
            request.secondary_run_id,
            tertiary_run_id=request.tertiary_run_id,
        ),
    }


@app.get("/comparisons/{comparison_id}")
def comparison_detail(comparison_id: str) -> dict[str, object]:
    payload = get_comparison(comparison_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Comparison not found")
    return {"ok": True, "result": payload}
