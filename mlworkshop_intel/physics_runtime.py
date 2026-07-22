from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from physics_ai.experiments import execute_experiment
from physics_ai.datasets.well_base import load_quartet_visualization_source, read_canonical_sample, write_canonical_sample
from physics_ai.evaluators.visualization_summary import build_visualization_summary
from physics_ai.schemas import ExperimentExecutionRequest, PhysicsEvalReport, PhysicsRunManifest

from .physics_artifacts import comparisons_root, dataset_root, load_json, physics_root, run_root, utc_now, write_json, write_run_bundle
from .physics_registry import EXTERNAL_WELL_BENCHMARKS, get_physics_experiment, list_physics_datasets, list_physics_experiments


def _repo_root(repo_root: Path | str | None = None) -> Path:
    return Path(repo_root or Path(__file__).resolve().parents[1]).resolve()


def _runtime_state_path(repo_root: Path) -> Path:
    return repo_root / "artifacts" / "runtime" / "physics_runtime_state.json"


def _coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _relative(path: Path, repo_root: Path) -> str:
    try:
        return str(path.relative_to(repo_root))
    except ValueError:
        return str(path)


def _build_run_id(experiment_id: str) -> str:
    seed = f"{experiment_id}:{utc_now()}"
    return hashlib.sha1(seed.encode("utf-8")).hexdigest()[:16]


def write_runtime_state(repo_root: Path | str, *, status: str, active_run_id: str | None = None) -> dict[str, Any]:
    repo_root = _repo_root(repo_root)
    path = _runtime_state_path(repo_root)
    payload = {
        "status": status,
        "active_run_id": active_run_id,
        "updated_at": utc_now(),
        "node": os.environ.get("SLURMD_NODENAME") or os.environ.get("HOSTNAME") or "segfault",
        "url": os.environ.get("ML_WORKSHOP_PHYSICS_URL", "http://127.0.0.1:8031"),
        "service": "physics-ai",
        "environment": os.environ.get("CONDA_DEFAULT_ENV") or os.environ.get("VIRTUAL_ENV") or "torch-gpu",
        "job_id": os.environ.get("SLURM_JOB_ID"),
    }
    write_json(path, payload)
    return payload


def get_runtime_state(repo_root: Path | str | None = None) -> dict[str, Any]:
    repo_root = _repo_root(repo_root)
    path = _runtime_state_path(repo_root)
    if not path.exists():
        return write_runtime_state(repo_root, status="offline", active_run_id=None)
    return load_json(path)


def _write_canonical_cache(repo_root: Path, dataset_id: str, quartet_path: Path) -> str:
    sample = load_quartet_visualization_source(quartet_path, dataset_id=dataset_id)
    cache_dir = physics_root(repo_root) / "cache"
    cache_path = cache_dir / f"{dataset_id}_{sample.field}_canonical.json"
    write_canonical_sample(cache_path, sample)
    read_canonical_sample(cache_path)
    return _relative(cache_path, repo_root)


def _field_visualization_paths(visualizations: dict[str, Any]) -> dict[str, dict[str, str]]:
    mapping: dict[str, dict[str, str]] = {}
    for artifact in visualizations.get("artifacts", []):
        if not isinstance(artifact, dict):
            continue
        field = str(artifact.get("field", "unknown"))
        kind = str(artifact.get("kind", ""))
        path = artifact.get("path")
        if not isinstance(path, str):
            continue
        mapping.setdefault(field, {})[kind] = path
    return mapping


def _field_metric_value(report: dict[str, Any], dataset_id: str, field: str, metric_name: str = "rel_l2") -> float | None:
    field_metrics = report.get("field_metrics", {}) if isinstance(report.get("field_metrics"), dict) else {}
    bucket_name = "rel_l2_by_field_mean" if metric_name == "rel_l2" else "mse_by_field_mean"
    bucket = field_metrics.get(bucket_name, {}) if isinstance(field_metrics.get(bucket_name), dict) else {}
    if dataset_id == "turbulence_gravity_cooling":
        if field in {"density", "temperature", "pressure"}:
            return _coerce_float(bucket.get(field))
        if field == "velocity_magnitude":
            components = [_coerce_float(bucket.get(name)) for name in ("velocity_x", "velocity_y", "velocity_z")]
            values = [value for value in components if value is not None]
            return sum(values) / len(values) if values else None
    if dataset_id == "MHD_64":
        if field == "density":
            return _coerce_float(bucket.get("density"))
        if field == "velocity_magnitude":
            components = [_coerce_float(bucket.get(name)) for name in ("velocity_x", "velocity_y", "velocity_z")]
            values = [value for value in components if value is not None]
            return sum(values) / len(values) if values else None
        if field == "magnetic_magnitude":
            components = [_coerce_float(bucket.get(name)) for name in ("magnetic_field_x", "magnetic_field_y", "magnetic_field_z")]
            values = [value for value in components if value is not None]
            return sum(values) / len(values) if values else None
    return None


def _preferred_fields(dataset_id: str) -> list[str]:
    if dataset_id == "MHD_64":
        return ["density", "velocity_magnitude", "magnetic_magnitude", "divergence_proxy"]
    return ["density", "temperature", "pressure", "velocity_magnitude"]


def _field_visualization_ref(run_payload: dict[str, Any], field: str) -> dict[str, Any]:
    bundle = run_payload.get("comparison_bundle") or {}
    field_bundle = bundle.get("field_bundle", {}) if isinstance(bundle.get("field_bundle"), dict) else {}
    volume_bundle = bundle.get("volume_bundle", {}) if isinstance(bundle.get("volume_bundle"), dict) else {}
    field_payload = field_bundle.get(field) if isinstance(field_bundle.get(field), dict) else None
    volume_payload = volume_bundle.get(field) if isinstance(volume_bundle.get(field), dict) else None
    return {
        "field_bundle": field_payload,
        "volume_bundle": volume_payload,
    }


def _winner_from_runs(dataset_id: str, classical_run: dict[str, Any] | None, hybrid_run: dict[str, Any] | None, external_runs: list[dict[str, Any]]) -> dict[str, Any]:
    classical_mse = _coerce_float(classical_run.get("report", {}).get("one_step_metrics", {}).get("global_mse_mean")) if classical_run else None
    hybrid_mse = _coerce_float(hybrid_run.get("report", {}).get("one_step_metrics", {}).get("global_mse_mean")) if hybrid_run else None
    short_horizon_winner = "Unavailable"
    if classical_mse is not None or hybrid_mse is not None:
        short_horizon_winner = "Physics Hybrid" if hybrid_mse is not None and (classical_mse is None or hybrid_mse < classical_mse) else "Classical Baseline"

    best_external = None
    external_rollout_scores: list[tuple[float, str]] = []
    for payload in external_runs:
        rollout = payload.get("report", {}).get("rollout_metrics", {})
        score = _coerce_float(rollout.get("rollout_13_30"))
        if score is not None:
            external_rollout_scores.append((score, str(payload["manifest"].get("experiment_id", payload["manifest"].get("model_family", "external")))))
    if external_rollout_scores:
        best_external = min(external_rollout_scores, key=lambda item: item[0])[1]

    long_horizon_winner = best_external or short_horizon_winner
    caveats = []
    if not classical_run or not hybrid_run:
        caveats.append("Notebook-native baseline/hybrid pair is incomplete.")
    if best_external:
        caveats.append("Long-horizon winner is based on published VRMSE anchors, not aligned notebook tensors.")
    if classical_run and hybrid_run and not (classical_run["manifest"].get("supports_direct_comparison") and hybrid_run["manifest"].get("supports_direct_comparison")):
        caveats.append("Direct field-by-field prediction tensors are not available; winner summary is metric-level.")
    return {
        "short_horizon_winner": short_horizon_winner,
        "long_horizon_winner": long_horizon_winner,
        "caveats": caveats,
    }


def _build_dataset_comparison_summary(dataset_id: str, run_payloads: list[dict[str, Any]], comparison_id: str) -> dict[str, Any]:
    classical_run = next((payload for payload in run_payloads if payload["manifest"]["metric_family"] == "notebook_mse_rel_l2" and "baseline" in str(payload["manifest"]["mode"])), None)
    hybrid_run = next((payload for payload in run_payloads if payload["manifest"]["metric_family"] == "notebook_mse_rel_l2" and "hybrid" in str(payload["manifest"]["mode"])), None)
    external_runs = [payload for payload in run_payloads if payload["manifest"]["metric_family"] == "published_vrmse"]

    per_field_metrics: dict[str, Any] = {}
    best_field = None
    worst_field = None
    best_improvement = None
    worst_improvement = None
    for field in _preferred_fields(dataset_id):
        if field == "divergence_proxy":
            classical_value = _coerce_float(classical_run.get("report", {}).get("diagnostics", {}).get("abs_divergence_b_mean")) if classical_run else None
            hybrid_value = _coerce_float(hybrid_run.get("report", {}).get("diagnostics", {}).get("abs_divergence_b_mean")) if hybrid_run else None
        else:
            classical_value = _field_metric_value(classical_run.get("report", {}), dataset_id, field) if classical_run else None
            hybrid_value = _field_metric_value(hybrid_run.get("report", {}), dataset_id, field) if hybrid_run else None
        improvement_pct = None
        if classical_value not in (None, 0) and hybrid_value is not None:
            improvement_pct = ((classical_value - hybrid_value) / classical_value) * 100.0
            if best_improvement is None or improvement_pct > best_improvement[1]:
                best_improvement = (field, improvement_pct)
            if worst_improvement is None or improvement_pct < worst_improvement[1]:
                worst_improvement = (field, improvement_pct)
        per_field_metrics[field] = {
            "classical_rel_l2": classical_value,
            "physics_nn_rel_l2": hybrid_value,
            "improvement_pct": improvement_pct,
            "metric_family": "notebook_mse_rel_l2" if field != "divergence_proxy" else "diagnostic_scalar",
            "available": classical_value is not None or hybrid_value is not None,
        }
    best_field = best_improvement[0] if best_improvement else None
    worst_field = worst_improvement[0] if worst_improvement else None

    notebook_series = []
    published_reference_anchors = []
    for payload in run_payloads:
        series = payload.get("timeseries_metrics")
        if not isinstance(series, dict):
            continue
        if payload["manifest"]["metric_family"] == "published_vrmse":
            published_reference_anchors.append(series)
        else:
            notebook_series.append(series)

    diagnostics_payloads = [payload.get("diagnostics", {}) for payload in run_payloads if isinstance(payload.get("diagnostics"), dict)]
    failure_modes = []
    attention_items = []
    for diag in diagnostics_payloads:
        failure_modes.extend(str(item) for item in diag.get("failure_modes", []) if item)
        attention_items.extend(diag.get("attention_items", []))
    failure_modes = list(dict.fromkeys(failure_modes))

    winner_summary = _winner_from_runs(dataset_id, classical_run, hybrid_run, external_runs)
    trustworthiness = "moderate" if classical_run and hybrid_run and classical_run["manifest"].get("supports_direct_comparison") and hybrid_run["manifest"].get("supports_direct_comparison") else "guarded"

    ground_truth_refs = {}
    reference_run = classical_run or hybrid_run or (external_runs[0] if external_runs else None)
    if reference_run:
        for field in _preferred_fields(dataset_id):
            ref = _field_visualization_ref(reference_run, field)
            field_bundle = ref.get("field_bundle") or {}
            ground_truth_refs[field] = {
                "timesteps": field_bundle.get("timesteps", []),
                "available_timesteps": field_bundle.get("available_timesteps", []),
                "volume": (ref.get("volume_bundle") or {}).get("path"),
            }

    comparison_readiness = "comparison_ready" if classical_run and hybrid_run and classical_run["manifest"].get("supports_direct_comparison") and hybrid_run["manifest"].get("supports_direct_comparison") else "report_only"
    supports_direct = comparison_readiness == "comparison_ready"
    lightweight_runs = {}
    for payload in run_payloads:
        lightweight_runs[payload["manifest"]["run_id"]] = {
            "manifest": payload["manifest"],
            "comparison_bundle": payload.get("comparison_bundle"),
            "timeseries_metrics": payload.get("timeseries_metrics"),
            "diagnostics": payload.get("diagnostics"),
        }

    return {
        "comparison_id": comparison_id,
        "dataset": dataset_id,
        "dataset_id": dataset_id,
        "created_at": utc_now(),
        "comparison_readiness": comparison_readiness,
        "supports_direct_comparison": supports_direct,
        "included_runs": [payload["manifest"]["run_id"] for payload in run_payloads],
        "ground_truth_refs": ground_truth_refs,
        "classical_run": classical_run["manifest"] if classical_run else None,
        "physics_nn_run": hybrid_run["manifest"] if hybrid_run else None,
        "external_baseline_runs": [payload["manifest"] for payload in external_runs],
        "metric_family_notes": [
            "Notebook-native baseline and hybrid metrics are directly comparable at the report level.",
            "Published The Well baselines remain reference-only unless aligned prediction tensors are exported.",
            "Quartet visualizations are sampled by shared constants and are not guaranteed to be the same physical trajectory across frames.",
        ],
        "per_field_metrics": per_field_metrics,
        "rollout_metrics": {
            "notebook_series": notebook_series,
            "published_reference_anchors": published_reference_anchors,
            "direct_rollout_available": any(bool(item.get("available")) for item in notebook_series),
        },
        "diagnostic_summary": {
            "attention_items": attention_items,
            "trustworthiness": trustworthiness,
            "best_field": best_field,
            "worst_field": worst_field,
            "what_matters": {
                "did_physics_nn_beat_classical": winner_summary["short_horizon_winner"] == "Physics Hybrid" if classical_run and hybrid_run else None,
                "best_field": best_field,
                "worst_field": worst_field,
                "dominant_failure_mode": failure_modes[0] if failure_modes else "Aligned comparison export pending",
                "is_result_trustworthy": trustworthiness != "limited",
                "what_to_run_next": "Export aligned notebook prediction tensors for direct slice/error comparison." if not supports_direct else "Run bounded long-rollout comparison on the current best pair.",
            },
        },
        "winner_summary": winner_summary,
        "failure_modes": failure_modes or ["Aligned comparison export pending"],
        "visualization_refs": {
            "fields": ground_truth_refs,
            "classical_prediction_available": False,
            "physics_prediction_available": False,
            "difference_maps_available": False,
        },
        "available_fields": list(ground_truth_refs.keys()),
        "available_timesteps": sorted({step for field in ground_truth_refs.values() for step in field.get("available_timesteps", [])}),
        "metric_family_badges": [
            {
                "run_id": payload["manifest"]["run_id"],
                "metric_family": payload["manifest"]["metric_family"],
                "label": "Directly Comparable" if payload["manifest"]["metric_family"] == "notebook_mse_rel_l2" else "Reference Only",
            }
            for payload in run_payloads
        ],
        "runs": lightweight_runs,
        "timeseries": {
            "notebook_series": notebook_series,
            "published_reference_anchors": published_reference_anchors,
        },
        "diagnostics": {
            "short_horizon_winner": winner_summary["short_horizon_winner"],
            "long_horizon_winner": winner_summary["long_horizon_winner"],
            "failure_modes": failure_modes or ["Aligned comparison export pending"],
            "artifact_completeness": {payload["manifest"]["run_id"]: payload["manifest"].get("artifact_completeness", 0.0) for payload in run_payloads},
            "best_field": best_field,
            "worst_field": worst_field,
        },
        "notes": _comparison_notes(dataset_id, run_payloads) + winner_summary["caveats"],
    }


def _build_diagnostics(report: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    one_step = report.get("one_step_metrics", {}) if isinstance(report.get("one_step_metrics"), dict) else {}
    rollout = report.get("rollout_metrics", {}) if isinstance(report.get("rollout_metrics"), dict) else {}
    field_metrics = report.get("field_metrics", {}) if isinstance(report.get("field_metrics"), dict) else {}
    diag = report.get("diagnostics", {}) if isinstance(report.get("diagnostics"), dict) else {}

    attention_items: list[dict[str, str]] = []
    failure_modes: list[str] = []

    div_b = _coerce_float(diag.get("abs_divergence_b_mean"))
    if div_b is not None and div_b > 0.02:
        attention_items.append(
            {
                "severity": "warning",
                "message": f"Divergence instability is elevated (|div B| mean {div_b:.3f}).",
            }
        )
        failure_modes.append("Divergence instability")

    dense_iou = _coerce_float(diag.get("dense_region_iou_mean") or diag.get("structure_region_iou_mean"))
    if dense_iou is not None:
        attention_items.append(
            {
                "severity": "info" if dense_iou >= 0.6 else "warning",
                "message": f"Structure overlap proxy is {dense_iou:.2f}.",
            }
        )
        if dense_iou < 0.6:
            failure_modes.append("Structure preservation weakness")

    rollout_13_30 = _coerce_float(rollout.get("rollout_13_30"))
    if rollout_13_30 is not None:
        attention_items.append(
            {
                "severity": "warning" if rollout_13_30 > 3 else "info",
                "message": f"Published long-rollout reference is {rollout_13_30:.2f} on steps 13-30.",
            }
        )
        if rollout_13_30 > 3:
            failure_modes.append("Long-horizon degradation")

    improvement = _coerce_float(one_step.get("velocity_magnitude_rel_l2_mean"))
    if improvement is not None:
        attention_items.append(
            {
                "severity": "info",
                "message": f"Velocity relative L2 proxy is {improvement:.3f}.",
            }
        )

    rel_by_field = field_metrics.get("rel_l2_by_field_mean", {}) if isinstance(field_metrics.get("rel_l2_by_field_mean"), dict) else {}
    most_improved_field = None
    worst_field = None
    if rel_by_field:
        ordered = sorted(
            ((key, _coerce_float(value)) for key, value in rel_by_field.items()),
            key=lambda item: item[1] if item[1] is not None else 1e9,
        )
        most_improved_field = ordered[0][0]
        worst_field = ordered[-1][0]

    if not attention_items:
        attention_items.append({"severity": "info", "message": "No critical diagnostics were available in the imported artifact bundle."})

    metric_family = manifest.get("metric_family", "unknown")
    comparison_readiness = manifest.get("comparison_readiness", "report_only")
    confidence = "moderate" if comparison_readiness == "comparison_ready" else ("limited" if metric_family == "published_vrmse" else "guarded")

    return {
        "attention_items": attention_items,
        "failure_modes": failure_modes or ["Aligned slice export pending"],
        "most_improved_field": most_improved_field,
        "worst_field": worst_field,
        "confidence": confidence,
    }


def _build_timeseries_payload(report: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    rollout = report.get("rollout_metrics", {}) if isinstance(report.get("rollout_metrics"), dict) else {}
    if manifest.get("metric_family") == "published_vrmse":
        anchors = []
        for label, step in (("rollout_6_12", 12), ("rollout_13_30", 30)):
            value = _coerce_float(rollout.get(label))
            if value is not None:
                anchors.append({"step": step, "value": value, "label": label, "series": manifest.get("model_family")})
        return {
            "available": False,
            "metric_family": manifest.get("metric_family"),
            "series": [],
            "reference_anchors": anchors,
            "notes": ["Published baseline references do not include aligned per-timestep notebook trajectories in this repo."],
        }
    return {
        "available": False,
        "metric_family": manifest.get("metric_family"),
        "series": [],
        "reference_anchors": [],
        "notes": ["Aligned per-timestep prediction trajectories are not available on this host yet."],
    }


def _build_field_and_volume_bundles(repo_root: Path, run_dir: Path, visualizations: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    fields: dict[str, Any] = {}
    volumes: dict[str, Any] = {}
    for field, kinds in _field_visualization_paths(visualizations).items():
        slice_path = kinds.get("slice_grid")
        if slice_path:
            slice_payload = load_json(repo_root / slice_path)
            timesteps = slice_payload.get("timesteps", [])
            timestep_paths: list[str] = []
            field_dir = run_dir / "field_bundle" / field
            for index, grid in enumerate(timesteps):
                bundle = {
                    "dataset_id": slice_payload.get("dataset_id"),
                    "field": field,
                    "timestep": index,
                    "comparison_ready": False,
                    "available_sources": {
                        "ground_truth": grid is not None,
                        "classical_prediction": False,
                        "physics_prediction": False,
                        "difference_map": False,
                    },
                    "source_labels": {
                        "ground_truth": "Reference quartet",
                        "classical_prediction": None,
                        "physics_prediction": None,
                        "difference_map": None,
                    },
                    "ground_truth": grid,
                    "classical_prediction": None,
                    "physics_prediction": None,
                    "classical_error": None,
                    "physics_error": None,
                    "relative_improvement": None,
                    "meta": slice_payload.get("meta", {}),
                    "notes": ["Only reference field slices are currently available in this run bundle."],
                }
                out_path = field_dir / f"{index}.json"
                write_json(out_path, bundle)
                timestep_paths.append(_relative(out_path, repo_root))
            fields[field] = {
                "field": field,
                "available_timesteps": list(range(len(timestep_paths))),
                "timesteps": timestep_paths,
                "comparison_ready": False,
            }
        volume_path = kinds.get("volume_points")
        if volume_path:
            volume_payload = load_json(repo_root / volume_path)
            out_path = run_dir / "volume_bundle" / f"{field}.json"
            wrapped = {
                "dataset_id": volume_payload.get("dataset_id"),
                "field": field,
                "view_mode": "particles",
                "comparison_ready": False,
                "sources": {
                    "ground_truth": volume_payload,
                    "classical_prediction": None,
                    "physics_prediction": None,
                    "difference_overlay": None,
                },
                "notes": ["Only reference sparse volume points are currently available in this run bundle."],
            }
            write_json(out_path, wrapped)
            volumes[field] = {"path": _relative(out_path, repo_root), "view_mode": "particles", "comparison_ready": False}
    return fields, volumes


def _build_run_extras(repo_root: Path, manifest: dict[str, Any], report: dict[str, Any], visualizations: dict[str, Any]) -> dict[str, Any]:
    run_dir = run_root(repo_root, manifest["dataset_id"], manifest["run_id"])
    fields, volumes = _build_field_and_volume_bundles(repo_root, run_dir, visualizations)
    available_timesteps = sorted({step for field_payload in fields.values() for step in field_payload["available_timesteps"]})
    diagnostics = _build_diagnostics(report, manifest)
    return {
        "comparison_bundle": {
            "dataset_id": manifest["dataset_id"],
            "run_id": manifest["run_id"],
            "comparison_readiness": manifest["comparison_readiness"],
            "metric_family": manifest["metric_family"],
            "supports_direct_comparison": manifest["supports_direct_comparison"],
            "available_fields": sorted(fields.keys()),
            "available_timesteps": available_timesteps,
            "field_bundle": fields,
            "volume_bundle": volumes,
            "source_labels": {
                "ground_truth": "Reference quartet",
                "classical_prediction": None,
                "physics_prediction": None,
                "difference_map": None,
            },
            "notes": report.get("notes", []),
        },
        "timeseries_metrics": _build_timeseries_payload(report, manifest),
        "diagnostics": diagnostics,
    }


def _best_model_label(runs: list[dict[str, Any]]) -> str:
    notebook_runs = [run for run in runs if run.get("metric_family") == "notebook_mse_rel_l2"]
    if notebook_runs:
        ranked = []
        for run in notebook_runs:
            report = run.get("_report", {})
            one_step = report.get("one_step_metrics", {}) if isinstance(report, dict) else {}
            value = _coerce_float(one_step.get("global_mse_mean"))
            ranked.append((value if value is not None else 1e9, run))
        ranked.sort(key=lambda item: item[0])
        if ranked:
            return "Physics Hybrid" if "hybrid" in str(ranked[0][1].get("model_family", "")) else "Classical Baseline"
    published_runs = [run for run in runs if run.get("metric_family") == "published_vrmse"]
    if published_runs:
        ranked = []
        for run in published_runs:
            report = run.get("_report", {})
            one_step = report.get("one_step_metrics", {}) if isinstance(report, dict) else {}
            value = _coerce_float(one_step.get("test_vrmse"))
            ranked.append((value if value is not None else 1e9, run))
        ranked.sort(key=lambda item: item[0])
        if ranked:
            return str(ranked[0][1].get("model_family", "Published baseline")).replace("_", " ").title()
    return "Unavailable"


def _dataset_summary(dataset_id: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        return {
            "dataset_id": dataset_id,
            "best_model": "Unavailable",
            "relative_gain_vs_classical": None,
            "failure_mode": "No run artifacts available",
            "confidence": "limited",
            "last_run_at": None,
            "attention_items": [],
        }
    latest = max(runs, key=lambda item: item.get("updated_at", ""))
    diagnostics = latest.get("_diagnostics", {})
    notebook = [run for run in runs if run.get("metric_family") == "notebook_mse_rel_l2"]
    improvement = None
    classical = next((run for run in notebook if "classical" in str(run.get("mode"))), None)
    hybrid = next((run for run in notebook if "hybrid" in str(run.get("mode"))), None)
    if classical and hybrid:
        classical_metric = _coerce_float(classical.get("_report", {}).get("one_step_metrics", {}).get("global_mse_mean"))
        hybrid_metric = _coerce_float(hybrid.get("_report", {}).get("one_step_metrics", {}).get("global_mse_mean"))
        if classical_metric and hybrid_metric and classical_metric != 0:
            improvement = ((classical_metric - hybrid_metric) / classical_metric) * 100.0
    return {
        "dataset_id": dataset_id,
        "best_model": _best_model_label(runs),
        "relative_gain_vs_classical": improvement,
        "failure_mode": (diagnostics.get("failure_modes") or ["Aligned slice export pending"])[0],
        "confidence": diagnostics.get("confidence", "guarded"),
        "last_run_at": latest.get("updated_at"),
        "attention_items": diagnostics.get("attention_items", []),
    }


def _normalize_manifest(raw: dict[str, Any], report: dict[str, Any], experiment: dict[str, Any] | None) -> dict[str, Any]:
    metric_family = str(
        raw.get("metric_family")
        or report.get("summary", {}).get("metric_family")
        or (experiment.get("metric_family") if experiment else "unknown")
    )
    comparison_readiness = str(raw.get("comparison_readiness") or "report_only")
    diagnostics = _build_diagnostics(report, {**raw, "metric_family": metric_family, "comparison_readiness": comparison_readiness})
    normalized = {
        **raw,
        "status": raw.get("status") or ("report_only" if comparison_readiness == "report_only" else "comparison_ready"),
        "launch_mode": raw.get("launch_mode") or (experiment.get("launch_mode") if experiment else "managed_worker"),
        "execution_backend": raw.get("execution_backend") or raw.get("launch_mode") or (experiment.get("launch_mode") if experiment else "managed_worker"),
        "source_truth_label": raw.get("source_truth_label") or raw.get("source_type") or "reference_import",
        "comparison_readiness": comparison_readiness,
        "artifact_completeness": raw.get("artifact_completeness", 0.35 if metric_family == "published_vrmse" else 0.62),
        "supports_direct_comparison": bool(raw.get("supports_direct_comparison", comparison_readiness == "comparison_ready")),
        "metric_family": metric_family,
        "hpc_resources": raw.get("hpc_resources") or (experiment.get("resource_profile") if experiment else {}),
        "diagnostics_summary": raw.get("diagnostics_summary") or diagnostics,
        "launch_config": raw.get("launch_config") or {
            "dataset": raw.get("dataset_id"),
            "model_family": raw.get("model_family"),
            "experiment_mode": raw.get("mode"),
            "resource_preset": "research_standard",
        },
        "template_id": raw.get("template_id") or (experiment.get("template_id") if experiment else None),
        "node": raw.get("node"),
        "worker_url": raw.get("worker_url"),
        "environment_name": raw.get("environment_name") or raw.get("launch_config", {}).get("resources", {}).get("environment"),
        "artifact_contract_version": raw.get("artifact_contract_version") or (experiment.get("artifact_contract_version") if experiment else "v1"),
        "execution_metadata": raw.get("execution_metadata", {}),
        "logs": tuple(raw.get("logs", ())),
    }
    return normalized


def _upgrade_existing_run_bundle(repo_root: Path, manifest_path: Path) -> dict[str, Any]:
    manifest = load_json(manifest_path)
    run_dir = manifest_path.parent
    report = load_json(run_dir / "report.json")
    visualizations = load_json(run_dir / "visualizations.json")
    experiment = get_physics_experiment(manifest["experiment_id"])
    normalized = _normalize_manifest(manifest, report, experiment)
    extras = _build_run_extras(repo_root, normalized, report, visualizations)
    manifest_model = PhysicsRunManifest(
        run_id=normalized["run_id"],
        experiment_id=normalized["experiment_id"],
        dataset_id=normalized["dataset_id"],
        model_family=normalized["model_family"],
        mode=normalized["mode"],
        status=normalized["status"],
        launch_mode=normalized["launch_mode"],
        execution_backend=normalized["execution_backend"],
        source_type=normalized["source_type"],
        source_truth_label=normalized["source_truth_label"],
        job_id=normalized.get("job_id"),
        session_id=normalized.get("session_id"),
        worker_id=normalized.get("worker_id"),
        created_at=normalized["created_at"],
        updated_at=normalized["updated_at"],
        comparison_readiness=normalized["comparison_readiness"],
        artifact_completeness=float(normalized["artifact_completeness"]),
        supports_direct_comparison=bool(normalized["supports_direct_comparison"]),
        metric_family=normalized["metric_family"],
        hpc_resources=dict(normalized["hpc_resources"]),
        diagnostics_summary=dict(normalized["diagnostics_summary"]),
        launch_config=dict(normalized["launch_config"]),
        checkpoint_refs=tuple(normalized.get("checkpoint_refs", ())),
        config_refs=tuple(normalized.get("config_refs", ())),
        artifact_paths=dict(normalized.get("artifact_paths", {})),
        template_id=normalized.get("template_id"),
        node=normalized.get("node"),
        worker_url=normalized.get("worker_url"),
        environment_name=normalized.get("environment_name"),
        artifact_contract_version=str(normalized.get("artifact_contract_version", "v1")),
        execution_metadata=dict(normalized.get("execution_metadata", {})),
        logs=tuple(normalized.get("logs", ())),
        warnings=tuple(normalized.get("warnings", ())),
        errors=tuple(normalized.get("errors", ())),
        comparison_ids=tuple(normalized.get("comparison_ids", ())),
    )
    report_model = PhysicsEvalReport(
        dataset_id=report["dataset_id"],
        experiment_id=report["experiment_id"],
        run_id=report["run_id"],
        model_family=report["model_family"],
        mode=report["mode"],
        source_type=report["source_type"],
        one_step_metrics=dict(report.get("one_step_metrics", {})),
        rollout_metrics=dict(report.get("rollout_metrics", {})),
        field_metrics=dict(report.get("field_metrics", {})),
        diagnostics=dict(report.get("diagnostics", {})),
        summary=dict(report.get("summary", {})),
        visualization_artifacts=tuple(),
        notes=tuple(report.get("notes", ())),
    )
    paths = write_run_bundle(repo_root, manifest_model, report_model, visualizations, extras=extras)
    normalized["artifact_paths"] = {key: _relative(Path(value), repo_root) for key, value in paths.items()}
    write_json(manifest_path, normalized)
    return normalized


def _execution_request(repo_root: Path, experiment: dict[str, Any], launch_config: dict[str, Any], run_id: str) -> ExperimentExecutionRequest:
    state = get_runtime_state(repo_root)
    return ExperimentExecutionRequest(
        experiment_id=str(experiment["id"]),
        dataset_id=str(experiment["dataset_id"]),
        model_family=str(experiment["family"]),
        mode=experiment["mode"],
        execution_backend=launch_config["launch_mode"],
        resource_preset=str(launch_config["resource_preset"]),
        resources=dict(launch_config["resources"]),
        template_id=str(launch_config["template_id"]),
        worker_action=str(experiment.get("worker_action") or ""),
        repo_root=str(repo_root),
        launch_config=launch_config,
        environment_name=str(launch_config["resources"]["environment"]),
        job_id=str(os.environ.get("SLURM_JOB_ID")) if os.environ.get("SLURM_JOB_ID") else None,
        session_id=str(state.get("active_run_id")) if state.get("active_run_id") else f"physics-{launch_config['launch_mode']}",
        worker_id=f"physics-worker-{run_id}",
        node=str(os.environ.get("SLURMD_NODENAME") or os.environ.get("HOSTNAME") or state.get("node") or "segfault"),
    )


def _execute_module_run(repo_root: Path, experiment: dict[str, Any], launch_config: dict[str, Any]) -> dict[str, Any]:
    run_id = _build_run_id(experiment["id"])
    request = _execution_request(repo_root, experiment, launch_config, run_id)
    result = execute_experiment(request, run_id=run_id)
    report = result.report
    base_manifest = {
        "run_id": run_id,
        "experiment_id": experiment["id"],
        "dataset_id": experiment["dataset_id"],
        "model_family": str(experiment["family"]),
        "mode": experiment["mode"],
        "status": "report_only",
        "launch_mode": launch_config["launch_mode"],
        "execution_backend": request.execution_backend,
        "source_type": result.source_type,
        "source_truth_label": result.source_truth_label,
        "job_id": request.job_id,
        "session_id": request.session_id,
        "worker_id": request.worker_id,
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "comparison_readiness": result.comparison_readiness,
        "artifact_completeness": result.artifact_completeness,
        "supports_direct_comparison": result.supports_direct_comparison,
        "metric_family": report.summary.get("metric_family", "notebook_mse_rel_l2"),
        "hpc_resources": dict(launch_config["resources"]),
        "diagnostics_summary": {},
        "launch_config": launch_config,
        "checkpoint_refs": tuple(result.checkpoint_refs),
        "config_refs": tuple(result.config_refs),
        "artifact_paths": {},
        "template_id": launch_config["template_id"],
        "node": request.node,
        "worker_url": launch_config.get("worker_url"),
        "environment_name": request.environment_name,
        "artifact_contract_version": result.artifact_contract.version,
        "execution_metadata": {
            "worker_action": request.worker_action,
            "resource_preset": request.resource_preset,
            "artifact_contract_root": result.artifact_contract.root,
            "required_files": list(result.artifact_contract.required_files),
            "execution_scope": report.summary.get("execution_scope"),
        },
        "logs": tuple(launch_config.get("logs", ())),
        "warnings": tuple(result.warnings),
        "errors": tuple(result.errors),
        "comparison_ids": (),
    }
    diagnostics_summary = _build_diagnostics(report.to_dict(), base_manifest)
    base_manifest["diagnostics_summary"] = diagnostics_summary
    manifest = PhysicsRunManifest(**base_manifest)
    visual_payload = result.visualizations
    extras = {**_build_run_extras(repo_root, manifest.to_dict(), report.to_dict(), visual_payload), **result.extras}
    paths = write_run_bundle(repo_root, manifest, report, visual_payload, extras=extras)
    manifest_dict = {**manifest.to_dict(), "artifact_paths": {key: _relative(Path(value), repo_root) for key, value in paths.items()}}
    write_json(run_root(repo_root, experiment["dataset_id"], run_id) / "manifest.json", manifest_dict)
    return manifest_dict


def _import_published_baseline(repo_root: Path, experiment: dict[str, Any], launch_config: dict[str, Any]) -> dict[str, Any]:
    run_id = _build_run_id(experiment["id"])
    baseline_id = experiment["id"].split("-")[-1]
    if baseline_id == "cnext":
        baseline_id = "cnext_unet"
    benchmark_id = "unet" if baseline_id == "unet" else baseline_id
    if experiment["id"].endswith("cnext-unet"):
        benchmark_id = "cnext_unet"
    metrics = EXTERNAL_WELL_BENCHMARKS[experiment["dataset_id"]][benchmark_id]
    report = PhysicsEvalReport(
        dataset_id=experiment["dataset_id"],
        experiment_id=experiment["id"],
        run_id=run_id,
        model_family=str(experiment["family"]),
        mode=experiment["mode"],
        source_type="published_benchmark_reference",
        one_step_metrics={"test_vrmse": metrics["test_vrmse"]},
        rollout_metrics={"rollout_6_12": metrics["rollout_6_12"], "rollout_13_30": metrics["rollout_13_30"]},
        field_metrics={},
        diagnostics={},
        summary={"metric_family": "published_vrmse", "source": "The Well benchmark tables"},
        visualization_artifacts=tuple(),
        notes=("Published The Well benchmark reference. Not directly comparable to notebook MSE metrics.",),
    )
    base_manifest = {
        "run_id": run_id,
        "experiment_id": experiment["id"],
        "dataset_id": experiment["dataset_id"],
        "model_family": str(experiment["family"]),
        "mode": experiment["mode"],
        "status": "report_only",
        "launch_mode": launch_config["launch_mode"],
        "execution_backend": launch_config["launch_mode"],
        "source_type": "published_benchmark_reference",
        "source_truth_label": "published_benchmark_reference",
        "job_id": None,
        "session_id": "physics-benchmark-reference",
        "worker_id": f"physics-worker-{run_id}",
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "comparison_readiness": "report_only",
        "artifact_completeness": 0.3,
        "supports_direct_comparison": False,
        "metric_family": "published_vrmse",
        "hpc_resources": dict(launch_config["resources"]),
        "diagnostics_summary": {},
        "launch_config": launch_config,
        "checkpoint_refs": (),
        "config_refs": (),
        "artifact_paths": {},
        "template_id": launch_config["template_id"],
        "node": None,
        "worker_url": launch_config.get("worker_url"),
        "environment_name": str(launch_config["resources"]["environment"]),
        "artifact_contract_version": str(experiment.get("artifact_contract_version", "v1")),
        "execution_metadata": {"source": "published_benchmark_reference"},
        "logs": tuple(launch_config.get("logs", ())),
        "warnings": ("Published benchmark metric family differs from notebook metrics.",),
        "errors": (),
        "comparison_ids": (),
    }
    diagnostics_summary = _build_diagnostics(report.to_dict(), base_manifest)
    base_manifest["diagnostics_summary"] = diagnostics_summary
    manifest = PhysicsRunManifest(**base_manifest)
    visual_payload = {"dataset_id": experiment["dataset_id"], "run_id": run_id, "artifacts": []}
    extras = _build_run_extras(repo_root, manifest.to_dict(), report.to_dict(), visual_payload)
    paths = write_run_bundle(repo_root, manifest, report, visual_payload, extras=extras)
    manifest_dict = {**manifest.to_dict(), "artifact_paths": {key: _relative(Path(value), repo_root) for key, value in paths.items()}}
    write_json(run_root(repo_root, experiment["dataset_id"], run_id) / "manifest.json", manifest_dict)
    return manifest_dict


def render_launch_config(
    experiment_id: str,
    *,
    resource_preset: str = "research_standard",
    resource_overrides: dict[str, Any] | None = None,
    experiment_mode: str | None = None,
    launch_mode: str | None = None,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    repo_root = _repo_root(repo_root)
    experiment = get_physics_experiment(experiment_id)
    if experiment is None:
        raise KeyError(experiment_id)
    presets = experiment.get("resource_presets", {})
    preset = presets.get(resource_preset) or experiment.get("resource_profile", {})
    resources = {
        "gpu_count": int((resource_overrides or {}).get("gpu_count", preset.get("gpu_count", 1))),
        "cpus": int((resource_overrides or {}).get("cpus", preset.get("cpus", 4))),
        "memory_gb": int((resource_overrides or {}).get("memory_gb", preset.get("memory_gb", 24))),
        "time_limit": str((resource_overrides or {}).get("time_limit", preset.get("time_limit", "01:00:00"))),
        "priority_preset": str((resource_overrides or {}).get("priority_preset", resource_preset)),
        "environment": str((resource_overrides or {}).get("environment", preset.get("environment", "torch-gpu"))),
    }
    resolved_launch_mode = launch_mode or str(experiment.get("launch_mode", "managed_worker"))
    template_id = "start-physics-worker" if experiment["id"] == "start-physics-server" else str(experiment["template_id"])
    worker_url = get_runtime_state(repo_root).get("url") if resolved_launch_mode in {"managed_worker", "persistent_service"} else None
    logs = (
        ["artifacts/runtime/physics_runtime_state.json"]
        if resolved_launch_mode in {"managed_worker", "persistent_service"}
        else [f"logs/{experiment_id.replace('run-', '').replace('-', '_')}-%j.out"]
    )
    return {
        "experiment_id": experiment["id"],
        "dataset": experiment["dataset_id"],
        "model_family": experiment["family"],
        "experiment_mode": experiment_mode or experiment["mode"],
        "launch_mode": resolved_launch_mode,
        "resource_preset": resource_preset,
        "template_id": template_id,
        "worker_action": experiment.get("worker_action"),
        "artifact_contract_version": experiment.get("artifact_contract_version", "v1"),
        "resources": resources,
        "worker_url": worker_url,
        "logs": logs,
        "rendered_yaml": "\n".join(
            [
                f"dataset: {experiment['dataset_id']}",
                f"family: {experiment['family']}",
                f"mode: {experiment_mode or experiment['mode']}",
                f"launch_mode: {resolved_launch_mode}",
                f"gpus: {resources['gpu_count']}",
                f"cpus: {resources['cpus']}",
                f"memory_gb: {resources['memory_gb']}",
                f"time_limit: {resources['time_limit']}",
                f"environment: {resources['environment']}",
                f"priority_preset: {resources['priority_preset']}",
            ]
        ),
    }


def launch_run(
    experiment_id: str,
    *,
    resource_preset: str = "research_standard",
    resource_overrides: dict[str, Any] | None = None,
    experiment_mode: str | None = None,
    launch_mode: str | None = None,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    repo_root = _repo_root(repo_root)
    experiment = get_physics_experiment(experiment_id)
    if experiment is None:
        raise KeyError(experiment_id)
    launch_config = render_launch_config(
        experiment_id,
        resource_preset=resource_preset,
        resource_overrides=resource_overrides,
        experiment_mode=experiment_mode,
        launch_mode=launch_mode,
        repo_root=repo_root,
    )
    write_runtime_state(repo_root, status="preparing_artifacts", active_run_id=experiment_id)
    if experiment["mode"] == "well_baseline":
        manifest = _import_published_baseline(repo_root, experiment, launch_config)
    else:
        manifest = _execute_module_run(repo_root, experiment, launch_config)
    write_runtime_state(repo_root, status="idle", active_run_id=manifest["run_id"])
    return manifest


def list_runs(repo_root: Path | str | None = None) -> list[dict[str, Any]]:
    repo_root = _repo_root(repo_root)
    roots = [dataset_root(repo_root, "MHD_64"), dataset_root(repo_root, "turbulence_gravity_cooling")]
    manifests: list[dict[str, Any]] = []
    for root in roots:
        if not root.exists():
            continue
        for manifest_path in root.glob("*/manifest.json"):
            manifest = _upgrade_existing_run_bundle(repo_root, manifest_path)
            manifests.append(manifest)
    manifests.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
    return manifests


def get_run(run_id: str, *, repo_root: Path | str | None = None) -> dict[str, Any] | None:
    repo_root = _repo_root(repo_root)
    for manifest in list_runs(repo_root):
        if manifest["run_id"] == run_id:
            run_dir = run_root(repo_root, manifest["dataset_id"], run_id)
            report = load_json(run_dir / "report.json")
            return {
                "manifest": manifest,
                "report": report,
                "metrics": load_json(run_dir / "metrics.json"),
                "visualizations": load_json(run_dir / "visualizations.json"),
                "comparison_bundle": load_json(run_dir / "comparison_bundle.json") if (run_dir / "comparison_bundle.json").exists() else None,
                "timeseries_metrics": load_json(run_dir / "timeseries_metrics.json") if (run_dir / "timeseries_metrics.json").exists() else None,
                "diagnostics": load_json(run_dir / "diagnostics.json") if (run_dir / "diagnostics.json").exists() else None,
            }
    return None


def _comparison_notes(dataset_id: str, run_payloads: list[dict[str, Any]]) -> list[str]:
    notes = [
        "Notebook-native metrics and published benchmark metrics remain visually separated.",
        "Direct slice-to-slice source comparison is unavailable until aligned prediction tensors are exported.",
    ]
    if dataset_id == "MHD_64":
        notes.append("Pay attention to divergence-related diagnostics before trusting short-horizon wins.")
    if dataset_id == "turbulence_gravity_cooling":
        notes.append("Dense-structure overlap is a useful proxy but not a substitute for rollout truth.")
    if any(payload["manifest"].get("comparison_readiness") == "comparison_ready" for payload in run_payloads):
        notes.append("At least one run includes comparison-ready aligned artifacts.")
    return notes


def create_comparison(
    dataset_id: str,
    primary_run_id: str,
    secondary_run_id: str,
    *,
    tertiary_run_id: str | None = None,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    repo_root = _repo_root(repo_root)
    run_payloads = [payload for payload in (get_run(primary_run_id, repo_root=repo_root), get_run(secondary_run_id, repo_root=repo_root), get_run(tertiary_run_id, repo_root=repo_root) if tertiary_run_id else None) if payload is not None]
    comparison_id = hashlib.sha1(f"{dataset_id}:{primary_run_id}:{secondary_run_id}:{tertiary_run_id}".encode("utf-8")).hexdigest()[:16]

    available_fields = sorted(
        {
            field
            for payload in run_payloads
            for field in ((payload.get("comparison_bundle") or {}).get("available_fields") or [])
        }
    )
    available_timesteps = sorted(
        {
            timestep
            for payload in run_payloads
            for timestep in ((payload.get("comparison_bundle") or {}).get("available_timesteps") or [])
        }
    )

    notebook_runs = [payload for payload in run_payloads if payload["manifest"]["metric_family"] == "notebook_mse_rel_l2"]
    published_runs = [payload for payload in run_payloads if payload["manifest"]["metric_family"] == "published_vrmse"]
    diagnostics = {
        "short_horizon_winner": _best_model_label([dict(payload["manifest"], _report=payload["report"]) for payload in notebook_runs]) if notebook_runs else "Unavailable",
        "long_horizon_winner": _best_model_label([dict(payload["manifest"], _report=payload["report"]) for payload in published_runs]) if published_runs else "Unavailable",
        "failure_modes": list(
            {
                failure
                for payload in run_payloads
                for failure in ((payload.get("diagnostics") or {}).get("failure_modes") or [])
            }
        ),
        "artifact_completeness": {
            payload["manifest"]["run_id"]: payload["manifest"].get("artifact_completeness", 0.0)
            for payload in run_payloads
        },
    }

    payload = _build_dataset_comparison_summary(dataset_id, run_payloads, comparison_id)
    payload["available_fields"] = available_fields or payload.get("available_fields", [])
    payload["available_timesteps"] = available_timesteps or payload.get("available_timesteps", [])
    payload["diagnostics"] = {**payload.get("diagnostics", {}), **diagnostics}
    write_json(comparisons_root(repo_root) / f"{comparison_id}.json", payload)
    write_json(comparisons_root(repo_root) / f"{dataset_id}_latest.json", payload)
    return payload


def get_comparison(comparison_id: str, *, repo_root: Path | str | None = None) -> dict[str, Any] | None:
    repo_root = _repo_root(repo_root)
    path = comparisons_root(repo_root) / f"{comparison_id}.json"
    if not path.exists():
        return None
    return load_json(path)


def list_comparisons(repo_root: Path | str | None = None) -> list[dict[str, Any]]:
    repo_root = _repo_root(repo_root)
    root = comparisons_root(repo_root)
    if not root.exists():
        return []
    latest_files = list(root.glob("*_latest.json"))
    paths = latest_files if latest_files else list(root.glob("*.json"))
    items = []
    for path in paths:
        if path.name == "physics_ai_data_audit.json":
            continue
        items.append(load_json(path))
    items.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    deduped: list[dict[str, Any]] = []
    seen_datasets: set[str] = set()
    seen_ids: set[str] = set()
    for item in items:
        comparison_id = str(item.get("comparison_id", ""))
        dataset_id = str(item.get("dataset_id") or item.get("dataset") or "")
        if comparison_id and comparison_id not in seen_ids:
            if dataset_id and dataset_id not in seen_datasets:
                deduped.append(item)
                seen_datasets.add(dataset_id)
                seen_ids.add(comparison_id)
            elif not dataset_id:
                deduped.append(item)
                seen_ids.add(comparison_id)
    return deduped


def audit_physics_data(repo_root: Path | str | None = None) -> dict[str, Any]:
    repo_root = _repo_root(repo_root)
    runs = list_runs(repo_root)
    comparisons = list_comparisons(repo_root)
    run_payloads = [payload for payload in (get_run(run["run_id"], repo_root=repo_root) for run in runs) if payload is not None]

    runs_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for payload in run_payloads:
        runs_by_dataset[payload["manifest"]["dataset_id"]].append(payload)

    run_entries = []
    for payload in run_payloads:
        manifest = payload["manifest"]
        comparison_bundle = payload.get("comparison_bundle") or {}
        field_bundle = comparison_bundle.get("field_bundle", {}) if isinstance(comparison_bundle.get("field_bundle"), dict) else {}
        prediction_fields = []
        for field_name, field_data in field_bundle.items():
            if not isinstance(field_data, dict):
                continue
            timesteps = field_data.get("timesteps", [])
            first_step = load_json(repo_root / timesteps[0]) if timesteps else {}
            if first_step.get("available_sources", {}).get("classical_prediction") or first_step.get("available_sources", {}).get("physics_prediction"):
                prediction_fields.append(field_name)
        run_entries.append(
            {
                "run_id": manifest["run_id"],
                "dataset_id": manifest["dataset_id"],
                "experiment_id": manifest["experiment_id"],
                "model_family": manifest["model_family"],
                "mode": manifest["mode"],
                "source_type": manifest["source_type"],
                "is_real_executed_run": manifest["source_type"] == "node_local_module_execution",
                "is_imported_metadata": manifest["source_type"] == "published_benchmark_reference",
                "has_metrics": bool(payload.get("metrics")),
                "has_visualization_artifacts": bool(payload.get("visualizations", {}).get("artifacts")),
                "has_comparison_bundle": payload.get("comparison_bundle") is not None,
                "has_timeseries_metrics": payload.get("timeseries_metrics") is not None,
                "has_diagnostics": payload.get("diagnostics") is not None,
                "comparison_readiness": manifest["comparison_readiness"],
                "prediction_fields_available": prediction_fields,
                "empty_reasons": [] if prediction_fields else ["No aligned classical/hybrid prediction tensors were exported into this run bundle."],
                "artifact_paths": manifest.get("artifact_paths", {}),
            }
        )

    comparison_entries = []
    for comparison in comparisons:
        comparison_entries.append(
            {
                "comparison_id": comparison.get("comparison_id"),
                "dataset_id": comparison.get("dataset_id") or comparison.get("dataset"),
                "comparison_readiness": comparison.get("comparison_readiness"),
                "included_runs": comparison.get("included_runs") or list((comparison.get("runs") or {}).keys()),
                "has_ground_truth_refs": bool(comparison.get("ground_truth_refs") or comparison.get("visualization_refs")),
                "has_direct_prediction_refs": bool((comparison.get("visualization_refs") or {}).get("classical_prediction_available")) or bool((comparison.get("visualization_refs") or {}).get("physics_prediction_available")),
                "missing_reasons": [] if comparison.get("supports_direct_comparison") else ["Comparison summary exists, but direct prediction slices are unavailable."],
            }
        )

    frontend_panel_status = {
        "comparison_room": {
            "ground_truth_panel": "populated",
            "classical_panel": "empty_due_to_missing_prediction_artifacts",
            "physics_nn_panel": "empty_due_to_missing_prediction_artifacts",
            "difference_panel": "empty_due_to_missing_prediction_artifacts",
            "metric_summary": "populated_from_report_metrics",
            "rollout_chart": "partially_populated_from_published_reference_anchors",
        },
        "visualization_room": {
            "ground_truth_volume": "populated",
            "classical_volume": "empty_due_to_missing_prediction_artifacts",
            "physics_volume": "empty_due_to_missing_prediction_artifacts",
            "difference_overlay": "empty_due_to_missing_prediction_artifacts",
            "camera_behavior": "frontend_plumbing_issue_orbits_need_reset_and_bounded_zoom",
        },
        "reports_room": {
            "run_reports": "populated",
            "comparison_reports": "partially_populated",
            "provenance": "populated",
        },
    }

    required_minimum = {}
    for dataset_id, payloads in runs_by_dataset.items():
        required_minimum[dataset_id] = {
            "classical_baseline": any("baseline" in str(payload["manifest"]["mode"]) and payload["manifest"]["metric_family"] == "notebook_mse_rel_l2" for payload in payloads),
            "physics_hybrid": any("hybrid" in str(payload["manifest"]["mode"]) and payload["manifest"]["metric_family"] == "notebook_mse_rel_l2" for payload in payloads),
            "external_well_baseline": any(payload["manifest"]["metric_family"] == "published_vrmse" for payload in payloads),
        }

    payload = {
        "generated_at": utc_now(),
        "questions": {
            "which_runs_exist": [entry["run_id"] for entry in run_entries],
            "which_runs_are_real_executed_runs": [entry["run_id"] for entry in run_entries if entry["is_real_executed_run"]],
            "which_runs_are_imported_metadata": [entry["run_id"] for entry in run_entries if entry["is_imported_metadata"]],
            "which_runs_have_metrics": [entry["run_id"] for entry in run_entries if entry["has_metrics"]],
            "which_runs_have_visualization_artifacts": [entry["run_id"] for entry in run_entries if entry["has_visualization_artifacts"]],
            "which_comparisons_exist": [entry["comparison_id"] for entry in comparison_entries],
            "which_comparisons_are_missing_direct_prediction_panels": [entry["comparison_id"] for entry in comparison_entries if not entry["has_direct_prediction_refs"]],
        },
        "runs": run_entries,
        "comparisons": comparison_entries,
        "required_minimum_presence": required_minimum,
        "frontend_panel_status": frontend_panel_status,
        "summary": {
            "empty_because_data_missing": [
                "Comparison classical/physics/difference slice panels",
                "Visualization classical/physics/difference 3D panels",
                "Notebook rollout curves",
            ],
            "empty_because_frontend_plumbing_broken": [
                "Visualization camera reset / bounded zoom controls were missing before this pass",
            ],
            "notes": [
                "Current ML Workshop Physics-AI runs are produced either by module-backed node-local execution or by published benchmark references.",
                "Published benchmark references remain truthfully labeled and are not presented as executed training jobs.",
                "The major scientific gap is missing exported prediction tensors, not missing report metrics.",
            ],
        },
    }
    write_json(physics_root(repo_root) / "physics_ai_data_audit.json", payload)
    return payload


def bootstrap_reference_runs(repo_root: Path | str | None = None) -> None:
    repo_root = _repo_root(repo_root)
    if list_runs(repo_root):
        return
    baseline_ids = [
        "run-turbulence-baseline",
        "run-turbulence-hybrid",
        "run-mhd-baseline",
        "run-mhd-hybrid",
        "run-turbulence-gravity-cooling-cnext_unet",
        "run-mhd-64-cnext_unet",
    ]
    run_ids = [launch_run(item, repo_root=repo_root)["run_id"] for item in baseline_ids]
    turbulence_runs = [run_id for run_id in run_ids if get_run(run_id, repo_root=repo_root)["manifest"]["dataset_id"] == "turbulence_gravity_cooling"]
    mhd_runs = [run_id for run_id in run_ids if get_run(run_id, repo_root=repo_root)["manifest"]["dataset_id"] == "MHD_64"]
    create_comparison("turbulence_gravity_cooling", turbulence_runs[0], turbulence_runs[1], tertiary_run_id=turbulence_runs[2], repo_root=repo_root)
    create_comparison("MHD_64", mhd_runs[0], mhd_runs[1], tertiary_run_id=mhd_runs[2], repo_root=repo_root)


def ensure_latest_comparisons(repo_root: Path | str | None = None) -> None:
    repo_root = _repo_root(repo_root)
    runs = list_runs(repo_root)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        grouped[run["dataset_id"]].append(run)
    for dataset_id, dataset_runs in grouped.items():
        notebook_runs = [run for run in dataset_runs if run["metric_family"] == "notebook_mse_rel_l2"]
        external_runs = [run for run in dataset_runs if run["metric_family"] == "published_vrmse"]
        classical = next((run for run in notebook_runs if "baseline" in str(run["mode"])), None)
        hybrid = next((run for run in notebook_runs if "hybrid" in str(run["mode"])), None)
        tertiary = external_runs[0] if external_runs else None
        if classical and hybrid:
            create_comparison(dataset_id, classical["run_id"], hybrid["run_id"], tertiary_run_id=tertiary["run_id"] if tertiary else None, repo_root=repo_root)


def get_status_summary(repo_root: Path | str | None = None) -> dict[str, Any]:
    repo_root = _repo_root(repo_root)
    bootstrap_reference_runs(repo_root)
    ensure_latest_comparisons(repo_root)
    audit_physics_data(repo_root)
    runs = list_runs(repo_root)
    run_details = []
    for run in runs:
        detail = get_run(run["run_id"], repo_root=repo_root)
        if detail is not None:
            run_details.append(detail)
    latest_by_dataset: dict[str, dict[str, Any]] = {}
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for detail in run_details:
        dataset_id = detail["manifest"]["dataset_id"]
        latest_by_dataset.setdefault(dataset_id, detail["manifest"])
        by_dataset.setdefault(dataset_id, []).append(
            {
                **detail["manifest"],
                "_report": detail["report"],
                "_diagnostics": detail.get("diagnostics", {}),
            }
        )
    dataset_summaries = {dataset_id: _dataset_summary(dataset_id, dataset_runs) for dataset_id, dataset_runs in by_dataset.items()}
    attention_items = [item for summary in dataset_summaries.values() for item in summary.get("attention_items", [])]
    counts_by_status: dict[str, int] = {}
    for run in runs:
        counts_by_status[run["status"]] = counts_by_status.get(run["status"], 0) + 1
    current = runs[0] if runs else None
    return {
        "generated_at": utc_now(),
        "runtime": {
            **get_runtime_state(repo_root),
            "counts_by_status": counts_by_status,
            "current_experiment": {
                "dataset": current["dataset_id"] if current else None,
                "model_family": current["model_family"] if current else None,
                "stage": current["status"] if current else None,
                "eta": None,
            },
        },
        "datasets": list_physics_datasets(repo_root),
        "experiments": list_physics_experiments(),
        "runs": runs,
        "latest_by_dataset": latest_by_dataset,
        "dataset_summaries": dataset_summaries,
        "attention_items": attention_items,
        "comparisons": list_comparisons(repo_root),
    }
