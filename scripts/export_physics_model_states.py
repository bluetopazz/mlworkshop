from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from physics_ai.archive_loader import load_torch_archive
from physics_ai.inference_models import (
    CompositeHybridMHDPINN3D,
    CompositeHybridPINN3D,
    MHDClassicalForecaster3D,
    TGCForecaster3D,
)
from physics_ai.numpy_inference import (
    infer_mhd_classical_with_trace,
    infer_mhd_hybrid_with_trace,
    infer_turbulence_classical_with_trace,
    infer_turbulence_hybrid_with_trace,
)

try:
    import torch
except Exception:  # pragma: no cover - optional on some hosts
    torch = None


REPO_ROOT = Path(__file__).resolve().parents[1]
HYBRID_ROOT = REPO_ROOT.parent / "HybridNets"
PHYSICS_ROOT = REPO_ROOT / "artifacts" / "physics_ai"
STATE_ROOT = PHYSICS_ROOT / "model_states"
COMPARISON_ROOT = PHYSICS_ROOT / "comparisons"

TURB_FIELDS = ["density", "pressure", "temperature", "velocity_x", "velocity_y", "velocity_z"]
MHD_FIELDS = ["density", "magnetic_field_x", "magnetic_field_y", "magnetic_field_z", "velocity_x", "velocity_y", "velocity_z"]
ROLLOUT_STEPS = 20


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _clean_json(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, dict):
        return {key: _clean_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_json(item) for item in value]
    if isinstance(value, tuple):
        return [_clean_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return _clean_json(value.tolist())
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean_json(payload), indent=2, allow_nan=False), encoding="utf-8")


def _write_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(array, dtype=np.float32))


def _relative(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def _comparison(dataset_id: str) -> dict[str, Any]:
    return _read_json(COMPARISON_ROOT / f"{dataset_id}_latest.json")


def _load_sample(sample_path: Path) -> dict[str, Any]:
    return load_torch_archive(sample_path, as_torch=False)


def _load_state_dict(checkpoint_path: Path) -> dict[str, np.ndarray]:
    payload = load_torch_archive(checkpoint_path, as_torch=False)
    state_dict = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
    return {key: np.asarray(value, dtype=np.float32) for key, value in state_dict.items()}


def _to_numpy_tree(value: Any) -> Any:
    if torch is not None and isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, dict):
        return {key: _to_numpy_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_numpy_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_numpy_tree(item) for item in value)
    return value


def _torch_state_dict(state_dict: dict[str, np.ndarray], device: "torch.device") -> dict[str, "torch.Tensor"]:
    assert torch is not None
    return {key: torch.from_numpy(np.asarray(value)).to(device=device) for key, value in state_dict.items()}


def _torch_trace(
    model_factory: Callable[[], Any],
    *,
    x: np.ndarray,
    state_dict: dict[str, np.ndarray],
    constants: np.ndarray | None = None,
) -> dict[str, Any]:
    assert torch is not None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_factory().to(device)
    model.load_state_dict(_torch_state_dict(state_dict, device))
    model.eval()
    x_tensor = torch.from_numpy(np.asarray(x, dtype=np.float32)).unsqueeze(0).to(device)
    constants_tensor = None if constants is None else torch.from_numpy(np.asarray(constants, dtype=np.float32)).unsqueeze(0).to(device)
    with torch.no_grad():
        result = model.forward_with_trace(x_tensor) if constants_tensor is None else model.forward_with_trace(x_tensor, constants_tensor)
    prediction = np.asarray(_to_numpy_tree(result["prediction"]), dtype=np.float32)[0]
    trace = _to_numpy_tree(result["trace"])
    return {"prediction": prediction, "trace": trace}


def _central_slice(field: np.ndarray) -> list[list[float]]:
    axis = field.shape[0] // 2
    return field[axis].astype(np.float32).tolist()


def _preview_slices(array: np.ndarray) -> list[list[list[float]]]:
    tensor = np.asarray(array, dtype=np.float32)
    previews: list[list[list[float]]] = []
    if tensor.ndim == 5:
        tensor = tensor[0]
    if tensor.ndim == 4:
        for channel_idx in range(min(2, tensor.shape[0])):
            previews.append(_central_slice(tensor[channel_idx]))
    elif tensor.ndim == 3:
        previews.append(_central_slice(tensor))
    return previews


def _sparse_points(field: np.ndarray, stride: int = 6) -> list[dict[str, float]]:
    points: list[dict[str, float]] = []
    for x in range(0, field.shape[0], stride):
        for y in range(0, field.shape[1], stride):
            for z in range(0, field.shape[2], stride):
                points.append({"x": float(x), "y": float(y), "z": float(z), "value": float(field[x, y, z])})
    return points


def _write_parquet_or_fallback(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        frame.to_parquet(path, index=False)
        return {"available": True, "path": _relative(path), "format": "parquet"}
    except Exception as exc:
        fallback = path.with_suffix(".json")
        fallback.write_text(frame.to_json(orient="records", indent=2), encoding="utf-8")
        return {
            "available": False,
            "path": _relative(fallback),
            "format": "json",
            "reason": f"Parquet export unavailable on this host: {exc.__class__.__name__}",
        }


def _load_trace_inputs() -> dict[str, Any]:
    return {
        "turbulence": {
            "sample": _load_sample(HYBRID_ROOT / "notebooks" / "cache" / "batches" / "sample0.pt"),
            "classical_state": _load_state_dict(HYBRID_ROOT / "notebooks" / "logs" / "best_tgc_model.pt"),
            "hybrid_state": _load_state_dict(HYBRID_ROOT / "notebooks" / "logs" / "best_composite_hybrid_pinn_tgc_model.pt"),
        },
        "mhd": {
            "sample": _load_sample(HYBRID_ROOT / "notebooks_mhd64" / "cache" / "batches" / "sample0.pt"),
            "classical_state": _load_state_dict(HYBRID_ROOT / "notebooks_mhd64" / "checkpoints" / "best_mhd_classical_model.pt"),
            "hybrid_state": _load_state_dict(HYBRID_ROOT / "notebooks_mhd64" / "checkpoints" / "best_mhd_hybrid_model.pt"),
        },
    }


def _comparison_run_ids(dataset_id: str) -> tuple[str, str]:
    comparison = _comparison(dataset_id)
    return comparison["classical_run"]["run_id"], comparison["physics_nn_run"]["run_id"]


def _field_rows(
    field_names: list[str],
    truth: np.ndarray,
    classical_prediction: np.ndarray,
    hybrid_prediction: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for idx, field_name in enumerate(field_names):
        truth_field = truth[idx]
        classical_error = classical_prediction[idx] - truth_field
        hybrid_error = hybrid_prediction[idx] - truth_field
        classical_rel = float(np.linalg.norm(classical_error) / max(np.linalg.norm(truth_field), 1e-8))
        hybrid_rel = float(np.linalg.norm(hybrid_error) / max(np.linalg.norm(truth_field), 1e-8))
        rows.append(
            {
                "field": field_name,
                "classical_rel_l2": classical_rel,
                "physics_nn_rel_l2": hybrid_rel,
                "classical_mse": float(np.mean(classical_error**2)),
                "physics_nn_mse": float(np.mean(hybrid_error**2)),
                "improvement_pct": float(((classical_rel - hybrid_rel) / max(classical_rel, 1e-8)) * 100.0),
                "winner": "physics_nn" if hybrid_rel < classical_rel else "classical",
            }
        )
    return rows


def _activation_layers(trace: dict[str, Any], names: list[str], base_dir: Path) -> dict[str, Any]:
    activations_dir = base_dir / "activations"
    activation_tensors = trace.get("activation_tensors", {}) if isinstance(trace.get("activation_tensors"), dict) else {}
    layers = []
    for layer_name, tensor in activation_tensors.items():
        array = np.asarray(tensor, dtype=np.float32)
        npy_path = activations_dir / f"{layer_name}.npy"
        _write_npy(npy_path, array)
        preview_slices = []
        if array.ndim == 5:
            batch = array[0]
            for channel_idx in range(min(3, batch.shape[0])):
                preview_slices.append(_central_slice(batch[channel_idx]))
        elif array.ndim == 4:
            for channel_idx in range(min(3, array.shape[0])):
                preview_slices.append(_central_slice(array[channel_idx]))
        elif array.ndim == 3:
            preview_slices.append(_central_slice(array))
        layers.append(
            {
                "id": layer_name,
                "label": layer_name.replace("_", " "),
                "path": _relative(npy_path),
                "shape": list(array.shape),
                "field_semantics": names,
                "mean": float(array.mean()),
                "std": float(array.std()),
                "max_abs": float(np.max(np.abs(array))),
                "preview_slices": preview_slices,
            }
        )
    table_export = _write_parquet_or_fallback(activations_dir / "layer_stats.parquet", layers)
    payload = {
        "available": bool(layers),
        "layers": layers,
        "table_export": table_export,
        "expected_layers": [{"id": layer["id"], "label": layer["label"]} for layer in layers],
    }
    _write_json(activations_dir / "index.json", payload)
    return payload


def _projection_from_stages(stages: list[dict[str, Any]], label: str) -> dict[str, Any]:
    if not stages:
        return {
            "available": False,
            "projection_method": "none",
            "points": [],
            "limitations": ["No latent trajectory stages were exported for this operator."],
        }
    def _stage_scalar(stage: dict[str, Any], key: str) -> float:
        if key in stage:
            return float(stage[key])
        summary = stage.get("activation_summary", {}) if isinstance(stage.get("activation_summary"), dict) else {}
        return float(summary.get(key, 0.0))

    matrix = np.asarray([[_stage_scalar(stage, "mean"), _stage_scalar(stage, "std"), _stage_scalar(stage, "l2_norm")] for stage in stages], dtype=np.float32)
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vh[:2].T
    return {
        "available": True,
        "kind": "latent_geometry_projection",
        "projection_method": "pca_over_trace_stage_statistics",
        "points": [
            {
                "series": label,
                "label": str(stage.get("step", index)),
                "step": int(stage.get("step", index)),
                "x": float(coords[index, 0]),
                "y": float(coords[index, 1] if coords.shape[1] > 1 else 0.0),
                "mean": _stage_scalar(stage, "mean"),
                "std": _stage_scalar(stage, "std"),
                "l2_norm": _stage_scalar(stage, "l2_norm"),
            }
            for index, stage in enumerate(stages)
        ],
        "limitations": [
            "Projection is derived from exported stage statistics of the checkpoint replay, not from a full multi-sample latent manifold.",
            "This is a truthful operator-trace projection on the cached notebook sample0 input.",
        ],
    }


def _rollout_payload(
    *,
    trace_fn: Callable[..., dict[str, Any]],
    field_names: list[str],
    x: np.ndarray,
    truth: np.ndarray,
    constants: np.ndarray | None,
    steps: int,
    label: str,
) -> dict[str, Any]:
    current = np.asarray(x, dtype=np.float32)
    points = []
    field_rollout = []
    activation_frames = []
    latent_frames = []
    constraint_frames = []
    for step in range(steps):
        result = trace_fn(current, constants) if constants is not None else trace_fn(current)
        prediction = np.asarray(result["prediction"], dtype=np.float32)
        trace = result.get("trace", {}) if isinstance(result.get("trace"), dict) else {}
        step_error = prediction - truth
        points.append(
            {
                "series": label,
                "label": f"step_{step}",
                "step": step,
                "x": float(step),
                "y": float(np.linalg.norm(step_error) / max(np.linalg.norm(truth), 1e-8)),
                "prediction_norm": float(np.linalg.norm(prediction)),
            }
        )
        field_rollout.append(
            {
                "step": step,
                "values": {
                    field_name: float(np.linalg.norm(step_error[idx]) / max(np.linalg.norm(truth[idx]), 1e-8))
                    for idx, field_name in enumerate(field_names)
                },
            }
        )
        activation_tensors = trace.get("activation_tensors", {}) if isinstance(trace.get("activation_tensors"), dict) else {}
        activation_layers = []
        for layer_name, tensor in list(activation_tensors.items())[:4]:
            array = np.asarray(tensor, dtype=np.float32)
            activation_layers.append(
                {
                    "id": layer_name,
                    "label": layer_name.replace("_", " "),
                    "shape": list(array.shape),
                    "mean": float(array.mean()),
                    "std": float(array.std()),
                    "max_abs": float(np.max(np.abs(array))),
                    "preview_slices": _preview_slices(array),
                }
            )
        activation_frames.append(
            {
                "step": step,
                "layers": activation_layers,
            }
        )
        latent_stages = ((trace.get("latent_trajectory", {}) or {}).get("stages", [])) if isinstance(trace, dict) else []
        latent_frames.append(
            {
                "step": step,
                "stages": [
                    {
                        "label": str(stage.get("label", stage.get("step", index))),
                        "mean": float((stage.get("activation_summary", {}) or {}).get("mean", stage.get("mean", 0.0))),
                        "std": float((stage.get("activation_summary", {}) or {}).get("std", stage.get("std", 0.0))),
                        "l2_norm": float((stage.get("activation_summary", {}) or {}).get("l2_norm", stage.get("l2_norm", 0.0))),
                    }
                    for index, stage in enumerate(latent_stages)
                    if isinstance(stage, dict)
                ],
            }
        )
        constraint_frames.append(
            {
                "step": step,
                "constraints": trace.get("physics_constraints", {}) if isinstance(trace.get("physics_constraints"), dict) else {},
            }
        )
        current = prediction
    return {
        "available": True,
        "projection_method": "autoregressive_rollout_error_trace",
        "points": points,
        "field_rollout": field_rollout,
        "activation_frames": activation_frames,
        "latent_frames": latent_frames,
        "constraint_frames": constraint_frames,
        "limitations": [
            "Rollout is computed autoregressively on cached sample0 state, not over the full benchmark dataset.",
            "Useful for operator debugging and instability onset inspection, not for headline benchmark claims.",
        ],
    }


def _phase_space_proxy(field_rollout: list[dict[str, Any]], label: str) -> dict[str, Any]:
    return {
        "available": True,
        "points": [
            {
                "series": label,
                "label": f"step_{point['step']}",
                "step": point["step"],
                "values": point["values"],
            }
            for point in field_rollout
        ],
        "limitations": [
            "Phase-space proxy is derived from per-field rollout error summaries on the cached sample0 trace.",
        ],
    }


def _constraint_payload(dataset_id: str, trace: dict[str, Any], classical_trace: dict[str, Any] | None) -> dict[str, Any]:
    observables = []
    hybrid_constraints = trace.get("physics_constraints", {}) if isinstance(trace.get("physics_constraints"), dict) else {}
    classical_constraints = classical_trace.get("physics_constraints", {}) if classical_trace and isinstance(classical_trace.get("physics_constraints"), dict) else {}
    if dataset_id == "MHD_64":
        observables.extend(
            [
                {
                    "metric": "divergence_proxy",
                    "direction": "lower_is_better",
                    "classical": classical_constraints.get("divergence_proxy"),
                    "physics_nn": hybrid_constraints.get("divergence_after_correction"),
                },
                {
                    "metric": "projection_cleanup",
                    "direction": "lower_is_better",
                    "classical": None,
                    "physics_nn": hybrid_constraints.get("divergence_after_projection"),
                },
            ]
        )
    else:
        eos = hybrid_constraints.get("eos_coupling", {}) if isinstance(hybrid_constraints.get("eos_coupling"), dict) else {}
        observables.append(
            {
                "metric": "pressure_delta_mean",
                "direction": "inspect_signed_shift",
                "classical": None,
                "physics_nn": eos.get("pressure_delta_mean"),
            }
        )
    return {
        "available": len(observables) > 0,
        "observables": observables,
        "raw_constraints": hybrid_constraints,
    }


def _failure_payload(
    *,
    truth: np.ndarray,
    prediction: np.ndarray,
    field_names: list[str],
    trace: dict[str, Any],
) -> dict[str, Any]:
    rows = []
    for idx, field_name in enumerate(field_names):
        error = prediction[idx] - truth[idx]
        rows.append(
            {
                "field": field_name,
                "mse": float(np.mean(error**2)),
                "max_abs": float(np.max(np.abs(error))),
                "rel_l2": float(np.linalg.norm(error) / max(np.linalg.norm(truth[idx]), 1e-8)),
            }
        )
    best = min(rows, key=lambda row: row["rel_l2"])
    worst = max(rows, key=lambda row: row["rel_l2"])
    return {
        "available": True,
        "best_field": best["field"],
        "worst_field": worst["field"],
        "largest_error_field": worst["field"],
        "trustworthiness": "medium" if worst["rel_l2"] < 0.75 else "guarded",
        "field_errors": rows,
        "failure_signals": trace.get("failure_signals", {}),
    }


def _comparison_payload(
    *,
    dataset_id: str,
    field_names: list[str],
    truth: np.ndarray,
    classical_prediction: np.ndarray,
    hybrid_prediction: np.ndarray,
    base_dir: Path,
) -> dict[str, Any]:
    correction_dir = base_dir / "correction_fields"
    _write_npy(correction_dir / "ground_truth.npy", truth)
    _write_npy(correction_dir / "classical_prediction.npy", classical_prediction)
    _write_npy(correction_dir / "nn_correction.npy", hybrid_prediction - classical_prediction)
    _write_npy(correction_dir / "corrected_prediction.npy", hybrid_prediction)
    rows = _field_rows(field_names, truth, classical_prediction, hybrid_prediction)
    table_export = _write_parquet_or_fallback(correction_dir / "field_metrics.parquet", rows)
    summary = {
        "available": True,
        "kind": "checkpoint_aligned_correction_summary",
        "dataset_id": dataset_id,
        "rows": rows,
        "best_field": min(rows, key=lambda row: row["physics_nn_rel_l2"])["field"],
        "worst_field": max(rows, key=lambda row: row["physics_nn_rel_l2"])["field"],
        "winner": "physics_nn" if np.mean([row["physics_nn_rel_l2"] for row in rows]) < np.mean([row["classical_rel_l2"] for row in rows]) else "classical",
        "paths": {
            "ground_truth": _relative(correction_dir / "ground_truth.npy"),
            "classical_prediction": _relative(correction_dir / "classical_prediction.npy"),
            "nn_correction": _relative(correction_dir / "nn_correction.npy"),
            "corrected_prediction": _relative(correction_dir / "corrected_prediction.npy"),
        },
        "table_export": table_export,
    }
    _write_json(correction_dir / "summary.json", summary)
    return summary


def _visual_payloads(
    *,
    dataset_id: str,
    run_id: str,
    field_names: list[str],
    truth: np.ndarray,
    classical_prediction: np.ndarray,
    hybrid_prediction: np.ndarray,
) -> None:
    dataset_slug = "mhd" if dataset_id == "MHD_64" else "turbulence"
    root = PHYSICS_ROOT / dataset_slug / run_id
    aligned_dir = root / "aligned_predictions"
    viz_dir = root / "visualization_payloads"
    _write_npy(aligned_dir / "ground_truth.npy", truth)
    _write_npy(aligned_dir / "classical_prediction.npy", classical_prediction)
    _write_npy(aligned_dir / "physics_nn_prediction.npy", hybrid_prediction)
    _write_npy(aligned_dir / "classical_error.npy", classical_prediction - truth)
    _write_npy(aligned_dir / "physics_nn_error.npy", hybrid_prediction - truth)
    _write_npy(aligned_dir / "relative_improvement.npy", np.abs(classical_prediction - truth) - np.abs(hybrid_prediction - truth))
    _write_json(
        aligned_dir / "metadata.json",
        {
            "dataset_id": dataset_id,
            "run_id": run_id,
            "field_names": field_names,
            "source": "checkpoint_trace_export_from_sample0",
        },
    )
    _write_json(
        viz_dir / "field_slices.json",
        {
            "available": True,
            "dataset_id": dataset_id,
            "run_id": run_id,
            "fields": {
                field_name: {
                    "ground_truth": _central_slice(truth[idx]),
                    "classical_prediction": _central_slice(classical_prediction[idx]),
                    "physics_nn_prediction": _central_slice(hybrid_prediction[idx]),
                    "classical_error": _central_slice(classical_prediction[idx] - truth[idx]),
                    "physics_nn_error": _central_slice(hybrid_prediction[idx] - truth[idx]),
                    "correction_map": _central_slice(hybrid_prediction[idx] - classical_prediction[idx]),
                }
                for idx, field_name in enumerate(field_names)
            },
        },
    )
    _write_json(
        viz_dir / "error_maps.json",
        {
            "available": True,
            "dataset_id": dataset_id,
            "run_id": run_id,
            "fields": {
                field_name: {
                    "classical_error": _central_slice(classical_prediction[idx] - truth[idx]),
                    "physics_nn_error": _central_slice(hybrid_prediction[idx] - truth[idx]),
                    "relative_improvement": _central_slice(np.abs(classical_prediction[idx] - truth[idx]) - np.abs(hybrid_prediction[idx] - truth[idx])),
                }
                for idx, field_name in enumerate(field_names)
            },
        },
    )
    _write_json(
        viz_dir / "rollout_series.json",
        {
            "available": True,
            "dataset_id": dataset_id,
            "run_id": run_id,
            "series": [
                {
                    "step": 0,
                    "field_metrics": {
                        field_name: {
                            "classical_rel_l2": float(np.linalg.norm(classical_prediction[idx] - truth[idx]) / max(np.linalg.norm(truth[idx]), 1e-8)),
                            "physics_nn_rel_l2": float(np.linalg.norm(hybrid_prediction[idx] - truth[idx]) / max(np.linalg.norm(truth[idx]), 1e-8)),
                        }
                        for idx, field_name in enumerate(field_names)
                    },
                },
            ],
            "notes": ["Single-sample bounded rollout export from cached sample0 trace."],
        },
    )
    _write_json(
        viz_dir / "volume_preview.json",
        {
            "available": True,
            "dataset_id": dataset_id,
            "run_id": run_id,
            "sources": {
                "ground_truth": {"timepoints": [{"timestep": 0, "points": _sparse_points(truth[0])}]},
                "classical_prediction": {"timepoints": [{"timestep": 0, "points": _sparse_points(classical_prediction[0])}]},
                "physics_prediction": {"timepoints": [{"timestep": 0, "points": _sparse_points(hybrid_prediction[0])}]},
            },
            "notes": ["Sparse particle preview derived from the first exported field for bounded browser rendering."],
        },
    )
    vector_fields = [field_name for field_name in field_names if field_name.endswith("_x")]
    _write_json(
        viz_dir / "vector_preview.json",
        {
            "available": len(vector_fields) > 0,
            "dataset_id": dataset_id,
            "run_id": run_id,
            "vectors": [
                {
                    "base_field": field_name[:-2],
                    "components": {
                        "x": _central_slice(truth[idx]),
                        "y": _central_slice(truth[idx + 1]) if idx + 1 < len(field_names) else None,
                        "z": _central_slice(truth[idx + 2]) if idx + 2 < len(field_names) else None,
                    },
                }
                for idx, field_name in enumerate(field_names)
                if field_name.endswith("_x")
            ],
        },
    )


def _write_bundle(
    *,
    base_dir: Path,
    model_id: str,
    dataset_id: str,
    run_id: str,
    field_names: list[str],
    sample: dict[str, Any],
    trace_result: dict[str, Any],
    classical_trace: dict[str, Any] | None,
    classical_prediction: np.ndarray,
    hybrid_prediction: np.ndarray | None,
    rollout_payload: dict[str, Any],
) -> None:
    trace = trace_result["trace"]
    truth = np.asarray(sample["y"], dtype=np.float32)
    prediction = np.asarray(trace_result["prediction"], dtype=np.float32)

    input_summary_path = base_dir / "input_summary.json"
    _write_json(
        input_summary_path,
        {
            "available": True,
            "dataset_id": dataset_id,
            "run_id": run_id,
            "field_stats": trace.get("input_summary", {}),
            "constants": np.asarray(sample.get("constants", []), dtype=np.float32).tolist(),
            "meta": sample.get("meta", {}),
        },
    )

    activation_payload = _activation_layers(trace, field_names, base_dir)
    latent_payload = _projection_from_stages(
        list(((trace.get("latent_trajectory", {}) or {}).get("stages", []))),
        "physics_nn" if "hybrid" in model_id else "classical",
    )
    _write_json(base_dir / "latent_states" / "projection_data.json", latent_payload)
    _write_json(base_dir / "hidden_rollouts" / "trajectory.json", rollout_payload)
    _write_json(
        base_dir / "projection_data" / "phase_space_proxy.json",
        _phase_space_proxy(rollout_payload.get("field_rollout", []), "physics_nn" if "hybrid" in model_id else "classical"),
    )

    correction_summary = _comparison_payload(
        dataset_id=dataset_id,
        field_names=field_names,
        truth=truth,
        classical_prediction=classical_prediction,
        hybrid_prediction=prediction if hybrid_prediction is None else hybrid_prediction,
        base_dir=base_dir,
    )
    constraint_summary = _constraint_payload(dataset_id, trace, classical_trace)
    _write_json(base_dir / "constraint_metrics" / "summary.json", constraint_summary)
    failure_summary = _failure_payload(truth=truth, prediction=prediction, field_names=field_names, trace=trace)
    _write_json(base_dir / "failure_modes" / "summary.json", failure_summary)

    residual_dir = base_dir / "residual_maps"
    for name, value in (trace.get("residual_maps", {}) or {}).items():
        if isinstance(value, np.ndarray):
            _write_npy(residual_dir / f"{name}.npy", value)

    manifest = {
        "available": True,
        "model_id": model_id,
        "dataset_id": dataset_id,
        "run_id": run_id,
        "exported_at": "checkpoint_trace_export",
        "paths": {
            "input_summary": _relative(input_summary_path),
            "activations": _relative(base_dir / "activations" / "index.json"),
            "latent_states": _relative(base_dir / "latent_states" / "projection_data.json"),
            "hidden_rollouts": _relative(base_dir / "hidden_rollouts" / "trajectory.json"),
            "correction_fields": _relative(base_dir / "correction_fields" / "summary.json"),
            "constraint_metrics": _relative(base_dir / "constraint_metrics" / "summary.json"),
            "failure_modes": _relative(base_dir / "failure_modes" / "summary.json"),
            "phase_space_proxy": _relative(base_dir / "projection_data" / "phase_space_proxy.json"),
        },
        "activation_layer_count": len(activation_payload.get("layers", [])),
        "correction_winner": correction_summary["winner"],
        "trustworthiness": failure_summary["trustworthiness"],
    }
    _write_json(base_dir / "manifest.json", manifest)


def main() -> None:
    trace_inputs = _load_trace_inputs()
    use_torch_backend = torch is not None

    turb_classical_run_id, turb_hybrid_run_id = _comparison_run_ids("turbulence_gravity_cooling")
    mhd_classical_run_id, mhd_hybrid_run_id = _comparison_run_ids("MHD_64")

    turb_sample = trace_inputs["turbulence"]["sample"]
    turb_x = np.asarray(turb_sample["x"], dtype=np.float32)
    turb_y = np.asarray(turb_sample["y"], dtype=np.float32)
    turb_constants = np.asarray(turb_sample["constants"], dtype=np.float32)
    turb_classical = _torch_trace(TGCForecaster3D, x=turb_x, state_dict=trace_inputs["turbulence"]["classical_state"]) if use_torch_backend else infer_turbulence_classical_with_trace(turb_x, trace_inputs["turbulence"]["classical_state"])
    turb_hybrid = _torch_trace(CompositeHybridPINN3D, x=turb_x, constants=turb_constants, state_dict=trace_inputs["turbulence"]["hybrid_state"]) if use_torch_backend else infer_turbulence_hybrid_with_trace(turb_x, turb_constants, trace_inputs["turbulence"]["hybrid_state"])
    turb_classical_prediction = np.asarray(turb_classical["prediction"], dtype=np.float32)
    turb_hybrid_prediction = np.asarray(turb_hybrid["prediction"], dtype=np.float32)

    _write_bundle(
        base_dir=STATE_ROOT / "classical_baseline" / "turbulence_gravity_cooling",
        model_id="classical_baseline",
        dataset_id="turbulence_gravity_cooling",
        run_id=turb_classical_run_id,
        field_names=TURB_FIELDS,
        sample=turb_sample,
        trace_result=turb_classical,
        classical_trace=None,
        classical_prediction=turb_classical_prediction,
        hybrid_prediction=turb_classical_prediction,
        rollout_payload=_rollout_payload(
            trace_fn=(lambda current: _torch_trace(TGCForecaster3D, x=current, state_dict=trace_inputs["turbulence"]["classical_state"])) if use_torch_backend else (lambda current: infer_turbulence_classical_with_trace(current, trace_inputs["turbulence"]["classical_state"])),
            field_names=TURB_FIELDS,
            x=turb_x,
            truth=turb_y,
            constants=None,
            steps=ROLLOUT_STEPS,
            label="classical",
        ),
    )
    _write_bundle(
        base_dir=STATE_ROOT / "turbulence_hybrid",
        model_id="turbulence_hybrid",
        dataset_id="turbulence_gravity_cooling",
        run_id=turb_hybrid_run_id,
        field_names=TURB_FIELDS,
        sample=turb_sample,
        trace_result=turb_hybrid,
        classical_trace=turb_classical["trace"],
        classical_prediction=turb_classical_prediction,
        hybrid_prediction=turb_hybrid_prediction,
        rollout_payload=_rollout_payload(
            trace_fn=(lambda current, constants: _torch_trace(CompositeHybridPINN3D, x=current, constants=constants, state_dict=trace_inputs["turbulence"]["hybrid_state"])) if use_torch_backend else (lambda current, constants: infer_turbulence_hybrid_with_trace(current, constants, trace_inputs["turbulence"]["hybrid_state"])),
            field_names=TURB_FIELDS,
            x=turb_x,
            truth=turb_y,
            constants=turb_constants,
            steps=ROLLOUT_STEPS,
            label="physics_nn",
        ),
    )
    _visual_payloads(
        dataset_id="turbulence_gravity_cooling",
        run_id=turb_hybrid_run_id,
        field_names=TURB_FIELDS,
        truth=turb_y,
        classical_prediction=turb_classical_prediction,
        hybrid_prediction=turb_hybrid_prediction,
    )

    mhd_sample = trace_inputs["mhd"]["sample"]
    mhd_x = np.asarray(mhd_sample["x"], dtype=np.float32)
    mhd_y = np.asarray(mhd_sample["y"], dtype=np.float32)
    mhd_constants = np.asarray(mhd_sample["constants"], dtype=np.float32)
    mhd_classical = _torch_trace(MHDClassicalForecaster3D, x=mhd_x, state_dict=trace_inputs["mhd"]["classical_state"]) if use_torch_backend else infer_mhd_classical_with_trace(mhd_x, trace_inputs["mhd"]["classical_state"])
    mhd_hybrid = _torch_trace(CompositeHybridMHDPINN3D, x=mhd_x, constants=mhd_constants, state_dict=trace_inputs["mhd"]["hybrid_state"]) if use_torch_backend else infer_mhd_hybrid_with_trace(mhd_x, mhd_constants, trace_inputs["mhd"]["hybrid_state"])
    mhd_classical_prediction = np.asarray(mhd_classical["prediction"], dtype=np.float32)
    mhd_hybrid_prediction = np.asarray(mhd_hybrid["prediction"], dtype=np.float32)

    _write_bundle(
        base_dir=STATE_ROOT / "classical_baseline" / "MHD_64",
        model_id="classical_baseline",
        dataset_id="MHD_64",
        run_id=mhd_classical_run_id,
        field_names=MHD_FIELDS,
        sample=mhd_sample,
        trace_result=mhd_classical,
        classical_trace=None,
        classical_prediction=mhd_classical_prediction,
        hybrid_prediction=mhd_classical_prediction,
        rollout_payload=_rollout_payload(
            trace_fn=(lambda current: _torch_trace(MHDClassicalForecaster3D, x=current, state_dict=trace_inputs["mhd"]["classical_state"])) if use_torch_backend else (lambda current: infer_mhd_classical_with_trace(current, trace_inputs["mhd"]["classical_state"])),
            field_names=MHD_FIELDS,
            x=mhd_x,
            truth=mhd_y,
            constants=None,
            steps=ROLLOUT_STEPS,
            label="classical",
        ),
    )
    _write_bundle(
        base_dir=STATE_ROOT / "mhd_hybrid",
        model_id="mhd_hybrid",
        dataset_id="MHD_64",
        run_id=mhd_hybrid_run_id,
        field_names=MHD_FIELDS,
        sample=mhd_sample,
        trace_result=mhd_hybrid,
        classical_trace=mhd_classical["trace"],
        classical_prediction=mhd_classical_prediction,
        hybrid_prediction=mhd_hybrid_prediction,
        rollout_payload=_rollout_payload(
            trace_fn=(lambda current, constants: _torch_trace(CompositeHybridMHDPINN3D, x=current, constants=constants, state_dict=trace_inputs["mhd"]["hybrid_state"])) if use_torch_backend else (lambda current, constants: infer_mhd_hybrid_with_trace(current, constants, trace_inputs["mhd"]["hybrid_state"])),
            field_names=MHD_FIELDS,
            x=mhd_x,
            truth=mhd_y,
            constants=mhd_constants,
            steps=ROLLOUT_STEPS,
            label="physics_nn",
        ),
    )
    _visual_payloads(
        dataset_id="MHD_64",
        run_id=mhd_hybrid_run_id,
        field_names=MHD_FIELDS,
        truth=mhd_y,
        classical_prediction=mhd_classical_prediction,
        hybrid_prediction=mhd_hybrid_prediction,
    )

    for model_id in ("fno", "tfno", "unet"):
        _write_json(
            STATE_ROOT / model_id / "manifest.json",
            {
                "available": False,
                "model_id": model_id,
                "dataset_id": None,
                "run_id": None,
                "exported_at": "reference_only",
                "paths": {},
                "reference_only": True,
            },
        )


if __name__ == "__main__":
    main()
