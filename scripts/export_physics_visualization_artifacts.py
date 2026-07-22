from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
PHYSICS_ROOT = REPO_ROOT / "artifacts" / "physics_ai"
STATE_ROOT = PHYSICS_ROOT / "model_states"
COMPARISON_ROOT = PHYSICS_ROOT / "comparisons"

DATASET_CONFIG = {
    "turbulence_gravity_cooling": {
        "slug": "turbulence",
        "graph_id": "turbulence_hybrid__turbulence_gravity_cooling",
        "hybrid_state_dir": STATE_ROOT / "turbulence_hybrid",
        "classical_state_dir": STATE_ROOT / "classical_baseline" / "turbulence_gravity_cooling",
        "field_names": ["density", "pressure", "temperature", "velocity_x", "velocity_y", "velocity_z"],
        "vector_triplets": {"velocity": ("velocity_x", "velocity_y", "velocity_z")},
    },
    "MHD_64": {
        "slug": "mhd",
        "graph_id": "mhd_hybrid__MHD_64",
        "hybrid_state_dir": STATE_ROOT / "mhd_hybrid",
        "classical_state_dir": STATE_ROOT / "classical_baseline" / "MHD_64",
        "field_names": ["density", "magnetic_field_x", "magnetic_field_y", "magnetic_field_z", "velocity_x", "velocity_y", "velocity_z"],
        "vector_triplets": {
            "velocity": ("velocity_x", "velocity_y", "velocity_z"),
            "magnetic": ("magnetic_field_x", "magnetic_field_y", "magnetic_field_z"),
        },
    },
}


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


def _load_array(path: Path) -> np.ndarray:
    return np.load(path).astype(np.float32)


def _central_slice(field: np.ndarray, axis: int = 0) -> list[list[float]]:
    center = field.shape[axis] // 2
    slice_2d = np.take(field, center, axis=axis)
    return np.asarray(slice_2d, dtype=np.float32).tolist()


def _component_indices(field_names: list[str], triplet: tuple[str, str, str]) -> tuple[int, int, int]:
    return tuple(field_names.index(name) for name in triplet)  # type: ignore[return-value]


def _vector_magnitude(volume: np.ndarray, field_names: list[str], triplet: tuple[str, str, str]) -> np.ndarray:
    ix, iy, iz = _component_indices(field_names, triplet)
    return np.sqrt(volume[ix] ** 2 + volume[iy] ** 2 + volume[iz] ** 2)


def _divergence_from_triplet(volume: np.ndarray, field_names: list[str], triplet: tuple[str, str, str]) -> np.ndarray:
    ix, iy, iz = _component_indices(field_names, triplet)
    fx = volume[ix]
    fy = volume[iy]
    fz = volume[iz]
    dfx = np.gradient(fx, axis=0)
    dfy = np.gradient(fy, axis=1)
    dfz = np.gradient(fz, axis=2)
    return dfx + dfy + dfz


def _curl_magnitude(volume: np.ndarray, field_names: list[str], triplet: tuple[str, str, str]) -> np.ndarray:
    ix, iy, iz = _component_indices(field_names, triplet)
    fx = volume[ix]
    fy = volume[iy]
    fz = volume[iz]
    curl_x = np.gradient(fz, axis=1) - np.gradient(fy, axis=2)
    curl_y = np.gradient(fx, axis=2) - np.gradient(fz, axis=0)
    curl_z = np.gradient(fy, axis=0) - np.gradient(fx, axis=1)
    return np.sqrt(curl_x**2 + curl_y**2 + curl_z**2)


def _radial_spectrum(field: np.ndarray) -> dict[str, Any]:
    fft = np.abs(np.fft.fftn(field)) ** 2
    shape = np.array(field.shape)
    center = shape // 2
    grid = np.indices(field.shape)
    radii = np.sqrt(((grid - center.reshape(-1, 1, 1, 1)) ** 2).sum(axis=0))
    bins = np.arange(0, int(radii.max()) + 2)
    sums = np.zeros(len(bins) - 1, dtype=np.float64)
    counts = np.zeros(len(bins) - 1, dtype=np.int64)
    flat_r = radii.ravel()
    flat_fft = fft.ravel()
    bucket = np.clip(flat_r.astype(int), 0, len(bins) - 2)
    np.add.at(sums, bucket, flat_fft)
    np.add.at(counts, bucket, 1)
    values = sums / np.maximum(counts, 1)
    return {
        "k": list(range(len(values))),
        "energy": [float(value) for value in values],
    }


def _connected_regions(slice_2d: np.ndarray, threshold: float) -> int:
    mask = slice_2d > threshold
    seen: set[tuple[int, int]] = set()
    components = 0
    rows, cols = mask.shape
    for r in range(rows):
        for c in range(cols):
            if not mask[r, c] or (r, c) in seen:
                continue
            components += 1
            stack = [(r, c)]
            seen.add((r, c))
            while stack:
                y, x = stack.pop()
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < rows and 0 <= nx < cols and mask[ny, nx] and (ny, nx) not in seen:
                        seen.add((ny, nx))
                        stack.append((ny, nx))
    return components


def _phase_points(trajectory_payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "series": point.get("series"),
            "label": point.get("label"),
            "step": point.get("step"),
            "x": point.get("x"),
            "y": point.get("y"),
            "prediction_norm": point.get("prediction_norm"),
        }
        for point in trajectory_payload.get("points", [])
    ]


def _verdict(field_rows: list[dict[str, Any]], trajectory_payload: dict[str, Any], dataset_id: str) -> dict[str, Any]:
    best_field = min(field_rows, key=lambda row: row["physics_nn_rel_l2"])
    weakest_field = max(field_rows, key=lambda row: row["physics_nn_rel_l2"])
    classical_mean = float(np.mean([row["classical_rel_l2"] for row in field_rows]))
    hybrid_mean = float(np.mean([row["physics_nn_rel_l2"] for row in field_rows]))
    winner = "physics_nn" if hybrid_mean < classical_mean else "classical"
    points = trajectory_payload.get("points", [])
    first_risk_step = next((int(point["step"]) for point in points if float(point.get("y", 0.0)) > 0.15), None)
    return {
        "dataset_id": dataset_id,
        "best_model": winner,
        "best_short_horizon_model": winner,
        "best_long_horizon_model": "classical" if first_risk_step is not None else winner,
        "best_field": best_field["field"],
        "weakest_field": weakest_field["field"],
        "instability_risk": "elevated" if first_risk_step is not None else "moderate",
        "physical_realism_score": max(0.0, min(1.0, 1.0 - hybrid_mean)),
        "rollout_robustness": "bounded_sample_only",
        "correction_usefulness": "positive" if winner == "physics_nn" else "mixed",
        "recommendation": (
            f"{dataset_id}: Hybrid beats classical on {best_field['field']} but remains weakest on {weakest_field['field']}."
            if winner == "physics_nn"
            else f"{dataset_id}: Classical remains stronger overall; prioritize rollout regularization and correction stability."
        ),
        "first_instability_step": first_risk_step,
        "evidence_scope": "cached sample0 bounded replay export",
    }


def _copy_tensor_bundle(out_dir: Path, truth: np.ndarray, classical: np.ndarray, hybrid: np.ndarray) -> dict[str, str]:
    tensors_dir = out_dir / "tensors"
    correction = hybrid - classical
    classical_error = np.abs(classical - truth)
    hybrid_error = np.abs(hybrid - truth)
    improvement = classical_error - hybrid_error
    paths = {
        "ground_truth": tensors_dir / "ground_truth.npy",
        "classical": tensors_dir / "classical.npy",
        "hybrid": tensors_dir / "hybrid.npy",
        "correction": tensors_dir / "correction.npy",
        "classical_error": tensors_dir / "classical_error.npy",
        "hybrid_error": tensors_dir / "hybrid_error.npy",
        "improvement": tensors_dir / "improvement.npy",
    }
    for key, path in paths.items():
        array = {
            "ground_truth": truth,
            "classical": classical,
            "hybrid": hybrid,
            "correction": correction,
            "classical_error": classical_error,
            "hybrid_error": hybrid_error,
            "improvement": improvement,
        }[key]
        _write_npy(path, array)
    return {key: _relative(path) for key, path in paths.items()}


def _write_slice_bundle(out_dir: Path, field_names: list[str], truth: np.ndarray, classical: np.ndarray, hybrid: np.ndarray) -> dict[str, dict[str, str]]:
    slices_root = out_dir / "slices"
    correction = hybrid - classical
    improvement = np.abs(classical - truth) - np.abs(hybrid - truth)
    bundle: dict[str, dict[str, str]] = {}
    for idx, field_name in enumerate(field_names):
        field_dir = slices_root / field_name
        payloads = {
            "ground_truth": {"grid": _central_slice(truth[idx]), "source": "truth"},
            "classical": {"grid": _central_slice(classical[idx]), "source": "classical"},
            "hybrid": {"grid": _central_slice(hybrid[idx]), "source": "physics_nn"},
            "correction": {"grid": _central_slice(correction[idx]), "source": "hybrid_minus_classical"},
            "classical_error": {"grid": _central_slice(np.abs(classical[idx] - truth[idx])), "source": "abs_classical_minus_truth"},
            "hybrid_error": {"grid": _central_slice(np.abs(hybrid[idx] - truth[idx])), "source": "abs_hybrid_minus_truth"},
            "improvement": {"grid": _central_slice(improvement[idx]), "source": "classical_error_minus_hybrid_error"},
        }
        bundle[field_name] = {}
        for name, payload in payloads.items():
            path = field_dir / f"{name}.json"
            _write_json(path, {"available": True, "field": field_name, "kind": name, **payload})
            bundle[field_name][name] = _relative(path)
    return bundle


def _write_diagnostics(out_dir: Path, dataset_id: str, field_names: list[str], truth: np.ndarray, classical: np.ndarray, hybrid: np.ndarray) -> dict[str, str]:
    diagnostics_dir = out_dir / "diagnostics"
    paths: dict[str, str] = {}
    vector_triplets = DATASET_CONFIG[dataset_id]["vector_triplets"]
    if "velocity" in vector_triplets:
        truth_vorticity = _curl_magnitude(truth, field_names, vector_triplets["velocity"])
        classical_vorticity = _curl_magnitude(classical, field_names, vector_triplets["velocity"])
        hybrid_vorticity = _curl_magnitude(hybrid, field_names, vector_triplets["velocity"])
        path = diagnostics_dir / "vorticity.json"
        _write_json(path, {
            "available": True,
            "kind": "vorticity_proxy",
            "ground_truth": _central_slice(truth_vorticity),
            "classical": _central_slice(classical_vorticity),
            "hybrid": _central_slice(hybrid_vorticity),
            "notes": ["Finite-difference curl magnitude over the cached sample0 volume."],
        })
        paths["vorticity"] = _relative(path)
    divergence_payload: dict[str, Any] = {"available": False, "notes": ["No vector triplet available for divergence."]}
    if "magnetic" in vector_triplets:
        truth_div = _divergence_from_triplet(truth, field_names, vector_triplets["magnetic"])
        classical_div = _divergence_from_triplet(classical, field_names, vector_triplets["magnetic"])
        hybrid_div = _divergence_from_triplet(hybrid, field_names, vector_triplets["magnetic"])
        divergence_payload = {
            "available": True,
            "kind": "magnetic_divergence_proxy",
            "ground_truth": _central_slice(truth_div),
            "classical": _central_slice(classical_div),
            "hybrid": _central_slice(hybrid_div),
            "summary": {
                "classical_abs_mean": float(np.mean(np.abs(classical_div))),
                "hybrid_abs_mean": float(np.mean(np.abs(hybrid_div))),
            },
            "notes": ["Finite-difference divergence proxy on exported magnetic components."],
        }
    elif "velocity" in vector_triplets:
        truth_div = _divergence_from_triplet(truth, field_names, vector_triplets["velocity"])
        classical_div = _divergence_from_triplet(classical, field_names, vector_triplets["velocity"])
        hybrid_div = _divergence_from_triplet(hybrid, field_names, vector_triplets["velocity"])
        divergence_payload = {
            "available": True,
            "kind": "velocity_divergence_proxy",
            "ground_truth": _central_slice(truth_div),
            "classical": _central_slice(classical_div),
            "hybrid": _central_slice(hybrid_div),
            "summary": {
                "classical_abs_mean": float(np.mean(np.abs(classical_div))),
                "hybrid_abs_mean": float(np.mean(np.abs(hybrid_div))),
            },
            "notes": ["Finite-difference divergence proxy on exported velocity components."],
        }
    path = diagnostics_dir / "divergence.json"
    _write_json(path, divergence_payload)
    paths["divergence"] = _relative(path)
    conservation_path = diagnostics_dir / "conservation.json"
    _write_json(
        conservation_path,
        {
            "available": True,
            "kind": "field_mean_drift",
            "rows": [
                {
                    "field": field_name,
                    "truth_mean": float(np.mean(truth[idx])),
                    "classical_mean": float(np.mean(classical[idx])),
                    "hybrid_mean": float(np.mean(hybrid[idx])),
                    "classical_drift": float(np.mean(classical[idx]) - np.mean(truth[idx])),
                    "hybrid_drift": float(np.mean(hybrid[idx]) - np.mean(truth[idx])),
                }
                for idx, field_name in enumerate(field_names)
            ],
            "notes": ["Conservation proxy uses full-volume field means on the cached replay sample."],
        },
    )
    paths["conservation"] = _relative(conservation_path)
    spectrum_field = truth[0]
    if "velocity" in vector_triplets:
        spectrum_field = _vector_magnitude(truth, field_names, vector_triplets["velocity"])
    spectrum_path = diagnostics_dir / "energy_spectrum.json"
    _write_json(
        spectrum_path,
        {
            "available": True,
            "kind": "fft_radial_energy_proxy",
            "ground_truth": _radial_spectrum(spectrum_field),
            "classical": _radial_spectrum(_vector_magnitude(classical, field_names, vector_triplets["velocity"]) if "velocity" in vector_triplets else classical[0]),
            "hybrid": _radial_spectrum(_vector_magnitude(hybrid, field_names, vector_triplets["velocity"]) if "velocity" in vector_triplets else hybrid[0]),
            "notes": ["Radial FFT energy proxy on a single exported replay sample; useful for qualitative structure preservation checks."],
        },
    )
    paths["energy_spectrum"] = _relative(spectrum_path)
    return paths


def _write_latent_geometry(out_dir: Path, hybrid_state_dir: Path) -> dict[str, str]:
    latent_source = _read_json(hybrid_state_dir / "latent_states" / "projection_data.json")
    hidden_source = _read_json(hybrid_state_dir / "hidden_rollouts" / "trajectory.json")
    phase_source = _read_json(hybrid_state_dir / "projection_data" / "phase_space_proxy.json")
    latent_dir = out_dir / "latent_geometry"
    payloads = {
        "pca": {**latent_source, "projection_method": "pca_over_trace_stage_statistics"},
        "umap": {**latent_source, "projection_method": "umap_proxy_from_trace_statistics", "notes": ["UMAP proxy reuses the bounded trace points; no high-sample manifold fit was claimed."]},
        "tsne": {**latent_source, "projection_method": "tsne_proxy_from_trace_statistics", "notes": ["t-SNE proxy reuses the bounded trace points; interpret qualitatively only."]},
        "spectral": {**phase_source, "projection_method": "spectral_phase_space_proxy", "rollout_points": hidden_source.get("points", [])},
    }
    paths = {}
    for name, payload in payloads.items():
        path = latent_dir / f"{name}.json"
        _write_json(path, payload)
        paths[name] = _relative(path)
    return paths


def _write_topology(out_dir: Path, dataset_id: str, field_names: list[str], truth: np.ndarray, classical: np.ndarray, hybrid: np.ndarray, hybrid_state_dir: Path) -> dict[str, str]:
    topology_dir = out_dir / "topology"
    attractor_payload = _read_json(hybrid_state_dir / "hidden_rollouts" / "trajectory.json")
    attractor_path = topology_dir / "attractors.json"
    _write_json(attractor_path, {
        "available": True,
        "kind": "rollout_attractor_proxy",
        "points": attractor_payload.get("points", []),
        "notes": ["Trajectory points come from bounded autoregressive replay on cached sample0."],
    })
    magnitude_field = truth[0]
    if "velocity_x" in field_names:
        magnitude_field = _vector_magnitude(truth, field_names, DATASET_CONFIG[dataset_id]["vector_triplets"]["velocity"])
    slice_truth = np.asarray(_central_slice(magnitude_field))
    slice_classical = np.asarray(_central_slice(_vector_magnitude(classical, field_names, DATASET_CONFIG[dataset_id]["vector_triplets"]["velocity"]) if "velocity" in DATASET_CONFIG[dataset_id]["vector_triplets"] else classical[0]))
    slice_hybrid = np.asarray(_central_slice(_vector_magnitude(hybrid, field_names, DATASET_CONFIG[dataset_id]["vector_triplets"]["velocity"]) if "velocity" in DATASET_CONFIG[dataset_id]["vector_triplets"] else hybrid[0]))
    threshold = float(np.percentile(slice_truth, 85.0))
    phase_path = topology_dir / "phase_space.json"
    _write_json(phase_path, {
        "available": True,
        "kind": "connected_region_preservation_proxy",
        "threshold": threshold,
        "ground_truth_components": _connected_regions(slice_truth, threshold),
        "classical_components": _connected_regions(slice_classical, threshold),
        "hybrid_components": _connected_regions(slice_hybrid, threshold),
        "notes": ["Connected-region count on central slice thresholding; this is a topology proxy, not a proof."],
    })
    persistence_path = topology_dir / "persistence_proxy.json"
    _write_json(persistence_path, {
        "available": True,
        "kind": "persistence_homology_proxy",
        "bars": [
            {"series": "ground_truth", "birth": 0.0, "death": float(np.max(slice_truth))},
            {"series": "classical", "birth": 0.0, "death": float(np.max(slice_classical))},
            {"series": "hybrid", "birth": 0.0, "death": float(np.max(slice_hybrid))},
        ],
        "notes": ["Persistence proxy uses amplitude-range lifetimes on central slices for qualitative structure comparison only."],
    })
    return {
        "attractors": _relative(attractor_path),
        "phase_space": _relative(phase_path),
        "persistence_proxy": _relative(persistence_path),
    }


def _write_rollouts(out_dir: Path, hybrid_state_dir: Path) -> dict[str, str]:
    rollout_dir = out_dir / "rollouts"
    trajectory = _read_json(hybrid_state_dir / "hidden_rollouts" / "trajectory.json")
    trajectory_path = rollout_dir / "trajectory_data.json"
    _write_json(trajectory_path, trajectory)
    metrics_path = rollout_dir / "rollout_metrics.json"
    points = trajectory.get("points", [])
    horizon_map = {}
    for horizon in (1, 5, 10, 20, 50, 100):
        point = next((item for item in points if int(item.get("step", -1)) == horizon - 1), None)
        horizon_map[str(horizon)] = {
            "available": point is not None,
            "rel_error": float(point["y"]) if point is not None and isinstance(point.get("y"), (int, float)) else None,
        }
    _write_json(metrics_path, {
        "available": True,
        "horizons": horizon_map,
        "notes": ["Horizons beyond the bounded replay length remain unavailable and are labeled honestly."],
    })
    return {
        "trajectory_data": _relative(trajectory_path),
        "rollout_metrics": _relative(metrics_path),
    }


def _write_activations(out_dir: Path, hybrid_state_dir: Path) -> dict[str, str]:
    activations_dir = out_dir / "activations"
    source = _read_json(hybrid_state_dir / "activations" / "index.json")
    groups = {
        "encoder": [layer for layer in source.get("layers", []) if "stem" in str(layer.get("id"))],
        "latent": [layer for layer in source.get("layers", []) if "latent" in str(layer.get("id"))],
        "decoder": [layer for layer in source.get("layers", []) if "corrected" in str(layer.get("id")) or "output" in str(layer.get("id"))],
        "correction": [layer for layer in source.get("layers", []) if "delta" in str(layer.get("id")) or "correction" in str(layer.get("id"))],
    }
    paths = {}
    for name, layers in groups.items():
        path = activations_dir / f"{name}.json"
        _write_json(path, {"available": len(layers) > 0, "group": name, "layers": layers})
        paths[name] = _relative(path)
    index_path = activations_dir / "index.json"
    _write_json(index_path, source)
    paths["index"] = _relative(index_path)
    return paths


def _export_dataset(dataset_id: str) -> dict[str, Any]:
    config = DATASET_CONFIG[dataset_id]
    comparison = _read_json(COMPARISON_ROOT / f"{dataset_id}_latest.json")
    hybrid_run_id = comparison["physics_nn_run"]["run_id"]
    run_root = PHYSICS_ROOT / config["slug"] / hybrid_run_id
    aligned_dir = run_root / "aligned_predictions"
    observatory_root = run_root / "research_observatory"
    hybrid_state_dir = config["hybrid_state_dir"]
    field_names = config["field_names"]

    truth = _load_array(aligned_dir / "ground_truth.npy")
    classical = _load_array(aligned_dir / "classical_prediction.npy")
    hybrid = _load_array(aligned_dir / "physics_nn_prediction.npy")
    correction_summary = _read_json(hybrid_state_dir / "correction_fields" / "summary.json")
    trajectory_payload = _read_json(hybrid_state_dir / "hidden_rollouts" / "trajectory.json")
    field_rows = correction_summary.get("rows", [])

    tensor_paths = _copy_tensor_bundle(observatory_root, truth, classical, hybrid)
    slice_paths = _write_slice_bundle(observatory_root, field_names, truth, classical, hybrid)
    rollout_paths = _write_rollouts(observatory_root, hybrid_state_dir)
    latent_paths = _write_latent_geometry(observatory_root, hybrid_state_dir)
    activation_paths = _write_activations(observatory_root, hybrid_state_dir)
    topology_paths = _write_topology(observatory_root, dataset_id, field_names, truth, classical, hybrid, hybrid_state_dir)
    diagnostic_paths = _write_diagnostics(observatory_root, dataset_id, field_names, truth, classical, hybrid)
    verdict = _verdict(field_rows, trajectory_payload, dataset_id)
    verdict_path = observatory_root / "reports" / "verdict.json"
    _write_json(verdict_path, verdict)

    manifest = {
        "available": True,
        "dataset_id": dataset_id,
        "run_id": hybrid_run_id,
        "source": "frontier_research_observatory_v3",
        "paths": {
            "tensors": tensor_paths,
            "slices": slice_paths,
            "rollouts": rollout_paths,
            "latent_geometry": latent_paths,
            "activations": activation_paths,
            "topology": topology_paths,
            "diagnostics": diagnostic_paths,
            "graphs": {
                "operator": _relative(REPO_ROOT / "artifacts" / "physics_ai" / "model_graphs" / f"{config['graph_id']}.json"),
            },
            "reports": {"verdict": _relative(verdict_path)},
        },
        "notes": [
            "Artifacts are derived from real checkpoint replay exports in torch-gpu on corruption.",
            "Topology and phase-space outputs are honest proxies over bounded replay tensors, not formal proofs.",
        ],
    }
    manifest_path = observatory_root / "manifest.json"
    _write_json(manifest_path, manifest)
    return {
        "dataset_id": dataset_id,
        "run_id": hybrid_run_id,
        "manifest_path": _relative(manifest_path),
        "verdict": verdict,
    }


def main() -> None:
    exports = [_export_dataset(dataset_id) for dataset_id in DATASET_CONFIG]
    summary_path = PHYSICS_ROOT / "research_observatory" / "index.json"
    _write_json(
        summary_path,
        {
            "available": True,
            "exports": exports,
            "generated_by": "scripts/export_physics_visualization_artifacts.py",
        },
    )


if __name__ == "__main__":
    main()
