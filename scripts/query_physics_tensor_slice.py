from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]

DATASET_FIELDS: dict[str, list[str]] = {
    "turbulence_gravity_cooling": [
        "density",
        "pressure",
        "temperature",
        "velocity_x",
        "velocity_y",
        "velocity_z",
    ],
    "MHD_64": [
        "density",
        "magnetic_field_x",
        "magnetic_field_y",
        "magnetic_field_z",
        "velocity_x",
        "velocity_y",
        "velocity_z",
    ],
}


def _component_indices(field_names: list[str], triplet: tuple[str, str, str]) -> tuple[int, int, int]:
    return tuple(field_names.index(name) for name in triplet)  # type: ignore[return-value]


def _vector_magnitude(volume: np.ndarray, field_names: list[str], triplet: tuple[str, str, str]) -> np.ndarray:
    ix, iy, iz = _component_indices(field_names, triplet)
    return np.sqrt(volume[ix] ** 2 + volume[iy] ** 2 + volume[iz] ** 2)


def _curl_magnitude(volume: np.ndarray, field_names: list[str], triplet: tuple[str, str, str]) -> np.ndarray:
    ix, iy, iz = _component_indices(field_names, triplet)
    fx = volume[ix]
    fy = volume[iy]
    fz = volume[iz]
    curl_x = np.gradient(fz, axis=1) - np.gradient(fy, axis=2)
    curl_y = np.gradient(fx, axis=2) - np.gradient(fz, axis=0)
    curl_z = np.gradient(fy, axis=0) - np.gradient(fx, axis=1)
    return np.sqrt(curl_x**2 + curl_y**2 + curl_z**2)


def _divergence(volume: np.ndarray, field_names: list[str], triplet: tuple[str, str, str]) -> np.ndarray:
    ix, iy, iz = _component_indices(field_names, triplet)
    fx = volume[ix]
    fy = volume[iy]
    fz = volume[iz]
    return np.gradient(fx, axis=0) + np.gradient(fy, axis=1) + np.gradient(fz, axis=2)


def _resolve_vector_triplet(dataset_id: str, field: str, vector_field: str | None) -> tuple[str, str, str] | None:
    field_names = DATASET_FIELDS[dataset_id]
    if vector_field == "off":
        return None
    if vector_field == "velocity":
        triplet = ("velocity_x", "velocity_y", "velocity_z")
        return triplet if all(name in field_names for name in triplet) else None
    if vector_field == "magnetic":
        triplet = ("magnetic_field_x", "magnetic_field_y", "magnetic_field_z")
        return triplet if all(name in field_names for name in triplet) else None
    if dataset_id == "MHD_64" and (
        field.startswith("magnetic_field")
        or field in {"magnetic_magnitude", "divergence_proxy"}
    ):
        triplet = ("magnetic_field_x", "magnetic_field_y", "magnetic_field_z")
        return triplet if all(name in field_names for name in triplet) else None
    triplet = ("velocity_x", "velocity_y", "velocity_z")
    return triplet if all(name in field_names for name in triplet) else None


def _resolve_field(volume: np.ndarray, dataset_id: str, field: str) -> np.ndarray:
    field_names = DATASET_FIELDS[dataset_id]
    if field in field_names:
        return volume[field_names.index(field)]
    if field == "velocity_magnitude":
        return _vector_magnitude(volume, field_names, ("velocity_x", "velocity_y", "velocity_z"))
    if field == "magnetic_magnitude":
        return _vector_magnitude(volume, field_names, ("magnetic_field_x", "magnetic_field_y", "magnetic_field_z"))
    if field == "vorticity":
        return _curl_magnitude(volume, field_names, ("velocity_x", "velocity_y", "velocity_z"))
    if field == "divergence_proxy":
        if dataset_id == "MHD_64":
            return _divergence(volume, field_names, ("magnetic_field_x", "magnetic_field_y", "magnetic_field_z"))
        return _divergence(volume, field_names, ("velocity_x", "velocity_y", "velocity_z"))
    raise KeyError(field)


def _normalize_volume(array: np.ndarray) -> np.ndarray:
    volume = np.asarray(array, dtype=np.float32)
    if volume.ndim == 5:
        volume = volume[0]
    if volume.ndim != 4:
        raise ValueError(f"Unsupported tensor shape {tuple(volume.shape)}")
    return volume


def _slice_2d(field: np.ndarray, plane: str, depth: int | None) -> tuple[np.ndarray, int]:
    axis_map = {"yz": 0, "xz": 1, "xy": 2, "x": 0, "y": 1, "z": 2, "central": 2}
    axis = axis_map.get(plane, 2)
    max_depth = field.shape[axis] - 1
    use_depth = max_depth // 2 if depth is None else max(0, min(int(depth), max_depth))
    slice_2d = np.take(field, use_depth, axis=axis)
    return np.asarray(slice_2d, dtype=np.float32), use_depth


def _slice_vector_components(
    volume: np.ndarray,
    field_names: list[str],
    triplet: tuple[str, str, str],
    plane: str,
    depth: int | None,
) -> tuple[np.ndarray, np.ndarray, int]:
    ix, iy, iz = _component_indices(field_names, triplet)
    fx = volume[ix]
    fy = volume[iy]
    fz = volume[iz]
    canonical_plane = plane if plane in {"xy", "xz", "yz"} else "xy"
    if canonical_plane == "yz":
        axis = 0
        max_depth = fx.shape[axis] - 1
        use_depth = max_depth // 2 if depth is None else max(0, min(int(depth), max_depth))
        return np.take(fy, use_depth, axis=axis), np.take(fz, use_depth, axis=axis), use_depth
    if canonical_plane == "xz":
        axis = 1
        max_depth = fx.shape[axis] - 1
        use_depth = max_depth // 2 if depth is None else max(0, min(int(depth), max_depth))
        return np.take(fx, use_depth, axis=axis), np.take(fz, use_depth, axis=axis), use_depth
    axis = 2
    max_depth = fx.shape[axis] - 1
    use_depth = max_depth // 2 if depth is None else max(0, min(int(depth), max_depth))
    return np.take(fx, use_depth, axis=axis), np.take(fy, use_depth, axis=axis), use_depth


def _bilinear_sample(grid: np.ndarray, x: float, y: float) -> float:
    rows, cols = grid.shape
    x = float(np.clip(x, 0.0, cols - 1.0))
    y = float(np.clip(y, 0.0, rows - 1.0))
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1 = min(cols - 1, x0 + 1)
    y1 = min(rows - 1, y0 + 1)
    tx = x - x0
    ty = y - y0
    top = grid[y0, x0] * (1 - tx) + grid[y0, x1] * tx
    bottom = grid[y1, x0] * (1 - tx) + grid[y1, x1] * tx
    return float(top * (1 - ty) + bottom * ty)


def _make_streamlines(u: np.ndarray, v: np.ndarray, max_lines: int = 18, max_steps: int = 28) -> list[list[list[float]]]:
    rows, cols = u.shape
    magnitude = np.sqrt(u**2 + v**2)
    max_mag = float(np.max(magnitude))
    if not np.isfinite(max_mag) or max_mag <= 1e-8:
        return []
    streamlines: list[list[list[float]]] = []
    seed_y = np.linspace(1, max(rows - 2, 1), num=min(4, rows))
    seed_x = np.linspace(1, max(cols - 2, 1), num=min(5, cols))
    step_scale = 0.6
    for sy in seed_y:
        for sx in seed_x:
            if len(streamlines) >= max_lines:
                return streamlines
            x = float(sx)
            y = float(sy)
            points: list[list[float]] = []
            for _ in range(max_steps):
                if x < 0 or x > cols - 1 or y < 0 or y > rows - 1:
                    break
                vx = _bilinear_sample(u, x, y)
                vy = _bilinear_sample(v, x, y)
                speed = float(np.hypot(vx, vy))
                if not np.isfinite(speed) or speed <= 1e-6:
                    break
                points.append([
                    x / max(cols - 1, 1),
                    y / max(rows - 1, 1),
                ])
                x += (vx / speed) * step_scale
                y += (vy / speed) * step_scale
            if len(points) >= 4:
                streamlines.append(points)
    return streamlines


def _vector_payload(
    volume: np.ndarray,
    dataset_id: str,
    field: str,
    plane: str,
    depth: int | None,
    vector_field: str | None,
) -> dict[str, Any] | None:
    triplet = _resolve_vector_triplet(dataset_id, field, vector_field)
    if not triplet:
        return None
    u, v, use_depth = _slice_vector_components(volume, DATASET_FIELDS[dataset_id], triplet, plane, depth)
    u = np.asarray(u, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    magnitude = np.sqrt(u**2 + v**2)
    rows, cols = u.shape
    sample_rows = min(rows, 16)
    sample_cols = min(cols, 16)
    row_idx = np.linspace(0, rows - 1, num=sample_rows, dtype=int)
    col_idx = np.linspace(0, cols - 1, num=sample_cols, dtype=int)
    arrows: list[dict[str, float]] = []
    max_mag = float(np.max(magnitude))
    for y in row_idx:
      for x in col_idx:
        mag = float(magnitude[y, x])
        arrows.append({
            "x": float(x / max(cols - 1, 1)),
            "y": float(y / max(rows - 1, 1)),
            "u": float(u[y, x]),
            "v": float(v[y, x]),
            "magnitude": mag,
            "normalized": float(mag / max(max_mag, 1e-6)),
        })
    return {
        "basis": "magnetic" if triplet[0].startswith("magnetic_field") else "velocity",
        "plane": plane,
        "depth": use_depth,
        "u_grid": u.tolist(),
        "v_grid": v.tolist(),
        "magnitude_grid": magnitude.tolist(),
        "magnitude_stats": {
            "min": float(np.min(magnitude)),
            "max": float(np.max(magnitude)),
            "mean": float(np.mean(magnitude)),
            "std": float(np.std(magnitude)),
        },
        "arrows": arrows,
        "streamlines": _make_streamlines(u, v),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tensor-path", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--field", required=True)
    parser.add_argument("--plane", default="xy")
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--vector-field", default="auto")
    args = parser.parse_args()

    tensor_path = Path(args.tensor_path)
    if not tensor_path.is_absolute():
        tensor_path = REPO_ROOT / tensor_path
    volume = _normalize_volume(np.load(tensor_path).astype(np.float32))
    field = _resolve_field(volume, args.dataset_id, args.field)
    grid, depth = _slice_2d(field, args.plane, args.depth)

    payload: dict[str, Any] = {
        "available": True,
        "dataset_id": args.dataset_id,
        "field": args.field,
        "plane": args.plane,
        "depth": depth,
        "max_depth": int(field.shape[{"yz": 0, "xz": 1, "xy": 2, "x": 0, "y": 1, "z": 2, "central": 2}.get(args.plane, 2)] - 1),
        "grid": grid.tolist(),
        "stats": {
            "min": float(np.min(field)),
            "max": float(np.max(field)),
            "mean": float(np.mean(field)),
            "std": float(np.std(field)),
        },
        "source_path": str(tensor_path.relative_to(REPO_ROOT)),
    }
    vector_payload = _vector_payload(
        volume,
        args.dataset_id,
        args.field,
        args.plane,
        depth,
        args.vector_field,
    )
    if vector_payload:
        payload["vector_field"] = vector_payload
    print(json.dumps(payload, allow_nan=False))


if __name__ == "__main__":
    main()
