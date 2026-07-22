from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from physics_ai.schemas import PhysicsVisualizationArtifact


def _sample_points(volume: np.ndarray, *, limit: int = 512) -> list[dict[str, float]]:
    flat = np.abs(volume).ravel()
    if flat.size == 0:
        return []
    k = min(limit, flat.size)
    idx = np.argpartition(flat, -k)[-k:]
    dims = volume.shape
    points: list[dict[str, float]] = []
    for flat_index in idx:
        z, y, x = np.unravel_index(int(flat_index), dims)
        points.append({"x": float(x), "y": float(y), "z": float(z), "value": float(volume[z, y, x])})
    return points


def build_visualization_summary(npz_path: str | Path, out_dir: str | Path, *, dataset_id: str) -> list[PhysicsVisualizationArtifact]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = np.load(Path(npz_path))
    traj = payload["traj"]
    meta = json.loads(str(payload["meta_json"].tolist()))
    field = str(meta.get("field_name", "unknown"))
    center_axis = traj.shape[1] // 2

    slice_payload = {
        "dataset_id": dataset_id,
        "field": field,
        "timesteps": [frame[center_axis].astype(float).tolist() for frame in traj],
        "meta": meta,
    }
    slice_path = out_dir / f"{field}_slices.json"
    slice_path.write_text(json.dumps(slice_payload), encoding="utf-8")

    volume_payload = {
        "dataset_id": dataset_id,
        "field": field,
        "timepoints": [
            {"timestep": index, "points": _sample_points(frame)}
            for index, frame in enumerate(traj)
        ],
        "meta": meta,
    }
    volume_path = out_dir / f"{field}_volume_points.json"
    volume_path.write_text(json.dumps(volume_payload), encoding="utf-8")

    return [
        PhysicsVisualizationArtifact(
            field=field,
            kind="slice_grid",
            label=f"{field} central slices",
            path=str(slice_path),
            source=str(npz_path),
            timestep_count=int(traj.shape[0]),
            metadata={"dataset_id": dataset_id},
        ),
        PhysicsVisualizationArtifact(
            field=field,
            kind="volume_points",
            label=f"{field} sparse volume points",
            path=str(volume_path),
            source=str(npz_path),
            timestep_count=int(traj.shape[0]),
            metadata={"dataset_id": dataset_id, "point_limit": 512},
        ),
    ]
