from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from physics_ai.schemas import PhysicsDatasetSchema


@dataclass(frozen=True)
class CanonicalSample:
    dataset_id: str
    field: str
    frames: tuple[list[list[float]], ...]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "field": self.field,
            "frames": self.frames,
            "metadata": self.metadata,
        }


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if value.startswith('"') and value.endswith('"'):
        return value[1:-1]
    if value.startswith("'") and value.endswith("'"):
        return value[1:-1]
    if value == "[]":
        return []
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def parse_simple_yaml(path: str | Path) -> dict[str, Any]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    root: dict[str, Any] = {}
    current_list_key: str | None = None
    current_map_key: str | None = None
    current_map_subkey: str | None = None

    for raw_line in lines:
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        line = raw_line.strip()

        if line.startswith("- "):
            if current_map_key:
                assert current_map_subkey is not None
                root[current_map_key][current_map_subkey].append(_parse_scalar(line[2:]))
            elif current_list_key:
                root[current_list_key].append(_parse_scalar(line[2:]))
            continue

        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()

        if indent == 0:
            current_list_key = None
            current_map_key = None
            current_map_subkey = None
            if not value:
                root[key] = []
                current_list_key = key
            else:
                root[key] = _parse_scalar(value)
        elif indent == 2 and current_list_key and key.isdigit():
            if not isinstance(root[current_list_key], dict):
                root[current_list_key] = {}
            if value:
                root[current_list_key][key] = [_parse_scalar(part.strip()) for part in value.split(",") if part.strip()]
                current_map_subkey = key
            else:
                root[current_list_key][key] = []
                current_map_key = current_list_key
                current_map_subkey = key
        else:
            if not value:
                root[key] = []
                current_map_key = key
                current_map_subkey = None
            else:
                root[key] = _parse_scalar(value)
    return root


def load_dataset_schema(path: str | Path) -> PhysicsDatasetSchema:
    payload = parse_simple_yaml(path)
    field_names = payload.get("field_names", {})
    scalar_fields = tuple(field_names.get("0", []) if isinstance(field_names, dict) else [])
    vector_fields = tuple(field_names.get("1", []) if isinstance(field_names, dict) else [])
    return PhysicsDatasetSchema(
        dataset_id=str(payload.get("dataset_name")),
        dimensionality=int(payload.get("n_spatial_dims", 0)),
        spatial_resolution=tuple(int(item) for item in payload.get("spatial_resolution", [])),
        boundary_conditions=tuple(str(item) for item in payload.get("boundary_condition_types", [])),
        scalar_fields=scalar_fields,
        vector_fields=vector_fields,
        derived_fields=_derived_fields_for_dataset(str(payload.get("dataset_name"))),
        constant_scalars=tuple(str(item) for item in payload.get("constant_scalar_names", [])),
        grid_type=str(payload.get("grid_type", "unknown")),
        n_files=int(payload.get("n_files", 0)),
        total_trajectories=sum(int(item) for item in payload.get("n_trajectories_per_file", [])),
        steps_per_trajectory=tuple(int(item) for item in payload.get("n_steps_per_trajectory", [])),
    )


def _derived_fields_for_dataset(dataset_id: str) -> tuple[str, ...]:
    if dataset_id == "MHD_64":
        return ("velocity_magnitude", "magnetic_magnitude", "divergence_b_proxy")
    if dataset_id == "turbulence_gravity_cooling":
        return ("velocity_magnitude", "dense_region_proxy")
    return ()


def load_quartet_visualization_source(path: str | Path, *, dataset_id: str) -> CanonicalSample:
    payload = np.load(Path(path))
    traj = payload["traj"]
    meta = json.loads(str(payload["meta_json"].tolist()))
    frames: list[list[list[float]]] = []
    center_axis = traj.shape[1] // 2
    for frame in traj:
        frames.append(frame[center_axis].astype(float).tolist())
    return CanonicalSample(
        dataset_id=dataset_id,
        field=str(meta.get("field_name", "unknown")),
        frames=tuple(frames),
        metadata=meta,
    )


def write_canonical_sample(path: str | Path, sample: CanonicalSample) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sample.to_dict(), indent=2), encoding="utf-8")


def read_canonical_sample(path: str | Path) -> CanonicalSample:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return CanonicalSample(
        dataset_id=str(payload["dataset_id"]),
        field=str(payload["field"]),
        frames=tuple(payload["frames"]),
        metadata=dict(payload["metadata"]),
    )
