from __future__ import annotations

from pathlib import Path

from .well_base import load_dataset_schema


def get_turbulence_dataset_schema(repo_root: Path | str):
    return load_dataset_schema(Path(repo_root) / "turbulence_gravity_cooling.yaml")
