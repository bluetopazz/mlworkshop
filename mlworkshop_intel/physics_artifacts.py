from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from physics_ai.schemas import PhysicsEvalReport, PhysicsRunManifest


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def physics_root(repo_root: Path | str) -> Path:
    return Path(repo_root).resolve() / "artifacts" / "physics_ai"


def dataset_root(repo_root: Path | str, dataset_id: str) -> Path:
    slug = "mhd" if dataset_id == "MHD_64" else "turbulence"
    return physics_root(repo_root) / slug


def run_root(repo_root: Path | str, dataset_id: str, run_id: str) -> Path:
    return dataset_root(repo_root, dataset_id) / run_id


def comparisons_root(repo_root: Path | str) -> Path:
    return physics_root(repo_root) / "comparisons"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_run_bundle(
    repo_root: Path | str,
    manifest: PhysicsRunManifest,
    report: PhysicsEvalReport,
    visualizations: dict[str, Any],
    *,
    extras: dict[str, Any] | None = None,
) -> dict[str, str]:
    root = run_root(repo_root, manifest.dataset_id, manifest.run_id)
    metrics_payload = {
        "one_step_metrics": report.one_step_metrics,
        "rollout_metrics": report.rollout_metrics,
        "field_metrics": report.field_metrics,
        "diagnostics": report.diagnostics,
    }
    manifest_path = root / "manifest.json"
    report_path = root / "report.json"
    metrics_path = root / "metrics.json"
    visualizations_path = root / "visualizations.json"
    write_json(manifest_path, manifest.to_dict())
    write_json(report_path, report.to_dict())
    write_json(metrics_path, metrics_payload)
    write_json(visualizations_path, visualizations)
    paths = {
        "manifest": str(manifest_path),
        "report": str(report_path),
        "metrics": str(metrics_path),
        "visualizations": str(visualizations_path),
    }
    for name, payload in (extras or {}).items():
        extra_path = root / f"{name}.json"
        write_json(extra_path, payload)
        paths[name] = str(extra_path)
    return paths


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
