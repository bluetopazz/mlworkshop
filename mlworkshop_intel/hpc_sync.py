from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

RunHealth = Literal[
    "active-looking",
    "completed-looking",
    "failed-looking",
    "stale",
    "unknown",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_from_timestamp(timestamp: float | None) -> str | None:
    if timestamp is None:
        return None
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def read_text_lossy(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


@dataclass
class SlurmLogSummary:
    path: str
    job_id: str | None = None
    job_name: str | None = None
    host: str | None = None
    start: str | None = None
    end: str | None = None
    pwd: str | None = None
    python: str | None = None
    torchrun: str | None = None
    cuda_visible_devices: str | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    last_lines: list[str] = field(default_factory=list)
    status: RunHealth = "unknown"


@dataclass
class TrainingMetricSeries:
    path: str
    rows: list[dict[str, Any]] = field(default_factory=list)
    malformed_rows: list[dict[str, Any]] = field(default_factory=list)
    latest_step: int | None = None
    max_step: int | None = None
    latest_stage: str | None = None
    latest_train_loss: float | None = None
    latest_val_loss: float | None = None
    latest_grad_norm: float | None = None
    latest_lr: float | None = None
    latest_tokens_per_sec: float | None = None
    latest_memory_gib: float | None = None
    first_step: int | None = None
    row_count: int = 0


@dataclass
class RunImport:
    id: str
    source_path: str
    imported_at: str
    source_mtime: str | None
    source_files: list[str]
    log: SlurmLogSummary | None
    metrics: TrainingMetricSeries | None
    health: RunHealth
    freshness_hours: float | None
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class HpcSyncSummary:
    generated_at: str
    sync_root: str
    imports: list[RunImport]
    latest_import: RunImport | None
    warnings: list[str]
    safety: dict[str, bool | str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_slurm_log(path: Path | str) -> SlurmLogSummary:
    path = Path(path)
    text = read_text_lossy(path)
    lines = text.splitlines()
    summary = SlurmLogSummary(path=str(path), last_lines=lines[-16:])

    filename_match = re.search(r"-(\d+)\.out$", path.name)
    if filename_match:
        summary.job_id = filename_match.group(1)
    if path.name.endswith(".out"):
        summary.job_name = path.name.rsplit("-", 1)[0]

    field_patterns = {
        "job_id": r"^JOB_ID:\s*(.+)$",
        "host": r"^HOST:\s*(.+)$",
        "start": r"^START:\s*(.+)$",
        "end": r"^END:\s*(.+)$",
        "pwd": r"^PWD:\s*(.+)$",
        "python": r"^PYTHON:\s*(.+)$",
        "torchrun": r"^TORCHRUN:\s*(.+)$",
        "cuda_visible_devices": r"^CUDA_VISIBLE_DEVICES:\s*(.+)$",
    }
    for line in lines:
        stripped = line.strip()
        for field_name, pattern in field_patterns.items():
            match = re.match(pattern, stripped)
            if match:
                setattr(summary, field_name, match.group(1).strip())

        lower = stripped.lower()
        if any(
            marker in lower
            for marker in (
                "traceback",
                "runtimeerror",
                "cuda out of memory",
                "slurmstepd: error",
                "exited with exit code",
                "cancelled",
                "failed",
            )
        ):
            summary.errors.append(stripped)
        elif any(marker in lower for marker in ("warning", "warn:", "no checkpoint found")):
            summary.warnings.append(stripped)

    if summary.errors:
        summary.status = "failed-looking"
    elif summary.end:
        summary.status = "completed-looking"
    elif summary.start or summary.host or summary.job_id:
        summary.status = "active-looking"
    else:
        summary.status = "unknown"

    return summary


def numeric_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_metrics_jsonl(path: Path | str) -> TrainingMetricSeries:
    path = Path(path)
    series = TrainingMetricSeries(path=str(path))
    if not path.exists():
        series.malformed_rows.append({"line": 0, "error": "metrics file does not exist"})
        return series

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                series.malformed_rows.append(
                    {"line": line_number, "error": str(exc), "text": raw[:240]}
                )
                continue
            if not isinstance(record, dict):
                series.malformed_rows.append(
                    {"line": line_number, "error": "metric row is not a JSON object"}
                )
                continue
            series.rows.append(record)

    series.row_count = len(series.rows)
    if not series.rows:
        return series

    steps = [int(row["step"]) for row in series.rows if isinstance(row.get("step"), int)]
    if steps:
        series.first_step = min(steps)
        series.max_step = max(steps)
    latest = series.rows[-1]
    if isinstance(latest.get("step"), int):
        series.latest_step = int(latest["step"])
    series.latest_stage = str(latest.get("stage")) if latest.get("stage") is not None else None
    series.latest_train_loss = numeric_or_none(latest.get("train_loss"))
    series.latest_val_loss = numeric_or_none(latest.get("val_loss"))
    series.latest_grad_norm = numeric_or_none(latest.get("grad_norm"))
    series.latest_lr = numeric_or_none(latest.get("lr"))
    series.latest_tokens_per_sec = numeric_or_none(latest.get("tokens_per_sec"))
    memory = latest.get("max_memory_gib", latest.get("rank0_max_reserved_gib"))
    series.latest_memory_gib = numeric_or_none(memory)
    return series


def discover_import_dirs(sync_root: Path) -> list[Path]:
    if not sync_root.exists():
        return []
    dirs: set[Path] = set()
    for path in sync_root.rglob("*"):
        if not path.is_file():
            continue
        if path.name == "metrics.jsonl" or path.suffix == ".out":
            dirs.add(path.parent)
    return sorted(dirs)


def latest_mtime(paths: list[Path]) -> float | None:
    timestamps = [path.stat().st_mtime for path in paths if path.exists()]
    return max(timestamps) if timestamps else None


def classify_health(
    log: SlurmLogSummary | None,
    metrics: TrainingMetricSeries | None,
    age_hours: float | None,
) -> RunHealth:
    if log and log.status == "failed-looking":
        return "failed-looking"
    if log and log.status == "completed-looking":
        return "completed-looking"
    if age_hours is not None and age_hours > 24:
        return "stale"
    if metrics and metrics.row_count > 0:
        return "active-looking"
    if log:
        return log.status
    return "unknown"


def build_run_import(import_dir: Path, generated_at: datetime) -> RunImport:
    log_paths = sorted(import_dir.glob("*.out"), key=lambda item: item.stat().st_mtime)
    metric_paths = sorted(import_dir.glob("metrics.jsonl"), key=lambda item: item.stat().st_mtime)
    source_files = log_paths + metric_paths
    mtime = latest_mtime(source_files)
    age_hours = None if mtime is None else (generated_at.timestamp() - mtime) / 3600

    log = parse_slurm_log(log_paths[-1]) if log_paths else None
    metrics = parse_metrics_jsonl(metric_paths[-1]) if metric_paths else None

    warnings: list[str] = []
    if not log:
        warnings.append("No Slurm log found in this import snapshot.")
    if not metrics:
        warnings.append("No metrics.jsonl found in this import snapshot.")
    if metrics and metrics.malformed_rows:
        warnings.append(f"{len(metrics.malformed_rows)} malformed metric row(s) skipped.")

    health = classify_health(log, metrics, age_hours)
    if health == "stale":
        warnings.append("Snapshot is older than 24 hours and may not reflect the remote run.")

    return RunImport(
        id=import_dir.relative_to(import_dir.parents[0]).as_posix()
        if import_dir.parent != import_dir
        else import_dir.name,
        source_path=str(import_dir),
        imported_at=generated_at.isoformat(),
        source_mtime=iso_from_timestamp(mtime),
        source_files=[str(path) for path in source_files],
        log=log,
        metrics=metrics,
        health=health,
        freshness_hours=None if age_hours is None else round(age_hours, 3),
        warnings=warnings,
    )


def build_hpc_sync_summary(sync_root: Path | str) -> HpcSyncSummary:
    sync_root = Path(sync_root)
    generated_at = utc_now()
    warnings: list[str] = []

    if not sync_root.exists():
        warnings.append("Sync root does not exist yet. Create it and copy Slurm logs/metrics snapshots into it.")
        imports: list[RunImport] = []
    else:
        imports = [build_run_import(path, generated_at) for path in discover_import_dirs(sync_root)]
        if not imports:
            warnings.append("No Slurm .out files or metrics.jsonl files found under the sync root.")

    latest = max(
        imports,
        key=lambda item: item.source_mtime or "",
        default=None,
    )
    return HpcSyncSummary(
        generated_at=generated_at.isoformat(),
        sync_root=str(sync_root),
        imports=imports,
        latest_import=latest,
        warnings=warnings,
        safety={
            "manual_sync_only": True,
            "ssh_disabled": True,
            "slurm_mutation_disabled": True,
            "checkpoint_download_disabled": True,
            "mode": "snapshot-based, not live remote telemetry",
        },
    )


def summary_to_json(summary: HpcSyncSummary) -> str:
    return json.dumps(summary.to_dict(), indent=2, sort_keys=True)
