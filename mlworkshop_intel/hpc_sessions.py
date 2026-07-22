from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal


SessionScope = Literal["control_host", "slurm_allocation", "managed_worker"]
SessionStatus = Literal[
    "running",
    "pending",
    "worker_reachable",
    "worker_unreachable",
    "stale",
    "stopped",
    "completed",
]


@dataclass(frozen=True)
class HpcControlPlane:
    hostname: str | None
    node_role: str


@dataclass(frozen=True)
class HpcSession:
    id: str
    title: str
    scope: SessionScope
    launch_mode: str
    status: SessionStatus
    status_label: str
    domain: str
    template_id: str | None
    experiment_id: str | None
    job_id: str | None
    job_name: str | None
    node: str | None
    partition: str | None
    worker_url: str | None
    worker_reachable: bool
    runtime_state_fresh: bool
    stale_reason: str | None
    started_at: str | None
    updated_at: str
    attach_instructions: tuple[str, ...]
    artifacts_root: str | None
    logs: tuple[str, ...]


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _runtime_dir(repo_root: Path) -> Path:
    return repo_root / "artifacts" / "runtime"


def _sessions_dir(repo_root: Path) -> Path:
    return _runtime_dir(repo_root) / "sessions"


def read_runtime_state(repo_root: Path | str) -> dict[str, Any] | None:
    repo_root = Path(repo_root).resolve()
    path = _runtime_dir(repo_root) / "runtime_state.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def session_is_stale(
    runtime_state: dict[str, Any] | None,
    *,
    active_job_ids: set[str] | None = None,
    worker_reachable: bool = False,
) -> tuple[bool, str | None]:
    if not runtime_state:
        return False, None

    status = str(runtime_state.get("status") or "").lower()
    if status in {"stopped", "failed", "dead"}:
        return True, f"runtime_state status is {status}"

    active_job_ids = active_job_ids or set()
    job_id = runtime_state.get("job_id")
    job_id_value = str(job_id) if job_id is not None else None
    if job_id_value and job_id_value not in active_job_ids and not worker_reachable:
        return True, f"runtime_state job {job_id_value} is not present in active Slurm jobs"

    return False, None


def build_managed_worker_session(
    runtime_state: dict[str, Any],
    *,
    hostname: str | None = None,
    node_role: str = "unknown",
    active_job_ids: set[str] | None = None,
    worker_reachable: bool = False,
) -> HpcSession:
    active_job_ids = active_job_ids or set()
    stale, stale_reason = session_is_stale(runtime_state, active_job_ids=active_job_ids, worker_reachable=worker_reachable)
    raw_status = str(runtime_state.get("status") or "unknown").lower()
    if stale:
        status = "stale"
        status_label = "STALE RUNTIME STATE"
    elif worker_reachable:
        status = "worker_reachable"
        status_label = "WORKER REACHABLE"
    elif runtime_state.get("job_id") and str(runtime_state.get("job_id")) in active_job_ids:
        status = "worker_unreachable"
        status_label = "WORKER UNREACHABLE"
    elif raw_status == "stopped":
        status = "stopped"
        status_label = "STOPPED"
    else:
        status = "running"
        status_label = raw_status.replace("_", " ").upper() or "RUNNING"

    node = runtime_state.get("node")
    worker_url = runtime_state.get("url")
    attach_lines = []
    if node:
        attach_lines.append(f"ssh {node}")
    if node and runtime_state.get("job_id"):
        attach_lines.append(f"srun --jobid={runtime_state['job_id']} --pty bash -l")
    if not attach_lines and hostname:
        attach_lines.append(f"Control host: {hostname} ({node_role})")

    return HpcSession(
        id=f"worker-{runtime_state.get('job_id') or 'runtime'}",
        title="Transformer Model Server",
        scope="managed_worker",
        launch_mode="persistent_service",
        status=status,
        status_label=status_label,
        domain="transformer",
        template_id="start-model-server",
        experiment_id="transformer-model-server",
        job_id=str(runtime_state.get("job_id")) if runtime_state.get("job_id") is not None else None,
        job_name="mlworkshop_model_server",
        node=str(node) if node is not None else None,
        partition=None,
        worker_url=str(worker_url) if worker_url else None,
        worker_reachable=worker_reachable,
        runtime_state_fresh=not stale,
        stale_reason=stale_reason,
        started_at=str(runtime_state.get("started_at")) if runtime_state.get("started_at") else None,
        updated_at=_now().isoformat(),
        attach_instructions=tuple(attach_lines),
        artifacts_root="artifacts/runtime",
        logs=("logs/",),
    )


def persist_sessions(repo_root: Path | str, sessions: list[HpcSession]) -> list[Path]:
    repo_root = Path(repo_root).resolve()
    directory = _sessions_dir(repo_root)
    directory.mkdir(parents=True, exist_ok=True)

    written_paths: list[Path] = []
    for session in sessions:
        path = directory / f"{session.id}.json"
        path.write_text(json.dumps(asdict(session), indent=2, sort_keys=True), encoding="utf-8")
        written_paths.append(path)

    index = directory / "index.json"
    index.write_text(
        json.dumps(
            {
                "generated_at": _now().isoformat(),
                "sessions": [session.id for session in sessions],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    written_paths.append(index)
    return written_paths


def load_persisted_sessions(repo_root: Path | str) -> list[dict[str, Any]]:
    repo_root = Path(repo_root).resolve()
    directory = _sessions_dir(repo_root)
    if not directory.exists():
        return []

    sessions: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        if path.name == "index.json":
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            sessions.append(payload)
    return sessions
