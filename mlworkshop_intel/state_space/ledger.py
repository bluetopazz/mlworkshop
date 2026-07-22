from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class LedgerEvent:
    id: str
    event_type: str
    domain: str
    path: str | None
    title: str
    source: str
    provenance_refs: tuple[str, ...] = ()
    status: str | None = None
    created_at: str | None = None
    warnings: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["timestamp"] = self.created_at
        payload["provenance"] = {
            "refs": list(self.provenance_refs),
            **self.metadata,
        }
        payload["operational"] = self.event_type != "report"
        return payload


def _repo_root(repo_root: Path | str) -> Path:
    return Path(repo_root).resolve()


def _read_research_notes(repo_root: Path) -> list[dict[str, Any]]:
    path = repo_root / "artifacts" / "research_notes" / "notes.json"
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    notes = payload.get("notes", []) if isinstance(payload, dict) else []
    return notes if isinstance(notes, list) else []


def ledger_index_path(repo_root: Path | str) -> Path:
    return _repo_root(repo_root) / "artifacts" / "state_space" / "ledger_index.jsonl"


def _iter_eval_traces(repo_root: Path) -> Iterable[LedgerEvent]:
    base = repo_root / "artifacts" / "eval_runs"
    if not base.exists():
        return
    for kind in ("generation", "next_token", "cloze", "sentence_suite"):
        kind_dir = base / kind
        if not kind_dir.exists():
            continue
        for path in sorted(kind_dir.glob("*.json"), reverse=True)[:16]:
            yield LedgerEvent(
                id=f"eval_trace:{kind}:{path.stem}",
                event_type="eval_trace",
                domain="transformer",
                path=str(path.relative_to(repo_root)),
                title=f"{kind} trace",
                source="ARTIFACT_MANIFEST",
                provenance_refs=(str(path.relative_to(repo_root)),),
                status="recorded",
            )


def _iter_physics_runs(repo_root: Path) -> Iterable[LedgerEvent]:
    base = repo_root / "artifacts" / "physics_ai"
    for slug in ("mhd", "turbulence"):
        root = base / slug
        if not root.exists():
            continue
        for manifest in sorted(root.glob("*/manifest.json"), reverse=True)[:24]:
            try:
                payload = json.loads(manifest.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            yield LedgerEvent(
                id=f"physics_run:{payload.get('run_id', manifest.parent.name)}",
                event_type="physics_run",
                domain="physics_ai",
                path=str(manifest.relative_to(repo_root)),
                title=str(payload.get("experiment_id", manifest.parent.name)),
                source=str(payload.get("source_truth_label", payload.get("source_type", "ARTIFACT_MANIFEST"))),
                provenance_refs=(str(manifest.relative_to(repo_root)),),
                status=str(payload.get("status", "unknown")),
                created_at=payload.get("updated_at"),
                metadata={"dataset_id": payload.get("dataset_id")},
            )


def _iter_physics_comparisons(repo_root: Path) -> Iterable[LedgerEvent]:
    root = repo_root / "artifacts" / "physics_ai" / "comparisons"
    if not root.exists():
        return
    for path in sorted(root.glob("*_latest.json"), reverse=True)[:16]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        yield LedgerEvent(
            id=f"physics_comparison:{payload.get('comparison_id', path.stem)}",
            event_type="physics_comparison",
            domain="physics_ai",
            path=str(path.relative_to(repo_root)),
            title=str(payload.get("dataset_id", path.stem)),
            source="ARTIFACT_MANIFEST",
            provenance_refs=(str(path.relative_to(repo_root)),),
            status=str(payload.get("comparison_readiness", "unknown")),
            created_at=payload.get("created_at"),
        )


def _iter_runtime_events(repo_root: Path) -> Iterable[LedgerEvent]:
    runtime_dir = repo_root / "artifacts" / "runtime"
    for name, domain in (("runtime_state.json", "transformer"), ("physics_runtime_state.json", "physics_ai")):
        path = runtime_dir / name
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        yield LedgerEvent(
            id=f"model_runtime:{name}",
            event_type="model_runtime",
            domain=domain,
            path=str(path.relative_to(repo_root)),
            title=str(payload.get("service", name)),
            source="RUNTIME_STATE_FILE",
            provenance_refs=(str(path.relative_to(repo_root)),),
            status=str(payload.get("status", "unknown")),
            created_at=payload.get("updated_at"),
        )


def _iter_reports(repo_root: Path) -> Iterable[LedgerEvent]:
    for path in sorted(repo_root.glob("*_REPORT.md"), reverse=True):
        yield LedgerEvent(
            id=f"report:{path.stem}",
            event_type="report",
            domain="ledger",
            path=str(path.relative_to(repo_root)),
            title=path.name,
            source="FALLBACK",
            provenance_refs=(str(path.relative_to(repo_root)),),
            status="archived",
        )


def _iter_research_notes(repo_root: Path) -> Iterable[LedgerEvent]:
    for note in _read_research_notes(repo_root):
        yield LedgerEvent(
            id=f"research_note:{note['id']}",
            event_type="research_note",
            domain="ledger",
            path=None,
            title=note["title"],
            source="ARTIFACT_MANIFEST",
            provenance_refs=(f"artifacts/research_notes/notes.json#{note['id']}",),
            status="saved",
            created_at=note.get("timestamp"),
            metadata={"target_type": note.get("targetType"), "target_id": note.get("targetId")},
        )


def build_ledger_index(repo_root: Path | str) -> list[LedgerEvent]:
    repo_root = _repo_root(repo_root)
    events = [
        *list(_iter_eval_traces(repo_root)),
        *list(_iter_physics_runs(repo_root)),
        *list(_iter_physics_comparisons(repo_root)),
        *list(_iter_runtime_events(repo_root)),
        *list(_iter_research_notes(repo_root)),
        *list(_iter_reports(repo_root)),
    ]
    return events


def write_ledger_index(repo_root: Path | str) -> Path:
    repo_root = _repo_root(repo_root)
    path = ledger_index_path(repo_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    events = build_ledger_index(repo_root)
    payload = "\n".join(json.dumps(event.to_dict(), sort_keys=True) for event in events)
    path.write_text(payload + ("\n" if payload else ""), encoding="utf-8")
    return path
