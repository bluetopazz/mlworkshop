from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .schemas import utc_now


@dataclass(frozen=True)
class PlannerAction:
    action_type: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CriticStep:
    verdict: str
    reasoning: str
    confidence: str = "guarded"


@dataclass(frozen=True)
class RepairStep:
    strategy: str
    applied: bool
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class VerificationStep:
    status: str
    checks: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlanningMetric:
    name: str
    value: float | int | str | None


@dataclass(frozen=True)
class PlanningStep:
    step_id: str
    timestamp: str
    planner_action: PlannerAction
    critic: CriticStep | None = None
    repair: RepairStep | None = None
    verification: VerificationStep | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return payload


@dataclass(frozen=True)
class PlanningEpisode:
    id: str
    domain: str
    status: str
    source: str
    task: str
    context_state: dict[str, Any]
    memory_state: dict[str, Any]
    proposed_plan: dict[str, Any]
    final_decision: dict[str, Any]
    success_estimate: float | None
    latency_seconds: float | None
    token_estimate: int | None
    failure_mode_labels: tuple[str, ...] = ()
    provenance_refs: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    steps: tuple[PlanningStep, ...] = ()
    metrics: tuple[PlanningMetric, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def planning_root(repo_root: Path | str) -> Path:
    return Path(repo_root).resolve() / "artifacts" / "planning_evals"


def write_planning_episode(repo_root: Path | str, episode: PlanningEpisode) -> Path:
    root = planning_root(repo_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{episode.id}.json"
    path.write_text(json.dumps(episode.to_dict(), indent=2), encoding="utf-8")
    return path


def load_planning_episode(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sample_planning_episode() -> PlanningEpisode:
    step = PlanningStep(
        step_id="step-1",
        timestamp=utc_now(),
        planner_action=PlannerAction(action_type="propose_plan", payload={"mode": "bounded"}),
        critic=CriticStep(verdict="revise", reasoning="Insufficient verification coverage."),
        repair=RepairStep(strategy="add_verification", applied=True, notes=("Added explicit verification phase.",)),
        verification=VerificationStep(status="pending", checks=("artifact_exists", "trace_written")),
    )
    return PlanningEpisode(
        id="planning-sample-episode",
        domain="planning",
        status="prototype",
        source="NOTEBOOK_PROVENANCE",
        task="Bounded scientific planning prototype import",
        context_state={"source": "scienceagentv1.ipynb"},
        memory_state={"mode": "prototype"},
        proposed_plan={"steps": ["plan", "critic", "repair", "verify"]},
        final_decision={"status": "sample_only"},
        success_estimate=0.5,
        latency_seconds=None,
        token_estimate=None,
        failure_mode_labels=("prototype_only",),
        provenance_refs=("scienceagentv1.ipynb",),
        steps=(step,),
        metrics=(PlanningMetric(name="critic_depth", value=1),),
    )
