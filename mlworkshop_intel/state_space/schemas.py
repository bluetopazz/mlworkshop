from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

Domain = Literal["transformer", "physics_ai", "hpc", "ledger", "planning", "global"]
TruthLevel = Literal[
    "LIVE_RUNTIME",
    "SLURM_ACTIVE",
    "RUNTIME_STATE_FILE",
    "ARTIFACT_MANIFEST",
    "SNAPSHOT",
    "NOTEBOOK_PROVENANCE",
    "FALLBACK",
    "UNKNOWN",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class BaseEntity:
    id: str
    domain: Domain
    status: str
    source: TruthLevel
    created_at: str | None = None
    updated_at: str | None = None
    provenance_refs: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    confidence: str | None = None
    truth_level: TruthLevel | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Run(BaseEntity):
    experiment_id: str | None = None
    session_id: str | None = None
    job_id: str | None = None


@dataclass(frozen=True)
class Session(BaseEntity):
    run_ids: tuple[str, ...] = ()
    service_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Experiment(BaseEntity):
    type: str | None = None
    launch_modes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Artifact(BaseEntity):
    path: str | None = None
    artifact_type: str | None = None


@dataclass(frozen=True)
class Trace(BaseEntity):
    transition_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Transition(BaseEntity):
    entity_id: str | None = None
    transition_type: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Projection(BaseEntity):
    entity_id: str | None = None
    projection_type: str | None = None


@dataclass(frozen=True)
class Checkpoint(BaseEntity):
    path: str | None = None
    model_id: str | None = None


@dataclass(frozen=True)
class Observation(BaseEntity):
    entity_id: str | None = None
    metric: str | None = None
    value: Any = None


@dataclass(frozen=True)
class Job(BaseEntity):
    scheduler_id: str | None = None
    session_id: str | None = None


@dataclass(frozen=True)
class Service(BaseEntity):
    url: str | None = None
    session_id: str | None = None


@dataclass(frozen=True)
class Model(BaseEntity):
    checkpoint_id: str | None = None
    architecture_id: str | None = None


@dataclass(frozen=True)
class Comparison(BaseEntity):
    left_id: str | None = None
    right_id: str | None = None
    comparison_type: str | None = None
