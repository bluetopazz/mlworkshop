from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TensorProjection:
    entity_type: str
    feature_names: tuple[str, ...]


@dataclass(frozen=True)
class LinearizationHeuristic:
    entity_type: str
    tensorizable: bool
    gpu_accelerable: str
    reason: str


@dataclass(frozen=True)
class StateQuery:
    entity_type: str
    filters: dict[str, Any]


@dataclass(frozen=True)
class StateStore:
    entities: list[dict[str, Any]]


def build_state_table(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(entity) for entity in entities]


def assess_tensorizability(entity_or_transition: str | dict[str, Any]) -> dict[str, Any]:
    entity_type = entity_or_transition if isinstance(entity_or_transition, str) else str(entity_or_transition.get("entity_type") or entity_or_transition.get("id") or "unknown")
    mapping = {
        "transformer_eval": ("strong", True, "strong"),
        "planning_eval": ("strong", True, "likely"),
        "hpc_orchestration": ("strong", False, "moderate"),
        "physics_rollouts": ("already_strong", True, "strong"),
        "physics_comparisons": ("strong", True, "strong"),
        "ledger": ("moderate", False, "weak"),
        "research_notes": ("weak", False, "none"),
        "ui_projections": ("moderate", False, "low"),
    }
    strength, tensorizable, gpu = mapping.get(entity_type, ("unknown", False, "unknown"))
    return {
        "entity_type": entity_type,
        "state_space_strength": strength,
        "tensorizable": tensorizable,
        "gpu_accelerable": gpu,
    }
