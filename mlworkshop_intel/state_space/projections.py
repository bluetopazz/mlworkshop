from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Projection:
    name: str
    entity_type: str


def project_state(state: dict[str, Any], projection: Projection | str) -> dict[str, Any]:
    projection_name = projection.name if isinstance(projection, Projection) else str(projection)
    return {
        "projection": projection_name,
        "entity_id": state.get("id") or state.get("entity_id"),
        "state": state,
    }
