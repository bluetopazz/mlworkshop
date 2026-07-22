from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .transitions import apply_transition


@dataclass(frozen=True)
class Reducer:
    name: str
    entity_type: str


def reduce_events(events: list[dict[str, Any]], initial_state: dict[str, Any] | None = None) -> dict[str, Any]:
    state = dict(initial_state or {})
    for event in events:
        state = apply_transition(state, event)
    return state
