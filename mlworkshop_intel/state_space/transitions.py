from __future__ import annotations

from copy import deepcopy
from typing import Any


def apply_transition(state: dict[str, Any], transition: dict[str, Any]) -> dict[str, Any]:
    next_state = deepcopy(state)
    payload = transition.get("payload", {})
    if isinstance(payload, dict):
        next_state.update(payload)
    if transition.get("entity_id"):
        next_state["entity_id"] = transition["entity_id"]
    if transition.get("transition_type"):
        next_state["last_transition_type"] = transition["transition_type"]
    return next_state
