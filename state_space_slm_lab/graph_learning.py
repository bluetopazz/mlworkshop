from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Any, Optional
import re
import time

from .graph_memory import DynamicGraphMemory


@dataclass
class GraphWriteEvent:
    """
    A structured event that can update external graph memory.

    The graph should not blindly learn from every model output.

    Preferred evidence sources:
        - user-confirmed
        - tool-confirmed
        - document-confirmed
        - system-confirmed
    """

    src_label: str
    dst_label: str
    relation: str = "related_to"

    evidence: float = 1.0
    confidence: float = 1.0
    reliability: float = 1.0

    source: str = "unknown"
    confirmed: bool = False

    metadata: dict[str, Any] = field(default_factory=dict)


class GraphWritePolicy:
    """
    Controls whether graph writes are allowed.

    Key safety rule:
        model-only outputs should not normally become durable graph truth.

    This prevents self-reinforcing hallucination.
    """

    def __init__(
        self,
        allow_model_self_writes: bool = False,
        require_confirmation_for_model_writes: bool = True,
        allowed_sources: Optional[set[str]] = None,
    ) -> None:
        self.allow_model_self_writes = allow_model_self_writes
        self.require_confirmation_for_model_writes = require_confirmation_for_model_writes
        self.allowed_sources = allowed_sources or {
            "user",
            "tool",
            "document",
            "system",
            "human_feedback",
        }

    def allow(self, event: GraphWriteEvent) -> bool:
        if event.source == "model" and not self.allow_model_self_writes:
            return False

        if (
            event.source == "model"
            and self.require_confirmation_for_model_writes
            and not event.confirmed
        ):
            return False

        if event.source not in self.allowed_sources and event.source != "model":
            return False

        return True


class GraphLearner:
    """
    Post-training graph updater.

    This is used after the SLM has been trained.

    It lets the system adapt to:
        - projects
        - documents
        - tools
        - user preferences
        - confirmed relations
        - environment state
    """

    def __init__(self, graph: DynamicGraphMemory, policy: Optional[GraphWritePolicy] = None):
        self.graph = graph
        self.policy = policy or GraphWritePolicy()

    def apply_event(self, event: GraphWriteEvent) -> bool:
        if not self.policy.allow(event):
            self.graph.write_attempts += 1
            return False

        return self.graph.strengthen_edge(
            src_label=event.src_label,
            dst_label=event.dst_label,
            relation=event.relation,
            evidence=event.evidence,
            confidence=event.confidence,
            reliability=event.reliability,
            confirmed=event.confirmed,
            metadata={
                **event.metadata,
                "source": event.source,
                "event_time": time.time(),
            },
        )

    def apply_events(self, events: list[GraphWriteEvent]) -> dict[str, Any]:
        accepted = 0

        for event in events:
            if self.apply_event(event):
                accepted += 1

        self.graph.decay_edges()
        pruned = self.graph.prune_edges()

        stats = self.graph.stats()
        stats.update({
            "events_seen": len(events),
            "events_accepted": accepted,
            "events_rejected": len(events) - accepted,
            "pruned_this_update": pruned,
        })

        return stats


def extract_simple_state_space_events(
    text: str,
    source: str = "document",
    confidence: float = 0.75,
    reliability: float = 0.75,
) -> list[GraphWriteEvent]:
    """
    Lightweight deterministic extractor.

    This is intentionally conservative.

    It handles patterns like:
        "SPU is hardware"
        "SPOS is an operating system model"
        "OPUS studies optical state"
        "SSPM uses state transitions"

    This is not meant to replace a real IE model.
    It gives a practical first graph-write path.
    """

    events: list[GraphWriteEvent] = []

    clean = text.strip()

    patterns = [
        (r"\\b([A-Z][A-Za-z0-9_\\-]{1,32})\\s+is\\s+(?:a|an|the)?\\s*([^\\.\\n]+)", "is_a"),
        (r"\\b([A-Z][A-Za-z0-9_\\-]{1,32})\\s+uses\\s+([^\\.\\n]+)", "uses"),
        (r"\\b([A-Z][A-Za-z0-9_\\-]{1,32})\\s+studies\\s+([^\\.\\n]+)", "studies"),
        (r"\\b([A-Z][A-Za-z0-9_\\-]{1,32})\\s+depends\\s+on\\s+([^\\.\\n]+)", "depends_on"),
        (r"\\b([A-Z][A-Za-z0-9_\\-]{1,32})\\s+controls\\s+([^\\.\\n]+)", "controls"),
        (r"\\b([A-Z][A-Za-z0-9_\\-]{1,32})\\s+projects\\s+([^\\.\\n]+)", "projects"),
    ]

    for pattern, relation in patterns:
        for match in re.finditer(pattern, clean):
            src = match.group(1).strip()
            dst = match.group(2).strip()

            if len(dst) > 96:
                dst = dst[:96]

            events.append(
                GraphWriteEvent(
                    src_label=src,
                    dst_label=dst,
                    relation=relation,
                    confidence=confidence,
                    reliability=reliability,
                    source=source,
                    confirmed=source in {"user", "tool", "document", "system"},
                    metadata={"extractor": "simple_regex"},
                )
            )

    return events
