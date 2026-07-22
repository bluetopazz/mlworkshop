from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Any


class TruthSource(IntEnum):
    LIVE_RUNTIME = 1
    SLURM_ACTIVE = 2
    RUNTIME_STATE_FILE = 3
    ARTIFACT_MANIFEST = 4
    SNAPSHOT = 5
    NOTEBOOK_PROVENANCE = 6
    FALLBACK = 7
    UNKNOWN = 8


@dataclass(frozen=True)
class TruthAssessment:
    source_type: str
    source_label: str
    confidence: str
    freshness: str
    contradiction: bool = False
    warnings: tuple[str, ...] = ()
    decision_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_source(value: TruthSource | str) -> TruthSource:
    if isinstance(value, TruthSource):
        return value
    return TruthSource[str(value)]


def choose_canonical(sources: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not sources:
        return None
    ranked = sorted(sources, key=lambda item: _normalize_source(item.get("source_type", "UNKNOWN")))
    return ranked[0]


def reconcile_truth(sources: list[dict[str, Any]], *, label: str | None = None) -> TruthAssessment:
    canonical = choose_canonical(sources)
    if canonical is None:
      return TruthAssessment(
          source_type="UNKNOWN",
          source_label=label or "unknown",
          confidence="low",
          freshness="unknown",
          contradiction=False,
          warnings=("No truth sources available.",),
          decision_reason="No candidate sources were provided.",
      )

    values = {repr(item.get("value")) for item in sources}
    contradiction = len(values) > 1
    source_type = str(canonical.get("source_type", "UNKNOWN"))
    confidence = "high" if source_type in {"LIVE_RUNTIME", "SLURM_ACTIVE"} else "moderate" if source_type in {"RUNTIME_STATE_FILE", "ARTIFACT_MANIFEST"} else "guarded"
    freshness = "live" if source_type in {"LIVE_RUNTIME", "SLURM_ACTIVE"} else "recent" if source_type in {"RUNTIME_STATE_FILE", "ARTIFACT_MANIFEST"} else "stale"
    warnings = tuple(str(item) for item in canonical.get("warnings", []) if item)
    return TruthAssessment(
        source_type=source_type,
        source_label=label or source_type.replace("_", " ").title(),
        confidence=confidence,
        freshness=freshness,
        contradiction=contradiction,
        warnings=warnings,
        decision_reason=explain_truth_decision(sources, canonical),
    )


def explain_truth_decision(sources: list[dict[str, Any]], canonical: dict[str, Any] | None = None) -> str:
    if canonical is None:
        canonical = choose_canonical(sources)
    if canonical is None:
        return "No truth source could be chosen."
    source_type = str(canonical.get("source_type", "UNKNOWN"))
    value = canonical.get("value")
    return f"Selected {source_type} as canonical because it has the highest precedence among {len(sources)} candidate sources; canonical value={value!r}."
