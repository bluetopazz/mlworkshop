from __future__ import annotations

from pathlib import Path
from typing import Any
import json

def load_statebench(path: str | Path) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))

def score_text_output(output: str, item: dict[str, Any]) -> dict[str, Any]:
    out_lower = output.lower()

    required = item.get("target_contains", [])
    forbidden = item.get("target_not_contains", [])

    contains_hits = [
        str(x).lower() in out_lower
        for x in required
    ]

    forbidden_hits = [
        str(x).lower() in out_lower
        for x in forbidden
    ]

    required_ok = all(contains_hits) if required else True
    forbidden_ok = not any(forbidden_hits) if forbidden else True
    ok = required_ok and forbidden_ok

    return {
        "category": item.get("category", "unknown"),
        "ok": bool(ok),
        "required_ok": bool(required_ok),
        "forbidden_ok": bool(forbidden_ok),
        "output": output,
    }

def summarize_statebench(results: list[dict[str, Any]]) -> dict[str, float]:
    by_cat = {}
    for r in results:
        by_cat.setdefault(r["category"], []).append(float(r["ok"]))

    summary = {
        "statebench_overall_acc": sum(float(r["ok"]) for r in results) / max(len(results), 1)
    }

    for cat, vals in by_cat.items():
        summary[f"statebench_{cat}_acc"] = sum(vals) / max(len(vals), 1)

    return summary
