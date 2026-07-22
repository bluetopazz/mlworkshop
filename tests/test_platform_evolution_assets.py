from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_model_lineage_schema_is_available() -> None:
    payload = json.loads((REPO_ROOT / "artifacts" / "model_registry" / "model_lineage.json").read_text(encoding="utf-8"))
    assert payload["activeModelId"] == "small_frontier_dense/base_pretrain/checkpoint_latest"
    assert payload["nodes"][0]["status"] == "active"
    assert any(node["status"] == "planned" for node in payload["nodes"])


def test_research_notes_schema_is_available() -> None:
    payload = json.loads((REPO_ROOT / "artifacts" / "research_notes" / "notes.json").read_text(encoding="utf-8"))
    assert payload["notes"]
    note = payload["notes"][0]
    assert note["title"]
    assert note["targetType"] in {"trace", "model", "run", "suite", "general"}


def test_training_placeholder_template_exists() -> None:
    script = (REPO_ROOT / "scripts" / "training_placeholder.slurm").read_text(encoding="utf-8")
    assert "#SBATCH --job-name=mlworkshop_training_placeholder" in script
    assert "No real training loop was started." in script
