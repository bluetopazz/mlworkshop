from __future__ import annotations

import json
from pathlib import Path

from mlworkshop_intel.state_space.ledger import build_ledger_index, write_ledger_index
from mlworkshop_intel.state_space.planning import load_planning_episode, sample_planning_episode, write_planning_episode
from mlworkshop_intel.state_space.registry import build_registry_artifact, write_registry_artifact
from mlworkshop_intel.state_space.truth import TruthSource, choose_canonical, reconcile_truth


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_truth_reconciliation_prefers_live_runtime_and_flags_contradiction() -> None:
    assessment = reconcile_truth([
        {"source_type": "ARTIFACT_MANIFEST", "value": "offline"},
        {"source_type": "LIVE_RUNTIME", "value": "running"},
    ], label="model server")

    assert assessment.source_type == "LIVE_RUNTIME"
    assert assessment.confidence == "high"
    assert assessment.contradiction is True


def test_choose_canonical_returns_highest_precedence_source() -> None:
    canonical = choose_canonical([
        {"source_type": TruthSource.FALLBACK.name, "value": "fallback"},
        {"source_type": TruthSource.SLURM_ACTIVE.name, "value": "running"},
    ])
    assert canonical is not None
    assert canonical["source_type"] == "SLURM_ACTIVE"


def test_planning_episode_roundtrip(tmp_path: Path) -> None:
    episode = sample_planning_episode()
    path = write_planning_episode(tmp_path, episode)
    payload = load_planning_episode(path)

    assert path.exists()
    assert payload["id"] == "planning-sample-episode"
    assert payload["steps"][0]["planner_action"]["action_type"] == "propose_plan"
    assert payload["steps"][0]["critic"]["verdict"] == "revise"


def test_registry_artifact_contains_canonical_source_and_sspm_decomposition(tmp_path: Path) -> None:
    path = write_registry_artifact(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    decomposition = json.loads((path.parent / "sspm_decomposition.json").read_text(encoding="utf-8"))

    assert path.exists()
    assert payload["canonical_source"] == "python_state_space_registry"
    assert "experiments" in payload
    assert "physics_datasets" in payload
    assert decomposition["transformer_eval"]["state_space_strength"] == "strong"


def test_ledger_index_separates_reports_from_operational_events() -> None:
    events = build_ledger_index(REPO_ROOT)

    assert any(event.event_type == "report" for event in events)
    assert any(event.event_type == "eval_trace" for event in events)

    report = next(event for event in events if event.event_type == "report")
    report_payload = report.to_dict()
    assert report_payload["operational"] is False
    assert report_payload["domain"] == "ledger"


def test_write_ledger_index_emits_jsonl_records(tmp_path: Path) -> None:
    (tmp_path / "artifacts" / "eval_runs" / "generation").mkdir(parents=True, exist_ok=True)
    (tmp_path / "artifacts" / "eval_runs" / "generation" / "sample.json").write_text("{}", encoding="utf-8")
    (tmp_path / "SAMPLE_REPORT.md").write_text("# sample\n", encoding="utf-8")

    path = write_ledger_index(tmp_path)
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    assert path.exists()
    assert any(line["event_type"] == "eval_trace" for line in lines)
    assert any(line["event_type"] == "report" for line in lines)
