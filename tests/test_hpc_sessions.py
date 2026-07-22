from __future__ import annotations

import json

from mlworkshop_intel.hpc_sessions import (
    build_managed_worker_session,
    load_persisted_sessions,
    persist_sessions,
    read_runtime_state,
    session_is_stale,
)


def test_read_runtime_state_and_persist_sessions(tmp_path) -> None:
    runtime_dir = tmp_path / "artifacts" / "runtime"
    runtime_dir.mkdir(parents=True)
    state_path = runtime_dir / "runtime_state.json"
    state_path.write_text(json.dumps({"job_id": "32754", "status": "running", "node": "corruption"}), encoding="utf-8")

    state = read_runtime_state(tmp_path)
    assert state is not None
    assert state["job_id"] == "32754"

    session = build_managed_worker_session(
        state,
        hostname="segfault",
        node_role="login",
        active_job_ids={"32754"},
        worker_reachable=True,
    )
    written = persist_sessions(tmp_path, [session])

    assert any(path.name == "worker-32754.json" for path in written)
    payloads = load_persisted_sessions(tmp_path)
    assert payloads[0]["worker_reachable"] is True
    assert payloads[0]["runtime_state_fresh"] is True


def test_stale_session_detection_when_runtime_state_is_stopped() -> None:
    stale, reason = session_is_stale(
        {"job_id": "32754", "status": "stopped"},
        active_job_ids={"32754"},
        worker_reachable=False,
    )
    assert stale is True
    assert reason == "runtime_state status is stopped"


def test_stale_session_detection_when_job_disappears() -> None:
    stale, reason = session_is_stale(
        {"job_id": "32754", "status": "running"},
        active_job_ids={"99999"},
        worker_reachable=False,
    )
    assert stale is True
    assert "32754" in str(reason)


def test_worker_reachability_truth_rules() -> None:
    session = build_managed_worker_session(
        {"job_id": "32754", "status": "running", "node": "corruption", "url": "http://corruption:8011"},
        hostname="segfault",
        node_role="login",
        active_job_ids={"32754"},
        worker_reachable=False,
    )
    assert session.status == "worker_unreachable"
    assert session.runtime_state_fresh is True
    assert session.stale_reason is None
