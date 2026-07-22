from __future__ import annotations

from pathlib import Path

from mlworkshop_intel.eval_snapshot import (
    SmokeEvalArtifact,
    compute_readiness,
    latest_smoke_eval_path,
    load_latest_smoke_eval,
    write_smoke_eval_artifact,
)


def test_compute_readiness_marks_successful_snapshot_ready() -> None:
    readiness = compute_readiness(
        status_result={
            "checkpoint_exists": True,
            "config_bundle_path": "artifacts_transformer/launch/dense_base_bundle.json",
            "tokenizer_status": "present",
            "tokenizer_path": "artifacts_transformer/tokenizer/spm_32000.model",
            "tokenizer_vocab_path": "artifacts_transformer/tokenizer/spm_32000.vocab",
            "tokenizer_vocab_size": 32000,
            "warnings": [],
            "errors": [],
        },
        smoke_test={"status": "passed"},
        generation={"status": "ok"},
        next_token={"status": "ok"},
    )

    assert readiness["metadata_ready"] is True
    assert readiness["tokenizer_ready"] is True
    assert readiness["torch_available"] is True
    assert readiness["checkpoint_loadable"] is True
    assert readiness["generation_ready"] is True
    assert readiness["next_token_ready"] is True


def test_write_and_load_latest_smoke_eval(tmp_path: Path) -> None:
    artifact = SmokeEvalArtifact(
        schema_version="mlworkshop.smoke_eval.v1",
        generated_at="2026-06-03T00:00:00+00:00",
        source="slurm_smoke_eval",
        job={"job_id": "123", "node": "corruption"},
        model={"checkpoint_path": "artifacts_transformer/small_frontier_dense/base_pretrain/checkpoint_latest.pt"},
        runtime={"status": "ready", "readiness": {"generation_ready": True}},
        smoke_test={"status": "passed"},
        status_result={"status": "ready"},
        next_token={"status": "ok", "prompt": "Paris is the capital of"},
        generation={"status": "ok", "prompt": "The scientist opened the notebook and"},
        cloze={"status": "ok"},
        sentence_suite={"status": "ok"},
        saved_results_path="artifacts/eval_runs/model_eval_results.jsonl",
        warnings=[],
        errors=[],
    )

    write_smoke_eval_artifact(tmp_path, artifact, latest=True)
    loaded = load_latest_smoke_eval(tmp_path)

    assert latest_smoke_eval_path(tmp_path).exists() is True
    assert loaded is not None
    assert loaded["job"]["job_id"] == "123"
    assert loaded["generation"]["status"] == "ok"
