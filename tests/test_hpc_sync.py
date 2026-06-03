from __future__ import annotations

import json
import os
from pathlib import Path

from mlworkshop_intel.hpc_sync import (
    build_hpc_sync_summary,
    parse_metrics_jsonl,
    parse_slurm_log,
)


def test_parse_slurm_log_without_metrics(tmp_path: Path) -> None:
    log_path = tmp_path / "arcticpenguin-123.out"
    log_path.write_text(
        "\n".join(
            [
                "JOB_ID: 123",
                "HOST: gpu-node",
                "START: Tue May 26 10:00:00 PDT 2026",
                "PWD: /home/b/bl/bluetopazzz/mlworkshop",
                "PYTHON: /env/bin/python",
                "TORCHRUN: /env/bin/torchrun",
                "CUDA_VISIBLE_DEVICES: 0,1",
            ]
        ),
        encoding="utf-8",
    )

    summary = parse_slurm_log(log_path)

    assert summary.job_id == "123"
    assert summary.job_name == "arcticpenguin"
    assert summary.host == "gpu-node"
    assert summary.status == "active-looking"


def test_parse_metrics_skips_malformed_rows(tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.jsonl"
    metrics_path.write_text(
        "\n".join(
            [
                json.dumps({"step": 1, "stage": "base", "train_loss": 4.2}),
                "{bad json",
                json.dumps(
                    {
                        "step": 2,
                        "stage": "base",
                        "train_loss": 4.0,
                        "val_loss": 4.1,
                        "grad_norm": 0.8,
                        "lr": 0.0003,
                        "tokens_per_sec": 1000,
                        "max_memory_gib": 18.5,
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    series = parse_metrics_jsonl(metrics_path)

    assert series.row_count == 2
    assert len(series.malformed_rows) == 1
    assert series.latest_step == 2
    assert series.latest_train_loss == 4.0
    assert series.latest_memory_gib == 18.5


def test_summary_supports_partial_metric_only_import(tmp_path: Path) -> None:
    import_dir = tmp_path / "hpc_sync" / "snapshot-a"
    import_dir.mkdir(parents=True)
    (import_dir / "metrics.jsonl").write_text(
        json.dumps({"step": 462000, "stage": "base", "train_loss": 2.7}) + "\n",
        encoding="utf-8",
    )

    summary = build_hpc_sync_summary(tmp_path / "hpc_sync")

    assert len(summary.imports) == 1
    assert summary.latest_import is not None
    assert summary.latest_import.metrics is not None
    assert summary.latest_import.metrics.latest_step == 462000
    assert "No Slurm log found" in summary.latest_import.warnings[0]


def test_summary_marks_old_unfinished_snapshot_stale(tmp_path: Path) -> None:
    import_dir = tmp_path / "hpc_sync" / "snapshot-old"
    import_dir.mkdir(parents=True)
    log_path = import_dir / "arcticpenguin-555.out"
    log_path.write_text("JOB_ID: 555\nSTART: old\n", encoding="utf-8")
    old_time = 1_700_000_000
    os.utime(log_path, (old_time, old_time))

    summary = build_hpc_sync_summary(tmp_path / "hpc_sync")

    assert summary.imports[0].health == "stale"
    assert any("older than 24 hours" in warning for warning in summary.imports[0].warnings)


def test_completed_log_is_not_marked_stale(tmp_path: Path) -> None:
    import_dir = tmp_path / "hpc_sync" / "snapshot-complete"
    import_dir.mkdir(parents=True)
    log_path = import_dir / "arcticpenguin-777.out"
    log_path.write_text("JOB_ID: 777\nSTART: now\nEND: later\n", encoding="utf-8")
    old_time = 1_700_000_000
    os.utime(log_path, (old_time, old_time))

    summary = build_hpc_sync_summary(tmp_path / "hpc_sync")

    assert summary.imports[0].health == "completed-looking"
