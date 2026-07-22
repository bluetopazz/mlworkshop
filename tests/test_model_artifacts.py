from __future__ import annotations

from pathlib import Path

import torch

from mlworkshop_intel.model_artifacts import build_model_artifact_summary, is_lfs_pointer


def write_checkpoint(root: Path) -> Path:
    checkpoint_dir = root / "artifacts_transformer" / "small_frontier_dense" / "base_pretrain"
    checkpoint_dir.mkdir(parents=True)
    checkpoint_path = checkpoint_dir / "checkpoint_latest.pt"
    torch.save(
        {
            "model_cfg": {
                "vocab_size": 16,
                "max_seq_len": 8,
                "d_model": 16,
                "n_heads": 4,
                "n_kv_heads": 2,
                "n_layers": 1,
                "mlp_ratio": 2.0,
                "qk_norm": True,
            },
            "train_cfg": {"run_name": "small_frontier_dense", "stage_name": "base_pretrain"},
            "stage_cfg": {"name": "base_pretrain", "stage_type": "pretrain"},
            "model_state_dict": {"embed_tokens.weight": torch.zeros(16, 16)},
            "optimizer_state_dict": {"state": {}},
            "rng_state": {"python_random_state": None},
            "step": 123,
        },
        checkpoint_path,
    )
    return checkpoint_path


def test_model_artifact_summary_detects_checkpoint_and_missing_tokenizer(tmp_path: Path) -> None:
    write_checkpoint(tmp_path)

    summary = build_model_artifact_summary(tmp_path, inspect_tensors=True, include_sha=True)
    artifact = summary.artifacts[0]

    assert artifact.exists is True
    assert artifact.is_lfs_pointer is False
    assert artifact.step == 123
    assert artifact.sha256 is not None
    assert artifact.optimizer_state_present is True
    assert artifact.rng_state_present is True
    assert artifact.tokenizer_status == "missing"
    assert artifact.eval_status == "blocked"
    assert "model_cfg" in artifact.checkpoint_keys


def test_model_artifact_summary_detects_tokenizer(tmp_path: Path) -> None:
    write_checkpoint(tmp_path)
    tokenizer_dir = tmp_path / "artifacts_transformer" / "tokenizer"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "spm_16.model").write_bytes(b"not a real tokenizer, metadata presence only")

    summary = build_model_artifact_summary(tmp_path, inspect_tensors=False, include_sha=False)
    artifact = summary.artifacts[0]

    assert artifact.tokenizer_status == "present"
    assert artifact.eval_status == "not_run"
    assert artifact.tokenizer_candidates == ["artifacts_transformer/tokenizer/spm_16.model"]


def test_lfs_pointer_detection(tmp_path: Path) -> None:
    pointer = tmp_path / "checkpoint_latest.pt"
    pointer.write_text(
        "\n".join(
            [
                "version https://git-lfs.github.com/spec/v1",
                "oid sha256:abc",
                "size 123",
            ]
        ),
        encoding="utf-8",
    )

    assert is_lfs_pointer(pointer) is True
