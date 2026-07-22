from __future__ import annotations

from pathlib import Path

import torch

from mlworkshop_intel.model_eval import (
    generate_text,
    list_eval_results,
    next_token,
    run_cloze_test,
    runtime_status,
    save_eval_result,
    sentence_heuristics,
)


def write_checkpoint(root: Path) -> None:
    checkpoint_dir = root / "artifacts_transformer" / "small_frontier_dense" / "base_pretrain"
    checkpoint_dir.mkdir(parents=True)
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
            },
            "model_state_dict": {"embed_tokens.weight": torch.zeros(16, 16)},
            "step": 123,
        },
        checkpoint_dir / "checkpoint_latest.pt",
    )


def test_runtime_status_blocks_without_tokenizer(tmp_path: Path) -> None:
    write_checkpoint(tmp_path)

    status = runtime_status(tmp_path)

    assert status["status"] == "blocked"
    assert status["checkpoint_exists"] is True
    assert status["tokenizer_status"] == "missing"
    assert "tokenizer" in status["warnings"][0].lower()


def test_generation_and_next_token_return_structured_unavailable_without_tokenizer(tmp_path: Path) -> None:
    write_checkpoint(tmp_path)

    generation = generate_text(tmp_path, "The sun rose over the", {"max_new_tokens": 8})
    token = next_token(tmp_path, "Paris is the capital of", {"top_k": 5}, expected="France")

    assert generation["status"] == "unavailable"
    assert generation["test_type"] == "generation"
    assert generation["prompt"] == "The sun rose over the"
    assert token["status"] == "unavailable"
    assert token["expected_answer"] == "France"
    assert token["top_tokens"] == []


def test_cloze_suite_preserves_expected_answers_when_unavailable(tmp_path: Path) -> None:
    write_checkpoint(tmp_path)

    suite = run_cloze_test(tmp_path, [{"prompt": "Two plus two equals", "expected": "four"}], {"top_k": 5})

    assert suite["status"] == "unavailable"
    assert suite["count"] == 1
    assert suite["results"][0]["expected_answer"] == "four"


def test_eval_result_save_and_load_round_trip(tmp_path: Path) -> None:
    record = {
        "test_type": "next_token",
        "status": "ok",
        "prompt": "A dog says",
        "expected_answer": "bark",
        "top_tokens": [{"rank": 1, "decoded": " bark", "probability": 0.42}],
    }

    saved = save_eval_result(tmp_path, record)
    loaded = list_eval_results(tmp_path)
    trace_dir = tmp_path / "artifacts" / "eval_runs" / "next_token"

    assert saved["status"] == "saved"
    assert loaded["status"] == "ok"
    assert loaded["results"][0]["prompt"] == "A dog says"
    assert loaded["results"][0]["top_tokens"][0]["decoded"] == " bark"
    assert trace_dir.exists() is True
    assert any(trace_dir.iterdir())


def test_sentence_heuristics_detects_basic_termination_and_loop() -> None:
    good = sentence_heuristics("The model wrote a clear sentence.")
    loop = sentence_heuristics("yes yes yes yes yes yes")

    assert good["ends_with_punctuation"] is True
    assert good["minimum_length"] is True
    assert good["coherence"] == "coherent"
    assert loop["repeated_token_loop"] is True
    assert loop["degeneration_warning"] is True
