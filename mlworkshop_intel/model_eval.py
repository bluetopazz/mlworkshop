from __future__ import annotations

import json
import math
import random
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any, Literal

from .model_artifacts import resolve_runtime_artifacts, summarize_base_checkpoint


EvalStatus = Literal["ok", "unavailable", "error"]
EvalType = Literal["generation", "next_token", "cloze", "sentence_suite"]

DEFAULT_SENTENCE_PROMPTS = [
    "The sun rose over the",
    "In the middle of the night, she",
    "The scientist opened the notebook and",
    "A machine learning model learns by",
    "The city was quiet because",
]

DEFAULT_CLOZE_TESTS = [
    {"prompt": "The capital of France is", "expected": "Paris"},
    {"prompt": "The opposite of hot is", "expected": "cold"},
    {"prompt": "A dog says", "expected": "bark"},
    {"prompt": "The sky is blue and grass is", "expected": "green"},
    {"prompt": "At night, the moon is in the", "expected": "sky"},
    {"prompt": "Two plus two equals", "expected": "four"},
]


@dataclass
class InferenceConfig:
    temperature: float = 0.8
    top_k: int = 20
    top_p: float = 0.95
    max_new_tokens: int = 48
    seed: int = 42
    repetition_penalty: float = 1.0
    deterministic: bool = False
    device: str = "cpu"

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None) -> "InferenceConfig":
        payload = payload or {}
        return cls(
            temperature=_clamp_float(payload.get("temperature"), 0.05, 2.0, cls.temperature),
            top_k=int(_clamp_float(payload.get("top_k", payload.get("topK")), 1, 200, cls.top_k)),
            top_p=_clamp_float(payload.get("top_p", payload.get("topP")), 0.05, 1.0, cls.top_p),
            max_new_tokens=int(_clamp_float(payload.get("max_new_tokens", payload.get("maxNewTokens")), 1, 256, cls.max_new_tokens)),
            seed=int(_clamp_float(payload.get("seed"), 0, 2**31 - 1, cls.seed)),
            repetition_penalty=_clamp_float(payload.get("repetition_penalty", payload.get("repetitionPenalty")), 0.5, 2.0, cls.repetition_penalty),
            deterministic=bool(payload.get("deterministic", False)),
            device=str(payload.get("device") or "cpu"),
        )


@dataclass
class EvalRecord:
    id: str
    timestamp: str
    test_type: EvalType
    status: EvalStatus
    prompt: str
    expected_answer: str | None = None
    generated_output: str | None = None
    top_tokens: list[dict[str, Any]] = field(default_factory=list)
    inference_config: dict[str, Any] = field(default_factory=dict)
    latency_ms: float | None = None
    model_identifier: str = "small_frontier_dense/base_pretrain/checkpoint_latest"
    notes: str | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clamp_float(value: Any, minimum: float, maximum: float, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return max(minimum, min(maximum, number))


def _repo_path(repo_root: Path | str) -> Path:
    return Path(repo_root).resolve()


def _eval_store_path(repo_root: Path | str) -> Path:
    override = os.environ.get("MODEL_EVAL_RESULTS_PATH") or os.environ.get("MLWORKSHOP_MODEL_EVAL_RESULTS_PATH")
    if override:
        return Path(override).expanduser().resolve()
    return _repo_path(repo_root) / "artifacts" / "eval_runs" / "model_eval_results.jsonl"


def _eval_trace_dir(repo_root: Path | str, trace_type: str) -> Path:
    return _repo_path(repo_root) / "artifacts" / "eval_runs" / trace_type


def _checkpoint_path(repo_root: Path | str) -> Path:
    runtime = resolve_runtime_artifacts(_repo_path(repo_root))
    path = runtime["checkpoint_path"]
    if path is None:
        raise RuntimeError("Resolved checkpoint path is unavailable.")
    return path


def _tokenizer_runtime(repo_root: Path | str) -> dict[str, Any]:
    return resolve_runtime_artifacts(_repo_path(repo_root))


def runtime_status(repo_root: Path | str) -> dict[str, Any]:
    repo_root = _repo_path(repo_root)
    artifact = summarize_base_checkpoint(repo_root, inspect_tensors=True, include_sha=False)
    runtime = _tokenizer_runtime(repo_root)
    tokenizer_path = runtime["tokenizer_model_path"]
    tokenizer_vocab_path = runtime["tokenizer_vocab_path"]
    tokenizer_library_available = _sentencepiece_available()
    ready = (
        artifact.exists
        and not artifact.is_lfs_pointer
        and tokenizer_path is not None
        and tokenizer_path.exists()
        and tokenizer_library_available
    )
    return {
        "status": "ready" if ready else "blocked",
        "model_loaded": False,
        "checkpoint_path": artifact.path,
        "checkpoint_exists": artifact.exists,
        "checkpoint_step": artifact.step,
        "model_identifier": artifact.id,
        "model_cfg": artifact.model_cfg,
        "context_length": (artifact.model_cfg or {}).get("max_seq_len") if artifact.model_cfg else None,
        "size_bytes": artifact.size_bytes,
        "tokenizer_status": "present" if tokenizer_path and tokenizer_path.exists() else "missing",
        "tokenizer_path": _relative(tokenizer_path, repo_root) if tokenizer_path else None,
        "tokenizer_vocab_path": _relative(tokenizer_vocab_path, repo_root) if tokenizer_vocab_path else None,
        "tokenizer_metadata_path": artifact.tokenizer_metadata_path,
        "tokenizer_vocab_size": artifact.tokenizer_vocab_size,
        "tokenizer_special_tokens": artifact.tokenizer_special_tokens,
        "config_bundle_path": artifact.config_bundle_path,
        "sentencepiece_available": tokenizer_library_available,
        "device": "cpu",
        "runtime_note": "Model is loaded per eval request in the current CLI-backed API; persistent serving is intentionally not enabled yet.",
        "warnings": _readiness_warnings(tokenizer_path, tokenizer_vocab_path, tokenizer_library_available),
        "errors": artifact.errors,
    }


def _sentencepiece_available() -> bool:
    try:
        import sentencepiece  # noqa: F401
    except Exception:
        return False
    return True


def _relative(path: Path | None, root: Path) -> str | None:
    if path is None:
        return None
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _readiness_warnings(tokenizer_path: Path | None, tokenizer_vocab_path: Path | None, sentencepiece_available: bool) -> list[str]:
    warnings: list[str] = []
    if tokenizer_path is None or not tokenizer_path.exists():
        warnings.append("Exact SentencePiece tokenizer artifact is missing; prompt generation, cloze tests, and next-token decoding are blocked.")
    if tokenizer_vocab_path is not None and not tokenizer_vocab_path.exists():
        warnings.append("Tokenizer vocab file is missing at the resolved path.")
    if tokenizer_path is not None and tokenizer_path.exists() and not sentencepiece_available:
        warnings.append("SentencePiece Python package is unavailable; tokenizer cannot be loaded.")
    return warnings


def _unavailable(repo_root: Path | str, action: EvalType, prompt: str = "", expected: str | None = None, config: InferenceConfig | None = None) -> dict[str, Any]:
    status = runtime_status(repo_root)
    record = EvalRecord(
        id=str(uuid.uuid4()),
        timestamp=utc_now(),
        test_type=action,
        status="unavailable",
        prompt=prompt,
        expected_answer=expected,
        inference_config=asdict(config or InferenceConfig()),
        warnings=status["warnings"],
        errors=status["errors"],
        metadata={"runtime_status": status},
    )
    return record.to_dict()


class LocalModelRuntime:
    def __init__(self, repo_root: Path | str, device: str = "cpu") -> None:
        self.repo_root = _repo_path(repo_root)
        self.device = str(device or "cpu")
        runtime = _tokenizer_runtime(self.repo_root)
        self.checkpoint_path = _checkpoint_path(self.repo_root)
        self.tokenizer_path = runtime["tokenizer_model_path"]
        self.tokenizer_vocab_path = runtime["tokenizer_vocab_path"]
        self.tokenizer_metadata = runtime["tokenizer_manifest"] if isinstance(runtime["tokenizer_manifest"], dict) else None
        self.expected_vocab_size = runtime["tokenizer_vocab_size"]
        self.expected_special_tokens = runtime["tokenizer_special_tokens"] if isinstance(runtime["tokenizer_special_tokens"], dict) else {}
        if self.tokenizer_path is None or not self.tokenizer_path.exists():
            raise RuntimeError("Exact SentencePiece tokenizer artifact is missing.")

        import sentencepiece as spm
        import torch

        from transformer_lab.modeling import ModelConfig, ResearchTransformer

        checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_cfg"), dict):
            raise RuntimeError("Checkpoint does not contain model_cfg.")
        self.torch = torch
        self.processor = spm.SentencePieceProcessor()
        self.processor.load(str(self.tokenizer_path))
        self.model_cfg = ModelConfig(**checkpoint["model_cfg"])
        actual_vocab_size = int(self.processor.get_piece_size())
        if actual_vocab_size != int(self.model_cfg.vocab_size):
            raise RuntimeError(
                f"Tokenizer vocab size {actual_vocab_size} does not match model embedding size {self.model_cfg.vocab_size}."
            )
        if self.expected_vocab_size is not None and int(self.expected_vocab_size) != actual_vocab_size:
            raise RuntimeError(
                f"Tokenizer manifest vocab size {self.expected_vocab_size} does not match tokenizer model size {actual_vocab_size}."
            )
        special_token_checks = {
            "bos_id": int(self.processor.bos_id()),
            "eos_id": int(self.processor.eos_id()),
            "pad_id": int(self.processor.pad_id()),
            "unk_id": int(self.processor.unk_id()),
        }
        for key, actual_value in special_token_checks.items():
            expected_value = self.expected_special_tokens.get(key)
            if expected_value is not None and int(expected_value) != actual_value:
                raise RuntimeError(f"Tokenizer special token mismatch for {key}: expected {expected_value}, got {actual_value}.")
        self.model = ResearchTransformer(self.model_cfg)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        requested_device = self.device
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            requested_device = "cpu"
        self.device = requested_device
        self.model.to(self.device)
        self.model.eval()
        self.checkpoint_step = checkpoint.get("step")
        self.loaded_at = time.time()

    def encode(self, prompt: str) -> list[int]:
        ids = list(self.processor.encode(prompt, out_type=int))
        if not ids and self.processor.bos_id() >= 0:
            ids = [int(self.processor.bos_id())]
        return [int(token_id) for token_id in ids]

    def decode(self, token_ids: list[int]) -> str:
        if not token_ids:
            return ""
        return str(self.processor.decode(token_ids))

    def piece(self, token_id: int) -> str:
        try:
            return str(self.processor.id_to_piece(int(token_id)))
        except Exception:
            return ""

    def next_token(self, prompt: str, top_k: int) -> dict[str, Any]:
        ids = self.encode(prompt)
        input_ids = self.torch.tensor([ids[-self.model_cfg.max_seq_len :]], dtype=self.torch.long, device=self.device)
        with self.torch.no_grad():
            output = self.model(input_ids)
            logits = output["logits"][:, -1, :].float()[0]
            probs = self.torch.softmax(logits, dim=-1)
            entropy = float((-(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum()).item())
            values, indices = self.torch.topk(probs, k=min(top_k, probs.shape[-1]))
        tokens = []
        for rank, (prob, token_id) in enumerate(zip(values.tolist(), indices.tolist()), start=1):
            tokens.append(
                {
                    "rank": rank,
                    "token_id": int(token_id),
                    "piece": self.piece(int(token_id)),
                    "decoded": self.decode([int(token_id)]),
                    "probability": float(prob),
                    "log_probability": float(math.log(max(prob, 1e-12))),
                }
            )
        return {
            "input_token_ids": ids,
            "input_tokens": [{"token_id": token_id, "piece": self.piece(token_id), "decoded": self.decode([token_id])} for token_id in ids],
            "top_tokens": tokens,
            "entropy": entropy,
            "confidence": float(tokens[0]["probability"]) if tokens else 0.0,
            "top_1_margin": float(tokens[0]["probability"] - tokens[1]["probability"]) if len(tokens) > 1 else float(tokens[0]["probability"]) if tokens else 0.0,
        }

    def generate(self, prompt: str, config: InferenceConfig) -> dict[str, Any]:
        torch = self.torch
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        ids = self.encode(prompt)
        generated = torch.tensor([ids[-self.model_cfg.max_seq_len :]], dtype=torch.long, device=self.device)
        emitted: list[int] = []
        past = None
        for _ in range(config.max_new_tokens):
            step_input = generated[:, -1:] if past is not None else generated[:, -self.model_cfg.max_seq_len :]
            with torch.no_grad():
                output = self.model(step_input, use_cache=True, past_key_values=past)
                past = output["past_key_values"]
                logits = output["logits"][:, -1, :].float()[0]
            logits = _apply_repetition_penalty(logits, generated[0].tolist(), config.repetition_penalty)
            next_id = _sample_token(torch, logits, config)
            emitted.append(int(next_id))
            generated = torch.cat([generated, torch.tensor([[next_id]], dtype=torch.long, device=self.device)], dim=-1)
            if int(next_id) == self.processor.eos_id():
                break
        generated_ids = [int(token) for token in generated[0].detach().cpu().tolist()]
        return {
            "input_token_ids": ids,
            "generated_token_ids": emitted,
            "generated_output": self.decode(emitted),
            "full_output": self.decode(generated_ids),
            "token_count": len(emitted),
        }

    def device_name(self) -> str:
        return str(self.device)

    def gpu_memory_used(self) -> int | None:
        if not self.device.startswith("cuda"):
            return None
        try:
            return int(self.torch.cuda.memory_allocated(self.device))
        except Exception:
            return None


def _apply_repetition_penalty(logits: Any, token_ids: list[int], penalty: float):
    if penalty == 1.0:
        return logits
    for token_id in set(token_ids):
        if logits[token_id] < 0:
            logits[token_id] *= penalty
        else:
            logits[token_id] /= penalty
    return logits


def _sample_token(torch: Any, logits: Any, config: InferenceConfig) -> int:
    if config.deterministic:
        return int(torch.argmax(logits).item())
    scaled = logits / max(config.temperature, 1e-5)
    if config.top_k > 0:
        values, indices = torch.topk(scaled, k=min(config.top_k, scaled.shape[-1]))
        filtered = torch.full_like(scaled, float("-inf"))
        filtered.scatter_(0, indices, values)
        scaled = filtered
    probs = torch.softmax(scaled, dim=-1)
    if config.top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        keep = cumulative <= config.top_p
        keep[0] = True
        filtered = torch.zeros_like(probs)
        filtered.scatter_(0, sorted_indices[keep], sorted_probs[keep])
        probs = filtered / filtered.sum().clamp_min(1e-12)
    return int(torch.multinomial(probs, num_samples=1).item())


def generate_text(repo_root: Path | str, prompt: str, config_payload: dict[str, Any] | None = None, *, save: bool = False, notes: str | None = None) -> dict[str, Any]:
    config = InferenceConfig.from_payload(config_payload)
    if runtime_status(repo_root)["status"] != "ready":
        result = _unavailable(repo_root, "generation", prompt, config=config)
        if save:
            save_eval_result(repo_root, result | {"notes": notes})
        return result
    started = time.perf_counter()
    try:
        runtime = LocalModelRuntime(repo_root, device=config.device)
        generated = runtime.generate(prompt, config)
        result = EvalRecord(
            id=str(uuid.uuid4()),
            timestamp=utc_now(),
            test_type="generation",
            status="ok",
            prompt=prompt,
            generated_output=generated["generated_output"],
            inference_config=asdict(config),
            latency_ms=(time.perf_counter() - started) * 1000,
            notes=notes,
            metadata={**generated, "device": runtime.device_name(), "checkpoint_step": runtime.checkpoint_step},
        ).to_dict()
    except Exception as exc:
        result = EvalRecord(
            id=str(uuid.uuid4()),
            timestamp=utc_now(),
            test_type="generation",
            status="error",
            prompt=prompt,
            inference_config=asdict(config),
            latency_ms=(time.perf_counter() - started) * 1000,
            notes=notes,
            errors=[str(exc)],
        ).to_dict()
    if save:
        save_eval_result(repo_root, result)
    return result


def next_token(repo_root: Path | str, prompt: str, config_payload: dict[str, Any] | None = None, expected: str | None = None, *, save: bool = False, notes: str | None = None) -> dict[str, Any]:
    config = InferenceConfig.from_payload(config_payload)
    if runtime_status(repo_root)["status"] != "ready":
        result = _unavailable(repo_root, "next_token", prompt, expected, config)
        if save:
            save_eval_result(repo_root, result | {"notes": notes})
        return result
    started = time.perf_counter()
    try:
        runtime = LocalModelRuntime(repo_root, device=config.device)
        prediction = runtime.next_token(prompt, top_k=config.top_k)
        top_tokens = prediction["top_tokens"]
        expected_norm = (expected or "").strip().lower()
        exact = bool(expected_norm) and any(str(token["decoded"]).strip().lower() == expected_norm for token in top_tokens[:1])
        partial = bool(expected_norm) and any(expected_norm in str(token["decoded"]).strip().lower() or str(token["decoded"]).strip().lower() in expected_norm for token in top_tokens)
        top_5 = bool(expected_norm) and any(str(token["decoded"]).strip().lower() == expected_norm for token in top_tokens[:5])
        result = EvalRecord(
            id=str(uuid.uuid4()),
            timestamp=utc_now(),
            test_type="next_token",
            status="ok",
            prompt=prompt,
            expected_answer=expected,
            top_tokens=top_tokens,
            inference_config=asdict(config),
            latency_ms=(time.perf_counter() - started) * 1000,
            notes=notes,
            metadata={**prediction, "exact_match": exact, "partial_match": partial, "top_5_match": top_5, "device": runtime.device_name(), "checkpoint_step": runtime.checkpoint_step},
        ).to_dict()
    except Exception as exc:
        result = EvalRecord(
            id=str(uuid.uuid4()),
            timestamp=utc_now(),
            test_type="next_token",
            status="error",
            prompt=prompt,
            expected_answer=expected,
            inference_config=asdict(config),
            latency_ms=(time.perf_counter() - started) * 1000,
            notes=notes,
            errors=[str(exc)],
        ).to_dict()
    if save:
        save_eval_result(repo_root, result)
    return result


def run_cloze_test(repo_root: Path | str, cases: list[dict[str, str]] | None = None, config_payload: dict[str, Any] | None = None, *, save: bool = False) -> dict[str, Any]:
    config = InferenceConfig.from_payload(config_payload)
    selected = cases or DEFAULT_CLOZE_TESTS
    results = [
        next_token(repo_root, str(case.get("prompt", "")), asdict(config), str(case.get("expected", "")), save=save)
        for case in selected
    ]
    result = {
        "status": "ok" if all(item["status"] == "ok" for item in results) else "unavailable" if all(item["status"] == "unavailable" for item in results) else "partial",
        "test_type": "cloze",
        "timestamp": utc_now(),
        "count": len(results),
        "results": results,
        "summary": {
            "exact_matches": sum(1 for item in results if item.get("metadata", {}).get("exact_match")),
            "top_5_matches": sum(1 for item in results if item.get("metadata", {}).get("top_5_match")),
            "partial_matches": sum(1 for item in results if item.get("metadata", {}).get("partial_match")),
            "accuracy": (sum(1 for item in results if item.get("metadata", {}).get("exact_match")) / max(len(results), 1)),
            "top_5_accuracy": (sum(1 for item in results if item.get("metadata", {}).get("top_5_match")) / max(len(results), 1)),
            "avg_confidence": (
                sum(float(item.get("metadata", {}).get("confidence", 0.0)) for item in results if item.get("status") == "ok") /
                max(sum(1 for item in results if item.get("status") == "ok"), 1)
            ),
            "unavailable": sum(1 for item in results if item.get("status") == "unavailable"),
        },
    }
    if save:
        save_eval_result(repo_root, result)
    return result


def run_sentence_suite(repo_root: Path | str, prompts: list[str] | None = None, config_payload: dict[str, Any] | None = None, *, save: bool = False) -> dict[str, Any]:
    config = InferenceConfig.from_payload(config_payload)
    selected = prompts or DEFAULT_SENTENCE_PROMPTS
    results = []
    for prompt in selected:
        item = generate_text(repo_root, prompt, asdict(config), save=save)
        output = str(item.get("generated_output") or "")
        item["metadata"] = {
            **(item.get("metadata") if isinstance(item.get("metadata"), dict) else {}),
            "heuristics": sentence_heuristics(output),
        }
        results.append(item)
    result = {
        "status": "ok" if all(item["status"] == "ok" for item in results) else "unavailable" if all(item["status"] == "unavailable" for item in results) else "partial",
        "test_type": "sentence_suite",
        "timestamp": utc_now(),
        "count": len(results),
        "results": results,
        "summary": {
            "terminated": sum(1 for item in results if item.get("metadata", {}).get("heuristics", {}).get("ends_with_punctuation")),
            "loop_risk": sum(1 for item in results if item.get("metadata", {}).get("heuristics", {}).get("repeated_token_loop")),
            "unavailable": sum(1 for item in results if item.get("status") == "unavailable"),
        },
    }
    if save:
        save_eval_result(repo_root, result)
    return result


def sentence_heuristics(text: str) -> dict[str, Any]:
    words = text.split()
    repeated_loop = False
    if len(words) >= 6:
        repeated_loop = len(set(words[-6:])) <= 2
    repetition_score = 0.0
    if words:
        repetition_score = 1.0 - (len(set(words)) / len(words))
    abrupt_stop = bool(text.strip()) and not text.rstrip().endswith((".", "!", "?"))
    coherence = "coherent" if len(words) >= 6 and not repeated_loop else "weak"
    return {
        "ends_with_punctuation": text.rstrip().endswith((".", "!", "?")),
        "minimum_length": len(words) >= 6,
        "word_count": len(words),
        "repeated_token_loop": repeated_loop,
        "repetition_score": repetition_score,
        "abrupt_stop": abrupt_stop,
        "termination_quality": "clean" if text.rstrip().endswith((".", "!", "?")) else "open_ended",
        "coherence": coherence,
        "degeneration_warning": repeated_loop or repetition_score > 0.45,
    }


def save_eval_result(repo_root: Path | str, result: dict[str, Any]) -> dict[str, Any]:
    path = _eval_store_path(repo_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(result)
    record.setdefault("id", str(uuid.uuid4()))
    record.setdefault("timestamp", utc_now())
    record.setdefault("runtime_source", record.get("source") or record.get("runtime_source") or "local_cli")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    trace_type = str(record.get("test_type") or record.get("testType") or "misc")
    trace_dir = _eval_trace_dir(repo_root, trace_type)
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_name = f"{record['timestamp'].replace(':', '').replace('.', '').replace('+', '_')}-{record['id']}.json"
    trace_path = trace_dir / trace_name
    trace_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"status": "saved", "path": _relative(path, _repo_path(repo_root)), "record": record}


def list_eval_results(repo_root: Path | str, limit: int = 50) -> dict[str, Any]:
    path = _eval_store_path(repo_root)
    if not path.exists():
        return {"status": "ok", "path": _relative(path, _repo_path(repo_root)), "results": []}
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return {"status": "ok", "path": _relative(path, _repo_path(repo_root)), "results": rows[-limit:][::-1]}
