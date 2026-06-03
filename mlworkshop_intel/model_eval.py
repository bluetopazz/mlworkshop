from __future__ import annotations

import json
import math
import random
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from .model_artifacts import discover_tokenizer_candidates, summarize_base_checkpoint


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
    return _repo_path(repo_root) / "artifacts" / "eval_runs" / "model_eval_results.jsonl"


def _checkpoint_path(repo_root: Path | str) -> Path:
    return _repo_path(repo_root) / "artifacts_transformer" / "small_frontier_dense" / "base_pretrain" / "checkpoint_latest.pt"


def _tokenizer_model_path(repo_root: Path | str) -> Path | None:
    candidates = discover_tokenizer_candidates(_repo_path(repo_root) / "artifacts_transformer")
    model_candidates = [path for path in candidates if path.suffix == ".model"]
    return model_candidates[0] if model_candidates else None


def runtime_status(repo_root: Path | str) -> dict[str, Any]:
    repo_root = _repo_path(repo_root)
    artifact = summarize_base_checkpoint(repo_root, inspect_tensors=True, include_sha=False)
    tokenizer_path = _tokenizer_model_path(repo_root)
    tokenizer_library_available = _sentencepiece_available()
    ready = artifact.exists and not artifact.is_lfs_pointer and tokenizer_path is not None and tokenizer_library_available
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
        "tokenizer_status": "present" if tokenizer_path else "missing",
        "tokenizer_path": _relative(tokenizer_path, repo_root) if tokenizer_path else None,
        "sentencepiece_available": tokenizer_library_available,
        "device": "cpu",
        "runtime_note": "Model is loaded per eval request in the current CLI-backed API; persistent serving is intentionally not enabled yet.",
        "warnings": _readiness_warnings(tokenizer_path, tokenizer_library_available),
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


def _readiness_warnings(tokenizer_path: Path | None, sentencepiece_available: bool) -> list[str]:
    warnings: list[str] = []
    if tokenizer_path is None:
        warnings.append("Exact SentencePiece tokenizer artifact is missing; prompt generation, cloze tests, and next-token decoding are blocked.")
    if tokenizer_path is not None and not sentencepiece_available:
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
    def __init__(self, repo_root: Path | str, config: InferenceConfig) -> None:
        self.repo_root = _repo_path(repo_root)
        self.config = config
        self.checkpoint_path = _checkpoint_path(self.repo_root)
        self.tokenizer_path = _tokenizer_model_path(self.repo_root)
        if self.tokenizer_path is None:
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
        self.model = ResearchTransformer(self.model_cfg)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.eval()
        self.checkpoint_step = checkpoint.get("step")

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
        input_ids = self.torch.tensor([ids[-self.model_cfg.max_seq_len :]], dtype=self.torch.long)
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
        }

    def generate(self, prompt: str) -> dict[str, Any]:
        torch = self.torch
        random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        ids = self.encode(prompt)
        generated = torch.tensor([ids[-self.model_cfg.max_seq_len :]], dtype=torch.long)
        emitted: list[int] = []
        past = None
        for _ in range(self.config.max_new_tokens):
            step_input = generated[:, -1:] if past is not None else generated[:, -self.model_cfg.max_seq_len :]
            with torch.no_grad():
                output = self.model(step_input, use_cache=True, past_key_values=past)
                past = output["past_key_values"]
                logits = output["logits"][:, -1, :].float()[0]
            logits = _apply_repetition_penalty(logits, generated[0].tolist(), self.config.repetition_penalty)
            next_id = _sample_token(torch, logits, self.config)
            emitted.append(int(next_id))
            generated = torch.cat([generated, torch.tensor([[next_id]], dtype=torch.long)], dim=-1)
            if int(next_id) == self.processor.eos_id():
                break
        return {
            "input_token_ids": ids,
            "generated_token_ids": emitted,
            "generated_output": self.decode(emitted),
            "full_output": self.decode(generated[0].tolist()),
            "token_count": len(emitted),
        }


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
        runtime = LocalModelRuntime(repo_root, config)
        generated = runtime.generate(prompt)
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
            metadata=generated,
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
        runtime = LocalModelRuntime(repo_root, config)
        prediction = runtime.next_token(prompt, top_k=config.top_k)
        top_tokens = prediction["top_tokens"]
        expected_norm = (expected or "").strip().lower()
        exact = bool(expected_norm) and any(str(token["decoded"]).strip().lower() == expected_norm for token in top_tokens[:1])
        partial = bool(expected_norm) and any(expected_norm in str(token["decoded"]).strip().lower() or str(token["decoded"]).strip().lower() in expected_norm for token in top_tokens)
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
            metadata={**prediction, "exact_match": exact, "partial_match": partial},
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
    return {
        "status": "ok" if all(item["status"] == "ok" for item in results) else "unavailable" if all(item["status"] == "unavailable" for item in results) else "partial",
        "test_type": "cloze",
        "timestamp": utc_now(),
        "count": len(results),
        "results": results,
        "summary": {
            "exact_matches": sum(1 for item in results if item.get("metadata", {}).get("exact_match")),
            "partial_matches": sum(1 for item in results if item.get("metadata", {}).get("partial_match")),
            "unavailable": sum(1 for item in results if item.get("status") == "unavailable"),
        },
    }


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
    return {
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


def sentence_heuristics(text: str) -> dict[str, Any]:
    words = text.split()
    repeated_loop = False
    if len(words) >= 6:
        repeated_loop = len(set(words[-6:])) <= 2
    return {
        "ends_with_punctuation": text.rstrip().endswith((".", "!", "?")),
        "minimum_length": len(words) >= 6,
        "word_count": len(words),
        "repeated_token_loop": repeated_loop,
    }


def save_eval_result(repo_root: Path | str, result: dict[str, Any]) -> dict[str, Any]:
    path = _eval_store_path(repo_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(result)
    record.setdefault("id", str(uuid.uuid4()))
    record.setdefault("timestamp", utc_now())
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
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
