from __future__ import annotations

import argparse
import atexit
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlworkshop_intel.model_artifacts import build_model_artifact_summary  # noqa: E402
from mlworkshop_intel.model_eval import (  # noqa: E402
    DEFAULT_CLOZE_TESTS,
    DEFAULT_SENTENCE_PROMPTS,
    InferenceConfig,
    LocalModelRuntime,
    EvalRecord,
    runtime_status,
    save_eval_result,
    sentence_heuristics,
    utc_now,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persistent ML Workshop GPU-backed model evaluation server.")
    parser.add_argument("--repo-root", default=".", help="Repository root.")
    parser.add_argument("--host", default=os.environ.get("MLWORKSHOP_MODEL_SERVER_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MLWORKSHOP_MODEL_SERVER_PORT", "8011")))
    parser.add_argument("--device", default=os.environ.get("MLWORKSHOP_MODEL_DEVICE", "cuda"))
    return parser.parse_args()


class ModelHarness:
    def __init__(self, repo_root: Path, device: str, host: str, port: int) -> None:
        self.repo_root = repo_root
        self.device = device
        self.host = host
        self.port = port
        self.started_at = time.time()
        self.active_requests = 0
        self.active_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.runtime_dir = self.repo_root / "artifacts" / "runtime"
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.runtime_state_path = self.runtime_dir / "runtime_state.json"
        self.server_url_path = self.runtime_dir / "server_url.txt"
        self.runtime_status = "starting"
        self.latest_error: str | None = None
        self._write_runtime_state(status="starting", health="booting")
        self.artifact_summary = build_model_artifact_summary(self.repo_root, inspect_tensors=True, include_sha=False)
        self.artifact = self.artifact_summary.artifacts[0]
        self.runtime = LocalModelRuntime(self.repo_root, device=self.device)
        self.runtime_status_payload = runtime_status(self.repo_root)
        self.runtime_status = "healthy"
        self._write_runtime_state(status="running", health="healthy")

    def _runtime_source(self) -> str:
        return "live_gpu"

    def _server_url(self) -> str:
        node = os.environ.get("SLURMD_NODENAME") or socket.gethostname()
        return f"http://{node}:{self.port}"

    def _runtime_state_payload(self, *, status: str, health: str) -> dict[str, Any]:
        gpu_metrics = self._gpu_metrics()
        return {
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "node": os.environ.get("SLURMD_NODENAME") or socket.gethostname(),
            "host": self.host,
            "port": self.port,
            "url": self._server_url(),
            "status": status,
            "checkpoint_step": self.runtime.checkpoint_step,
            "checkpoint_path": self.artifact.path,
            "tokenizer_path": self.artifact.tokenizer_model_path,
            "started_at": datetime.fromtimestamp(self.started_at, tz=timezone.utc).isoformat(),
            "gpu": gpu_metrics["gpu_name"],
            "device": self.runtime.device_name(),
            "health": health,
            "uptime_seconds": int(max(0, time.time() - self.started_at)),
            "gpu_memory_used": gpu_metrics["gpu_memory_used"],
            "gpu_memory_total": gpu_metrics["gpu_memory_total"],
            "gpu_memory_free": gpu_metrics["gpu_memory_free"],
            "gpu_utilization": gpu_metrics["gpu_utilization"],
            "gpu_stats_source": gpu_metrics["gpu_stats_source"],
            "queue_depth": self.queue_depth(),
            "latest_error": self.latest_error,
        }

    def _write_runtime_state(self, *, status: str, health: str) -> None:
        payload = self._runtime_state_payload(status=status, health=health) if hasattr(self, "runtime") else {
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "node": os.environ.get("SLURMD_NODENAME") or socket.gethostname(),
            "host": self.host,
            "port": self.port,
            "url": self._server_url(),
            "status": status,
            "started_at": datetime.fromtimestamp(self.started_at, tz=timezone.utc).isoformat(),
            "health": health,
        }
        with self.state_lock:
            self.runtime_state_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            self.server_url_path.write_text(f"{payload['url']}\n", encoding="utf-8")

    def mark_stopped(self) -> None:
        self.runtime_status = "stopped"
        try:
            self._write_runtime_state(status="stopped", health="stopped")
        except Exception:
            pass

    def queue_depth(self) -> int:
        with self.active_lock:
            return self.active_requests

    def _gpu_name(self) -> str | None:
        if not self.runtime.device_name().startswith("cuda"):
            return None
        try:
            return str(self.runtime.torch.cuda.get_device_name(0))
        except Exception:
            return None

    def _gpu_metrics(self) -> dict[str, Any]:
        if not self.runtime.device_name().startswith("cuda"):
            return {
                "gpu_name": None,
                "gpu_memory_total": None,
                "gpu_memory_used": None,
                "gpu_memory_free": None,
                "gpu_utilization": None,
                "gpu_stats_source": "cpu",
            }

        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                capture_output=True,
                encoding="utf-8",
                timeout=2,
            )
            line = next((raw.strip() for raw in result.stdout.splitlines() if raw.strip()), "")
            if result.returncode == 0 and line:
                name, total_mb, used_mb, util = [item.strip() for item in line.split(",", 3)]
                total_bytes = int(float(total_mb) * 1024 * 1024)
                used_bytes = int(float(used_mb) * 1024 * 1024)
                return {
                    "gpu_name": name,
                    "gpu_memory_total": total_bytes,
                    "gpu_memory_used": used_bytes,
                    "gpu_memory_free": max(total_bytes - used_bytes, 0),
                    "gpu_utilization": int(float(util)),
                    "gpu_stats_source": "nvidia-smi",
                }
        except Exception:
            pass

        try:
            free_bytes, total_bytes = self.runtime.torch.cuda.mem_get_info()
            used_bytes = max(int(total_bytes) - int(free_bytes), 0)
            return {
                "gpu_name": self._gpu_name(),
                "gpu_memory_total": int(total_bytes),
                "gpu_memory_used": used_bytes,
                "gpu_memory_free": int(free_bytes),
                "gpu_utilization": None,
                "gpu_stats_source": "torch.cuda.mem_get_info",
            }
        except Exception:
            return {
                "gpu_name": self._gpu_name(),
                "gpu_memory_total": None,
                "gpu_memory_used": self.runtime.gpu_memory_used(),
                "gpu_memory_free": None,
                "gpu_utilization": None,
                "gpu_stats_source": "torch.cuda.memory_allocated",
            }

    def _metadata(self) -> dict[str, Any]:
        return {
            "model_name": self.artifact.id,
            "checkpoint_path": self.artifact.path,
            "checkpoint_step": self.runtime.checkpoint_step,
            "checkpoint_size_bytes": self.artifact.size_bytes,
            "tokenizer_path": self.artifact.tokenizer_model_path,
            "tokenizer_vocab_path": self.artifact.tokenizer_vocab_path,
            "tokenizer_metadata_path": self.artifact.tokenizer_metadata_path,
            "tokenizer_vocab_size": self.artifact.tokenizer_vocab_size,
            "tokenizer_special_tokens": self.artifact.tokenizer_special_tokens,
            "config_bundle_path": self.artifact.config_bundle_path,
            "model_cfg": self.artifact.model_cfg,
            "train_cfg": self.artifact.train_cfg,
            "stage_cfg": self.artifact.stage_cfg,
        }

    def health(self) -> dict[str, Any]:
        gpu_metrics = self._gpu_metrics()
        return {
            "runtime_ready": True,
            "gpu_available": self.runtime.device_name().startswith("cuda"),
            "checkpoint_loaded": True,
            "tokenizer_loaded": True,
            "model_name": self.artifact.id,
            "device": self.runtime.device_name(),
            "step": self.runtime.checkpoint_step,
            "context_length": (self.artifact.model_cfg or {}).get("max_seq_len") if self.artifact.model_cfg else None,
            "uptime_seconds": int(max(0, time.time() - self.started_at)),
            "gpu_name": gpu_metrics["gpu_name"],
            "gpu_memory_used": gpu_metrics["gpu_memory_used"],
            "gpu_memory_total": gpu_metrics["gpu_memory_total"],
            "gpu_memory_free": gpu_metrics["gpu_memory_free"],
            "gpu_utilization": gpu_metrics["gpu_utilization"],
            "gpu_stats_source": gpu_metrics["gpu_stats_source"],
            "queue_depth": self.queue_depth(),
        }

    def status(self) -> dict[str, Any]:
        base = self.runtime_status_payload
        return {
            "checkpoint_exists": base.get("checkpoint_exists"),
            "sentencepiece_available": base.get("sentencepiece_available"),
            "warnings": base.get("warnings", []),
            "errors": base.get("errors", []),
            "status": "ready",
            "mode": "live_gpu",
            "source_label": "LIVE GPU",
            "live_inference_ready": True,
            "runtime_note": "Persistent Slurm GPU model server is active and serving live inference.",
            "runtime_state_path": "artifacts/runtime/runtime_state.json",
            "server_url_path": "artifacts/runtime/server_url.txt",
            "health": self.health(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_node": os.environ.get("SLURMD_NODENAME") or socket.gethostname(),
            "server_url": self._server_url(),
            "metadata_ready": True,
            "tokenizer_ready": True,
            "torch_available": True,
            "checkpoint_loadable": True,
            "generation_ready": True,
            "next_token_ready": True,
            "model_loaded": True,
            "device": self.runtime.device_name(),
            "context_length": (self.artifact.model_cfg or {}).get("max_seq_len") if self.artifact.model_cfg else None,
            **self._metadata(),
        }

    def _record(self, *, test_type: str, prompt: str, status: str, config: InferenceConfig, expected: str | None = None,
                generated_output: str | None = None, top_tokens: list[dict[str, Any]] | None = None,
                latency_ms: float | None = None, warnings: list[str] | None = None, errors: list[str] | None = None,
                metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        record = EvalRecord(
            id=os.urandom(8).hex(),
            timestamp=utc_now(),
            test_type=test_type,  # type: ignore[arg-type]
            status=status,  # type: ignore[arg-type]
            prompt=prompt,
            expected_answer=expected,
            generated_output=generated_output,
            top_tokens=top_tokens or [],
            inference_config=asdict(config),
            latency_ms=latency_ms,
            model_identifier=self.artifact.id,
            warnings=warnings or [],
            errors=errors or [],
            metadata=metadata or {},
        ).to_dict()
        record["runtime_source"] = self._runtime_source()
        record["source"] = "live"
        record["sourceLabel"] = "LIVE GPU"
        return record

    def _persist(self, record: dict[str, Any]) -> dict[str, Any]:
        save_eval_result(self.repo_root, record)
        return record

    def generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        config = InferenceConfig.from_payload(payload.get("config") if isinstance(payload.get("config"), dict) else payload)
        config.device = self.runtime.device_name()
        prompt = str(payload.get("prompt", ""))
        started = time.perf_counter()
        generated = self.runtime.generate(prompt, config)
        record = self._record(
            test_type="generation",
            status="ok",
            prompt=prompt,
            generated_output=generated["generated_output"],
            config=config,
            latency_ms=(time.perf_counter() - started) * 1000,
            metadata={**generated, "checkpoint_step": self.runtime.checkpoint_step, "device": self.runtime.device_name()},
        )
        return self._persist(record)

    def next_token(self, payload: dict[str, Any]) -> dict[str, Any]:
        config = InferenceConfig.from_payload(payload.get("config") if isinstance(payload.get("config"), dict) else payload)
        config.device = self.runtime.device_name()
        prompt = str(payload.get("prompt", ""))
        expected = payload.get("expected") if isinstance(payload.get("expected"), str) else None
        started = time.perf_counter()
        prediction = self.runtime.next_token(prompt, top_k=config.top_k)
        top_tokens = prediction["top_tokens"]
        expected_norm = (expected or "").strip().lower()
        exact = bool(expected_norm) and any(str(token["decoded"]).strip().lower() == expected_norm for token in top_tokens[:1])
        partial = bool(expected_norm) and any(expected_norm in str(token["decoded"]).strip().lower() or str(token["decoded"]).strip().lower() in expected_norm for token in top_tokens)
        top_5 = bool(expected_norm) and any(str(token["decoded"]).strip().lower() == expected_norm for token in top_tokens[:5])
        record = self._record(
            test_type="next_token",
            status="ok",
            prompt=prompt,
            expected=expected,
            top_tokens=top_tokens,
            config=config,
            latency_ms=(time.perf_counter() - started) * 1000,
            metadata={**prediction, "exact_match": exact, "partial_match": partial, "top_5_match": top_5, "checkpoint_step": self.runtime.checkpoint_step, "device": self.runtime.device_name()},
        )
        return self._persist(record)

    def cloze(self, payload: dict[str, Any]) -> dict[str, Any]:
        config = InferenceConfig.from_payload(payload.get("config") if isinstance(payload.get("config"), dict) else payload)
        cases = payload.get("cases")
        selected = cases if isinstance(cases, list) else DEFAULT_CLOZE_TESTS
        results = [self.next_token({"prompt": str(case.get("prompt", "")), "expected": str(case.get("expected", "")), "config": asdict(config)}) for case in selected]
        result = {
            "status": "ok" if all(item["status"] == "ok" for item in results) else "partial",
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
            },
            "runtime_source": self._runtime_source(),
            "source": "live",
            "sourceLabel": "LIVE GPU",
        }
        save_eval_result(self.repo_root, result)
        return result

    def sentence_suite(self, payload: dict[str, Any]) -> dict[str, Any]:
        config = InferenceConfig.from_payload(payload.get("config") if isinstance(payload.get("config"), dict) else payload)
        prompts = payload.get("prompts")
        selected = prompts if isinstance(prompts, list) else DEFAULT_SENTENCE_PROMPTS
        results: list[dict[str, Any]] = []
        for prompt in selected:
            record = self.generate({"prompt": str(prompt), "config": asdict(config)})
            output = str(record.get("generated_output") or "")
            metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
            metadata["heuristics"] = sentence_heuristics(output)
            record["metadata"] = metadata
            results.append(record)
        result = {
            "status": "ok" if all(item["status"] == "ok" for item in results) else "partial",
            "test_type": "sentence_suite",
            "timestamp": utc_now(),
            "count": len(results),
            "results": results,
            "summary": {
                "terminated": sum(1 for item in results if item.get("metadata", {}).get("heuristics", {}).get("ends_with_punctuation")),
                "loop_risk": sum(1 for item in results if item.get("metadata", {}).get("heuristics", {}).get("repeated_token_loop")),
                "degeneration_warnings": sum(1 for item in results if item.get("metadata", {}).get("heuristics", {}).get("degeneration_warning")),
            },
            "runtime_source": self._runtime_source(),
            "source": "live",
            "sourceLabel": "LIVE GPU",
        }
        save_eval_result(self.repo_root, result)
        return result

    def save_trace(self, payload: dict[str, Any]) -> dict[str, Any]:
        record = payload.get("record")
        if not isinstance(record, dict):
            raise ValueError("save-trace requires a `record` object.")
        record.setdefault("runtime_source", self._runtime_source())
        return save_eval_result(self.repo_root, record)


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "MLWorkshopModelServer/1.0"

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_payload(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        data = self.rfile.read(length)
        try:
            payload = json.loads(data.decode("utf-8"))
        except Exception:
            return {}
        return payload if isinstance(payload, dict) else {}

    def do_GET(self) -> None:  # noqa: N802
        harness: ModelHarness = self.server.harness  # type: ignore[attr-defined]
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            harness._write_runtime_state(status="running", health="healthy")
            self._json(200, harness.health())
            return
        if parsed.path == "/metadata":
            self._json(200, harness._metadata())
            return
        if parsed.path == "/status":
            harness._write_runtime_state(status="running", health="healthy")
            self._json(200, harness.status())
            return
        self._json(404, {"error": f"Unknown route: {parsed.path}"})

    def do_POST(self) -> None:  # noqa: N802
        harness: ModelHarness = self.server.harness  # type: ignore[attr-defined]
        parsed = urlparse(self.path)
        payload = self._read_payload()
        with harness.active_lock:
            harness.active_requests += 1
        try:
            if parsed.path == "/generate":
                result = harness.generate(payload)
            elif parsed.path == "/next-token":
                result = harness.next_token(payload)
            elif parsed.path == "/cloze":
                result = harness.cloze(payload)
            elif parsed.path == "/sentence-suite":
                result = harness.sentence_suite(payload)
            elif parsed.path == "/save-trace":
                result = harness.save_trace(payload)
            else:
                self._json(404, {"error": f"Unknown route: {parsed.path}"})
                return
            harness._write_runtime_state(status="running", health="healthy")
            self._json(200, result)
        except Exception as exc:
            harness.latest_error = str(exc)
            harness._write_runtime_state(status="running", health="degraded")
            self._json(500, {"error": str(exc), "source": "live"})
        finally:
            with harness.active_lock:
                harness.active_requests -= 1


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    harness = ModelHarness(repo_root, device=args.device, host=args.host, port=args.port)
    server = ThreadingHTTPServer((args.host, args.port), RequestHandler)
    server.harness = harness  # type: ignore[attr-defined]

    def _shutdown(*_: Any) -> None:
        harness.mark_stopped()
        threading.Thread(target=server.shutdown, daemon=True).start()

    atexit.register(harness.mark_stopped)
    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    print(json.dumps({"status": "serving", "url": harness._server_url(), "runtime_state": "artifacts/runtime/runtime_state.json"}, indent=2))
    server.serve_forever()


if __name__ == "__main__":
    main()
