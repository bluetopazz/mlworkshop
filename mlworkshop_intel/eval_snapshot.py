from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _repo_path(repo_root: Path | str) -> Path:
    return Path(repo_root).resolve()


def eval_runs_root(repo_root: Path | str) -> Path:
    return _repo_path(repo_root) / "artifacts" / "eval_runs"


def latest_smoke_eval_path(repo_root: Path | str) -> Path:
    return eval_runs_root(repo_root) / "latest_smoke_eval.json"


def timestamped_smoke_eval_path(repo_root: Path | str, job_id: str | None = None) -> Path:
    root = eval_runs_root(repo_root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = str(job_id or os.environ.get("SLURM_JOB_ID") or stamp)
    return root / f"smoke_eval_{suffix}.json"


def slurm_smoke_command(script_path: str = "scripts/mlworkshop_eval_smoke.slurm") -> str:
    return f"sbatch {script_path}"


def default_runtime_message(script_path: str = "scripts/mlworkshop_eval_smoke.slurm") -> str:
    return (
        "Live torch inference requires a Slurm GPU allocation. "
        f"Run `{slurm_smoke_command(script_path)}` to refresh the latest smoke artifact."
    )


@dataclass
class SmokeEvalArtifact:
    schema_version: str
    generated_at: str
    source: str
    job: dict[str, Any]
    model: dict[str, Any]
    runtime: dict[str, Any]
    smoke_test: dict[str, Any] | None
    status_result: dict[str, Any]
    next_token: dict[str, Any] | None
    generation: dict[str, Any] | None
    cloze: dict[str, Any] | None
    sentence_suite: dict[str, Any] | None
    saved_results_path: str | None
    warnings: list[str]
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_readiness(
    *,
    status_result: dict[str, Any],
    smoke_test: dict[str, Any] | None,
    generation: dict[str, Any] | None,
    next_token: dict[str, Any] | None,
) -> dict[str, bool]:
    warnings = status_result.get("warnings") if isinstance(status_result.get("warnings"), list) else []
    errors = status_result.get("errors") if isinstance(status_result.get("errors"), list) else []
    metadata_ready = bool(status_result.get("checkpoint_exists")) and bool(status_result.get("config_bundle_path"))
    tokenizer_ready = (
        status_result.get("tokenizer_status") == "present"
        and bool(status_result.get("tokenizer_path"))
        and bool(status_result.get("tokenizer_vocab_path"))
        and bool(status_result.get("tokenizer_vocab_size"))
    )
    torch_available = "No module named 'torch'" not in " ".join(str(item) for item in errors)
    checkpoint_loadable = bool(smoke_test and smoke_test.get("status") == "passed")
    generation_ready = bool(generation and generation.get("status") == "ok")
    next_token_ready = bool(next_token and next_token.get("status") == "ok")
    return {
        "metadata_ready": metadata_ready,
        "tokenizer_ready": tokenizer_ready,
        "torch_available": torch_available,
        "checkpoint_loadable": checkpoint_loadable,
        "generation_ready": generation_ready,
        "next_token_ready": next_token_ready,
        "has_warnings": bool(warnings),
        "has_errors": bool(errors),
    }


def write_smoke_eval_artifact(repo_root: Path | str, artifact: SmokeEvalArtifact, *, latest: bool = True) -> dict[str, str]:
    root = eval_runs_root(repo_root)
    root.mkdir(parents=True, exist_ok=True)
    latest_path = latest_smoke_eval_path(repo_root)
    stamped_path = timestamped_smoke_eval_path(repo_root, str(artifact.job.get("job_id") or "manual"))
    text = json.dumps(artifact.to_dict(), indent=2, sort_keys=True) + "\n"
    stamped_path.write_text(text, encoding="utf-8")
    if latest:
        latest_path.write_text(text, encoding="utf-8")
    return {
        "latest_path": str(latest_path),
        "timestamped_path": str(stamped_path),
    }


def load_latest_smoke_eval(repo_root: Path | str) -> dict[str, Any] | None:
    path = latest_smoke_eval_path(repo_root)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None
