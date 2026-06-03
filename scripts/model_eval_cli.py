from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlworkshop_intel.model_eval import (
    generate_text,
    list_eval_results,
    next_token,
    run_cloze_test,
    run_sentence_suite,
    runtime_status,
    save_eval_result,
)


def load_payload(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    payload_path = Path(path)
    if not payload_path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Input payload must be a JSON object.")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="ML Workshop local model evaluation CLI.")
    parser.add_argument("--repo-root", default=".", help="Path to the ML Workshop repository root.")
    parser.add_argument("--action", required=True, choices=["status", "generate", "next-token", "cloze", "sentence-suite", "save", "list"])
    parser.add_argument("--input", help="Optional JSON payload path.")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    payload = load_payload(args.input)
    config = payload.get("config") if isinstance(payload.get("config"), dict) else {}

    if args.action == "status":
        result = runtime_status(repo_root)
    elif args.action == "generate":
        result = generate_text(
            repo_root,
            str(payload.get("prompt", "")),
            config,
            save=bool(payload.get("save", False)),
            notes=payload.get("notes") if isinstance(payload.get("notes"), str) else None,
        )
    elif args.action == "next-token":
        result = next_token(
            repo_root,
            str(payload.get("prompt", "")),
            config,
            expected=payload.get("expected") if isinstance(payload.get("expected"), str) else None,
            save=bool(payload.get("save", False)),
            notes=payload.get("notes") if isinstance(payload.get("notes"), str) else None,
        )
    elif args.action == "cloze":
        cases = payload.get("cases")
        result = run_cloze_test(repo_root, cases if isinstance(cases, list) else None, config, save=bool(payload.get("save", False)))
    elif args.action == "sentence-suite":
        prompts = payload.get("prompts")
        result = run_sentence_suite(repo_root, prompts if isinstance(prompts, list) else None, config, save=bool(payload.get("save", False)))
    elif args.action == "save":
        record = payload.get("record")
        if not isinstance(record, dict):
            raise ValueError("Save action requires a `record` object.")
        result = save_eval_result(repo_root, record)
    elif args.action == "list":
        result = list_eval_results(repo_root, limit=int(payload.get("limit", 50)))
    else:  # pragma: no cover
        raise ValueError(args.action)

    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
