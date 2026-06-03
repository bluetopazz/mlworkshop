from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlworkshop_intel.model_artifacts import build_model_artifact_summary, summary_to_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize local ML Workshop model artifacts and checkpoint readiness."
    )
    parser.add_argument("--repo-root", default=".", help="ML Workshop repository root.")
    parser.add_argument("--write", default=None, help="Optional JSON path for the generated summary.")
    parser.add_argument(
        "--no-tensor-inspect",
        action="store_true",
        help="Skip torch.load checkpoint inspection and only report file/metadata state.",
    )
    parser.add_argument(
        "--no-sha",
        action="store_true",
        help="Skip SHA256 hashing for faster local checks.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_model_artifact_summary(
        Path(args.repo_root).resolve(),
        inspect_tensors=not args.no_tensor_inspect,
        include_sha=not args.no_sha,
    )
    text = summary_to_json(summary)
    if args.write:
        output = Path(args.write)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
