from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlworkshop_intel.hpc_sync import build_hpc_sync_summary, summary_to_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize manually synced Slurm logs and transformer metrics."
    )
    parser.add_argument(
        "--sync-root",
        default="hpc_sync",
        help="Local folder containing copied .out logs and metrics.jsonl snapshots.",
    )
    parser.add_argument(
        "--write",
        default=None,
        help="Optional JSON path for the generated summary artifact.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_hpc_sync_summary(args.sync_root)
    text = summary_to_json(summary)
    if args.write:
        output = Path(args.write)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
