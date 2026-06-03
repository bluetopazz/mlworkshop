from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlworkshop_intel.research_streams import build_research_stream_summary, summary_to_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize ML Workshop research streams from repo-local notebook metadata."
    )
    parser.add_argument(
        "--repo-root",
        default=".",
        help="ML Workshop repository root.",
    )
    parser.add_argument(
        "--write",
        default=None,
        help="Optional JSON path for the generated research stream summary.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_research_stream_summary(Path(args.repo_root).resolve())
    text = summary_to_json(summary)
    if args.write:
        output = Path(args.write)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
