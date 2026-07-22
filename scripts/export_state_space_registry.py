from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlworkshop_intel.state_space.ledger import write_ledger_index
from mlworkshop_intel.state_space.planning import sample_planning_episode, write_planning_episode
from mlworkshop_intel.state_space.registry import state_space_root, write_registry_artifact


def main() -> None:
    repo_root = REPO_ROOT
    registry_path = write_registry_artifact(repo_root)
    ledger_path = write_ledger_index(repo_root)
    planning_path = write_planning_episode(repo_root, sample_planning_episode())
    root = state_space_root(repo_root)
    summary = {
        "registry": str(registry_path.relative_to(repo_root)),
        "ledger_index": str(ledger_path.relative_to(repo_root)),
        "sample_planning_episode": str(planning_path.relative_to(repo_root)),
        "sspm_decomposition": str((root / "sspm_decomposition.json").relative_to(repo_root)),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
