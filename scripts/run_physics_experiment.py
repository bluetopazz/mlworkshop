from __future__ import annotations

import argparse
import json

from mlworkshop_intel.physics_runtime import launch_run, render_launch_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a registered Physics-AI experiment through the bounded execution contract.")
    parser.add_argument("--experiment-id", required=True, help="Registered physics experiment id.")
    parser.add_argument("--execution-backend", choices=("batch_slurm", "managed_worker", "persistent_service"), default="batch_slurm")
    parser.add_argument("--resource-preset", default="research_standard")
    parser.add_argument("--experiment-mode")
    parser.add_argument("--resource-overrides")
    parser.add_argument("--render-launch", action="store_true", help="Preview the launch config instead of executing.")
    args = parser.parse_args()

    resource_overrides = json.loads(args.resource_overrides) if args.resource_overrides else None
    if args.render_launch:
        payload = render_launch_config(
            args.experiment_id,
            resource_preset=args.resource_preset,
            resource_overrides=resource_overrides,
            experiment_mode=args.experiment_mode,
            launch_mode=args.execution_backend,
        )
    else:
        payload = launch_run(
            args.experiment_id,
            resource_preset=args.resource_preset,
            resource_overrides=resource_overrides,
            experiment_mode=args.experiment_mode,
            launch_mode=args.execution_backend,
        )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
