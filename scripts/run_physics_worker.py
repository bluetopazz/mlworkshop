from __future__ import annotations

import argparse
import json

from mlworkshop_intel.physics_runtime import create_comparison, launch_run, render_launch_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a bounded Physics-AI worker task.")
    parser.add_argument("--experiment-id", help="Registered physics experiment id.")
    parser.add_argument("--compare", action="store_true", help="Create a comparison artifact instead of a run.")
    parser.add_argument("--dataset-id")
    parser.add_argument("--primary-run-id")
    parser.add_argument("--secondary-run-id")
    parser.add_argument("--tertiary-run-id")
    parser.add_argument("--resource-preset", default="research_standard")
    parser.add_argument("--experiment-mode")
    parser.add_argument("--resource-overrides")
    parser.add_argument("--launch-mode", choices=("batch_slurm", "managed_worker", "persistent_service"), default="managed_worker")
    parser.add_argument("--render-launch", action="store_true", help="Render bounded launch config instead of launching.")
    args = parser.parse_args()

    resource_overrides = json.loads(args.resource_overrides) if args.resource_overrides else None

    if args.compare:
        payload = create_comparison(
            args.dataset_id,
            args.primary_run_id,
            args.secondary_run_id,
            tertiary_run_id=args.tertiary_run_id,
        )
    elif args.render_launch:
        if not args.experiment_id:
            raise SystemExit("--experiment-id is required for --render-launch.")
        payload = render_launch_config(
            args.experiment_id,
            resource_preset=args.resource_preset,
            resource_overrides=resource_overrides,
            experiment_mode=args.experiment_mode,
            launch_mode=args.launch_mode,
        )
    else:
        if not args.experiment_id:
            raise SystemExit("--experiment-id is required unless --compare is used.")
        payload = launch_run(
            args.experiment_id,
            resource_preset=args.resource_preset,
            resource_overrides=resource_overrides,
            experiment_mode=args.experiment_mode,
            launch_mode=args.launch_mode,
        )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
