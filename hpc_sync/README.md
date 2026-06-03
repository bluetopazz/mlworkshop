# Manual HPC Sync Folder

This folder is the local, read-only landing zone for copied Slurm artifacts.

Milestone 1 only ingests:

- Slurm output logs such as `arcticpenguin-123456.out`
- transformer training metric files named `metrics.jsonl`

Recommended layout:

```text
hpc_sync/
  arcticpenguin-123456/
    arcticpenguin-123456.out
    metrics.jsonl
```

Safety boundaries:

- No SSH connector.
- No Slurm job control.
- No checkpoint downloads.
- No mutation of the remote training run.
- The cockpit reports "last synced" state, not live remote telemetry.

Generate a local summary:

```bash
python scripts/summarize_hpc_sync.py --sync-root hpc_sync
```
