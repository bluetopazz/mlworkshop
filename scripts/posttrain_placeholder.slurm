#!/bin/bash
#SBATCH --job-name=mlworkshop_posttrain_placeholder
#SBATCH --output=logs/mlworkshop_posttrain_placeholder-%j.out
#SBATCH --error=logs/mlworkshop_posttrain_placeholder-%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:10:00

set -eo pipefail

mkdir -p logs artifacts/training_runs

export MAMBA_ROOT_PREFIX="$HOME/mamba"
eval "$($HOME/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate torch-gpu

cd /home/b/bl/bluetopazzz/mlworkshop

python - <<'PY'
import json, os
from datetime import datetime, timezone
from pathlib import Path

job_id = os.environ.get("SLURM_JOB_ID", "manual")
payload = {
    "job_id": job_id,
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "status": "placeholder",
    "message": "Post-training orchestration slot reserved. No training logic is launched by this template.",
}
path = Path("artifacts/training_runs") / f"posttrain_placeholder_{job_id}.json"
path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
PY
