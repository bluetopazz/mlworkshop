#!/bin/bash
#SBATCH --job-name=mlworkshop_training_placeholder
#SBATCH --output=logs/training_placeholder-%j.out
#SBATCH --error=logs/training_placeholder-%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00

set -euo pipefail

export MAMBA_ROOT_PREFIX="$HOME/mamba"
eval "$($HOME/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate torch-gpu

cd /home/b/bl/bluetopazzz/mlworkshop
mkdir -p artifacts/training_runs logs

python - <<'PY'
import json
import os
import socket
from datetime import datetime, timezone
from pathlib import Path

job_id = os.environ.get("SLURM_JOB_ID", "unknown")
payload = {
    "job_id": job_id,
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "hostname": socket.gethostname(),
    "status": "placeholder",
    "note": "Training placeholder only. No real training loop was started.",
}
path = Path("artifacts/training_runs") / f"training_placeholder_{job_id}.json"
path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps(payload, indent=2))
PY
