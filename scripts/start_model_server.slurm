#!/bin/bash
#SBATCH --job-name=mlworkshop_model_server
#SBATCH --output=logs/mlworkshop_model_server-%j.out
#SBATCH --error=logs/mlworkshop_model_server-%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00

set -eo pipefail

mkdir -p logs artifacts/runtime

export MAMBA_ROOT_PREFIX="$HOME/mamba"
eval "$($HOME/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate torch-gpu

cd /home/b/bl/bluetopazzz/mlworkshop

export MLWORKSHOP_MODEL_SERVER_HOST=0.0.0.0
export MLWORKSHOP_MODEL_SERVER_PORT="${MLWORKSHOP_MODEL_SERVER_PORT:-8011}"
export MLWORKSHOP_MODEL_DEVICE="${MLWORKSHOP_MODEL_DEVICE:-cuda}"

cat > artifacts/runtime/runtime_state.json <<JSON
{
  "job_id": "${SLURM_JOB_ID}",
  "node": "$(hostname)",
  "port": ${MLWORKSHOP_MODEL_SERVER_PORT},
  "status": "starting",
  "started_at": "$(date --iso-8601=seconds)",
  "health": "booting"
}
JSON

echo "http://$(hostname):${MLWORKSHOP_MODEL_SERVER_PORT}" > artifacts/runtime/server_url.txt

python scripts/serve_model_eval.py \
  --repo-root . \
  --host "${MLWORKSHOP_MODEL_SERVER_HOST}" \
  --port "${MLWORKSHOP_MODEL_SERVER_PORT}" \
  --device "${MLWORKSHOP_MODEL_DEVICE}"
