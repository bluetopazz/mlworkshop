#!/bin/bash
#SBATCH -p ocf-hpc
#SBATCH --job-name=mlworkshop_eval_smoke
#SBATCH --output=/home/b/bl/bluetopazzz/mlworkshop/logs/mlworkshop_eval_smoke-%j.out
#SBATCH --error=/home/b/bl/bluetopazzz/mlworkshop/logs/mlworkshop_eval_smoke-%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00

set -eo pipefail

export MAMBA_ROOT_PREFIX="$HOME/mamba"
eval "$($HOME/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate torch-gpu

set -u

cd /home/b/bl/bluetopazzz/mlworkshop
mkdir -p logs /tmp/mlworkshop_eval_smoke

echo "JOB_ID=${SLURM_JOB_ID:-unknown}"
echo "HOST=$(hostname)"
echo "DATE=$(date --iso-8601=seconds)"
echo "PYTHON=$(which python)"
python -V
free -h || true
nvidia-smi || true

python - <<'PY'
import torch
import sentencepiece as spm
print("torch", torch.__version__)
print("cuda", torch.cuda.is_available())
print("cuda_device_count", torch.cuda.device_count())
print("sentencepiece", getattr(spm, "__version__", "unknown"))
PY

python scripts/run_model_eval_smoke.py --repo-root . --save-jsonl
