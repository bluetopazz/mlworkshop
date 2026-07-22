#!/usr/bin/env bash
#SBATCH --job-name=cuda_probe
#SBATCH --partition=ocf-hpc
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=artifacts_state_space_slm_300m/logs/%x-%j.out
#SBATCH --error=artifacts_state_space_slm_300m/logs/%x-%j.err

set -euo pipefail

cd /home/b/bl/bluetopazzz/mlworkshop

export MAMBA_ROOT_PREFIX="$HOME/mamba"

set +u
eval "$($HOME/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate torch-gpu
set -u

echo "host=$(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset}"
echo "SLURM_GPUS=${SLURM_GPUS:-unset}"
echo "SLURM_STEP_GPUS=${SLURM_STEP_GPUS:-unset}"
echo "which python=$(which python)"

echo "=== nvidia-smi ==="
nvidia-smi

echo "=== device files ==="
ls -l /dev/nvidia* || true

echo "=== python torch probe ==="
python - <<'PY'
import os, torch, traceback

print("env CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("torch:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("cuda.is_available before count:", torch.cuda.is_available())

try:
    print("device_count:", torch.cuda.device_count())
except Exception:
    traceback.print_exc()

try:
    torch.cuda.init()
    print("cuda.init OK")
except Exception:
    print("cuda.init FAILED")
    traceback.print_exc()

try:
    print("cuda.is_available after init:", torch.cuda.is_available())
    print("current_device:", torch.cuda.current_device())
    print("name0:", torch.cuda.get_device_name(0))
    x = torch.ones(4, device="cuda")
    print("tensor:", x, "sum:", x.sum().item())
except Exception:
    print("CUDA tensor FAILED")
    traceback.print_exc()
PY
