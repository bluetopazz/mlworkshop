#!/usr/bin/env bash
#SBATCH --job-name=cuda_probe_unset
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
echo "before CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset}"

# Critical test.
unset CUDA_VISIBLE_DEVICES
echo "after CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

nvidia-smi

python - <<'PY'
import os, torch, traceback
print("env CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("torch:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("is_available:", torch.cuda.is_available())
print("device_count:", torch.cuda.device_count())
try:
    torch.cuda.init()
    print("cuda.init OK")
    for i in range(torch.cuda.device_count()):
        print(i, torch.cuda.get_device_name(i))
    x = torch.ones(1, device="cuda")
    print("CUDA tensor OK:", x.item())
except Exception:
    traceback.print_exc()
    raise
PY
