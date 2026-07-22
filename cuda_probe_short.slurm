#!/usr/bin/env bash
#SBATCH --job-name=cuda_probe_short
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
echo "before CVD=${CUDA_VISIBLE_DEVICES:-unset}"
unset CUDA_VISIBLE_DEVICES
echo "after CVD=${CUDA_VISIBLE_DEVICES:-unset}"
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset}"
which python
nvidia-smi

python -c 'import os, torch; print("CVD", os.environ.get("CUDA_VISIBLE_DEVICES")); print("torch", torch.__version__, "torch_cuda", torch.version.cuda); print("avail", torch.cuda.is_available(), "count", torch.cuda.device_count()); torch.cuda.init(); print("init ok"); print("name0", torch.cuda.get_device_name(0)); x=torch.ones(1,device="cuda"); print("tensor ok", x.item())'
