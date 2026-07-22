#!/usr/bin/env bash
#SBATCH --job-name=arcticpenguinv1_resume
#SBATCH --partition=ocf-hpc
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=50-00:00:00
#SBATCH --output=artifacts_state_space_slm_300m/logs/%x-%j.out
#SBATCH --error=artifacts_state_space_slm_300m/logs/%x-%j.err

set -euo pipefail

cd /home/b/bl/bluetopazzz/mlworkshop

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN
export CUDA_DEVICE_ORDER=PCI_BUS_ID

export MAMBA_ROOT_PREFIX="$HOME/mamba"

set +u
eval "$($HOME/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate torch-gpu
set -u

BUNDLE="/home/b/bl/bluetopazzz/mlworkshop/artifacts_state_space_slm_300m/bundles/state_space_slm_300m_base_pretrain_d5c135937e5cb765.json"
RESUME="/home/b/bl/bluetopazzz/mlworkshop/artifacts_state_space_slm_300m/checkpoints/state_space_slm_300m/base_pretrain/checkpoint_latest.pt"

echo "Job: $SLURM_JOB_NAME"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "SLURM_JOB_GPUS: ${SLURM_JOB_GPUS:-unset}"
echo "PYTHON: $(which python)"
echo "BUNDLE: $BUNDLE"
echo "RESUME: $RESUME"

nvidia-smi

python - <<'PY'
from pathlib import Path
import torch

ckpt = Path("/home/b/bl/bluetopazzz/mlworkshop/artifacts_state_space_slm_300m/checkpoints/state_space_slm_300m/base_pretrain/checkpoint_latest.pt")
payload = torch.load(ckpt, map_location="cpu")
print("resume checkpoint step:", payload.get("step"))

model_py = Path("/home/b/bl/bluetopazzz/mlworkshop/state_space_slm_lab/model.py").read_text()
assert "parallel_fast_surrogate" in model_py, "fast SSM surrogate marker missing"
print("checkpoint/model preflight OK")
PY

echo "=== launching through srun ==="
srun --gres=gpu:2 --ntasks=1 --cpus-per-task=8 \
  torchrun --standalone --nproc_per_node=2 \
    -m state_space_slm_lab.fsdp_worker \
    --bundle "$BUNDLE" \
    --resume "$RESUME"
