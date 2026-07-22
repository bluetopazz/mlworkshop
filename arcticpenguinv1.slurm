#!/bin/bash
#SBATCH -p ocf-hpc
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=50-00:00:00
#SBATCH --job-name=arcticpenguinv1
#SBATCH --output=artifacts_state_space_slm_300m/logs/%x-%j.out
#SBATCH --error=artifacts_state_space_slm_300m/logs/%x-%j.err

set -euo pipefail

cd /home/b/bl/bluetopazzz/mlworkshop

mkdir -p logs
mkdir -p artifacts_state_space_slm_300m/logs
mkdir -p artifacts_state_space_slm_300m/checkpoints
mkdir -p artifacts_state_space_slm_300m/evals
mkdir -p artifacts_state_space_slm_300m/diagnostics
mkdir -p artifacts_state_space_slm_300m/graph_state

export MAMBA_ROOT_PREFIX="$HOME/mamba"

# Micromamba/conda activation scripts may reference unset variables.
set +u
eval "$($HOME/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate torch-gpu
set -u

export PYTHONPATH="/home/b/bl/bluetopazzz/mlworkshop:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export NCCL_DEBUG=WARN

BUNDLE="/home/b/bl/bluetopazzz/mlworkshop/artifacts_state_space_slm_300m/bundles/state_space_slm_300m_base_pretrain_d5c135937e5cb765.json"

echo "============================================================"
echo "JOB_ID: ${SLURM_JOB_ID:-unknown}"
echo "JOB_NAME: ${SLURM_JOB_NAME:-arcticpenguinv1}"
echo "HOST: $(hostname)"
echo "START: $(date)"
echo "PWD: $(pwd)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "PYTHON: $(which python)"
echo "BUNDLE: $BUNDLE"
echo "============================================================"

python - <<'PY'
import torch
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}:", torch.cuda.get_device_name(i))
PY

torchrun --standalone --nproc_per_node=2 \
    -m state_space_slm_lab.fsdp_worker \
    --bundle "$BUNDLE"

echo "============================================================"
echo "END: $(date)"
echo "============================================================"
