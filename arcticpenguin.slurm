#!/bin/bash
#SBATCH -p ocf-hpc
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=45-00:00:00
#SBATCH --job-name=arcticpenguin
#SBATCH --output=/home/b/bl/bluetopazzz/mlworkshop/logs/%x-%j.out

set -eo pipefail

cd /home/b/bl/bluetopazzz/mlworkshop
mkdir -p logs

export MAMBA_ROOT_PREFIX="$HOME/mamba"
eval "$($HOME/micromamba/bin/micromamba shell hook --shell=bash)"
micromamba activate torch-gpu

set -u

echo "============================================================"
echo "JOB_ID: ${SLURM_JOB_ID:-unknown}"
echo "HOST: $(hostname)"
echo "START: $(date)"
echo "PWD: $(pwd)"
echo "PYTHON: $(which python)"
echo "TORCHRUN: $(which torchrun)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "============================================================"

test -f artifacts_transformer/launch/dense_base_bundle.json

python -m torch.distributed.run --standalone --nproc_per_node=2 -m transformer_lab.fsdp_worker --bundle artifacts_transformer/launch/dense_base_bundle.json

echo "============================================================"
echo "END: $(date)"
echo "============================================================"
