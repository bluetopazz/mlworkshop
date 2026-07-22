#!/bin/bash
#SBATCH --job-name=mlworkshop_ckpt_smoke
#SBATCH --output=logs/checkpoint_smoke-%j.out
#SBATCH --error=logs/checkpoint_smoke-%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00

set -eo pipefail

mkdir -p logs

export MAMBA_ROOT_PREFIX="$HOME/mamba"
eval "$($HOME/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate torch-gpu

cd /home/b/bl/bluetopazzz/mlworkshop

python scripts/test_base_model_checkpoint.py --repo-root . --seq-len 8 --batch-size 1
