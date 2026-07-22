#!/bin/bash
#SBATCH --job-name=mlworkshop_physics_server
#SBATCH --output=logs/physics_server-%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
export MAMBA_ROOT_PREFIX="${HOME}/mamba"
eval "$("${HOME}/micromamba/bin/micromamba" shell hook --shell bash)"
micromamba activate torch-gpu

python -m uvicorn scripts.serve_physics_ai:app --host 0.0.0.0 --port 8031
