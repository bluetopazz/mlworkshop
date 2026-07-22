#!/bin/bash
#SBATCH --job-name=mlworkshop_physics_worker
#SBATCH --output=logs/physics_worker-%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source /etc/profile || true
module load python || true
conda activate torch-gpu

python scripts/serve_physics_ai.py
