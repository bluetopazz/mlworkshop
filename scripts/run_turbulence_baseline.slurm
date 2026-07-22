#!/bin/bash
#SBATCH --job-name=mlworkshop_turbulence_baseline
#SBATCH --output=logs/turbulence_baseline-%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source /etc/profile || true
module load python || true
conda activate torch-gpu

python scripts/run_physics_experiment.py \
  --experiment-id run-turbulence-baseline \
  --execution-backend batch_slurm
