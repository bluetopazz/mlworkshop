#!/bin/bash
#SBATCH --job-name=mlworkshop_sentence
#SBATCH --output=logs/mlworkshop_sentence-%j.out
#SBATCH --error=logs/mlworkshop_sentence-%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00

set -eo pipefail

mkdir -p logs

export MAMBA_ROOT_PREFIX="$HOME/mamba"
eval "$($HOME/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate torch-gpu

cd /home/b/bl/bluetopazzz/mlworkshop

cat > /tmp/mlworkshop-sentence.json <<'JSON'
{
  "config": {
    "top_k": 10,
    "temperature": 0.8,
    "max_new_tokens": 24
  },
  "save": true
}
JSON

python scripts/model_eval_cli.py --repo-root . --action sentence-suite --input /tmp/mlworkshop-sentence.json
