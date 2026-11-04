#!/bin/bash
#SBATCH --job-name=b18-e22-e28
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --time=01:30:00
#SBATCH --array=0-19
#SBATCH --output=/home/hpc/v123be/user/b18/E22/logs/e28_%A_%a.out
# E22 · E28: independent re-check of E27. 80 fine-tuning runs (consistent/shuffled x 4 sigma levels x seeds 10-19) in 20 shards, 4 processes per GPU, 1 run each
set -euo pipefail
unset SLURM_EXPORT_ENV
source ${$SCRATCH:-/home/vault/v123be/user}/lit_venv/bin/activate
cd ~/b18/E22/code
export HF_HOME=$HOME/b18/E22/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi -L
for w in 0 1 2 3; do
  python e28_natural.py --out ~/b18/E22/res/e28 --shard $SLURM_ARRAY_TASK_ID --nshards 20 --worker $w --nworkers 4 &
done
wait
