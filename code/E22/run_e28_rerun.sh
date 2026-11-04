#!/bin/bash
#SBATCH --job-name=b18-e22-e28r
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --time=01:30:00
#SBATCH --array=0-3
#SBATCH --output=/home/hpc/v123be/user/b18/E22/logs/e28r_%A_%a.out
# E22 · E28 rerun: the 16 fine-tuning runs in 4610051 that wrote no result because the comparatives evaluation ran out of GPU memory (list in e28_missing.txt), 4 shards x 4 processes per GPU
set -euo pipefail
unset SLURM_EXPORT_ENV
source ${$SCRATCH:-/home/vault/v123be/user}/lit_venv/bin/activate
cd ~/b18/E22/code
export HF_HOME=$HOME/b18/E22/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi -L
for w in 0 1 2 3; do
  python e28_natural.py --out ~/b18/E22/res/e28 --tasklist e28_missing.txt --shard $SLURM_ARRAY_TASK_ID --nshards 4 --worker $w --nworkers 4 &
done
wait
