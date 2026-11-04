#!/bin/bash
#SBATCH --job-name=b18-e22-e20
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --time=03:00:00
#SBATCH --array=0-15
#SBATCH --output=/home/hpc/v123be/user/b18/E22/logs/e20_%A_%a.out
# E22 · E20 re-check: 908 fine-tuning runs (toy 80 + WCS 828) in 16 shards, 4 processes per GPU; existing results are skipped, so it can resume
set -euo pipefail
unset SLURM_EXPORT_ENV
source $SCRATCH/lit_venv/bin/activate
cd ~/b18/E22/code
export E22_WCS=~/b18/E22/data/wcs HF_HOME=$HOME/b18/E22/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi -L
for w in 0 1 2 3; do
  python plm.py --out ~/b18/E22/res/e20 --shard $SLURM_ARRAY_TASK_ID --nshards 16 --worker $w --nworkers 4 &
done
wait
