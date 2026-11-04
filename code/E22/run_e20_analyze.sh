#!/bin/bash
#SBATCH --job-name=b18-e22-e20an
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --time=01:30:00
#SBATCH --output=/home/hpc/v123be/user/b18/E22/logs/e20an_%j.out
# E22 · E20 re-check judgement (CPU only; the GPU partition is the only place to get 16 cores)
set -euo pipefail
unset SLURM_EXPORT_ENV
source $SCRATCH/lit_venv/bin/activate
cd ~/b18/E22/code
export E22_WCS=~/b18/E22/data/wcs
ls ~/b18/E22/res/e20/*.npz | wc -l
python e20_analyze.py --res ~/b18/E22/res/e20 --out ~/b18/E22/res/e20/summary_e20.json --procs 16
