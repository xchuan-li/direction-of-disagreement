#!/bin/bash
#SBATCH --job-name=b18-e22-e19
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --time=03:00:00
#SBATCH --array=0-2
#SBATCH --output=/home/hpc/v123be/user/b18/E22/logs/e19_%A_%a.out
# E22 · E19 re-check: each array task is one learner (toy 80 models + WCS 6 groups x 92 models); after training, judge that learner in place
set -euo pipefail
unset SLURM_EXPORT_ENV
source $SCRATCH/lit_venv/bin/activate
cd ~/b18/E22/code
export E22_WCS=~/b18/E22/data/wcs
LEARNERS=(tf4-128 tf6-256 lstm2-256)
L=${LEARNERS[$SLURM_ARRAY_TASK_ID]}
nvidia-smi -L
python e19_run.py --learner $L --part toy --out ~/b18/E22/res/e19
python e19_run.py --learner $L --part wcs --seeds 10-11 --out ~/b18/E22/res/e19
python e19_analyze.py --res ~/b18/E22/res/e19 --learners $L --out ~/b18/E22/res/e19/summary_$L.json --procs 16
