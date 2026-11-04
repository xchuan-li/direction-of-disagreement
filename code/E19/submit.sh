#!/bin/bash -l
# B18 E19 (confirmation of E14, B18d9 §2). On cluster, from ~/b18/E19: sbatch submit.sh
#SBATCH --job-name=b18-e19
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --array=0-7
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --export=NONE
set -euo pipefail
unset SLURM_EXPORT_ENV
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 NTHREADS=1 WCS_DATA="$HOME/b18/E11/data/wcs"
source "$SCRATCH/lit_venv/bin/activate"
for j in 0 1 2 3 4 5 6 7; do
  python3 code/E19/scale.py --slot $((SLURM_ARRAY_TASK_ID * 8 + j)) --nslots 64 \
    --out "results/$SLURM_ARRAY_JOB_ID" > "log_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${j}.txt" 2>&1 &
done
wait
