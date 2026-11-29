#!/bin/bash -l
# B18 E35 trained-learner part: 92 WCS languages x corpora R,N,M x seeds 10-14; 8 processes per a40, one language each.
# On cluster, from ~/b18/E35:  sbatch submit.sh
#SBATCH --job-name=b18-e35
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH --array=0-11
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --export=NONE
set -euo pipefail
unset SLURM_EXPORT_ENV
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 NTHREADS=1 WCS_DATA="$PWD/data/wcs"
source "$SCRATCH/lit_venv/bin/activate"
python3 -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
for j in 0 1 2 3 4 5 6 7; do
  python3 e35_lm.py --slot $((SLURM_ARRAY_TASK_ID * 8 + j)) --nslots 96 \
    --out "results/$SLURM_ARRAY_JOB_ID" > "log_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${j}.txt" 2>&1 &
done
wait
