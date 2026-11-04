#!/bin/bash -l
# B18 E06 K1 (confirmation, B18d3 §4): 80 runs, 8 processes on one a40.  On cluster, from ~/b18/E06:  sbatch submit_k1.sh
#SBATCH --job-name=b18-e06k1
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --export=NONE
set -euo pipefail
unset SLURM_EXPORT_ENV
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
source "$SCRATCH/lit_venv/bin/activate"
python3 -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
for j in 0 1 2 3 4 5 6 7; do
  python3 vague.py --task $j --ntasks 8 --out "results/K1_$SLURM_JOB_ID" > "log_K1_${SLURM_JOB_ID}_${j}.txt" 2>&1 &
done
wait
