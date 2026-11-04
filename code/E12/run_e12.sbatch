#!/bin/bash -l
#SBATCH --job-name=b18-e12
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --time=04:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/task_%A_%a.out
#SBATCH --export=NONE
# E12: one a40 per array task, 8 parallel processes, one language per process (92 languages -> 12 tasks).
unset SLURM_EXPORT_ENV
source "$SCRATCH/lit_venv/bin/activate"
cd "$HOME/b18/E12"
export E12_DATA="$HOME/b18/E12/data"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia-smi --query-gpu=name --format=csv,noheader
LANGS=$(python -c "import json; l=json.load(open('langs.json')); t=$SLURM_ARRAY_TASK_ID; print(' '.join(map(str, l[8*t:8*t+8])))")
echo "task $SLURM_ARRAY_TASK_ID languages: $LANGS  start $(date '+%F %T')"
for L in $LANGS; do
  python train12.py --lang "$L" --out out --analyze > "logs/L$L.log" 2>&1 &
done
wait
echo "done $(date '+%F %T')"
