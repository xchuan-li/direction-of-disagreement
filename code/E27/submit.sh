#!/bin/bash -l
# B18 E27 (confirmation of E25, B18d13): 80 runs = 20 GPUs x 4 processes.
# On cluster, from ~/b18/E27:  sha256sum -c SHA256SUMS && sbatch --array=0-19 submit.sh
#SBATCH --job-name=b18-e27
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --export=NONE
set -euo pipefail
unset SLURM_EXPORT_ENV
cd "${SLURM_SUBMIT_DIR:?}"
sha256sum -c SHA256SUMS
P=4; G=${SLURM_ARRAY_TASK_COUNT:-1}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 NTHREADS=2
export HF_HOME="$SCRATCH/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
source "$SCRATCH/lit_venv/bin/activate"
OUT="results/E27_${SLURM_ARRAY_JOB_ID}"
for j in $(seq 0 $((P - 1))); do
  python3 natural.py --slot $((SLURM_ARRAY_TASK_ID * P + j)) --nslots $((G * P)) --out "$OUT" \
    > "log_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${j}.txt" 2>&1 &
done
wait
