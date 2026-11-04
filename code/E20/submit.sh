#!/bin/bash -l
# B18 E20 (confirmation of E15): Pythia-160M, lr 1e-4, toy seeds 10-19, WCS 92 languages x R/M/N x seeds 10-12.
# On cluster, from ~/b18/E20:  sha256sum -c SHA256SUMS && sbatch --array=0-<G-1> submit.sh frozen.json <procs per GPU>
#SBATCH --job-name=b18-e20
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --export=NONE
set -euo pipefail
unset SLURM_EXPORT_ENV
cd "${SLURM_SUBMIT_DIR:?}"
sha256sum -c SHA256SUMS
PLAN=${1:?plan}; P=${2:-4}; G=${SLURM_ARRAY_TASK_COUNT:-1}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 NTHREADS=2 WCS_DATA="$PWD/data/wcs"
export HF_HOME="$SCRATCH/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source "$SCRATCH/lit_venv/bin/activate"
python3 -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"
OUT="results/E20_${SLURM_ARRAY_JOB_ID}"
for j in $(seq 0 $((P - 1))); do
  python3 plm.py --plan "$PLAN" --slot $((SLURM_ARRAY_TASK_ID * P + j)) --nslots $((G * P)) --out "$OUT" \
    > "log_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${j}.txt" 2>&1 &
done
wait
