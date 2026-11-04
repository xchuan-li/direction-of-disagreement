#!/bin/bash -l
# A2w7 §12 vagueness exploration. From this directory on cluster:  sbatch submit.sh
#SBATCH --job-name=a2w7-vague
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:30:00
#SBATCH --array=0-15
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --export=NONE
set -euo pipefail
unset SLURM_EXPORT_ENV
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
source "$SCRATCH/lit_venv/bin/activate"
python3 -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
python3 vague.py --task "$SLURM_ARRAY_TASK_ID" --ntasks 16 --out "results/$SLURM_ARRAY_JOB_ID"
