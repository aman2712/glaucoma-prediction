#!/bin/bash
# E30: 5 folds x 2 networks (E0, E2) x 3 seeds = 30 trainings, each scoring its held-out fold.
# First fix the folds once: python -m glaucoma_project.family1_image_classifier.grouped_cv prepare --study runs/grouped_cv
# Then submit from the repository root:
#   sbatch --export=ALL,STUDY=runs/grouped_cv hpc/grouped_cv.sbatch
#SBATCH --job-name=grouped-cv
#SBATCH --array=0-29%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
: "${STUDY:?set STUDY to the study folder, for example runs/grouped_cv}"
mkdir -p runs/slurm
source /apps/local/anaconda3/conda_init.sh
conda activate glaucoma
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "commit $(git rev-parse HEAD) | $STUDY task $SLURM_ARRAY_TASK_ID | $(hostname)"
python -m glaucoma_project.family1_image_classifier.grouped_cv run --study "$STUDY" --task "$SLURM_ARRAY_TASK_ID"
