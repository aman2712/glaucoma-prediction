#!/bin/bash
# Indira's CNN study: 6 experiments x 3 seeds = 18 trainings on the development data.
# Tasks 0-8 are the main controlled study (resnet_reference, ratio_head, ratio_fusion); 9-17 are last_block,
# efficientnet and strong_colour. Submit from the repository root:
#   sbatch hpc/anatomy_train.sbatch
#SBATCH --job-name=anatomy-cnn
#SBATCH --array=0-17%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
mkdir -p runs/slurm
source /apps/local/anaconda3/conda_init.sh
conda activate glaucoma
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # reproducible GPU matrix kernels

experiments=(resnet_reference ratio_head ratio_fusion last_block efficientnet strong_colour)
seeds=(2440 2441 2442)
EXPERIMENT="${experiments[$((SLURM_ARRAY_TASK_ID / 3))]}"
SEED="${seeds[$((SLURM_ARRAY_TASK_ID % 3))]}"
echo "commit $(git rev-parse HEAD) | $EXPERIMENT seed $SEED | $(hostname)"
python -m glaucoma_project.family2_anatomy_guided.anatomy_study --experiment "$EXPERIMENT" --seed "$SEED"
