#!/bin/bash
# robust_blend input: the three ratios of every classification image from the frozen robust_segmentation network, with batch-norm
# statistics re-estimated on each split. Needs docs/records/frozen/robust_segmentation.json and the robust_segmentation weights.
#   sbatch hpc/robust_blend_ratios.sbatch
#SBATCH --job-name=robust_blend-ratios
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=runs/slurm/%x_%j.out
set -euo pipefail
mkdir -p runs/slurm
source /apps/local/anaconda3/conda_init.sh
conda activate glaucoma

echo "commit $(git rev-parse HEAD) | $(hostname)"
python -m glaucoma_project.baselines.measurements_model.measurements.classification_inputs --manifest docs/records/frozen/robust_segmentation.json --adapt --out runs/robust_segmentation/measurements.csv
