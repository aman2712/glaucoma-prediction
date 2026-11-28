#!/bin/bash
# efficientnet_test: score the fixed resnet_reference and efficientnet ensembles once on both test sets. Run the "prepare" step of ensemble_test.py first.
#   sbatch --export=ALL,OUT=runs/ensemble_test hpc/ensemble_test.sbatch
#SBATCH --job-name=ensemble-test
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=runs/slurm/%x_%j.out
set -euo pipefail
: "${OUT:?set OUT to the folder made by prepare, for example runs/ensemble_test}"
mkdir -p runs/slurm
source /apps/local/anaconda3/conda_init.sh
conda activate glaucoma
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "commit $(git rev-parse HEAD) | $OUT | $(hostname)"
python -m glaucoma_project.family1_image_classifier.ensemble_test evaluate --out "$OUT"
