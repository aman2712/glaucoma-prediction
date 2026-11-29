#!/bin/bash
# ratio_inputs development runs: one array task per (arm, seed), 10 in all. Submit from the repository root:
#   sbatch hpc/ratio_inputs_train.sbatch
# The %2 keeps at most two tasks running at once, so the shared lab is not monopolised.
#SBATCH --job-name=ratio_inputs
#SBATCH --array=0-9%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=runs/ratio_inputs/slurm/%x_%A_%a.out
set -euo pipefail
mkdir -p runs/ratio_inputs/slurm
source /apps/local/anaconda3/conda_init.sh
conda activate glaucoma
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # reproducible GPU matrix kernels

read -r CONFIG SEED < <(python -m glaucoma_project.family3_fusion_measurement.study job "$SLURM_ARRAY_TASK_ID")
MEASUREMENTS=()
grep -q measurement_columns "$CONFIG" && MEASUREMENTS=(--measurements runs/ratio_inputs/measurements.csv)
echo "commit $(git rev-parse HEAD) | $CONFIG | seed $SEED | $(hostname)"
python -m glaucoma_project.baselines.image_model.develop --config "$CONFIG" --seed "$SEED" \
    --runs-dir runs/ratio_inputs "${MEASUREMENTS[@]}"
