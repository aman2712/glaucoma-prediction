# Cluster job scripts

We trained these models on the university GPU cluster. You don't need the cluster to check the
results: they are saved in `docs/records/`, and `make robust_segmentation` re-scores the main model
on a laptop.

Lab rule: compute only inside a job (`sbatch` or `salloc`), never on the login node.

## Setup, once
1. Clone the repository into your work folder on the cluster.
2. `bash hpc/setup_env.sh` builds the `glaucoma` conda environment and checks the GPU.
3. Copy `runs/prep/` over from your computer, then run `make check_split`.

## Running
From the repository root: `sbatch hpc/<script>`. Every run gets its own folder under `runs/`.

| Experiment | Script |
|---|---|
| ratio_inputs | `ratio_inputs_train.sbatch` |
| score_blend | `score_blend_train.sbatch` |
| disc_crop, colour_augment, dinov2 | `variant_gate.sbatch`, then `variant_train.sbatch` |
| robust_segmentation (main model) | `segmentation_gate.sbatch`, then `segmentation_final.sbatch` |
| multitask | `multitask_gate.sbatch`, then `multitask_train.sbatch` |
| robust_blend | `robust_blend_ratios.sbatch` |
| Indira's six CNN variants | `anatomy_train.sbatch` |
| efficientnet_resplit | `grouped_cv.sbatch` |
| efficientnet_test | `ensemble_test.sbatch` |

The settings each script needs are in its first lines. The steps of each study are in
`docs/experiment_log.md`.
