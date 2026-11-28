# Running on the university GPU cluster

The lab's rules apply: compute only inside an allocation (`salloc` or `sbatch`), never on the login
node; no sudo; release the allocation and log out when finished. Two jobs can run at once per user.

## One-time setup
1. Log in with `ssh <user>@login-student-lab.mbzu.ae` and start `tmux`, so the session survives a disconnect.
2. The repository is private and the cluster has no GitHub login, so copy it over as a git bundle and
   clone it into the work folder `/l/users/<user>/`.
3. `bash hpc/setup_env.sh` creates the `glaucoma` conda environment and checks the GPU. The lab's
   driver supports CUDA 12.8, so it installs torch 2.11.0.
4. Copy the prepared data (`runs/prep/`) from your computer with `rsync`, then run `make check_split`.

## Which script runs which experiment
Submit from the repository root with `sbatch hpc/<script>`. Each run writes to its own folder under
`runs/`, with a `run.json` that records the commit, the GPU and the library versions.

| Experiment | What it is | Script | Settings |
|---|---|---|---|
| ratio_inputs | CNN given the ratios as extra inputs | `ratio_inputs_train.sbatch` | `configs/ratio_inputs.yaml`, `photo_only.yaml`, `photo_with_ratios.yaml` |
| score_blend | blend of the image score and the ratios | `score_blend_train.sbatch` | `configs/score_blend.yaml` |
| disc_crop, colour_augment, dinov2 | photo-model variants | `variant_gate.sbatch`, `variant_train.sbatch` | `configs/disc_crop*.yaml`, `colour_augment*.yaml`, `dinov2*.yaml` |
| robust_segmentation | robust U-Net (main method) | `segmentation_gate.sbatch`, `segmentation_final.sbatch` | `configs/robust_segmentation*.yaml` |
| multitask | one network that outlines and classifies | `multitask_gate.sbatch`, `multitask_train.sbatch` | `configs/multitask*.yaml` |
| robust_blend | blend with the robust_segmentation ratios | `robust_blend_ratios.sbatch` | `configs/robust_blend.yaml` |
| resnet_reference to strong_colour | Indira's six CNN variants | `anatomy_train.sbatch` | `configs/anatomy_cnn.yaml` |
| efficientnet_resplit | EfficientNet on five grouped resplits | `grouped_cv.sbatch` | |
| efficientnet_test | EfficientNet ensembles on the test sets | `ensemble_test.sbatch` | |

The order of the steps for each study (development gate, training, freezing, scoring the test sets
once, analysis) is in `docs/experiment_log.md`. The results are already saved in `docs/`, so none of
this needs to be run again; `make robust_segmentation` re-scores the main result.
