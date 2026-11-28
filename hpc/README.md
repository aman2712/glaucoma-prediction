# Running on the university GPU cluster

The lab's rules apply: compute only inside an allocation (`salloc` or `sbatch`), never on the login
node; no sudo; release the allocation and log out when finished. Two jobs can run at once per user.

## One-time setup
1. Log in with `ssh <user>@login-student-lab.mbzu.ae` and start `tmux`, so the session survives a disconnect.
2. The repository is private and the cluster has no GitHub login, so copy it over as a git bundle and
   clone it into the work folder `/l/users/<user>/`.
3. `bash hpc/setup_env.sh` creates the `glaucoma` conda environment and checks the GPU. The lab's
   driver supports CUDA 12.8, so it installs torch 2.11.0.
4. Copy the prepared data (`runs/prep/`) from your computer with `rsync`, then run `make check-split`.

## Which script runs which experiment
Submit from the repository root with `sbatch hpc/<script>`. Each run writes to its own folder under
`runs/`, with a `run.json` that records the commit, the GPU and the library versions.

| Experiment | Script | Settings |
|---|---|---|
| P01: image only vs image + ratios (E13) | `p01_train.sbatch` | `configs/p01*.yaml` |
| P01b: two-step blend (E14) | `p01b_train.sbatch` | `configs/p01b.yaml` |
| X2-X4: photo-model variants (E16-E18) | `variant_gate.sbatch`, `variant_train.sbatch` | `configs/x2.yaml` to `x4.yaml` |
| X5: robust segmentation (E19, E20) | `segmentation_gate.sbatch`, `segmentation_final.sbatch` | `configs/x5*.yaml` |
| X6: outline-and-classify network (E21, E22) | `multitask_gate.sbatch`, `multitask_train.sbatch` | `configs/x6*.yaml` |
| X7: blend with the X5 ratios (E23) | `x7_measurements.sbatch` | `configs/x7.yaml` |
| Indira's CNN study (E24-E29) | `anatomy_train.sbatch` | `configs/anatomy_cnn.yaml` |
| EfficientNet grouped resplits (E30) | `grouped_cv.sbatch` | |
| EfficientNet ensembles on the test sets (E31) | `ensemble_test.sbatch` | |

The order of the steps for each study (development gate, training, freezing, scoring the test sets
once, analysis) is in `docs/experiment_log.md`. The results are already saved in `docs/`, so none of
this needs to be run again; `make x5` re-scores the main result.
