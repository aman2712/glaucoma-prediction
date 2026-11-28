# Running on the HPC lab

How the P01 experiment is run on the MBZUAI lab cluster. The rules of the lab apply: compute only inside
an allocation (`salloc` or `sbatch`), never on the login node; no sudo; release the allocation and log out
when finished.

## One-time setup
1. Log in: `ssh <user>@login-student-lab.mbzu.ae`, then start `tmux` so the session survives a disconnect.
2. Get an allocation: `salloc -N1 -n12 --mem=24G` (add the GPU option the lab documents; `sinfo` lists what exists).
3. The repository is private and the cluster has no GitHub login, so copy it with `git bundle create p01.bundle main <branch>`, `rsync` the bundle over and `git clone -b <branch> p01.bundle` there. Clone the repository into the work directory (`/l/users/<user>/`, 3 TB; home is 1 TB) and check out the branch.
4. `bash hpc/setup_env.sh` creates the `glaucoma` conda environment and prints whether the GPU is visible. The lab's driver supports CUDA 12.8, so it installs torch 2.11.0 (the newest CUDA 12.8 build) instead of the version in `requirements.txt`.
5. Copy the prepared data and the inputs from your computer, then check the copy:
   `rsync -av runs/prep/ <user>@login-student-lab.mbzu.ae:<repo>/runs/prep/`, the same for `runs/p01/measurements.*`,
   `runs/final/common_split/scores.csv`, then `python -m glaucoma_project.shared.data.common_split --check`
   and compare the SHA-256 of `runs/p01/measurements.csv` with `runs/p01/measurements.json`.

## P01 runs
1. Smoke test first, in the allocation: `python -m glaucoma_project.baselines.image_model.develop --config configs/p01_image_only.yaml --seed 2440`
   with `--runs-dir runs/p01_smoke` instead, and note the time per epoch to confirm the job time limit in
   `hpc/p01_train.sbatch`. Delete the smoke folder afterwards; it is not part of the study.
2. `sbatch hpc/p01_train.sbatch` runs all 10 (arm, seed) combinations; `squeue -u $USER` shows progress.
3. Freeze, then score the test sets once: `python -m glaucoma_project.family3_fusion_measurement.study freeze`,
   then `... study score`, then `python -m glaucoma_project.shared.analysis --scores runs/p01/final --out runs/p01/analysis`.
   Commit `docs/frozen_p01.json`; it records the commit, the checkpoint hashes and the inputs.

All 10 runs use the same GPU type. Each run folder records its commit, library versions and GPU in `run.json`.

## P01b runs
Same environment and data as P01. The design is in `docs/experiment_log.md` ("P01b design").
1. `sbatch hpc/p01b_train.sbatch` trains 5 seeds x 5 fold networks (25 in all) and scores each network's held-out fold.
2. When all 5 tasks are done: `python -m glaucoma_project.family3_fusion_measurement.blend_study fit` (CPU) chooses C and fits the blend on development data. It prints the development diagnostic.
3. Commit the code, then `python -m glaucoma_project.family3_fusion_measurement.blend_study freeze`.
4. `python -m glaucoma_project.family3_fusion_measurement.blend_study score --out runs/p01b/final` (GPU, once), then
   `python -m glaucoma_project.family3_fusion_measurement.blend_study analyse --scores runs/p01b/final --out runs/p01b/analysis`.
   Commit `docs/frozen_p01b.json` and the analysis tables.

## X-series runs
The design is in `docs/experiment_log.md` ("X-series design"), the write-up in `docs/x_series.md`. Every study has a config `configs/xN.yaml`, and each freeze is committed as `docs/frozen_xN.json`. Run from the repository root; the cluster allows two running jobs per user.
- **X2, X3, X4 (image variants).** `sbatch --export=ALL,STUDY=configs/xN.yaml hpc/variant_gate.sbatch`, then `python -m glaucoma_project.family1_image_classifier.variant_study configs/xN.yaml gate-verdict`. Only a variant that passes goes on: `hpc/variant_train.sbatch` (5 seeds), then `freeze`, `score --out runs/xN/final` (once) and `analyse`.
- **X5 (robust segmentation).** `sbatch --export=ALL,STUDY=configs/x5.yaml hpc/segmentation_gate.sbatch`, then `python -m glaucoma_project.family3_fusion_measurement.robust_study configs/x5.yaml gate-verdict`. If it passes: `hpc/segmentation_final.sbatch` (train and fit the classifier), then `python -m glaucoma_project.family3_fusion_measurement.robust_final configs/x5.yaml freeze` and `score --out runs/x5/test` (once).
- **X6 (multi-task).** Copy the P01 image-only gate scores of X2 into `runs/x6/gate/baseline_seed*/`, then `hpc/multitask_gate.sbatch`, `variant_study ... gate-verdict`, `hpc/multitask_train.sbatch`, then `multitask_study configs/x6.yaml freeze`, `score --out runs/x6/final` (once) and `variant_study configs/x6.yaml analyse`.
- **X7 (blend with the X5 ratios).** `sbatch hpc/x7_measurements.sbatch` writes the X5 ratios of every image, then `ratio_blend_study configs/x7.yaml fit`, `freeze`, `score --out runs/x7/final` (once) and `analyse`. The CPU steps run with `srun --cpus-per-task=4 --mem=8G`.
