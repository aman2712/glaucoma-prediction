# Experiment log

One row per experiment, data check or software check, in the order they ran.

How we kept it:
- The hypothesis and the decision rule are written **before** the run; the outcome is added after.
  A hypothesis is never edited after its result is seen.
- Every number points to a saved file or a commit. Anything worked out after seeing test results
  is marked **post-hoc**.
- A frozen model scores the test sets once. Changing it afterwards makes a new experiment.

Types: **experiment**, **audit** (checks the data or the pipeline), **post-hoc**, **verification**
(checks software, no new result).

On 28 November 2026 this log was reworded in plainer language, the experiments were renamed and
the paths were updated to the new folders. No date, hypothesis, rule or result changed. The
wording as it was written at the time is in Git: the log started at commit `f42813d`, and its last
version before the rewording is commit `e8476a4`.

## Old names

Commits and notes before 28 November 2026 use short codes.

| Name | Old log ID | Old study code |
|---|---|---|
| unet_training, ratio_classifier, pooled_development, pretest_audit | E01 to E04 | |
| measurement_baseline_first, papila_diagnosis | E05, E06 | Baseline A (first freeze) |
| photo_baseline, port_check, paired_comparison | E07 to E09 | Baseline B |
| measurement_baseline, split_check, ratio_check | E10 to E12 | Baseline A, P00 (common_split) |
| ratio_inputs, score_blend | E13, E14 | P01, P01b |
| ratio_rescaling, disc_crop_gate, colour_augment_gate, dinov2_gate | E15 to E18 | X1 to X4 |
| robust_segmentation_gate, robust_segmentation | E19, E20 | X5 |
| multitask_gate, multitask, robust_blend | E21 to E23 | X6, X7 |
| resnet_reference, last_block, efficientnet, ratio_head, ratio_fusion, strong_colour | E24 to E29 | Indira's E0 to E5 |
| efficientnet_resplit, efficientnet_test | E30, E31 | |
| expert_masks, papila_fix (planned, not run) | | P02, P03 |

## Completed

| Name | Type | Date | Hypothesis | Configuration | Metric | Outcome | Next |
|---|---|---|---|---|---|---|---|
| unet_training | experiment | 2026-10-05 | A U-Net trained on CHAKSU train outlines the disc and cup well enough to measure them. | `configs/segmentation.yaml`: ResNet-34 encoder, ImageNet start, Dice + cross-entropy, 40 epochs, batch 8, lr 3e-4, seed 2440. Run `unet_resnet34`, commit 30f50e2. | Validation Dice, disc / cup | Best epoch 25: 0.975 / 0.919. Supported. | ratio_classifier |
| ratio_classifier | experiment | 2026-10-05 | A logistic regression on the three cup-to-disc ratios classifies glaucoma, and the gap between predicted and expert outlines shows what outline errors cost. | `configs/measurement_baseline.yaml`, commit 61c22a0. Trained on train, tuned on validation (27 glaucoma). | Validation AUC, predicted / expert | 0.952 / 0.982. Supported, but validation is too small for a stable threshold. | pooled_development |
| pooled_development | experiment | 2026-10-05 | Pooling train and validation, picking the regression strength by grouped 5-fold cross-validation and the threshold from held-out-fold scores, is more stable than validation alone. | Commit c6d3d1e. Record `records/frozen/measurement_baseline_original_split.json` (C 0.1 / 100, thresholds 0.540 / 0.386). | Held-out-fold AUC, predicted / expert | 0.960 / 0.980. Adopted and frozen. | pretest_audit |
| pretest_audit | audit | 2026-10-05 | The pipeline has no bug or leak that would spoil a test result. | Run before testing: pooled grouped cross-validation, leave-one-camera-out, label against ratio, photo similarity. Numbers recorded here only. | AUC; vertical ratio by votes; counts | No bug found. CHAKSU labels rise steadily with the expert vertical ratio (0 votes 0.50, 5 votes 0.69), so CHAKSU flatters a ratio method. Leave-one-camera-out AUC at least 0.956. 20 of 987 pipeline expert ratios differ by more than 0.05 (stray pixels; we keep the largest region). No near-copies. | measurement_baseline_first |
| measurement_baseline_first | experiment | 2026-10-05 | The frozen measurement_baseline holds up on the CHAKSU test set and on PAPILA. | Commit 0f92eef, record `records/frozen/measurement_baseline_original_split.json`, scored once. | AUC, predicted / expert / vertical ratio alone | CHAKSU 0.934 / 0.984 / 0.937. PAPILA 0.718 / 0.799 / 0.722. Supported on CHAKSU, **not on PAPILA** (sensitivity 0.40). The classifier adds nothing over the vertical ratio alone. | papila_diagnosis |
| papila_diagnosis | post-hoc | 2026-10-06 | PAPILA fails because of how its cups are drawn and how ours are segmented, not only because of the classifier. | Commits 7cbea1d, b31a76a. | Expert vertical ratio; cup size; missing outlines | Expert vertical ratio 0.36 on PAPILA, 0.55 on CHAKSU. Our cups about 2.2 times too large. No disc in 20 and no cup in 40 of 486 photos. Explains the drop; nothing was changed because of it. | papila_fix (planned) |
| photo_baseline | experiment | 2026-10-06 | A pretrained ResNet-18 that sees only the photo ranks glaucoma usefully, and holds up less well on a new camera and hospital. | `records/photo_baseline/config.json`, frozen record in the same folder. Run `20261006T074808Z_resnet18_6051f432`, Slurm jobs 219631 and 219927, commits 8324bf0, 0f74810. | AUC: validation / CHAKSU test / PAPILA | 0.839 / 0.792 / 0.736 (epoch 8 of 14). Overfits after epoch 8. The 90% sensitivity target didn't carry over (PAPILA 0.60). | common_split, then ratio_inputs |
| port_check | verification | 2026-11-07 | The photo model's code, moved into `src/`, reproduces the original exactly. | Commit 22c1cb0. Original and moved code run side by side on the CPU with fixed seeds. | Audit, split, history, weights, predictions, tables, intervals | Identical on real data (audit and split) and on made-up data (the rest). The real checkpoint was not re-scored. | |
| paired_comparison | experiment (parked) | 2026-11-07 | measurement_baseline and the photo model differ in AUC on the same photos. | Needed the teammate's per-photo scores, which are not in the repository. | Paired bootstrap AUC difference | CHAKSU +0.142 (0.078 to 0.209, n=326); PAPILA -0.017 (-0.09 to 0.062, n=418). **Parked**: can't be reproduced from the repository and the splits didn't match. | Redo on the common split (ratio_inputs) |
| measurement_baseline | experiment | 2026-11-07 | Moving measurement_baseline to the common split changes its results only within sampling noise. The move leaves out two photos (one CHAKSU train, one test), moves two from validation to train, and groups the cross-validation folds the new way. The U-Net is retrained. | Every setting unchanged (`segmentation.yaml` apart from `run_name`; `measurement_baseline.yaml`; same seeds). The test sets were already used once by measurement_baseline_first, so this is a re-run with nothing changed. | AUC on both test sets, predicted and expert; Dice | Re-frozen at commit 55ff4b4 (`records/frozen/measurement_baseline.json`). Validation Dice 0.975 / 0.916 (was 0.975 / 0.919). Held-out-fold AUC 0.959 / 0.979 (was 0.960 / 0.980), same C. Test AUC, predicted / expert / vertical ratio: CHAKSU 0.943 / 0.984 / 0.948 (was 0.934 / 0.984 / 0.937); PAPILA 0.731 / 0.799 / 0.762 (was 0.718 / 0.799 / 0.722). **Every AUC is inside its earlier interval: supported.** PAPILA sensitivity / specificity moved from 0.40 / 0.94 to 0.59 / 0.78, outside the earlier intervals, so we looked into it: not a bug. The retrained U-Net draws larger cups on PAPILA (mean predicted ratio 0.51 to 0.56; no disc in 36 instead of 20 photos), while CHAKSU barely changed. The ranking is stable, the operating point isn't. The new numbers are the ones of record. We also fixed an old typo (CHAKSU glaucoma mean expert ratio 0.67, not 0.65). | ratio_inputs. Report the PAPILA operating point as a limit. |
| split_check | verification | 2026-11-07 | The common split is the same split the photo baseline already used. | `splits/all.csv` against the split saved with the photo run (kept in team storage). | Agreement per photo | All 1,833 photos agree on split, patient group, label and eligibility. Both baselines now share one split. | |
| ratio_check | verification | 2026-11-07 | The ratios measured for every classification photo (the ratio_inputs input) match measurement_baseline's own measurements. | `runs/ratio_inputs/measurements.csv` from the frozen measurement_baseline U-Net, compared with its saved measurements. | Largest difference of each ratio; missing values | Identical on all 1,730 shared photos. 33 photos without expert masks are new. 30 PAPILA photos have no disc found and get the training median. | ratio_inputs runs |
| ratio_inputs | experiment | 2026-11-07 | See "ratio_inputs design" below, fixed before any run. | 10 runs (2 arms, seeds 2440 to 2444), `configs/ratio_inputs*.yaml`, trained at commit c606261 on the university cluster (one RTX 5000 Ada). Frozen at 02becaa (`records/frozen/ratio_inputs.json`), scored once. A first scoring attempt (frozen at 45c2dc1) crashed on a bug before any number was computed or seen; its partial files were set aside unused, the bug fixed and the same checkpoints frozen again. Tables in `records/ratio_inputs/`. | AUC, photo and ratios minus photo only, 5-seed average, paired bootstrap over patient groups (2,000) | **No gain shown on either test set.** CHAKSU 0.813 and 0.816, +0.003 (-0.005 to +0.011). PAPILA 0.764 and 0.770, +0.006 (-0.002 to +0.015). Per-seed differences -0.006 to +0.019 and -0.004 to +0.017. Against the ratios alone: -0.129 (-0.197 to -0.059) on CHAKSU, +0.039 (-0.033 to +0.111) on PAPILA. Both arms drive the training loss close to 0 from the photo alone, so the network barely uses the ratios. Seed 2440 of the photo arm reproduces photo_baseline on validation (0.838 against 0.839). | score_blend, which can't memorise the labels first |
| score_blend | experiment | 2026-11-14 | See "score_blend design" below, fixed before any model was trained. | 25 networks (5 grouped folds, seeds 2440 to 2444), `configs/score_blend.yaml`, trained at commit 31fd3c8 on the cluster. Blend fitted and frozen at the same commit (`records/frozen/score_blend.json`), scored once. Tables in `records/score_blend/`. | AUC, blend minus image score, paired bootstrap over patient groups (2,000) | **CHAKSU: gain** (0.837 to 0.945, +0.108, +0.040 to +0.175). **PAPILA: not shown** (0.779 to 0.749, -0.030, -0.101 to +0.040). Against the ratios alone: +0.001 (-0.004 to +0.007) on CHAKSU, +0.014 (+0.004 to +0.024) on PAPILA. The CHAKSU gain is the ratios themselves (0.945 against 0.943). Before freezing: image score 0.854, blend 0.957 on development (C = 1.0). The test sets were used before, so this is exploratory. | Pick the next study (became the shift studies) |
| ratio_rescaling | experiment | 2026-11-14 | See "shift studies design". | `configs/ratio_rescaling.yaml`, frozen at commit c79c61b (`records/frozen/ratio_rescaling.json`), scored once. Development check: balanced accuracy 0.882 rescaled against 0.860 raw, passed. Tables in `records/ratio_rescaling/`. | Balanced accuracy at each arm's own threshold, rescaled minus raw, paired bootstrap | **Rejected.** PAPILA 0.649 against 0.702, -0.053 (-0.111 to -0.001): worse. AUC +0.005 (-0.002 to +0.013). CHAKSU -0.004 (-0.009 to 0.000), AUC unchanged (0.945). Post-hoc reading: after rescaling only 10% of PAPILA eyes are flagged (27% before) although 21% have glaucoma, so sensitivity falls from 0.59 to 0.33. Rescaling forces CHAKSU's share of flagged eyes onto a dataset with more glaucoma. | disc_crop |
| disc_crop_gate | experiment | 2026-11-15 | See "shift studies design". | `configs/disc_crop.yaml`. Trained on Remidio, scored on Bosch and Forus development photos, seeds 2440 to 2442. `records/disc_crop/gate.json`. | Mean development AUC, variant minus baseline, must be above 0 | **Failed the check**: 0.804 against 0.805. Never tested. | colour_augment |
| colour_augment_gate | experiment | 2026-11-15 | See "shift studies design". | `configs/colour_augment.yaml`, check as for disc_crop. `records/colour_augment/gate.json`. | As disc_crop | **Failed the check**: 0.776 against 0.805. Never tested. | dinov2 |
| dinov2_gate | experiment | 2026-11-15 | See "shift studies design". | `configs/dinov2.yaml`, check as for disc_crop. `records/dinov2/gate.json`. | As disc_crop | **Failed the check**: 0.680 against 0.805, all three seeds below 0.71. Never tested. | robust_segmentation |
| robust_segmentation_gate | experiment | 2026-11-15 | See "shift studies design" and the robust_segmentation clarification. | `configs/robust_segmentation.yaml`. 3 seeds each of the old and the robust U-Net recipe, trained on Remidio only. `records/robust_segmentation/gate.json`. | Dice (disc and cup averaged) on Bosch and Forus development photos, higher than baseline, and Remidio validation at most 0.01 lower | **Passed**: 0.936 against 0.932; Remidio 0.942 against 0.945. For information only: without the batch-norm step the variant scores 0.939, so the gain comes from the training changes. | robust_segmentation |
| robust_segmentation | experiment | 2026-11-15 | See "shift studies design" and the robust_segmentation clarification. | One robust U-Net (seed 2440) trained on CHAKSU train on the cluster, the measurement_baseline classifier refitted on its development ratios, frozen at commit 7c31341 (`records/frozen/robust_segmentation.json`), scored once, each test set adapted on its own unlabelled photos. Tables in `records/robust_segmentation/`. | AUC, robust_segmentation minus frozen measurement_baseline, paired bootstrap over patient groups (2,000), each test set separately | **PAPILA: gain** (0.731 to 0.823, +0.092, +0.036 to +0.151). **CHAKSU: not shown** (0.943 to 0.932, -0.011, -0.040 to +0.015). On PAPILA disc Dice 0.800 to 0.926, cup Dice 0.458 to 0.535, vertical ratio error 0.215 to 0.172. The batch-norm step changed nothing measurable (PAPILA disc Dice 0.926 with it, 0.923 without). At the development threshold PAPILA sensitivity 0.51, specificity 0.98. One trained network; test sets used before (4 test comparisons in the series so far), so exploratory. Its PAPILA AUC is above the expert-outline reference (0.799), which we don't explain. | robust_blend may run; take the result to the team |
| multitask_gate | experiment | 2026-11-15 | See "shift studies design" and the multitask clarification. | `configs/multitask.yaml`. 3 seeds trained on Remidio photos with masks and labels, scored on Bosch and Forus development photos. Baseline: the photo-only check runs of disc_crop to dinov2. `records/multitask/gate.json`. | Mean development AUC, above baseline | **Passed**: 0.831 (0.821, 0.809, 0.863) against 0.805 (0.799, 0.791, 0.824). Every seed above the baseline mean. A pass only allows the test. | multitask |
| multitask | experiment | 2026-11-16 | See "shift studies design" and the multitask clarification. | Five networks (seeds 2440 to 2444) trained on CHAKSU train on the cluster, frozen at commit 9babc7e (`records/frozen/multitask.json`), scored once. Tables in `records/multitask/`. | AUC, multitask minus photo only, 5-seed average, paired bootstrap (2,000) | **Rejected.** CHAKSU not shown (0.813 to 0.854, +0.040, -0.009 to +0.090). **PAPILA worse** (0.764 to 0.653, -0.111, -0.181 to -0.039); all five seeds below their photo-only partner. The development check passed and still didn't predict PAPILA. Possible reasons, not tested: the shared encoder learned CHAKSU-specific cues, or the 512 px input and recipe differ from the 224 px baseline. Exploratory. | robust_blend |
| robust_blend | experiment | 2026-11-16 | See "shift studies design" and the robust_blend clarification. | `configs/robust_blend.yaml`. score_blend's image scores reused, ratios from the frozen robust_segmentation network (batch-norm step on each split), blend fitted on development (C = 0.01; development AUC 0.944 against 0.854 for the image score alone), frozen at commit 9babc7e (`records/frozen/robust_blend.json`), scored once. Tables in `records/robust_blend/`. | AUC, blend minus robust_segmentation alone, paired bootstrap on photos both scored | **No gain shown.** CHAKSU 0.932 to 0.929, -0.003 (-0.012 to +0.005). PAPILA 0.823 to 0.825, +0.002 (-0.006 to +0.011). Once the ratios are good the image score adds nothing. For information: against the score_blend blend +0.077 on PAPILA (+0.023 to +0.134); against measurement_baseline +0.094 (+0.037 to +0.155). | Write up the shift studies |
| resnet_reference | experiment | 2026-11-14 | A matched ResNet-18 photo-only reference under the new training code sets the bar for the other five variants. | Run by Indira. Plan fixed in `configs/anatomy_cnn.yaml` and her write-up (commit 60afdb1) before any run. CHAKSU train 808 / validation 200, ImageNet ResNet-18, 224 px, seeds 2440 to 2442, epoch by validation AUC. `records/anatomy_cnn/variants/`. | Validation AUC, mean of 3 seeds | 0.816 (SD 0.017), AP 0.458. Reference only. | The other five variants |
| last_block | experiment | 2026-11-14 | Fine-tuning only the last ResNet block reduces overfitting. | Run by Indira. As resnet_reference, early blocks frozen after warm-up. | Validation AUC, mean of 3 seeds; per-seed difference | 0.752 (SD 0.019); every seed below the reference (-0.077, -0.062, -0.055). **Rejected.** | Dropped |
| efficientnet | experiment | 2026-11-14 | An EfficientNet-B0 backbone separates glaucoma better than ResNet-18 in development. | Run by Indira. As resnet_reference with the backbone changed (a comparison of two networks, not a single change: size, pretraining and dropout differ). | As last_block | 0.859 (SD 0.006), AP 0.515; every seed above the reference (+0.046, +0.032, +0.052). **Supported on validation** (selection data, 28 glaucoma). | efficientnet_resplit |
| ratio_head | experiment | 2026-11-14 | Teaching the image features to also predict the three ratios (targets from expert development outlines) improves classification. | Run by Indira. As resnet_reference plus a ratio head; loss = cross-entropy + 0.5 Smooth L1; photo only at prediction time. | As last_block | 0.816 (SD 0.019); seed differences -0.0004, +0.001, -0.002. **Not shown.** | ratio_fusion |
| ratio_fusion | experiment | 2026-11-14 | Feeding the predicted ratios to the classifier improves on ratio_head. | Run by Indira. As ratio_head, predicted ratios joined to the image features. | Validation AUC; difference against ratio_head | 0.818 (SD 0.020); differences +0.002, +0.004, +0.0004. **Not shown.** Agrees with ratio_inputs. | strong_colour |
| strong_colour | experiment | 2026-11-14 | Stronger brightness, contrast and saturation changes in training improve robustness on validation. | Run by Indira. As ratio_fusion with stronger colour changes. | Validation AUC; difference against ratio_fusion | 0.824 (SD 0.014); differences -0.001, +0.0002, +0.018. **Not shown.** | efficientnet chosen; efficientnet_resplit |
| efficientnet_resplit | experiment | 2026-11-15 | EfficientNet-B0 beats ResNet-18 on new grouped splits of the development data, not just on the one validation split. | Run by Indira. Plan fixed (commit 06ae904) before training: 1,008 development photos, 5 grouped folds (seed 73115), an inner grouped part picks epoch and threshold, 3 seeds per network, 30 trainings. `records/anatomy_cnn/efficientnet_resplit/` (commit 4edbe40). | Mean fold AUC difference of 3-seed averages, paired grouped bootstrap (2,000), must exclude 0 | 0.868 against 0.838, **+0.030 (+0.006 to +0.053): rule met.** Higher in all 5 folds and 13 of 15 seed-fold pairs. A check after the choice, not independent proof. | efficientnet_test |
| efficientnet_test | experiment | 2026-11-15 | The EfficientNet gain holds on the CHAKSU test set and PAPILA. | Run by Indira. Plan fixed (commit a2850d4) before test photos were opened: the original 808/200 checkpoints, 3 seeds per network averaged, thresholds from validation (90% sensitivity rule). `records/anatomy_cnn/efficientnet_test/` (commit 78667ec). | AUC difference, EfficientNet minus ResNet-18 (3 seeds each), paired bootstrap (2,000), each test set | **Not shown on either.** CHAKSU 0.842 against 0.811, +0.031 (-0.012 to +0.072). PAPILA 0.727 against 0.736, -0.009 (-0.086 to +0.064). At the frozen threshold PAPILA sensitivity 0.63, specificity 0.71. Exploratory. measurement_baseline stays higher on CHAKSU (0.943) and similar on PAPILA (0.731). | None: a better image network didn't fix the PAPILA drop |
| seed_check | post-hoc | 2026-11-28 | robust_segmentation's PAPILA gain over measurement_baseline does not depend on its one training seed. | The final-stage recipe (`configs/robust_segmentation.yaml`) with only the seed changed: 2441 to 2444. Each U-Net trained on CHAKSU train on the cluster (one RTX 5000 Ada, commit f595a06), the classifier refitted, both test sets scored once with the same paired bootstrap. Not frozen as models of record; the frozen model stays seed 2440. Run after the robust_segmentation result was known. `records/seed_check/seed_check.csv`. | PAPILA AUC per seed, and its paired difference to measurement_baseline (2,000 resamples over patient groups) | PAPILA AUC 0.823 (frozen seed 2440), 0.800, 0.812, 0.754, 0.799: mean 0.797 (SD 0.026). Difference positive for all five seeds, mean +0.066; interval above 0 for four (seed 2443: +0.023, -0.026 to +0.069). The frozen seed is the best of the five. CHAKSU 0.931 to 0.941, level with measurement_baseline for every seed. PAPILA sensitivity at the development threshold varies from 0.21 to 0.55. | Quote the five-seed mean next to the frozen result |
| paired_comparisons | post-hoc | 2026-12-01 | (No hypothesis fixed in advance: added for the final report, after every test result was known.) How the main models compare on the same photos, and with the same classifier on expert outlines. | `python -m glaucoma_project.family3_fusion_measurement.trust --comparisons` on saved per-photo scores of the frozen measurement_baseline, robust_segmentation and photo_baseline runs; no model was run, nothing was changed. Records: `docs/records/trust/comparisons.csv`, `calibration_by_model.csv`, input hashes in `comparisons_inputs.json` (the photo_baseline per-photo scores are kept outside the repository). | AUC difference, paired bootstrap over patient groups (2,000 resamples, seed 2440); Brier score and calibration error | measurement_baseline minus photo_baseline: CHAKSU +0.151 (+0.080 to +0.221), PAPILA -0.004 (-0.087 to +0.081). robust_segmentation minus photo_baseline: +0.139 (+0.085 to +0.196), +0.088 (+0.017 to +0.165). robust_segmentation minus expert outlines: -0.052 (-0.094 to -0.019), +0.023 (-0.009 to +0.058). measurement_baseline PAPILA Brier 0.205 against 0.109 for robust_segmentation. Exploratory: both test sets were already used. | Report them as post hoc. |

## Planned

Each hypothesis here was written before its run, and each needed the team to agree on one
common split first.

| Name | Type | Hypothesis | Design | Metric and decision rule | Status |
|---|---|---|---|---|---|
| common_split | decision | One split for all models makes the comparison fair. | photo_baseline's split becomes the split of record in `splits/`; measurement_baseline is re-run on it. | Same photo IDs and hashes for every model. | Done (measurement_baseline, split_check) |
| ratio_inputs | experiment | Giving the CNN the three measured ratios as well as the photo improves glaucoma prediction over the photo alone. This is the project question. | Same CNN and recipe with and without the ratios, 5 seeds each; see "ratio_inputs design". | AUC difference, paired bootstrap over patient groups, each test set separately. An improvement only if the 95% interval excludes 0. | Done |
| score_blend | experiment | Image scores that were never fitted on their own photos, plus the three ratios, beat the image score alone. Pre-registered as a secondary comparison in "ratio_inputs design". | 5 grouped folds, fixed epoch count, 5 seeds, logistic regression on the image score and the ratios. New freeze; test sets once. | As ratio_inputs. | Done |
| expert_masks | experiment | Outline errors limit the combined model. | Combined model with predicted against expert outlines. | AUC gap on both test sets. | Proposed, not run |
| papila_fix | experiment | One principled correction reduces the PAPILA drop without using PAPILA labels. | Chosen before looking, using CHAKSU development data only. | PAPILA AUC and sensitivity before and after; reported even if it fails. | Proposed, not run |
| ratio_rescaling | experiment | Rescaling the ratios within each dataset (from its unlabelled photos) moves the PAPILA threshold to a sensible place, because PAPILA's experts draw smaller cups. | measurement_baseline classifier, inputs rescaled per dataset; see "shift studies design". | Balanced accuracy, paired bootstrap, interval must exclude 0 (AUC secondary). | Done |
| disc_crop | experiment | A crop centred on the disc, which gives every camera the same scale, improves the photo model. | photo_only recipe and seeds, crop around the predicted disc. | As ratio_inputs, against photo_only. | Failed the development check |
| colour_augment | experiment | Stronger colour changes and per-photo normalisation improve the photo model on a new camera. | As disc_crop, whole photo. | As disc_crop. | Failed the development check |
| dinov2 | experiment | A DINOv2 backbone beats the ImageNet ResNet-18. | As disc_crop, backbone changed. | As disc_crop. | Failed the development check |
| robust_segmentation | experiment | A U-Net trained with zoom and colour changes, with its batch-norm statistics re-estimated on unlabelled target photos, gives better PAPILA ratios and a better ratio classifier. | measurement_baseline pipeline, new U-Net, same classifier recipe. | AUC difference against frozen measurement_baseline, interval must exclude 0; Dice reported. | Done |
| multitask | experiment | One network trained to outline the disc and cup and to classify at the same time improves the photo model. | U-Net (ResNet-34) encoder with a classification head, joint loss. Overlaps Indira's plan; agree with her first. | As disc_crop. | Done |
| robust_blend | experiment | The score_blend blend of the best image variant and the best ratio variant beats each one alone. | Only if one of the first five shift studies shows a gain. | As score_blend. | Done |

## ratio_inputs design

Fixed before any ratio_inputs model was trained. Changing any of this after seeing a result makes
the result post-hoc.

**Arms**, all on `splits/all.csv`, test sets used once after freezing:
- Photo only: ResNet-18 with the photo_baseline recipe.
- Photo and ratios (primary): the same network and recipe, with the three predicted ratios,
  standardised with training statistics, joined to the 512 image features before the last layer.
  Nothing else differs.
- Ratios only: the frozen measurement_baseline, not retrained.

**Inputs.** The ratios come from the frozen measurement_baseline U-Net, never from expert outlines,
for every classification photo. Photos with no disc found get the training median and are also
reported on their own.

**Training.** 5 seeds per arm (2440 to 2444). Epoch choice and early stopping as in
photo_baseline, on CHAKSU validation only. Same GPU type for all runs; each run records its commit,
library versions and device.

**Primary comparison.** The arm's score is the average of its 5 seeds' logits. Photo and ratios
minus photo only, AUC, on each test set separately. Paired bootstrap, 2,000 resamples of whole
patient groups, 95% interval. An improvement only if the interval excludes 0; otherwise "not
shown", not "no effect". Per-seed differences are reported too.

**Secondary comparisons** (not used for the headline):
- Photo and ratios against ratios only, on shared photos.
- The two-step blend: image scores cross-fitted over 5 grouped folds of the development data
  (same seeds, fold seed 2440, fixed epoch count from the validation-only runs), then a logistic
  regression on the image score and the ratios, against the image score alone. Run after the
  primary result.
- Sensitivity and specificity at the photo_baseline threshold rule, for information.

**Caveats stated in advance.** CHAKSU labels follow the ratios, so a CHAKSU gain may be circular
and PAPILA is the better test. The network may lean on the ratios; the ratios-only comparison
shows whether the photo still adds anything. Training ratios come from photos the U-Net learned
from. With 50 and 85 test positives only fairly large differences show up. The photo-only arm is a
new run, not the photo_baseline checkpoint.

**Freeze.** Configs, commit, split and measurement files recorded with SHA-256 before the test sets
are opened.

## score_blend design

Fixed on 2026-11-14, before any score_blend model was trained. It was pre-registered as a secondary
comparison of ratio_inputs and runs now because ratio_inputs showed no gain, most likely because
the network fitted its training labels from the photo alone. The test sets were already used, so
the result is exploratory.

**Question.** Do the three predicted ratios improve an image score that was never fitted on its
own photos?

**Data.** The 1,008 classification photos of train and validation. Test sets scored once after
freezing.

**Image model.** The photo_only recipe, trained for a fixed 10 epochs (2 for the last layer, then 8
fine-tuning), the median best epoch of the five photo_only runs (8, 10, 11, 8, 11). No early
stopping; the last epoch is used.

**Cross-fitting.** 5 folds that keep patient groups together and balance the labels (fold seed
2440). For each of 5 seeds, 5 networks each train on 4 folds and score the fifth: 25 checkpoints.
A development photo's image score is the average logit over the 5 seeds of the network that never
saw it. A test photo's score is the average over all 25.

**Blend.** The measurement_baseline classifier (median fill, standardise, logistic regression with
balanced class weights) on the image score and the three ratios from the ratio_inputs file. C from
the measurement_baseline grid (0.001 to 100) by grouped 5-fold cross-validated AUC. Final blend
fitted on all 1,008 photos.

**Primary comparison.** Blend minus image score, AUC, each test set separately, paired bootstrap
over patient groups (2,000), improvement only if the interval excludes 0.

**Secondary.** Blend against frozen measurement_baseline on shared photos. Before freezing, for
information only: development AUC of the image score and of the blend.

**Caveats stated in advance.** Development scores come from single networks on 80% of the data and
test scores average 25 networks, so their spread differs; this is usual in stacking and not
corrected. CHAKSU labels follow the ratios. Development ratios come from a U-Net trained on those
photos. Only fairly large differences are detectable.

**Freeze.** All 25 checkpoints, the blend, the measurements file and the split recorded with
SHA-256 and the commit before the test sets are opened.

## shift studies design

Fixed on 2026-11-14, before any shift study ran. Why: the photo alone reaches 0.78 to 0.81 AUC and
the ratios reach 0.94 on CHAKSU but only 0.73 on PAPILA. The PAPILA drop traces to how cups are
drawn, segmentation on a new camera, disc scale and a network that memorises its labels. The ideas
come from published work on glaucoma across datasets: foundation-model backbones (GONet, DINOv2
against RETFound), joint segmentation and classification (Pascal et al. 2022), and unsupervised
adaptation of disc and cup segmentation (SCUDA, DDS-UDA; batch-norm adaptation as in TENT).

**Rules for the series.**
1. Order: ratio_rescaling, disc_crop, colour_augment, dinov2, robust_segmentation, multitask,
   robust_blend. One attempt each; every result is logged, including nulls.
2. **Development check.** Before touching a test set, a study must pass a check on development
   data. It trains on Remidio train photos only (646), picks the epoch on Remidio validation photos,
   and scores the other cameras' development photos (Bosch and Forus, 198 photos, 35 glaucoma),
   standing in for a new camera. Three seeds (2440 to 2442), the baseline run the same way. Pass if
   the mean AUC beats the baseline's. The check is small and keeps CHAKSU's labels, so it can't
   stand in for PAPILA. A study that fails is never tested.
3. A study that passes is frozen (commit and SHA-256) and scored once on each test set, never
   pooled. Photo variants follow the ratio_inputs protocol (5 seeds, validation picks the epoch,
   seed-averaged scores, paired bootstrap over patient groups, 2,000 resamples) against photo_only
   (0.813, 0.764). Ratio variants are compared with frozen measurement_baseline (0.943, 0.731).
4. An improvement only if the 95% interval excludes 0. The test sets were already used and the
   series can make up to 14 test comparisons, so any single win is exploratory. The write-up says
   how many comparisons were made.
5. PAPILA labels are never used for training or choosing settings. ratio_rescaling and
   robust_segmentation use unlabelled PAPILA photos to adapt; this is reported as label-free
   adaptation.
6. Once a result is seen nothing is changed or re-run, except a disclosed bug fix.

**ratio_rescaling.** Each ratio is rescaled (mean 0, SD 1) within its own dataset: CHAKSU
development photos for fitting, CHAKSU test for CHAKSU test, PAPILA for PAPILA. The measurement_baseline
classifier is refitted on the rescaled development ratios. Rescaling moves the threshold more than
the ranking, so the primary metric is balanced accuracy; AUC is secondary. Check: train on Remidio
rescaled within camera, score Bosch and Forus rescaled within their cameras, against no rescaling.
Caveat: the share of glaucoma also shifts the mean (13% against 20%).

**disc_crop.** A square of 3 times the predicted disc's longer side, centred on the disc, cut from
the 512 px photo and resized to 224 px. Photos with no disc found keep the whole photo. Recipe and
seeds as photo_only. Crops are never committed.

**colour_augment.** The whole photo with stronger colour changes (brightness, contrast and
saturation 0.4, hue 0.1), random gamma, random greyscale (0.1) and per-photo normalisation of each
colour channel. Otherwise as photo_only.

**dinov2.** DINOv2 ViT-B/14 (public weights, natural images, no eye photos) instead of ResNet-18,
fine-tuned with learning rates 1e-3 (head) and 1e-5 (backbone), 2 head-only epochs first, 224 px.
If the weights can't be used, log it as not run. RETFound is not used because its weights need
approval.

**robust_segmentation.** The measurement_baseline U-Net retrained on CHAKSU train with random zoom
(0.6 to 1.6) and stronger colour changes, same loss and schedule, with batch-norm statistics
re-estimated on each target set's unlabelled photos. Check: Dice on Bosch and Forus of a
Remidio-only run, losing no more than 0.01 Dice on Remidio validation. Then Dice on both test sets
and the measurement_baseline classifier on the new ratios, against frozen measurement_baseline.

**multitask.** A U-Net (ResNet-34) encoder with a glaucoma head on the deepest features, loss =
glaucoma cross-entropy plus the segmentation loss, equal weights, trained on photos with both
labels and outlines. Indira's plan includes similar networks, so this runs only after agreeing
with her; otherwise it is logged as not run.

**robust_blend.** Only if one of the first five studies passes its check and shows a gain. The best
image variant is cross-fitted as in score_blend, the best ratio variant gives the ratios, and the
score_blend recipe and rule are used, against the best single-input result.

**Limits stated in advance.** The check has 35 positives and CHAKSU's labels. A study may fail it
by chance and then never be tested. Seeds cover training variation; intervals cover which test
photos were sampled.

**ratio_rescaling clarification** (written before any ratio_rescaling result). Both arms are
refitted with the measurement_baseline recipe on the same development and test photos: one on the
ratios as measured, one rescaled. Each arm gets its own C (grouped cross-validated AUC) and
threshold (Youden's J on held-out-fold scores). This replaces "the threshold of frozen
measurement_baseline", which can't apply to rescaled inputs, and gives a paired comparison on
identical photos. Frozen measurement_baseline stays as the reference.

**disc_crop clarification** (written after making the crop boxes, before any training). Six PAPILA
photos got a box under 100 px (as small as 27 px; the smallest CHAKSU box is 147 px), which is a
stray blob, not a disc. A box under 100 px counts as "no disc found" and the photo stays whole,
like the 30 photos with no disc. After cropping the disc fills the same share of every photo
(PAPILA boxes average 299 px, CHAKSU 212 px).

**robust_segmentation clarification** (written before any robust_segmentation code ran).
*Training changes:* with the usual random horizontal flip, the photo and masks are zoomed together
by a factor between 0.6 and 1.6, then cut (factor above 1) or padded with black (below 1) back to
512 px at a random position. The photo alone gets contrast 0.6 to 1.4, brightness ±0.2, a gain of
0.85 to 1.15 on each colour channel and gamma 0.7 to 1.4. Loss, optimiser, 40 epochs, batch 8 and
learning rate as measurement_baseline. *Batch-norm step:* on the set being scored, every batch-norm
layer's statistics are reset and re-estimated over one pass of that set's unlabelled photos (batch
8, no weights change, no labels or masks read). *Check:* three seeds of each arm trained on
Remidio train only, epoch by Remidio validation Dice. The variant uses the training changes and the
batch-norm step; the baseline is the measurement_baseline recipe without it. Score: mean of disc
and cup Dice on Bosch and Forus. Pass if the variant's mean is higher and its Remidio validation
Dice is at most 0.01 lower. For information only: the variant without the batch-norm step. *Then:*
one network, seed 2440, trained on CHAKSU train, the measurement_baseline classifier refitted on its
development ratios, scored once on each test set, each adapted on its own photos. Primary: AUC
against frozen measurement_baseline (0.943 and 0.731), paired bootstrap over patient groups. One
network per arm, so training variation is not in the interval.

**multitask clarification** (written before any multitask code ran). It was run on the project
owner's instruction although the plan said to agree it with Indira first. Her branch then held
code and a plan but no results, and uses its own protocol, so multitask does not replace her work.
*Network:* U-Net (ResNet-34, ImageNet encoder) with a glaucoma head (average of the deepest
features and one linear unit), 512 px photo. *Loss:* the segmentation loss plus glaucoma
cross-entropy, equal weights. *Training:* AdamW, lr 3e-4 with cosine decay, weight decay 1e-4,
batch 8, 30 epochs, the standard flip, brightness and contrast changes; trained only on photos
with a label and expert masks (how many this leaves out is reported). Epoch by validation AUC of
the glaucoma output. *Check:* three seeds on Remidio, scored on Bosch and Forus; the baseline is
the photo_only check already run for disc_crop to dinov2 (same code, data and seeds). *Then:* five
seeds on CHAKSU train, frozen, scored once, seed-averaged, against photo_only.

**robust_blend clarification** (written before any robust_blend ratio was computed). *Image
score:* score_blend's cross-fitted scores are reused, because no photo variant passed its check. A
cross-fitted multitask score is not made, and that is listed as a limit. *Ratios:* the frozen
robust_segmentation network, with the batch-norm step on each split separately, gives the three
ratios for every classification photo; no label or mask is read. The file is written before the
blend is fitted and frozen with it. *Blend:* the score_blend recipe unchanged. *Test comparison:*
blend minus robust_segmentation alone, paired bootstrap over patient groups on the photos both
scored (326 CHAKSU test, 418 PAPILA); interval must exclude 0. For information only: against the
image score, the score_blend blend and frozen measurement_baseline.

**dinov2 clarification** (written before any dinov2 training). The weights come from `timm`
(`vit_base_patch14_dinov2.lvd142m`, Apache licence, 224 px input). The "linear probe" is the 2-epoch
head-only warm-up, read from each run's `history.csv`; there is no separate probe. colour_augment
changes two things at once (stronger changes and per-photo normalisation), as designed, so a gain
could not be credited to one of them.
