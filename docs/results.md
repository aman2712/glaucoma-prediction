# Results

Every study we ran, what it tried and what came out. The data and the split are described in
[data.md](data.md). The day-by-day record, with each hypothesis written before its run, is the
[experiment log](experiment_log.md).

## How we compare models

- A model is **frozen** before it sees a test photo: its code version and the hash of every file
  it depends on go into a record in [`records/frozen/`](records/frozen/). Then it scores the CHAKSU
  test set and PAPILA **once**. The code refuses to score them twice.
- The two test sets are always reported separately, never pooled.
- To compare two models we resample whole patient groups 2,000 times and look at the difference in
  AUC (the paired bootstrap). We only call something an improvement if the 95% interval of that
  difference is entirely above 0.
- Our two baselines were the first to use the test sets. Every later study reused them, so its
  results are exploratory: a win would need new data to confirm it.

## Summary

AUC on the CHAKSU test set and on PAPILA. Brackets are 95% intervals.

| Study | What it does | CHAKSU test | PAPILA | Verdict |
|---|---|---:|---:|---|
| measurement_baseline | U-Net outlines disc and cup, three ratios, logistic regression | 0.943 | 0.731 | Baseline |
| photo_baseline | ResNet-18 on the whole photo | 0.792 | 0.736 | Baseline |
| ratio_inputs | CNN given the photo and the three ratios | 0.816 | 0.770 | No gain over the photo alone |
| score_blend | Image score from networks that never saw the photo, blended with the ratios | 0.945 | 0.749 | Gain on CHAKSU is the ratios; no gain on PAPILA |
| ratio_rescaling | Ratios rescaled within each dataset | 0.945 | (balanced accuracy worse) | Rejected |
| disc_crop, colour_augment, dinov2 | Changes to the photo model | not tested | not tested | Failed the development check |
| **robust_segmentation** | **U-Net trained to cope with new cameras** | **0.932** | **0.823** | **+0.092 [+0.036, +0.151] on PAPILA** |
| multitask | One network that outlines and classifies | 0.854 | 0.653 | Worse on PAPILA |
| robust_blend | Image score blended with the robust_segmentation ratios | 0.929 | 0.825 | Same as robust_segmentation alone |
| Indira's CNN study | Anatomy supervision; EfficientNet-B0 | 0.842 | 0.727 | Gain in development, not on the test sets |

The short version: on CHAKSU the three ratios are hard to beat, because CHAKSU's labels follow
them closely. Everything struggles on PAPILA. The one change that helped there was making the
segmentation network robust to a new camera.

## measurement_baseline: ratios from predicted outlines

A U-Net (ResNet-34 encoder, ImageNet start) is trained on CHAKSU train to outline the disc and cup
at 512 px. From its outlines we measure the vertical, horizontal and area cup-to-disc ratios. A
logistic regression on those three ratios gives the score. We left the disc and cup areas out
because they depend on each camera's field of view; a check on development data agreed.

The regression uses all development photos (train and validation together, since validation alone
has only 27 glaucoma cases). Its strength is picked by 5-fold
cross-validation with patient groups kept together, and the threshold is the one that best
balances sensitivity and specificity on the held-out folds (Youden's J). For reference we run the
same classifier on ratios from the expert outlines (the "oracle") and on the vertical ratio alone.

| | CHAKSU test (326 photos, 50 glaucoma) | PAPILA (418, 85) |
|---|---:|---:|
| AUC | 0.943 [0.898, 0.976] | 0.731 [0.663, 0.791] |
| AUC with expert outlines | 0.984 [0.973, 0.993] | 0.799 [0.738, 0.856] |
| AUC of the vertical ratio alone | 0.948 [0.909, 0.979] | 0.762 [0.694, 0.824] |
| Sensitivity / specificity | 0.80 / 0.92 | 0.59 / 0.78 |
| Dice, disc / cup | 0.977 / 0.914 | 0.800 / 0.458 |

On CHAKSU the vertical ratio alone does as well as the classifier. On PAPILA even perfect expert
outlines only reach 0.80, so the outlines are not the whole problem. Looking at the results
afterwards (nothing was changed because of this):

- PAPILA's experts draw smaller cups. The average expert vertical ratio is 0.36 on PAPILA and 0.55
  on CHAKSU, and PAPILA's glaucoma eyes (0.52) look like CHAKSU's healthy ones (0.53).
- Our U-Net draws CHAKSU-sized cups on PAPILA, about 2.3 times the experts' size, and finds no disc
  at all in 36 of 486 photos.
- PAPILA discs are about 1.8 times larger in pixels.

The first version of this baseline ran on the data pipeline's split, before we had one common
split. Re-run on the common split with no setting changed, every AUC stayed inside its earlier
interval. The PAPILA sensitivity and specificity did not: they went from 0.40 / 0.94 to 0.59 /
0.78, because the retrained U-Net draws slightly larger cups on PAPILA, and a threshold picked on
CHAKSU then cuts PAPILA's scores in a different place. So read the AUC on PAPILA, not the
operating point.

## photo_baseline: the photo alone

An ImageNet ResNet-18 sees only the 224 px photo. Two epochs train the new last layer, then the
whole network is fine-tuned (AdamW, learning rates 1e-4 and 1e-5, batch 16, seed 2440, early
stopping). The epoch with the best validation AUC is kept. The threshold is the most specific one
that still finds 90% of validation glaucoma cases.

| | Validation (200, 28) | CHAKSU test (335, 51) | PAPILA (420, 87) |
|---|---:|---:|---:|
| AUC | 0.839 | 0.792 [0.722, 0.851] | 0.736 [0.664, 0.804] |
| Sensitivity | 0.93 | 0.86 | 0.60 |
| Specificity | 0.55 | 0.56 | 0.76 |

It overfits quickly: training loss kept falling after epoch 8 while validation loss rose. The 90%
sensitivity target held on CHAKSU but not on PAPILA, where 35 of 87 glaucoma eyes were missed.
The scores are not calibrated probabilities (the average score is half the real share of
glaucoma). The intervals here come from 1,000 resamples.

## Photo plus ratios: ratio_inputs and score_blend

**ratio_inputs** asked our main project question: does a CNN do better if it gets the three
ratios as well as the photo? Two arms, same recipe, 5 seeds each: photo only, and photo with the
ratios joined to the image features before the last layer.

| | CHAKSU test | PAPILA |
|---|---:|---:|
| Photo only | 0.813 | 0.764 |
| Photo and ratios | 0.816 | 0.770 |
| Difference | +0.003 [-0.005, +0.011] | +0.006 [-0.002, +0.015] |

No gain shown. Both arms drive the training loss close to 0 from the photo alone, so the network
has little reason to use the ratios. On CHAKSU both CNNs are far below the ratios alone (0.943).

**score_blend** tried the other way round. 25 networks each score only the development photos they
didn't train on, and a logistic regression then combines that image score with the three ratios.

| | CHAKSU test | PAPILA |
|---|---:|---:|
| Image score | 0.837 | 0.779 |
| Blend | 0.945 | 0.749 |
| Blend minus image score | +0.108 [+0.040, +0.175] | -0.030 [-0.101, +0.040] |

The CHAKSU gain is just the ratios: the blend equals the ratios alone (0.943). On PAPILA there is
no gain.

## The shift studies: closing the PAPILA gap

Seven attempts, each chosen from published work on glaucoma across datasets and each run once in
a fixed order. Before an attempt could touch a test set it had to pass a **development check**:
train on CHAKSU's Remidio photos only and score the Bosch and Forus development photos (198
photos, 35 glaucoma), standing in for a new camera. An attempt that failed was never tested.

| Study | Change | Development check | CHAKSU test | PAPILA |
|---|---|---|---|---|
| ratio_rescaling | Ratios rescaled within each dataset | passed | AUC unchanged (0.945) | balanced accuracy 0.649 vs 0.702: worse |
| disc_crop | Photo cropped around the predicted disc | AUC 0.804 vs 0.805: failed | | |
| colour_augment | Stronger colour changes in training | 0.776 vs 0.805: failed | | |
| dinov2 | DINOv2 backbone | 0.680 vs 0.805: failed | | |
| robust_segmentation | U-Net trained with zoom and colour changes | Dice 0.936 vs 0.932: passed | 0.932 vs 0.943 (-0.011 [-0.040, +0.015]) | **0.823 vs 0.731 (+0.092 [+0.036, +0.151])** |
| multitask | One network that outlines and classifies | 0.831 vs 0.805: passed | 0.854 vs 0.813 (+0.040 [-0.009, +0.090]) | 0.653 vs 0.764 (-0.111 [-0.181, -0.039]) |
| robust_blend | Image score plus robust_segmentation ratios | | 0.929 vs 0.932 | 0.825 vs 0.823 |

**robust_segmentation is our main result.** The U-Net is trained with random zoom (0.6 to 1.6
times) and stronger colour, contrast and gamma changes. At test time its batch-norm statistics are
re-estimated on each test set's own unlabelled photos. The classifier on top is unchanged. On
PAPILA disc Dice rose from 0.800 to 0.926 and cup Dice from 0.458 to 0.535, and the vertical ratio
error fell from 0.215 to 0.172. The batch-norm step made no measurable difference (disc Dice
0.926 with it, 0.923 without), so the training changes did the work.

What the rest tells us:

- Ratio rescaling moved the threshold the wrong way. It can't change the ranking, only where the
  cut falls.
- A passed development check is not a result. multitask passed and was clearly worse on PAPILA.
- Once the ratios are good, the image score adds nothing (robust_blend equals robust_segmentation).
- The threshold still doesn't transfer. At the development threshold robust_segmentation finds 51%
  of PAPILA's glaucoma eyes with 98% specificity.

The series made 8 test comparisons, both on test sets already used, so the PAPILA gain is
exploratory. Its PAPILA AUC is even above the expert-outline reference (0.799), which we can't
explain and don't read as better than experts.

**Seed check (post-hoc).** The frozen network is one training run, so after the result was known we
retrained the same recipe with seeds 2441 to 2444, changing nothing else, and scored them the same
way. PAPILA AUC per seed: 0.823 (frozen), 0.800, 0.812, 0.754, 0.799. Every seed beat
measurement_baseline, four with the whole interval above zero; the mean gain is +0.066 against the
frozen run's +0.092, so the frozen seed was the best of five. CHAKSU stayed level (0.931 to 0.941).
PAPILA sensitivity at the development threshold varied from 0.21 to 0.55. The frozen model is still
the seed 2440 network; the other four only test how much the seed matters. Table:
[`records/seed_check/`](records/seed_check/).

## Indira's CNN study

Study and runs by Indira Duisembayeva. Six variants of the photo CNN, each trained with seeds 2440
to 2442 and compared on validation (200 photos, 28 glaucoma). Some also learn to predict the three
ratios from the expert outlines while training; at prediction time every variant sees only the
photo.

| Variant | Change | Validation AUC (mean ± SD) |
|---|---|---:|
| resnet_reference | ResNet-18, photo only | 0.816 ± 0.017 |
| last_block | Fine-tune only the last block | 0.752 ± 0.019 |
| efficientnet | EfficientNet-B0 | 0.859 ± 0.006 |
| ratio_head | Also predicts the ratios while training | 0.816 ± 0.019 |
| ratio_fusion | Also uses its predicted ratios | 0.818 ± 0.020 |
| strong_colour | ratio_fusion with stronger colour changes | 0.824 ± 0.014 |

Learning the anatomy didn't help. EfficientNet did, so two checks followed:

- **efficientnet_resplit**: the 1,008 development photos split five new ways, three seeds per
  network. EfficientNet 0.868 against ResNet 0.838, difference +0.030 [+0.006, +0.053], higher in
  all five folds. EfficientNet was picked after seeing validation, so this is a check after the
  choice, not independent proof.
- **efficientnet_test**: three-seed averages, thresholds from validation. CHAKSU test 0.842 against
  0.811 (+0.031 [-0.012, +0.072]); PAPILA 0.727 against 0.736 (-0.009 [-0.086, +0.064]). No gain
  shown, and on PAPILA EfficientNet misses 32 of 87 glaucoma eyes.

A better network on CHAKSU did not fix the drop on a new hospital, the same lesson as the shift
studies.

## How far can the main model be trusted?

Worked out after the test results were seen, from the frozen run's saved per-photo results. It
describes robust_segmentation; nothing was changed because of it. Tables and figure:
[`records/trust/`](records/trust/); notebook 09.

**Its mistakes.** At the frozen threshold it misses 7 of 50 glaucoma eyes on CHAKSU and flags 38
healthy ones. On PAPILA it is the other way round: it misses 42 of 85 glaucoma eyes and flags only
8 healthy ones. The disc outline is good in every case (Dice about 0.93 or higher), so the mistakes
aren't lost discs. They follow the cup size the experts drew:

| PAPILA | Photos | Vertical ratio, expert's outline | Vertical ratio, model's outline |
|---|---:|---:|---:|
| Glaucoma, caught | 43 | 0.65 | 0.62 |
| Glaucoma, missed | 42 | 0.38 | 0.53 |
| Healthy, cleared | 325 | 0.31 | 0.50 |
| Healthy, flagged | 8 | 0.56 | 0.59 |

The model can't see glaucoma that doesn't show as a large cup, and it flags healthy eyes that have
one. It also draws PAPILA's cups the way CHAKSU's experts did, larger than PAPILA's experts.

**Cameras.** Only Remidio (CHAKSU, AUC 0.926) and Topcon (PAPILA, 0.823) have enough glaucoma
photos to judge. Bosch and Forus have 1 and 2, so we make no claim about them.

**The score is not a probability.** On CHAKSU it overstates the risk (photos scored about 0.93 had
glaucoma 74% of the time); on PAPILA it understates it (scored about 0.49, glaucoma 75% of the
time). It ranks photos usefully, but it must not be shown as "the chance of glaucoma".

**The threshold doesn't carry over.** At the frozen threshold PAPILA sensitivity is 0.51. Looking
back, a threshold low enough to catch 90% of PAPILA's glaucoma would also flag about two thirds of
its healthy eyes (specificity 0.35). Picking a threshold on PAPILA itself would be tuning on the
test set, so this is for discussion only. A new hospital would need its own threshold, set on its
own data, before any clinical use.

## A failure case

We picked it by a rule, not by hand: the PAPILA glaucoma eye that the main model scored lowest,
its most confident miss. `make failure_case` finds it from the recorded scores and runs it again.

| papila_Topcon_RET088OS | Vertical | Horizontal | Area |
|---|---:|---:|---:|
| Ratios from the model's outline | 0.49 | 0.47 | 0.24 |
| Ratios from the expert's outline | 0.19 | 0.19 | 0.03 |

The eye has glaucoma, but it scored 0.001 against a threshold of 0.426, so it was not flagged.
The other eye of the same patient (RET088OD) was missed the same way.

Why: the model only looks at the cup-to-disc ratios, and this eye doesn't have a large cup. The
expert's own outline gives a vertical ratio of 0.19, smaller than most of PAPILA's healthy eyes.
The model actually drew a bigger cup than the expert, and even that is below the cup sizes that
CHAKSU taught it to call glaucoma. PAPILA's diagnosis comes from clinical tests such as eye
pressure and the visual field, which a photo can't show. A photo-and-cup method can't catch this
eye, however good its outline is.

It isn't a one-off. The model misses 42 of PAPILA's 85 glaucoma eyes, and the missed ones have
smaller cups by the experts' outlines (median vertical ratio 0.38) than PAPILA's glaucoma eyes as a
whole (0.51). The opposite error happens too: the healthy eye with the highest score (RET274OD,
0.951) has a large cup by the expert's outline (0.66).

Would it matter clinically? Yes. In screening, a missed glaucoma eye means the person isn't sent
on for a full eye exam, and glaucoma damage can't be undone. A tool like this could only be one
part of screening, next to eye-pressure measurement and other tests, never the only check.

## Limits that apply to everything

- Patient IDs are missing for 1,304 CHAKSU photos, so a repeat patient could cross splits
  (see [data.md](data.md)). PAPILA is not affected.
- CHAKSU's label is an expert opinion that follows the cup-to-disc ratio; PAPILA's is a clinical
  diagnosis. Part of the PAPILA drop is this difference, not the camera.
- Thresholds picked on CHAKSU don't carry over to PAPILA. Treat PAPILA sensitivity and specificity
  with care.
- Most models were trained once per setting. The intervals cover which test photos were sampled,
  not how much retraining would change things.
- The test sets have 50 to 87 glaucoma cases, so only fairly large differences can be detected.
- Comparisons with published PAPILA numbers aren't like for like (different label handling and
  training data), so we make no claim to beat them.
- This is research on curated clinic data. Nothing here shows the tool is safe to screen people
  with.

## Where each number comes from

| Study | Frozen record | Saved tables | Notebook | Settings |
|---|---|---|---|---|
| measurement_baseline | [`measurement_baseline.json`](records/frozen/measurement_baseline.json) | `runs/final/common_split/` (local) | 03 | `measurement_baseline.yaml`, `segmentation.yaml` |
| photo_baseline | [`photo_baseline/frozen_protocol.json`](records/photo_baseline/frozen_protocol.json) | [`records/photo_baseline/`](records/photo_baseline/) | 04 | `photo_baseline.yaml` |
| ratio_inputs | [`ratio_inputs.json`](records/frozen/ratio_inputs.json) | [`records/ratio_inputs/`](records/ratio_inputs/) | 05 | `ratio_inputs.yaml` |
| score_blend | [`score_blend.json`](records/frozen/score_blend.json) | [`records/score_blend/`](records/score_blend/) | 06 | `score_blend.yaml` |
| shift studies | `records/frozen/<study>.json` | `records/<study>/` | 07 | `configs/<study>.yaml` |
| Indira's CNN study | | [`records/anatomy_cnn/`](records/anatomy_cnn/) | 08 | `anatomy_cnn.yaml` |
| Seed check (main model) | | [`records/seed_check/`](records/seed_check/) | | `robust_segmentation.yaml`, seeds changed |
| Paired comparisons across models (post-hoc) | | [`records/trust/comparisons.csv`](records/trust/comparisons.csv), `calibration_by_model.csv` | | |
| Trust and errors (main model) | [`robust_segmentation.json`](records/frozen/robust_segmentation.json) | [`records/trust/`](records/trust/) | 09 | |

`make measurement_baseline` and `make robust_segmentation` re-score the two main models and
should print the AUCs above. The cluster job for each study is listed in
[`hpc/README.md`](../hpc/README.md).
