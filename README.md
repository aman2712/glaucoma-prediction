# Glaucoma prescreening from eye photographs

ENG 2440 capstone project by Indira Duisembayeva, Md Aman Khan and Yomna Elnikety.

Glaucoma slowly damages the optic nerve. Most people don't notice it until part of their sight
is already gone, and that loss can't be reversed. A photo of the back of the eye (a fundus
photograph) is cheap to take, but someone trained has to read it. We built a tool that reads
the photo and gives a glaucoma risk score. The idea is to help a screening program decide who
should see an eye doctor for a full exam. It is a research prototype, not a diagnostic device.

The question we asked: **does measuring the optic disc and cup in the photo help predict
glaucoma, compared with a network that only looks at the whole photo?** And does it still work
on photos from a hospital and camera the model has never seen?

## Data

| Dataset | Used for | Photos used | With glaucoma |
|---|---|---:|---:|
| CHAKSU (India, 3 cameras) | training and choosing settings | 808 + 200 | 109 + 28 |
| CHAKSU test release | test, same source | 335 | 51 |
| PAPILA (Spain, a different camera) | test, new hospital | 420 | 87 |

The datasets are not in this repository; the only photographs here are four cropped PAPILA eyes
in a figure of the report (PAPILA, GPL 3.0+; Kovalyk et al., 2022). You download the datasets
yourself (see [`docs/data.md`](docs/data.md)). The split is fixed in
[`splits/all.csv`](splits/all.csv). All photos of the same patient stay on the same side of
the split, so the model is never tested on a person it trained on. PAPILA's labels were never
used for training or for picking any setting.

## What the models do

- **measurement_baseline.** A U-Net outlines the optic disc and the cup inside it.
  From the outlines we compute three cup-to-disc ratios. A bigger cup compared with the disc is
  the classic sign of glaucoma. A logistic regression turns the three ratios into a score.
- **photo_baseline.** A ResNet-18 looks at the photo and outputs a score directly,
  with no measurements.
- **robust_segmentation, the main method.** Same as measurement_baseline, but the U-Net is trained
  on photos that we randomly resize and recolour. That way it learns to outline the disc and cup
  on cameras it hasn't seen. It also re-estimates some internal statistics (batch norm) from
  the new photos, without their labels. That step made no measurable difference. The classifier
  on top is unchanged.

## Main results

AUC is the chance that the model gives a random glaucoma eye a higher score than a random
healthy eye. 1.0 is perfect and 0.5 is a coin flip. Brackets show the 95% confidence interval.

| Model | CHAKSU test | PAPILA (new hospital) |
|---|---:|---:|
| measurement_baseline | 0.943 [0.898, 0.976] | 0.731 [0.663, 0.791] |
| photo_baseline | 0.792 | 0.736 |
| **robust_segmentation (main method)** | 0.932 | **0.823** |

On the new hospital, the main method beats measurement_baseline by **+0.092 [+0.036, +0.151]**. The
whole interval is above zero. On CHAKSU the two are tied (−0.011 [−0.040, +0.015]).

What we learned:

1. **The measurements beat the whole-photo network on the training hospital (0.943 vs 0.792).**
   CHAKSU's labels follow the cup-to-disc ratio closely, which partly explains this.
2. **Both baselines drop on the new hospital.** For the measurements, most of the drop came from
   badly drawn outlines. Predicted cups were about twice too large on PAPILA.
3. **Fixing the outlines fixed most of the drop.** On PAPILA, robust training raised the overlap
   with the expert outlines (Dice) from 0.80 to 0.93 for the disc and from 0.46 to 0.54 for the
   cup.
4. **Adding the measurements to the photo network did not help.** We tried this three ways and
   none showed a gain: measurements as extra input (ratio_inputs), a learned blend (score_blend,
   robust_blend), and a network trained to predict the ratios too (ratio_head, ratio_fusion).
5. **A better photo network did not fix the new hospital either.** EfficientNet beat ResNet-18
   during development, but not on PAPILA (efficientnet_resplit, efficientnet_test).

## Limits

- Both test sets had already been used by earlier experiments when robust_segmentation was
  designed. So the PAPILA gain is exploratory. A new, unseen dataset is needed to confirm it.
- The frozen robust_segmentation is one trained network. Retrained afterwards with four more seeds,
  it beat measurement_baseline on PAPILA every time, but by less on average: +0.066 against the
  frozen run's +0.092 (`docs/records/seed_check/`).
- The score cutoff picked on CHAKSU doesn't suit PAPILA. On PAPILA, robust_segmentation catches
  51% of glaucoma eyes and clears 98% of healthy ones. A real screening program would need a cutoff
  tuned for its own population.
- We only have two datasets, both small (51 and 87 glaucoma eyes in the test sets). The models
  were never tested in a clinic.

[`MODEL_CARD.md`](MODEL_CARD.md) sums up the main model on one page: what it's for, its results,
calibration and known failures.

## Everything we tried

[`docs/experiment_log.md`](docs/experiment_log.md) lists all 32 experiments, including the
ones that failed. Each entry has its hypothesis (written before the run), settings, result and
next step. [`docs/results.md`](docs/results.md) explains each study and its result in plain words,
and says which saved file every number comes from.

## Repository layout

```
src/glaucoma_project/
  shared/                      data loading, evaluation, freezing, run records
  baselines/
    measurements_model/        measurement_baseline: U-Net outlines, cup-to-disc ratios, classifier
    image_model/               photo_baseline: whole-photo CNN
  family1_image_classifier/    disc_crop, colour_augment, dinov2, efficientnet_resplit, efficientnet_test
  family2_anatomy_guided/      Indira's CNN variants (resnet_reference to strong_colour), multitask
  family3_fusion_measurement/  ratio_inputs, score_blend, robust_blend, robust_segmentation, ratio_rescaling
configs/                       settings for each experiment (YAML)
splits/                        the fixed patient-level split
scripts/                       prepares the raw datasets and makes the split
docs/                          write-ups, experiment log, frozen records and result tables
notebooks/                     one notebook per study, showing the saved results
tests/                         unit tests, no patient data needed
hpc/                           job scripts for the university GPU cluster
```

## Run it

You need Python 3.11 or newer. Training needs a GPU; the tests and the notebooks don't.

```bash
make setup                 # create .venv and install the project
make test                  # 213 tests, no patient data needed
```

To use the real data, download CHAKSU and PAPILA and prepare them as described in
[`docs/data.md`](docs/data.md). Then:

```bash
make check_split           # your prepared data gives the committed split
make measurement_baseline  # re-score measurement_baseline on both test sets: AUC 0.943 and 0.731 (a few minutes)
make robust_segmentation   # re-score robust_segmentation on both test sets: AUC 0.932 and 0.823 (about 2 minutes)
make predict CASE=papila_Topcon_RET004OD   # score one photo with the main model; prints the decision
                                           # and saves runs/demo/<case>.png with the outlines
make failure_case          # the same for the model's worst PAPILA miss (explained in docs/results.md)
```

The trained models are too large for the repository. The last four commands download them
from the GitHub release `model-weights-v1` the first time (`make weights` does only that) and check
each file against its frozen record in `docs/records/frozen/`.

The notebooks in `notebooks/` walk through each model with its saved results. Training jobs for the
cluster are in `hpc/`, one script per experiment.

Every run saves its settings, code version and results in its own folder under `runs/`. Before a
model is scored on a test set, its commit, settings and file fingerprints are recorded
(`docs/records/frozen/`), and a test set is never scored twice into the same folder. Seeds are fixed;
retraining on a different GPU can still change the numbers slightly.

The code was simplified after the experiments ran (tag `pre-rewrite` is the version that produced
them). The simplified code gives the same results: measurement_baseline, robust_segmentation, ratio_rescaling and score_blend were re-run and
match the saved results exactly.
