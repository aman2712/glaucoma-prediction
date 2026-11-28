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

The photos are not in this repository. You download them yourself (see
[`data_pipeline/README.md`](data_pipeline/README.md)). The split is fixed in
[`splits/all.csv`](splits/all.csv). All photos of the same patient stay on the same side of
the split, so the model is never tested on a person it trained on. PAPILA's labels were never
used for training or for picking any setting.

## What the models do

- **Baseline A, the measurements.** A U-Net outlines the optic disc and the cup inside it.
  From the outlines we compute three cup-to-disc ratios. A bigger cup compared with the disc is
  the classic sign of glaucoma. A logistic regression turns the three ratios into a score.
- **Baseline B, the whole photo.** A ResNet-18 looks at the photo and outputs a score directly,
  with no measurements.
- **Main method, robust measurements (X5).** Same as Baseline A, but the U-Net is trained on
  photos that we randomly resize and recolour. That way it learns to outline the disc and cup
  on cameras it hasn't seen. It also re-estimates some internal statistics (batch norm) from
  the new photos, without their labels. That step made no measurable difference. The classifier
  on top is unchanged.

## Main results

AUC is the chance that the model gives a random glaucoma eye a higher score than a random
healthy eye. 1.0 is perfect and 0.5 is a coin flip. Brackets show the 95% confidence interval.

| Model | CHAKSU test | PAPILA (new hospital) |
|---|---:|---:|
| Baseline A, measurements | 0.943 [0.898, 0.976] | 0.731 [0.663, 0.791] |
| Baseline B, whole photo | 0.792 | 0.736 |
| **Main method, robust measurements (X5)** | 0.932 | **0.823** |

On the new hospital, the main method beats Baseline A by **+0.092 [+0.036, +0.151]**. The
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
   none showed a gain: measurements as extra input (E13), a learned blend (E14, E23), and a
   network trained to predict the ratios too (E27, E28).
5. **A better photo network did not fix the new hospital either.** EfficientNet beat ResNet-18
   during development, but not on PAPILA (E30, E31).

## Limits

- Both test sets had already been used by earlier experiments when X5 was designed. So the
  PAPILA gain is exploratory. A new, unseen dataset is needed to confirm it.
- X5 is one trained network. The confidence interval doesn't cover what happens with a
  different random seed.
- The score cutoff picked on CHAKSU doesn't suit PAPILA. On PAPILA, X5 catches 51% of glaucoma
  eyes and clears 98% of healthy ones. A real screening program would need a cutoff tuned for
  its own population.
- We only have two datasets, both small (51 and 87 glaucoma eyes in the test sets). The models
  were never tested in a clinic.

## Everything we tried

[`docs/experiment_log.md`](docs/experiment_log.md) lists all 31 experiments, including the
ones that failed. Each entry has its hypothesis (written before the run), settings, result and
next step. The write-ups give the details:

| Topic | Write-up |
|---|---|
| Baseline A and the PAPILA diagnosis | [`docs/baseline_a.md`](docs/baseline_a.md) |
| Baseline B | [`docs/image_model.md`](docs/image_model.md) |
| Measurements added to the photo network (P01, P01b) | [`docs/combined_model.md`](docs/combined_model.md) |
| Seven attempts to fix the new-hospital drop (X1 to X7, includes the main method) | [`docs/x_series.md`](docs/x_series.md) |
| Indira's photo-network study (EfficientNet, anatomy supervision) | [`hpc_experiments/README.md`](hpc_experiments/README.md) |

## Repository layout

```
src/glaucoma_project/
  shared/                      data loading, evaluation, freezing, run records
  baselines/
    measurements_model/        Baseline A: U-Net outlines, cup-to-disc ratios, classifier
    image_model/               Baseline B: whole-photo CNN
  family1_image_classifier/    input and backbone variants of the photo model (X2-X4)
  family2_anatomy_guided/      one network that outlines and classifies (X6)
  family3_fusion_measurement/  fusion (P01, P01b, X7), robust measurements (X5), rescaling (X1)
configs/                       settings for each experiment (YAML)
splits/                        the fixed patient-level split
data_pipeline/                 how the raw datasets are prepared and split
docs/                          write-ups, experiment log, frozen records and result tables
notebooks/                     one notebook per model, reading the saved results
tests/                         unit tests, no patient data needed
hpc/                           job scripts for the university GPU cluster
hpc_experiments/               Indira's photo-network study (own scripts and results)
```

## Run it

You need Python 3.11 or newer. Training needs a GPU. The tests and the notebooks don't.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest    # 162 tests, no patient data needed
```

To rebuild the results, download CHAKSU and PAPILA and prepare them as described in
[`data_pipeline/README.md`](data_pipeline/README.md). Then check that your copy matches the
fixed split:

```bash
python -m glaucoma_project.shared.data.common_split --check
```

The commands for each experiment are in [`hpc/README.md`](hpc/README.md). For the main method
(X5), run the steps in this order:

```bash
python -m glaucoma_project.family3_fusion_measurement.robust_final configs/x5.yaml train
python -m glaucoma_project.family3_fusion_measurement.robust_final configs/x5.yaml fit-classifier
python -m glaucoma_project.family3_fusion_measurement.robust_final configs/x5.yaml freeze
python -m glaucoma_project.family3_fusion_measurement.robust_final configs/x5.yaml score --out runs/x5/test
```

Every run saves its settings, code version and results in its own folder under `runs/`. Before
a model is scored on a test set, its commit, settings and the fingerprints of its files are
recorded (`docs/frozen_*.json`). The code refuses to score a test set twice. Seeds are fixed.
Retraining on a different GPU can still change the numbers slightly.

The code was simplified after the experiments ran (tag `pre-rewrite` is the version that produced
them). The simplified code gives the same results: Baseline A, X5, X1 and P01b were re-run and
match the saved results exactly.
