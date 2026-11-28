# Indira's CNN study: anatomy supervision and the backbone (E24 to E31)

Study design and runs by Indira Duisembayeva. In her notes the experiments are E0 to E5; the
experiment log calls them E24 to E29, and the two follow-up checks E30 and E31.

## Question
Does the photo-only CNN get better if it also learns the cup-to-disc ratios, or if it is given its
own predicted ratios? A different backbone and fine-tuning choice are tested on the side.

## The model
```text
224 px photo -> ResNet-18 (or EfficientNet-B0) -> image features ------------------+
                                       |                                            |
                                       +-> 3 predicted ratios (E27-E29) ------------+-> glaucoma logit
                                              |                                (E28, E29 only)
                         training only: compared with the expert ratios
```
The ratio head predicts the vertical, horizontal and area cup-to-disc ratios. The expert ratios come
from the development masks and are only used as training targets, so at prediction time the model
sees the photo alone. Loss: glaucoma cross-entropy + 0.5 x Smooth L1 on the ratios (only photos with
masks count). Code: `src/glaucoma_project/family2_anatomy_guided/anatomy_cnn.py` and `anatomy_study.py`;
settings: `configs/anatomy_cnn.yaml`.

| Log ID | Her ID | Change | Compared with | Question |
|---|---|---|---|---|
| E24 | E0 | ResNet-18, photo only | | the reference |
| E25 | E1 | fine-tune only the last block | E24 | does freezing early blocks reduce overfitting? |
| E26 | E2 | EfficientNet-B0 | E24 | does another compact backbone help? |
| E27 | E3 | + ratio head while training | E24 | does learning the anatomy help? |
| E28 | E4 | + predicted ratios fed to the classifier | E27 | does using the predicted ratios help? |
| E29 | E5 | + stronger colour augmentation | E28 | does it help on new cameras? |

## Protocol (fixed before the runs)
- Common split: CHAKSU train (808 photos, 109 glaucoma) and validation (200, 28). No test photo is opened.
- Seeds 2440, 2441, 2442 for every experiment; no best seed is picked.
- ImageNet weights; batch 16; up to 25 epochs, the first 2 train only the heads; early stopping after
  6 epochs without a validation AUC gain; AdamW, learning rate 1e-4 (heads) and 1e-5 (backbone).
  Batch-norm statistics stay fixed.
- Each run keeps the epoch with the best validation AUC. Experiments are compared by the mean
  validation AUC of the three seeds. The cutoff is the best specificity with at least 90% validation sensitivity.
- The classifier heads of E24/E27 and the ratio heads of E27/E28 start from the same weights for each
  seed, so a pair differs only in what is being tested.

## Results

**Development (validation, mean of 3 seeds):**

| | Change | AUC mean ± SD | Mean AP |
|---|---|---:|---:|
| E24 | ResNet-18 reference | 0.816 ± 0.017 | 0.458 |
| E25 | last block only | 0.752 ± 0.019 | 0.343 |
| E26 | EfficientNet-B0 | **0.859 ± 0.006** | **0.515** |
| E27 | + ratio head | 0.816 ± 0.019 | 0.458 |
| E28 | + predicted-ratio fusion | 0.818 ± 0.020 | 0.446 |
| E29 | + stronger colour | 0.824 ± 0.014 | 0.466 |

**E30, grouped resplits.** EfficientNet against ResNet on 5 new grouped splits of the 1,008 development
photos (30 trainings). In each fold, "fit" photos train, "select" photos pick the epoch and cutoff,
and only then are the "held" photos scored. Three-seed ensembles per fold:
mean AUC 0.868 against 0.838, difference **+0.030 (95% interval +0.006 to +0.053)**. The rule set in
advance (difference above 0 and the interval above 0) is met. EfficientNet was higher in all 5 folds.

| Fold | fit (glaucoma) | select (glaucoma) | held (glaucoma) |
|---|---|---|---|
| 0 | 647 (93) | 160 (14) | 201 (30) |
| 1 | 647 (85) | 160 (24) | 201 (28) |
| 2 | 645 (89) | 161 (22) | 202 (26) |
| 3 | 646 (93) | 161 (22) | 201 (22) |
| 4 | 643 (86) | 162 (20) | 203 (31) |

**E31, test sets (three-seed ensembles, cutoffs from validation only):**

| | CHAKSU test (335, 51 glaucoma) | PAPILA (420, 87 glaucoma) |
|---|---:|---:|
| Baseline B, single ResNet (saved scores) | 0.792 | 0.736 |
| E24 ResNet-18 x 3 | 0.811 | 0.736 |
| E26 EfficientNet-B0 x 3 | 0.842 | 0.727 |
| EfficientNet minus ResNet ensemble | +0.031 (-0.012 to +0.072) | -0.009 (-0.086 to +0.064) |

## What it shows
- Learning the anatomy (E27 to E29) did not help the photo network on validation.
- EfficientNet helped during development, and the gain held up on grouped resplits (E30).
- On the test sets the gain is not shown, and on PAPILA EfficientNet is no better (E31). A better
  network on CHAKSU did not fix the drop on a new hospital.

## Limits
- E26 was chosen after seeing the validation results, so E30 is a check after selection, not independent proof.
- The test sets had been used by earlier experiments: E31 is exploratory.
- Some CHAKSU photos have no patient ID, so grouping covers known identities only.
- Validation has 28 glaucoma cases; differences of a few AUC points are within seed noise.

## Run it
On the cluster (job scripts in `hpc/`; each run writes to `runs/`):
```bash
sbatch hpc/anatomy_train.sbatch                                   # E24-E29: 18 trainings
python -m glaucoma_project.family2_anatomy_guided.anatomy_summary --runs runs/anatomy_cnn --out runs/anatomy_cnn_summary
python -m glaucoma_project.family1_image_classifier.grouped_cv prepare --study runs/grouped_cv
sbatch --export=ALL,STUDY=runs/grouped_cv hpc/grouped_cv.sbatch   # E30: 30 trainings
python -m glaucoma_project.family1_image_classifier.grouped_cv summarize --study runs/grouped_cv
python -m glaucoma_project.family1_image_classifier.ensemble_test prepare --out runs/ensemble_test \
    --runs runs/anatomy_cnn --selection runs.json --historical runs/image_model/resnet18
sbatch --export=ALL,OUT=runs/ensemble_test hpc/ensemble_test.sbatch   # E31
```
Saved results: `docs/anatomy_cnn_evidence/` (the tables behind every number above).

## Code history
The study first ran from its own folder (`hpc_experiments/`, Indira's commits on 14 and 15 November).
It was then moved into `src/` and simplified to use the shared code. On the same real photos, with
a fixed seed on the CPU, the old and new code give identical weights, predictions, cutoffs and folds.
