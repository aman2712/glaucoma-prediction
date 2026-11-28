# Model card: robust_segmentation

The main model of this project, as frozen in
[`docs/records/frozen/robust_segmentation.json`](docs/records/frozen/robust_segmentation.json).
Full results are in [`docs/results.md`](docs/results.md).

## What it does

It takes one fundus photo and gives a glaucoma score between 0 and 1. A U-Net (ResNet-34
encoder) outlines the optic disc and the cup at 512 px. From the outlines it measures three
cup-to-disc ratios (vertical, horizontal, area), and a logistic regression turns them into the
score. A photo at or above 0.426 is flagged as a glaucoma suspect.

What makes it "robust": the U-Net was trained on randomly zoomed and recoloured photos, so it
copes better with a camera it hasn't seen. At test time it also re-estimates its batch-norm
statistics on the new photos, without their labels. That second step made no measurable
difference; the training changes did the work.

## Intended use

Research on glaucoma prescreening: sorting photos so the ones that look most like glaucoma reach
an eye doctor first. It is not a diagnostic device, and it hasn't been tested on people outside
these two datasets.

Don't use it to clear anyone without a doctor's review. Don't read the score as a probability.
Don't use the 0.426 threshold on a new camera or hospital without setting a new one on that
site's own labelled data.

## Training data

CHAKSU (India; Remidio, Bosch and Forus cameras). The U-Net learned from the expert outlines of
CHAKSU's training photos; the classifier and its threshold were fitted on CHAKSU's development
photos (training and validation). All photos of a known patient stay on one side of the split
([`splits/all.csv`](splits/all.csv)). PAPILA was never used for training or for choosing any
setting.

## Results

Each test set was scored once, after the model was frozen. Brackets are 95% intervals from
resampling patient groups.

| | CHAKSU test (326 photos, 50 glaucoma) | PAPILA, new hospital (418, 85) |
|---|---:|---:|
| AUC | 0.932 [0.892, 0.968] | 0.823 [0.766, 0.873] |
| Sensitivity at 0.426 | 0.86 (7 missed) | 0.51 (42 missed) |
| Specificity at 0.426 | 0.86 (38 false alarms) | 0.98 (8 false alarms) |
| Disc / cup Dice | 0.97 / 0.91 | 0.93 / 0.53 |

AUC is the chance that a random glaucoma eye gets a higher score than a random healthy one.

## Did the fix for the new hospital help?

Yes on PAPILA, at no clear cost on CHAKSU. Compared with the same pipeline without the robust
training (measurement_baseline):

| | measurement_baseline | robust_segmentation | Difference |
|---|---:|---:|---:|
| CHAKSU test AUC | 0.943 | 0.932 | -0.011 [-0.040, +0.015] |
| PAPILA AUC | 0.731 | 0.823 | +0.092 [+0.036, +0.151] |

The fix was chosen before any test run, by a check on CHAKSU's Bosch and Forus development
photos standing in for a new camera. Three other fixes failed that check and were never tested.
PAPILA had been scored by earlier studies, though, so treat the gain as exploratory until new
data confirms it.

After the result was known, we retrained the same recipe with four more seeds. Each one beat
measurement_baseline on PAPILA, but the average gain over all five is +0.066, so the frozen
run's +0.092 is the high end.

## Calibration

The score ranks photos usefully, but it is not the chance of glaucoma. On CHAKSU it overstates the
risk (the average score is 0.24 against 15% with glaucoma). On PAPILA it understates it (0.13
against 20%).

## Known failures

- It catches only half of PAPILA's glaucoma at the threshold set on CHAKSU. Scores shift down at
  the new hospital, so the ranking holds but the cut-off falls in the wrong place.
- It misses glaucoma that doesn't show as a large cup. The PAPILA glaucoma eyes it misses have
  small cups even in the experts' outlines (median vertical ratio 0.38, against 0.65 for the ones
  it catches). PAPILA's diagnosis also uses eye pressure and visual-field tests, which a photo
  can't show. `make failure_case` shows the worst example.
- It draws PAPILA's cups larger than PAPILA's experts do, the way CHAKSU's experts draw them.
- We can only judge it on two cameras, Remidio (AUC 0.93) and Topcon (0.82). The Bosch and Forus
  test photos include 1 and 2 glaucoma eyes, too few to say anything.

## Limits

- One frozen network (seed 2440). We retrained the recipe afterwards with four more seeds: the
  PAPILA gain held every time but averaged +0.066, not +0.092 (`docs/records/seed_check/`). The
  intervals cover which test photos were sampled, not retraining.
- Two hospitals, and only 50 and 85 glaucoma eyes in the test sets.
- CHAKSU's label is an expert opinion that follows the cup size; PAPILA's is a clinical
  diagnosis. Part of the drop on PAPILA comes from that difference, not from the camera.
- Patient IDs are missing for most CHAKSU photos, so a repeat patient could sit on both sides of
  the split.
- Clinical use would need tests on more hospitals and cameras, a threshold set at each new site,
  and a prospective study on real screening patients.

## Reproduce

`make robust_segmentation` downloads the frozen files and re-scores both test sets. `make predict
CASE=<image_id>` scores one photo, and `make failure_case` runs the worst miss.
