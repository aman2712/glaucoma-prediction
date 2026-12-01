# Data

We use two public datasets of fundus photos. CHAKSU is for building the models and for a first
test. PAPILA, from another country, camera and hospital, is the second test, and no model ever
trains on it. The datasets are not in this repository: you
download them yourself. The only photographs here are four cropped PAPILA eyes in a figure of the
report.

## The two datasets

**CHAKSU** (Kumar et al., 2023, *Scientific Data* 10:70). 1,345 photos from Kasturba Medical
College in Manipal, India, taken with three cameras. The publishers split it into a train release
(1,009 photos) and a test release (336). Five experts outlined the optic disc and cup on every
photo and voted on whether it looks like glaucoma.

| Camera | Train release | Test release |
|---|---:|---:|
| Remidio | 810 | 264 |
| Bosch | 104 | 41 |
| Forus | 95 | 31 |

The label is the majority of the five votes: "glaucoma suspect" or "normal". It is an expert
opinion about the photo, not a confirmed diagnosis. As outlines we use the STAPLE combination of
the five experts, because the paper reports that it agrees best with each expert.

**PAPILA** (Kovalyk et al., 2022, *Scientific Data* 9:291). 488 photos of both eyes of 244
patients at a hospital in Murcia, Spain, all taken with one Topcon camera. Each eye has a clinical
diagnosis (healthy 333, glaucoma 87, suspect 68) and outlines from two experts; we use expert 1.
The 68 suspect eyes are left out of classification, as the dataset's own authors did, which
leaves 420 photos.

Both counts match the papers exactly, which was our first check that the photos and labels were
read correctly.

## How the photos are prepared

`python scripts/prepare_data.py` runs three steps (settings in `configs/data_preparation.json`,
output in `runs/prep/`):

1. **inventory** lists every photo with its label and outlines.
2. **prepare** pads each photo to a square with black borders and resizes it to 224 px (for the
   photo models) and 512 px (for segmentation). It turns the outlines into masks, measures the
   expert cup-to-disc ratios and flags anything a person should look at. 33 photos have an expert
   mask that can't be used (empty, or a cup that goes outside the disc). They are kept for
   classification and left out of segmentation.
3. **split** groups related photos and makes the split.

The real data turned up two surprises. Some CHAKSU test tables call the label column
"Glaucoma Decision" instead of "Majority Decision"; we accept both and still check the value
against the five votes. And the Bosch label table lists all 145 Bosch photos in both releases, so
we only keep the rows whose photo is actually in that release.

## The split

| Split | Source | Photos for classification | Glaucoma |
|---|---|---:|---:|
| train | CHAKSU train release | 808 | 109 |
| validation | CHAKSU train release | 200 | 28 |
| in_domain_test | CHAKSU test release | 335 | 51 |
| external_test | PAPILA | 420 | 87 |

The split every model uses is [`splits/all.csv`](../splits/all.csv). It is the data pipeline's
split plus one extra precaution for possible repeat patients (below), which moved four photos:
two were left out and two went from validation to train ([`splits/changes.csv`](../splits/changes.csv)).
`make check_split` checks that your prepared data gives exactly this split.

Some groups are very small. The Bosch part of the CHAKSU test set has 1 glaucoma photo, so we make
no claims per camera.

## Duplicates

Seven pairs of CHAKSU photos have identical pixels, all from the Bosch camera and none across the
two releases. The split keeps each pair together.

Finding near-duplicates was harder. Our first attempt compared a small fingerprint of each whole
photo and flagged 50,333 pairs, because every fundus photo has the same round black border. We
then fingerprinted only the centre of each photo, used a finer fingerprint and only compared photos
from the same camera. That left 26 possible pairs, all Remidio. A person looked at each pair and
all 26 were different photos.

## Which photos belong to the same patient

PAPILA names every photo after its patient, so both eyes of a patient always stay in one split.

CHAKSU gives no patient IDs. We checked its README, its paper and the file names. Only the Bosch
test release has usable names (`P11_Image1`, `P11_Image2`), and looking at the photos confirmed that
the number is the patient. These 41 photos are grouped in
[`splits/patient_groups.csv`](../splits/patient_groups.csv). For the other 1,304 CHAKSU photos there
is no way to tell, so the split is marked provisional. As an extra precaution, Bosch photos that
share a `P` number across releases are kept together or left out.

This can only make CHAKSU results look a little better than they are. It can't affect PAPILA, where
patients are known.

## Things to keep in mind

- CHAKSU's label follows the cup-to-disc ratio closely, so CHAKSU flatters any method built on that
  ratio. PAPILA's label is a clinical diagnosis made with pressure, visual-field and other tests.
- All PAPILA photos come from one camera that CHAKSU doesn't have, so a model could pick up camera
  differences rather than disease.
- Neither dataset says how advanced each glaucoma case is, so we can't tell how well early cases are
  caught.
- Both come from eye clinics, where glaucoma is far more common than in the people a screening tool
  would see.

## Rebuild it

Put the downloads in `data/raw/`, then:

```bash
python scripts/prepare_data.py inventory
python scripts/prepare_data.py prepare
python scripts/prepare_data.py split --patient-groups splits/patient_groups.csv \
    --allow-provisional --limitation-note "..."
```

Before `split`, copy the two reviewed files from
[`records/data_preparation/`](records/data_preparation/) into `runs/prep/`. The exact note is in
`split_summary.json` in the same folder, along with the counts and file hashes of the run we used.
