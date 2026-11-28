# Data preparation

This folder turns the raw CHAKSU and PAPILA downloads into resized photos, masks and the
fixed split every model uses. CHAKSU (Kumar et al., 2023) is for development and the
in-domain test. PAPILA (Kovalyk et al., 2022) is the external test.

[data_preprocessing.md](data_preprocessing.md) explains every choice, the problems we found
in the real data and why the split is still marked provisional.

## The four splits

| Split | Source | Photos for classification | When it may be used |
|---|---|---|---|
| `train` | CHAKSU train release | 807 | Any time while building models |
| `validation` | CHAKSU train release | 202 | Any time while building models |
| `in_domain_test` | CHAKSU test release | 336 | Only once the model and its settings are final |
| `external_test` | PAPILA | 420 | Only once the model and its threshold are final |

There are 1,833 photos in all: 1,009 CHAKSU train, 336 CHAKSU test and 488 PAPILA. The
68 PAPILA photos labelled "suspicious" are kept out of classification.

## Files

| File | What it does |
|---|---|
| `prepare_data.py` | The command you run, with the three steps below |
| `inventory.py` | Step 1: lists every photo with its label and expert outlines |
| `preparation.py` | Step 2: resizes photos and masks, measures the outlines, flags problems |
| `splitting.py` | Step 3: groups related photos and makes the split |
| `pipeline_files.py` | Reading and writing the CSV, JSON and config files |
| `load_images.py` | A small loader for the prepared classification photos |
| `check_chaksu.py`, `check_papila.py` | Read-only checks of the downloaded ZIP files |
| `dev/` | One-off helpers we used for the manual reviews |
| `patient_groups.csv` | The CHAKSU patients we could identify (Bosch test release only) |

## Run it

Download the datasets yourself (they are not in this repository) and set the three folders
in `config.json`. Paths in it are relative to the config file. Then:

```bash
python prepare_data.py inventory --out artifacts
python prepare_data.py prepare --out artifacts
python prepare_data.py split --out artifacts --patient-groups patient_groups.csv \
    --allow-provisional --limitation-note "..."
```

Between `prepare` and `split`, a person goes through two files:

- `near_duplicate_review.csv`: pairs of photos that might be the same picture. Set each
  `decision` to `duplicate` or `not_duplicate`. `dev/recompute_duplicates.py` makes a stricter
  list than `prepare` does, and `dev/make_review_folders.py` puts each pair in a folder to compare.
- `quality_review.csv`: photos whose masks look wrong, plus a few normal ones per camera.

We only know which CHAKSU photos belong to the same patient for the Bosch test release, so
the split needs `--allow-provisional` and a note saying so. The note we used is in
`../docs/pipeline_evidence/split_summary.json`.

## How `split` stops leaks

- Photos with the same patient, identical pixels or a confirmed duplicate are grouped and
  always go to the same split.
- A group found in both CHAKSU releases is left out of both (`quarantine_release_overlap`).
  A CHAKSU photo that matches a PAPILA photo is left out of CHAKSU (`quarantine_external_overlap`).
  Both counts are 0 in the real data.
- `split` stops if the in-domain test would end up with only one label.
- `split` refuses to write over a split that already exists.

## Tests

```bash
python -m unittest discover -s tests
```

The 11 tests use made-up data, so no dataset is needed.
