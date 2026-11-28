# Contribution statement

What each member built, checked by each member against their own commits and the experiment log.

| Member | Technical work |
|---|---|
| Yomna Elnikety | Data pipeline: dataset inventory, preparation and the frozen split (`scripts/prepare_data.py`, `inventory.py`, `preparation.py`, `splitting.py`); near-duplicate detection; patient linkage for the CHAKSU Bosch test release; mask quality review; unit tests for masks, measurements and the split; the data documentation. |
| Indira Duisembayeva | photo_baseline (ResNet-18 training, held-out evaluation, uncertainty and limits); the photo-model study (six variants, efficientnet_resplit, efficientnet_test) and its cluster jobs; code review and merges. |
| Md Aman Khan | Dataset checks; measurement_baseline (U-Net, measurements, classifier, freezing and one-shot evaluation); the common split; ratio_inputs, score_blend and the seven shift studies including robust_segmentation; cluster setup; repository restructuring, demo commands and the trust analysis. |

## Confirmed by

- Yomna Elnikety, 29 November 2026
- Indira Duisembayeva, 29 November 2026
- Md Aman Khan, 29 November 2026
