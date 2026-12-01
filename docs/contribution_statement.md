# Contribution statement

What each member built and wrote, checked by each member against their own commits and the
experiment log. Section numbers refer to the final report (`report/main.pdf`).

| Member | Technical work | Report sections |
|---|---|---|
| Yomna Elnikety | Data pipeline: dataset inventory, preparation and the frozen split (`scripts/prepare_data.py`, `inventory.py`, `preparation.py`, `splitting.py`); near-duplicate detection; patient linkage for the CHAKSU Bosch test release; mask quality review; unit tests for masks, measurements and the split; the data documentation. | 3 Data and Cohort; the data-related limits in 7 Discussion |
| Indira Duisembayeva | photo_baseline (ResNet-18 training, held-out evaluation, uncertainty and limits); the photo-model study (six variants, efficientnet_resplit, efficientnet_test) and its cluster jobs; code review and merges. | 4.2 Baseline 2: photo_baseline; the photo-model study in 4.4 and its results in 6.1; Appendix B, Table 5 |
| Md Aman Khan | Dataset checks; measurement_baseline (U-Net, measurements, classifier, freezing and one-shot evaluation); the common split; ratio_inputs, score_blend and the seven shift studies including robust_segmentation; cluster setup; repository restructuring, demo commands and the trust analysis. | 4.1 Baseline 1: measurement_baseline; 4.3 Main method; 5 Experimental Design; 6 Results (main comparison, outlines, seed check, failures and trust); Figures 1 to 4; Appendix A |

The Abstract, 1 Introduction, 2 Related Work, 7 Discussion and 8 Conclusion were written by all
three members together.

## Confirmed by

- Yomna Elnikety, 29 November 2026
- Indira Duisembayeva, 29 November 2026
- Md Aman Khan, 29 November 2026
