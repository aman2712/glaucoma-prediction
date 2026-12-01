# Final report

`main.tex` is the report source (LNCS / MICCAI template, `llncs.cls` and `splncs04.bst`, both
unchanged). `main.pdf` is the compiled copy. The main text is 10 pages; references and appendices
follow.

## Build

    tectonic main.tex

Overleaf works too: upload the folder and compile `main.tex` with pdfLaTeX or XeLaTeX.

## Figures

- Fig. 1 (`figures/overview.tex`) is drawn in TikZ. It uses no patient photo.
- Fig. 2 (`figures/qualitative_cases.png`) shows four cropped PAPILA eyes with the expert's and
  the networks' outlines, each picked by a fixed rule. `make case_figure` redraws it; it needs the
  prepared data. Photos from PAPILA (GPL 3.0+; Kovalyk et al., 2022).
- Fig. 3 and 4 (`figures/trust.pdf`, `figures/paired_differences.pdf`) come from
  `python report/make_figures.py`, run from the repository root after `make weights`. The script
  reads the saved records in `docs/records/` and runs no model.

## Evidence

Every number in the report comes from `docs/records/` (see `docs/results.md`).

## Before submission

The team reads every reference and confirms it says what the text claims.
