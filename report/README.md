# Final report

`main.tex` is the report source (LNCS / MICCAI template, `llncs.cls` and `splncs04.bst`, both
unchanged). `main.pdf` is the compiled copy. The main text is 10 pages; references and appendices
follow.

## Build

    tectonic main.tex

Overleaf works too: upload the folder and compile `main.tex` with pdfLaTeX or XeLaTeX.

## Figures

- Fig. 1 (`figures/overview.tex`) is drawn in TikZ. It uses no patient photo.
- Fig. 2 and 3 (`figures/paired_differences.pdf`, `figures/trust.pdf`) come from
  `python report/make_figures.py`, run from the repository root after `make weights`. The script
  reads the saved records in `docs/records/` and runs no model.

## Evidence

Every number in the report comes from `docs/records/` (see `docs/results.md`).

## Before submission

Search `main.tex` for `TO DO`:
- each member checks and signs the contribution statement (Appendix A),
- each student writes their own AI-use log (Appendix B),
- the team reads every reference and confirms it says what the text claims.
