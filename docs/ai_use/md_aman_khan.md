# AI-use log: Md Aman Khan

**Placeholder.** Complete with the earlier entries (proposal, baselines, studies) and check every
row. The entries below are a first draft.

Fields from the course brief (§10.1): tool/model, date/stage, purpose, what was used, what I did
with it, and how I checked it.

| Tool | Date, stage | Purpose | What was used | What I did with it | How I checked it |
|---|---|---|---|---|---|
| Claude Code | 28 Nov, repository clean-up | Make the code consistent and readable | Refactoring of the data pipeline and dataset checks, file moves, plain-language docs | Reviewed each change and kept or rejected it | Old and new code run side by side on the real data with byte-identical outputs; 213 unit tests pass |
| Claude Code | 28 Nov, trust analysis and demo | Error analysis and a one-command demo | Code for the trust tables, the single-case and failure-case commands, the model-weights release | Chose the analyses and read the code | Per-photo scores match the frozen run exactly; fresh-clone test; unit tests |
| Claude Code | 28 Nov, seed check | Test whether the main gain depends on one seed | A driver script and cluster job calling the unchanged training code with seeds 2441 to 2444 | Decided to run it and reviewed the results | Same code and settings as the frozen run; split hash checked on the cluster |
| Claude Code | 28 Nov, final report | Restructure the team draft | Rewritten sections, Fig. 1 to 3, new references | *TO DO: what I changed or rejected* | Every number against `docs/records/`; *TO DO: each new reference read and checked* |
| *TO DO* | *earlier entries* | | | | |
