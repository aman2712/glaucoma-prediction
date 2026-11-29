# AI-use log: Md Aman Khan

**Student ID:** 25011138  
**Project:** Glaucoma Prescreening - ENG 2440  
**Tools used:** Claude (Claude Code)

This log covers my own use of AI tools during the project, traced from my Claude Code session
history. I remain responsible for the code, text, figures and claims I submit.

Fields: tool/model, stage, purpose, what was used, what I did with it, and how I checked it.

| Tool | Stage | Purpose | What was used | What I did with it | How I checked it |
|---|---|---|---|---|---|
| Claude Code | First pipeline | Understand and debug the first version of measurement_baseline: the dataset checks, the U-Net, the cup-to-disc ratios and the classifier | Explanations, debugging help and code suggestions | Wrote and ran the pipeline myself, kept only the suggestions I understood and tested | Dataset counts matched both dataset papers; pre-test audit before any test run; model frozen before scoring the test sets |
| Claude Code | Common split and project structure | Port the photo baseline into the main package, re-run measurement_baseline on the common split, plan ratio_inputs | Code for the port and the re-run, explanations of results, a draft of the ratio_inputs design and cluster job scripts | Decided the design with the team, fixed it in the experiment log before any run, reviewed the code | Port checked against the original code side by side (port_check); split checked photo by photo (split_check); unit tests |
| Claude Code | Fusion and shift studies | Run score_blend and the seven shift studies on the university cluster | A literature search for ideas, study code, cluster jobs, summaries of results | Chose the studies and their order, wrote each hypothesis and rule into the log before running, reviewed every result | Development checks before any test, frozen records with file hashes, test sets scored once, paired bootstrap |
| Claude Code | Repository restructuring | Organise the code into three experiment families and simplify it; rewrite the docs in plain language | Refactored code, moved files, rewritten README and docs | Reviewed each change and kept or rejected it | Old and new code give identical outputs on the real data; four studies re-run and matched their saved results; 213 unit tests |
| Claude Code | Trust analysis, demo and seed check | Error and calibration analysis, one-command demo, model-weights release, four extra training seeds | Analysis code, demo commands, a driver script and cluster job for the seeds | Chose the analyses, decided to run the seed check, reviewed the results | Per-photo scores match the frozen run exactly; fresh-clone test; same code, settings and split hash as the frozen run |

## Verification and responsibility

I reviewed every AI suggestion before using it, and no number in the project comes from the
tool: each one comes from a saved run in `docs/records/`. I remain responsible for all submitted
work.

**Md Aman Khan - 25011138**
