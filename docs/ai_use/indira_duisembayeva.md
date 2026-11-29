# AI-use log: Indira Duisembayeva

**Student ID:** 25011125 
**Project:** Anatomy-Informed Glaucoma Prescreening — ENG 2440  
**Tools used:** OpenAI Codex

I declare that OpenAI Codex was used for learning purposes, experiment design discussions, code editing, HPC troubleshooting, analysis of saved outputs, writing and logging the results. Its contribution included initial improvements of parts of my CNN training and evaluation pipeline. The numerical results below come from recorded model runs. 

| Tool | Stage, Date | My task | What I did | How Codex supported me | How I checked the result |
|---|---|---|---|---|---|
| OpenAI Codex | Project planning and baseline run, 6 Oct | Photo-only baseline| Set up and ran the baseline on the lab cluster with Slurm. | Helped with environment setup, examination of checkpoints and validation history| The run saved the configuration, epoch-8 checkpoint and validation cutoff. |
| OpenAI Codex | Baseline Evaluation, 6-9 Oct | Frozen evaluation and Week 8 write-up | Kept the split and validation cutoff fixed. Ran evaluation on held-out CHAKSU and PAPILA. | Drafted tables and interpretation text, proposed limitations and error examples. | Job 219927 confirmed the manifest checksum matched and no training ran. PAPILA counts at the cutoff were 52 TP, 35 FN, 81 FP and 252 TN. See commits 0f74810 and 4d02f19. |
| OpenAI Codex | Pipeline development, 14 Nov | Controlled CNN study | Chose six matched experiments and caught the missing fusion seeds.| Generated first-draft code and tests. | Three seeds per configuration in the experiment log; |
| OpenAI Codex | Improvement experiments, 15-19 Nov | Checking whether EfficientNet's gain depended on one split | After EfficientNet led on the original validation set, I decided to test it on a new development split. I treated it as a follow-up to selection, not as a result on its own. | Enhanced cross-validation code and helped interpret results. | 30 fits; AUROC 0.868 vs 0.838 |
| OpenAI Codex | Evaluation, 20 Nov | Test evaluation of the ensembles | Evaluated both ensembles with fixed cutoffs and kept the negative finding. | Cleaned inference and comparison code, made tables and plots. | Differences +0.031 and −0.009, both including zero; |
| OpenAI Codex | Final package preperation, 28-29 Nov | Packaging my experiments | Decided the structure and checked claims against the repository. | Helped with the rebase and report draft. | I compared the draft with the cleaned repository and found a mix-up: robust segmentation (X5) is the main method, and X7 is the follow-up blend. I corrected it. |

## Verification and responsibility

I report that AI suggestions were reviewed and verified before implementation. I remain responsible for all submitted work. This log records my own use of AI to prepare shared materials; it does not assign me ownership of every team experiment described in them.
