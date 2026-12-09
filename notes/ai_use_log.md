# AI use log

| Date | Person | Tool | What it was used for | Files |
|---|---|---|---|---|
| 2026-11-18 | Christy | Claude (Cowork) | Created the repository structure, README, .gitignore, requirements.txt | all initial files |
| 2026-11-19 | Christy | Claude (Cowork) | Wrote and ran the data exploration notebook; I reviewed the outputs and findings | notebooks/01_eda.ipynb, results/figures/ |
| 2026-11-19 | Christy | Claude (Cowork) | Wrote the train/validation split script; I reviewed and ran it | src/split.py, splits/ |
| 2026-11-20 | Christy | Claude (Cowork) | Wrote and ran shared data/scoring helpers and the three brief baselines; I reviewed the code and results | src/data.py, src/baselines.py |
| 2026-11-20 | Christy | Claude (Cowork) | Wrote and ran the history features and the LightGBM model; I reviewed the code and results | src/features.py, src/lgbm.py |
| 2026-11-23 | Christy | Claude (Cowork) | Ran the LightGBM feature ablations and seed noise check, added a --seed option; I reviewed the results | src/lgbm.py, results/results.csv |
| 2026-11-23 | Rui Gao | Claude Code | Wrote the deep-model data cache, GRU/Transformer training script, tuning driver and Slurm scripts; I review the code and results | src/deep_data.py, src/deep.py, src/tune.py, slurm/ |
| 2026-11-24 | Rui Gao | Claude Code | Wrote stage-2 runner, ablation runner and ensemble/blend script; I review the code and results | src/stage2.py, src/ablate.py, src/blend.py, slurm/ |
| 2026-11-27 | Kutbol Almanov (Part C) | OpenAI Codex | Implemented and executed validation error analysis and an event-only GRU study, compared sampled and real suffixes, checked repeatability, and drafted the report, slides, reproduction instructions and oral notes from team records and measured outputs. | src/error_analysis.py, src/generation.py, results/part_c/, report/, README.md, requirements.txt, notes/ |
| 2026-12-09 | Ziyue Zhang | Claude (Cowork) | Wrote the script that draws part A's slide figures from the data, results.csv and saved predictions; I checked the numbers against our results | report/make_slide_figures.py, results/figures/slides/ |
| 2026-12-09 | Rui Gao | Claude Code | Drafted the LaTeX report from the team logs, code and the earlier report; wrote the figure script and the paired-bootstrap and calibration analysis on saved validation predictions; added training-decision notes. | report/eventflow_report.tex, report/eventflow_report.pdf, report/make_figures.py, report/figures/, notes/oral_prep.md |
