# EventFlow
AI2210 Deep Learning & Neural Networks • Rui Gao, Kutbol Almanov and Ziyue Zhang

Predict a probability distribution over 14 next-event classes for each system. The shared validation set contains 1,300 systems. The common test set contains 900. Lower multiclass Log Loss is better.

[Final report](report/eventflow_report.pdf) · [Presentation](report/presentation.pdf) · [Oral exam notes](notes/oral_prep.md) · [AI-use disclosure](notes/ai_use_log.md)

**Final report:** `report/eventflow_report.pdf` (source `report/eventflow_report.tex`, figures rebuilt by `report/make_figures.py`). `report/report.md` and `report/report.pdf` are an earlier draft.

## Results

| Model | Validation | Test |
| --- | ---: | ---: |
| Uniform | 2.6391 | — |
| Previous-event transition table | 1.7566 | — |
| Current-row logistic regression | 1.7086 | — |
| LightGBM, seed 42 / three-seed probability average | 1.4968 / 1.4893 | — |
| GRU, nine runs averaged | 1.3946 | 1.4496 |
| Transformer, nine runs averaged | 1.3914 | 1.4341 |
| GRU + Transformer, 18 runs averaged | **1.3883** | **1.4356** |

The mean *individual-run loss* of the best three-seed configuration is about 1.405 for both deep families. The table compares like-for-like *probability averages*. Dashes mean no measured team test score was recorded for that row. Part B scored test predictions after model selection. Use validation for development.

Final probabilities are in `results/preds/ensemble_gru_tr_test.npy`, shape (900, 14), rows in sorted test sequence ID order, columns in `src/data.py::CLASSES`. Deep training used the 5,200-system pool, including 520 internal stopping systems. There was no supervised refit on the 1,300 validation systems.

## Run Part C

Place the course CSVs in `data/` as described in [data/README.md](data/README.md). For Part C alone, only `eventflow_train.csv` is needed. Run from the repository root.

```bash
python -m pip install -r requirements.txt
python src/error_analysis.py
python src/generation.py
python report/render.py
```

Error analysis reads the committed 18-run validation probabilities and the split in its original row order. It checks the matrix and logged loss, then writes class scores, repeat/change scores, a confusion matrix, five high-loss cases and a system-bootstrap interval to [results/part_c](results/part_c).

The event-only generator trains from scratch with the existing GRU architecture. Five 30-step samples per validation prefix are compared with real and within-suffix shuffled continuations. Details, full examples, and all diagnostics are in [generation.json](results/part_c/generation.json). The complete integer arrays, class labels and sequence IDs are written to `cache/part_c_rollouts.npz`. Reference CPU run: PyTorch 2.14.0, NumPy 2.5.2, four threads. Fixed seeds reproduced the same archive in two independent runs here. Software and platform differences can affect sampled paths. The PDF renderer typesets the editable Markdown containing the reported run.

## Reproduce the predictive experiments

[Part B's handoff](notes/part_B_handoff.md) documents the deep tuning and Slurm jobs. The cluster used Python 3.12 and the CUDA 12.8 PyTorch wheel (`pip install torch --index-url https://download.pytorch.org/whl/cu128` in a fresh cluster environment). Check GPU availability with `python -c "import torch; print(torch.cuda.is_available())"`. The Part C scripts run on CPU.

```bash
python src/split.py
python src/baselines.py
python src/lgbm.py
for seed in 42 1 2; do
  python src/lgbm.py --lr 0.03 --leaves 15 --min_leaf 200 --seed "$seed"
done
for group in telemetry sensors timing recency counts last_events missing context; do
  python src/lgbm.py --lr 0.03 --leaves 15 --min_leaf 200 --drop "$group"
done
python src/deep_data.py
python src/deep.py --check
python src/stage2.py
for seed in 0 1 2; do python src/ablate.py --seed "$seed"; done
python src/blend.py
python src/stage2.py --final
python src/test_ensemble.py
```

Stage 2 uses the committed search rankings. To repeat the base searches separately, use the commands in the handoff. For the data exploration, run `notebooks/01_eda.ipynb`. Training scripts may append rows to `results/results.csv`, so use a fresh checkout for an independent reproduction. `python src/stage2.py --ckpt` rebuilds the seed-0 weights locally under `results/ckpt/`. The saved validation predictions and checkpoint scripts are tracked, while the weight files were absent at the Part C base commit.

## Experiment records

[Predictive experiment log](results/results.csv) · [Tuning trials](results/tuning) · [Validation and generation analyses](results/part_c) · [Editable report and slide sources](report)
