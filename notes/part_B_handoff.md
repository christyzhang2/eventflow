# Part B (GRU + Transformer): handoff and reproduction

For whoever writes the README, the report and the generation study. Numbers are validation Log Loss on the shared split unless stated.

## Final numbers (part B)
| Model | Val Log Loss |
|---|---|
| GRU, tuned, one run (mean of 3 seeds, best config) | 1.405 |
| Transformer (RoPE), tuned, one run (mean of 3 seeds, best config) | 1.405 |
| GRU + Transformer, 18 runs averaged (6 configs x 3 seeds) | **1.3883** |
| LightGBM (A), 3 seeds averaged / single seed | 1.489 / 1.497 |

Test Log Loss (scored once): GRU (9 runs) 1.4496, Transformer (9 runs) 1.4341, ensemble (18 runs) 1.4356. Best single family on test is the Transformer; the ensemble does not beat it there (difference 0.0015, noise).

Averaging in LightGBM does not help (cross-fitted weight 0). Test predictions: `results/preds/ensemble_gru_tr_test.npy` (900 x 14, rows = sorted test sequence_id, columns = `data.CLASSES`). They were produced WITHOUT reading the test labels. The test set was then scored ONCE (2026-11-24, `python src/test_ensemble.py --score`, logged in `results/results.csv`): **GRU 1.4496, Transformer 1.4341, GRU + Transformer 1.4356** (test Log Loss). Test is about 0.047 worse than validation for every model (validation 1.3883 for the ensemble); this is the test set being harder or differently cut, not leakage in validation, but nothing was retuned on it and nothing should be. Do not re-score the test set to pick between variants. LightGBM's test score is A's to report.

## Best configurations (random search, results/tuning/*.csv)
- GRU (trial 39): d_model 64, 2 layers, dropout 0.003, lr 0.0018, weight decay 0.09, batch 32.
- Transformer (trial 43): d_model 256, 3 layers, 8 heads, RoPE, attention window 32, dropout 0.301, lr 0.0025, weight decay 0.009, batch 16.
- Both: inputs `sev,gap,sens,miss,ctx` (+ event type), AdamW, cosine schedule, 60 epochs max, early stopping (patience 8) on 10% held-out training sequences.

## Using our code (for the generation study)
- `src/deep.py` has `make_model`, `Tensors` (padded tensors on the GPU), `train`, `predict_prefixes` and `heldout_nll`. Models output next-event logits at EVERY position; a rollout needs the logits at the last observed position.
- `--inputs ""` gives an event-type-only model, which already scores 1.43 (better than LightGBM). Gaps and sensors are inputs, not outputs: a model that generates time gaps needs an extra output head, and sensors are unavailable after the first generated step (project PDF section 4.4 allows a reduced event/time model).
- Saved models: `results/ckpt/ckpt_gru.pt` and `results/ckpt/ckpt_transformer.pt` (best configs, seed 0, trained on the 5,200 train-split sequences; validation 1.4002 and 1.4008). They are committed (10 MB); to regenerate: `sbatch --partition=gpu slurm/save_models.sbatch` (about 3 min). Load with:
  ```python
  import sys; sys.path.insert(0, "src"); import deep; from deep_data import load_cache
  model, a = deep.load_model("results/ckpt/ckpt_transformer.pt")        # eval mode, on deep.DEV
  D = deep.Tensors(load_cache(), "train", a.inputs)                     # padded tensors on deep.DEV
  p = deep.predict_prefixes(model, D, idx, prefix_len)                  # probs [n, 14] for the event after the first prefix_len events
  # a rollout: build the batch with D.get(idx, T, prefix=...), append the sampled event (and a gap/sensor guess, or use an
  # event-only model) and call model(batch) -> logits [B, T, 14]; take the position of the last observed event.
  ```

- Findings that matter for generation: only the last ~16 events matter (attention window 8 hurts by 0.042; 16, 32, 64 and unlimited are equal); RoPE is clearly the best positional encoding.

## Files
`src/deep_data.py` (cache), `src/deep.py` (models, training), `src/tune.py` (stage 1), `src/stage2.py` (stage 2 and `--final`), `src/ablate.py`, `src/blend.py`, `src/test_ensemble.py`; Slurm scripts in `slurm/`; tuning logs in `results/tuning/`; every scored run in `results/results.csv` (person "Rui Gao"); predictions in `results/preds/` (`*_val.npy`, `final_*_test.npy`).

## Reproduction (from the repository root, GPU node)
Environment: Python 3.12 venv, `pip install numpy pandas scikit-learn lightgbm matplotlib`, and torch built for the cluster driver: `pip install torch --index-url https://download.pytorch.org/whl/cu128` (the default torch wheel needs CUDA 13 and silently falls back to CPU on this cluster).
```bash
python src/deep_data.py                                  # build cache/deep_data.npz (about a minute)
python src/deep.py --check                               # causality tests, no training
python src/tune.py --model gru --name gru_base --trials 60                       # stage 1 (also tr_base, gru_rec, tr_rec: see slurm/tune.sbatch calls)
python src/tune.py --model transformer --name tr_base --trials 60
python src/stage2.py                                     # top 3 configs x 3 seeds, logs to results/results.csv
python src/ablate.py --seed 0                            # also seeds 1 and 2 (slurm/ablate.sbatch runs all three)
python src/blend.py --log                                # seed averaging and the LightGBM blend test
python src/stage2.py --final && python src/test_ensemble.py   # test probabilities
```
Run times on one RTX 5000 Ada: one GRU run about 1 minute, one Transformer run 1-2 minutes, a 60-trial search 30-60 minutes. Slurm: `slurm/*.sbatch` (use `--partition=gpu` if `ws-ia` hits the per-user job limit).
