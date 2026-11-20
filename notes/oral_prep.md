# Oral exam prep notes

After each task: what we built, the result, why we did it this way, and what didn't work.

## 2026-11-19 – Data exploration (notebooks/01_eda.ipynb)

- 6,500 train histories (120–250 events), 900 test prefixes (90–220). 14 classes; RECOVERY is 27%, CONTROL_ALERT 1%.
- `subsystem` is fully determined by event type → redundant.
- Last event is very predictive (RECOVERY→RECOVERY 73%). Last two events reduce uncertainty more (2.64 → 2.49 bits) → history matters → sequence models / history features.
- Sensors: ~1.5% missing, outliers up to ±4, vibration pair correlated 0.8. coolant_flow, efficiency, vibration, temperature carry signal; telemetry_ch_1–4 look like pure noise (ablation idea).

## 2026-11-19 – Validation split (src/split.py)

- Split by **sequence**, 80/20, seed 42 → 5,200 train / 1,300 validation. Splitting by row would leak: the model would see parts of the same system's history in training.
- Test prefixes = full histories minus their last 30 events (lengths 90–220 = 120–250 minus 30, same spread). So each validation history is also cut 30 events before its end; label = the next event.
- Check: validation prefix median 159 vs test 155; RECOVERY share 31.5% vs 31.4%.
- First attempt (didn't work well): drawing cut lengths from the test length distribution gave validation prefixes that were too short (median 127), because short histories can't take long cuts.
- Bonus: the 30 removed events of each validation history are the real continuations for the generation study.
## 2026-11-20 – Baselines (src/baselines.py)

| Baseline | Uses | Our val | Brief (test) |
|---|---|---|---|
| Uniform | nothing | 2.639 | ~2.64 |
| Transition table | last event only | 1.757 | ~1.81 |
| Logistic regression | last event record (type, context, sensors) | 1.709 | ~1.75 |

- Matching the brief = our split and Log Loss code work. Ours slightly lower because val and test are different samples.
- Uniform = ln(14) = 2.639 exactly: the Log Loss of knowing nothing.
- Transition table uses add-one smoothing so no class gets probability 0 (Log Loss would be infinite).

## 2026-11-20 – Features + LightGBM (src/features.py, src/lgbm.py)

- Features (122) describe the history up to the last observed event, never the future. Groups: last_events, counts (last 10/50), recency (steps since each type), timing, sensors (value, mean of last 10, trend), telemetry, missing, context.
- Training data: 20 random cut points per training history (prefix ≥ 90 events, like the test), label = next event. ~93,600 samples.
- Early stopping uses 10% of the TRAINING sequences, not the validation set, so the validation score stays honest.
- Memory problem: computing features for all 1.2M rows at once crashed (3 GB). Fix: compute in batches of 400 sequences and keep only the rows we need.
- Bug found: a cut point picked twice created duplicate rows → sample cut points without replacement.
- Results: first run (lr 0.05, 31 leaves) **1.509**; simpler trees (lr 0.03, 15 leaves, min 200 per leaf) **1.497**. The first run stopped after 121 trees → it was overfitting fast; simpler trees generalise better.
- Feature importance (gain): recency 45%, sensors ~18%, timing ~16%, last events ~13%, counts ~7%, telemetry ~5%, context and missing ~0%. Next: ablations to check whether removing groups actually changes the Log Loss (importance ≠ usefulness).
