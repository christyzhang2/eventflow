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
