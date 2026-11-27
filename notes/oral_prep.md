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
## 2026-11-23 – LightGBM feature ablations (drop one group at a time)

Same settings for every run (lr 0.03, 15 leaves, min 200 per leaf, seed 42). Noise check: the full model with 3 seeds gives 1.4968 / 1.4941 / 1.5014 (mean 1.497, spread about ±0.004), so changes smaller than ~0.005 are not meaningful.

| Dropped group | Val Log Loss | Change vs full (1.497) | Verdict |
|---|---|---|---|
| recency (steps since each type) | 1.524 | +0.027 | most useful |
| timing (gaps, rate, time since each type) | 1.512 | +0.015 | useful |
| sensors (10 main sensors) | 1.510 | +0.013 | useful |
| counts (last 10/50) | 1.506 | +0.009 | small help |
| last_events (last 5 types, severity) | 1.506 | +0.009 | small help |
| missing (missing-value counts) | 1.503 | +0.006 | ~noise |
| context (device, firmware, shift, operator, position) | 1.502 | +0.005 | ~noise |
| telemetry (4 channels) | 1.500 | +0.003 | no effect (noise) |

Takeaways:
- History matters most: "how long since each event type last happened" is the strongest group. This supports using sequence models.
- Dropping last_events hurts less than expected because recency already contains it (steps_since = 0 for the current event type). Groups overlap, so an ablation measures what a group adds ON TOP of the others.
- Telemetry had ~5% of the feature importance but removing it changes nothing → importance ≠ usefulness. Matches the EDA (telemetry barely shifts with the next event: looks like noise).
- Background runs on the laptop VM got killed after a few minutes → ran the last ablations one at a time.

## 2026-11-23/24 – Part B: GRU + Transformer (src/deep_data.py, deep.py, tune.py, stage2.py, ablate.py, blend.py)

**What we built.** Two sequence models that read a history once and predict the next event at *every* position (≈1M targets from 5,200 training histories, instead of 20 cut points per history for LightGBM): a GRU, and a causal Transformer written by hand (pre-LayerNorm blocks, causal self-attention, optional attention window, positional encoding switchable: RoPE / learned / sinusoidal / none). Inputs per event: event-type embedding (32), severity and 4 context columns as small embeddings, log time-gap to the PREVIOUS event, the 12 main sensors (standardised, clipped ±5, missing → 0 plus a missing flag). Telemetry channels and "steps since each event type" are optional inputs used only in ablations.

**Leakage rules we checked.** Standardisation statistics come from the 5,200 training sequences of the shared split only (PDF §7.6). Causality is tested (changing events after position t leaves the output at t unchanged, for all 6 model variants; changing events before t does change it). The gap input is the gap to the previous event, never to the next one. The label of a validation cut is asserted to be event number `prefix_len` of the full history.

**How we selected models.** Early stopping and the hyper-parameter search use 10% of the TRAINING sequences (520, fixed), scored only at test-like positions (≥ 90 events observed, not later than 30 events before the end). The shared validation split (1,300 cuts) is used to score finished models, never to choose among configurations, because 1,300 samples are too noisy to separate configs that differ by 0.01 (seed std ≈ 0.004).

**Procedure and numbers (validation Log Loss).**
- Untuned defaults (d=128, 2 layers, 3 seeds): GRU 1.420, Transformer-RoPE 1.421 (LightGBM 1.497, transition table 1.757, uniform 2.639).
- Stage 1: random search, 60 trials per model and input set (results/tuning/*.csv). Best held-out score: GRU 1.4407, Transformer 1.4272. RoPE had a much better median than the other positional encodings (1.440 vs 1.470–1.500).
- Stage 2: top 3 configs per model × 3 seeds: all six land at 1.405–1.408. GRU and Transformer tie (1.4050 vs 1.4049). Tuning gain over defaults ≈ 0.015.
- Averaging seeds: ≈ −0.009; averaging GRU + Transformer (18 runs): **1.3883**, 0.101 better than LightGBM (3-seed mean 1.4893). Different architectures make different errors (mean |p_gru − p_tr| on the true class 0.033).

**Ablations (one change at a time, tuned hyper-parameters kept, 3 seeds; Δ vs reference 1.405).**
- Event type only: +0.027 (GRU) / +0.030 (Tr) → event identity carries most of the signal (already beats LightGBM).
- No time gap +0.018, no sensors +0.013 → both help. No context, no severity: ≈ 0. + telemetry: ≈ 0 (it is noise, as in the EDA and the LightGBM ablation). + recency features: ≈ 0 / slightly worse (the deep models learn recency themselves; it was LightGBM's best group because trees cannot).
- Positional encoding: sin +0.032, learned +0.041, none +0.054 → relative position (RoPE) is what matters.
- Attention window: 8 → +0.042; 16, 32, 64 and the whole history are equal (±0.003). The next event depends on roughly the last 16 events; there is no useful long-range structure.

**What didn't work / what surprised us.**
- Training longer: 300 epochs with patience 40 picked epoch 85 (GRU) / 42 (Transformer) and the held-out score did not improve. The plateau is not an epoch problem; every configuration lands in a narrow band, which suggests we are near the noise floor of the data.
- Blending with LightGBM: any weight > 0 made the ensemble worse; the cross-fitted weight was 0 in all 5 folds.
- Held-out and validation do not always agree on small differences (e.g. Transformer ahead by 0.013 on held-out, tie on validation) → we call differences below ≈ 0.01 noise.
- Environment: the cluster GPU driver supports CUDA 12.8 only, so the default torch 2.13 (CUDA 13) silently ran on CPU; we use a venv with the cu128 build. Per-user job/GPU/memory caps limit concurrent Slurm jobs.

### Part B: final test score (2026-11-24)
Test labels were read exactly once, after all selection was finished (`src/test_ensemble.py --score`). Test Log Loss: GRU 9 runs 1.4496, Transformer 9 runs 1.4341, GRU + Transformer 18 runs 1.4356. Every model scores about 0.045 worse on test than on validation (ensemble 1.3883 on validation), so the test set is harder or cut differently; ranking is the same (deep models are clearly better than the baselines on validation). On test the ensemble does not beat the Transformer alone (0.0015, within noise), so the honest headline is "both deep models about 1.44 on test". Nothing was retuned on test. Models were trained on the 5,200 train-split sequences only (no retrain on all 6,500).

## Part C · validation errors and sampled continuations

**Which model are we explaining?** The predictive result is the arithmetic mean of 18 probability vectors, with three configurations and three seeds for each architecture. Recomputing its score on 1,300 validation cuts gives 1.3882789. Averaging per-run losses and scoring the average probabilities are different operations. The logarithm is nonlinear.

**Why are repeats easier?** On 526 repeats the loss is 0.588, compared with 1.932 on 774 changes. The latter group contributes about 83% of the total loss. On TR02291 the model put 89.1% on another RECOVERY and 0.13% on the actual PRESSURE_WARNING. Explain how −ln(0.0013) gives about 6.65. Small rare-class counts limit how confidently we can generalize.

**What do the training counts mean?** The predictors use a training pool of 5,200 systems. Part B's normal stage-2 command fits weights on 4,680 and stops on 520. The event-only Part C generator has a fixed 16 epochs and fits on all 5,200. The report compares 9-run validation probabilities with 9-run test probabilities for each family.

**How does the rollout avoid future information?** Keep the most recent 32 observed event IDs. Sample an event from the full softmax, append it and drop the oldest ID. Only that window reaches the next model call. The 30 real future events are used for diagnostics. Training an identity-only GRU means no fabricated future sensor readings or gaps. No elapsed-time claim follows from its samples.

**Why shuffle real suffixes?** Each shuffle preserves one system's class frequencies and breaks most ordering. Its marginal JS divergence from real data is zero, but adjacent-pair divergence rises to 0.0639 bits. The generator scores 0.0100. At lag ten, 0.0128 versus 0.0135 is weak evidence of longer-range fidelity. Pooling can obscure differences between systems.

**Does diversity rule out copying?** All five full samples differ at each prefix. Exact 12-event training-window hits occur in 20.5% of generated windows and 18.9% of real windows. The real baseline matters because common recovery runs recur naturally. This test cannot rule out near-copying.

**Walk through slide 6.** For TR03264 the context ends in four recoveries. The real history leaves recovery at step three. Both samples continue it and later diverge. Use slides 7–8 to quantify how typical that behaviour is. The generator oversamples recovery by 5.5 percentage points overall.

**Limit on context conclusions.** An attention window is per layer. Similar validation scores from 16 to unlimited do not establish that the process has no long-range structure. Longer-range generation is a separate empirical question.
