# EventFlow
## Predicting the next event in an operational history
Team EventFlow • Rui Gao, Kutbol Almanov and Ziyue Zhang

AI2210 • Deep Learning & Neural Networks • November 2026

Across 1,300 held-out systems, averaging the GRU and Transformer predictions reduced Log Loss to **1.3883**. The same ensemble scored **1.4356** on 900 test systems. Predicting a change of event remained substantially harder than predicting a repeat.

A separate generative study followed 1,300 prefixes for 30 steps each. An event-only GRU captured short runs but overproduced recovery events as its own predictions became inputs.

---
# Data and validation
Given a prefix ending at event t, the task is to assign probabilities to the 14 possible identities at t+1. Each system contributes one prediction at evaluation. Multiclass Log Loss is the mean of −ln p(true event). A probability of 0.01 costs 4.61 even if the model usually ranks the correct class first.

## What makes history useful?
The release contains 6,500 complete histories, each 120–250 events long. In the team's exploration, RECOVERY accounts for roughly 27% of events, CONTROL_ALERT about 1%. After RECOVERY, about 73% of next events are another RECOVERY. The estimated conditional entropy drops from 2.64 bits given one previous event to 2.49 given two. A model can exploit persistence, but persistence alone will miss transitions out of frequent states.

The subsystem is determined by the event type. The two vibration probes are correlated (about 0.8), and about 1–1.6% of entries are missing per sensor. We therefore tested whether measuring time, recording missingness and summarizing recent sensors added information beyond event identity.

## A split that resembles the prediction task
| Partition | Systems | Role |
| --- | --- | --- |
| Training pool | 5,200 | Fit models and select deep configurations |
| Shared validation | 1,300 | One held-out cut and one real 30-event suffix per system |
| Common test | 900 | Final next-event evaluation, one prefix per system |

The split samples whole system IDs with seed 42. The cut evidence is that test lengths = train lengths −30 with the same spread: training histories span 120–250 events (median 185), while test prefixes span 90–220 (median 155). This is a distribution-level comparison, not a pairing of train and test systems. Removing the last 30 events from each validation history approximates this range and gives a median prefix length of 159 versus 155 on test. Matching lengths supports the cut as a proxy. It does not establish how the organizers actually cut the test data.

Test labels were never used for training or model selection. We looked at their overall class mix as part of a sanity check of the validation cut, and scored each model’s test predictions once at the end. The class-mix sanity check may have involved multiple comparisons; it was not a literal single inspection of the labels.

At a cut k, rows 0 through k−1 are visible and row k supplies the label. The final training event has no next-event target. Deep-model scaling uses the 5,200-system pool. The shared validation and test systems contribute no scaling statistics. The 520 internal stopping systems do contribute to these input statistics.

Source: notebooks/01_eda.ipynb, src/split.py, src/deep_data.py and the committed split files.

---
# Representations and models
## A classical model with explicit memory
A smoothed transition table estimates the next-event distribution from the last event. Current-row logistic regression adds measurements and context, using training-median sensor imputation and standardized inputs. It fits up to 300,000 event pairs. Both baselines ignore most of the history.

LightGBM receives the last five event types, class counts over 10 and 50 events, steps and elapsed time since each type, recent event rates, and sensor levels, rolling means and deviations. Recency distinguishes a warning that happened one step ago from the same warning 30 steps back, even when the latest record is identical. Features are evaluated at the last observed row of each prefix. Twenty distinct random cuts per fit system give 93,600 examples across 4,680 systems. LightGBM samples prefixes of at least 90 events throughout each history, including positions after length −30, and uses similarly varied cuts for early stopping. Its training cuts therefore differ from the fixed length −30 shared-validation cut and the restricted positions used for deep-model selection.

## Two architectures learn from the ordered records
| Design | How the model uses history | Main limitation |
| --- | --- | --- |
| GRU | Gates update a hidden state at each event. A classifier reads that state at every step. | Earlier detail must survive repeated state updates. |
| Causal Transformer | Each position attends to earlier or current records. Rotary embeddings encode relative position in query–key comparisons. | Attention costs more as the context grows. |
| LightGBM | Trees split on engineered prefix features and their interactions. | Sequence patterns outside the specified summaries are hard to recover. |

The deep models embed event identity in 32 dimensions, embed severity and context, and project the combined vector into their hidden width. The time input is log(1 + gap since the previous event). The 12 primary sensor channels are standardized, clipped at ±5 and set to zero when missing, with separate missingness flags. Four telemetry channels and explicit recency features are available for ablations.

Training predicts the following event at every valid position. Padding and the last position are excluded from the objective. The GRU runs left to right and the Transformer masks future positions. The repository's causality check perturbs future inputs and verifies that earlier logits stay fixed.

Source: src/features.py, src/baselines.py, src/lgbm.py and src/deep.py.

---
# Optimization and controlled comparisons
Deep tuning used a fixed 520-system holdout inside the training pool. The other 4,680 systems supplied gradient updates. Selection used next-event loss at positions with at least 90 observed events, up to and including the inferred length −30 cut. It covered multiple positions per internal holdout history, not just the single shared-validation cut. Random search ranked configurations on this internal score. The top three per architecture ran at three seeds. The final 18-member forecast averages their probabilities with equal weights.

| Choice | GRU | Transformer |
| --- | --- | --- |
| Best base trial | 39 | 43 |
| Width / layers | 64 / 2 | 256 / 3 |
| Dropout / batch | 0.003 / 32 | 0.301 / 16 |
| Learning rate / weight decay | 0.0018 / 0.09 | 0.0025 / 0.009 |
| Position / window | Recurrent state | RoPE, 8 heads, 32 events per layer |

Deep training used AdamW, warmup, cosine decay, a 60-epoch cap and patience 8. At the best configuration, mean single-run validation loss was about 1.405 in each family, down from about 1.420–1.421 at defaults. For LightGBM, reducing the learning rate to 0.03, using 15 leaves and requiring 200 samples per leaf improved validation loss from 1.5090 to 1.4968. Its seed check spanned 1.4941–1.5014.

## Which inputs and architectural choices mattered?
| One change from the tuned reference | Change in validation Log Loss |
| --- | --- |
| Drop explicit recency from LightGBM | +0.027 |
| Drop timing / sensors from LightGBM | +0.015 / +0.013 |
| Drop telemetry from LightGBM | +0.003: no effect |
| Use event identity alone, GRU / Transformer | +0.027 / +0.030 |
| Drop gap, GRU / Transformer | +0.019 / +0.017 |
| Drop sensors, GRU / Transformer | +0.013 / +0.014 |
| Replace RoPE with sinusoidal / learned / none | +0.032 / +0.041 / +0.054 |
| Restrict the Transformer to 8 events per layer | +0.042 |

LightGBM deltas use the tuned single-seed reference (1.4968). For telemetry, “no effect” means no meaningful observed gain beyond the seed variation, not a proven zero effect. Deep deltas compare three-seed means with tuning settings fixed. Windows of 16, 32, 64 and unlimited were within the observed variation. Stacked layers can transmit information beyond one layer's window. The experiment supports short local attention on this task. It cannot identify a hard memory horizon. Telemetry, severity and context had little measurable incremental value for the tuned deep models.

Source: results/results.csv, results/tuning/ and notes/part_B_handoff.md.

---
# Predictive results and failure cases
| Forecast | Validation Log Loss | Test Log Loss |
| --- | --- | --- |
| Uniform / transition table | 2.6391 / 1.7566 | — |
| Current-row logistic regression | 1.7086 | — |
| LightGBM, average of three probability matrices | 1.4893 | 1.4918 |
| GRU, 9 runs averaged | 1.3946 | 1.4496 |
| Transformer, 9 runs averaged | 1.3914 | 1.4341 |
| GRU + Transformer, 18 runs averaged | 1.3883 | 1.4356 |

Dashes mark reference baselines that remain unscored on test. LightGBM’s 3-seed probability average scores 1.4893 on validation and 1.4918 on test, an increase of 0.0025 (about +0.003). The test score is recorded in the team’s pushed results log. The deep forecasts increase by roughly +0.045: Transformer +0.0427 and combined ensemble +0.0473, with a larger GRU increase of +0.0550. The combined ensemble’s advantage over LightGBM narrows from 0.1010 on validation to 0.0562 (about 0.06) on test. The Transformer’s test advantage is 0.0577, while the GRU’s is 0.0422.

Footnote: 1.4968 is the tuned single-seed LightGBM validation reference used for ablations. The headline 1.4893 averages three probability matrices, not three Log Loss values.

**Hypothesis, not an established explanation:** LightGBM’s varied fitting and early-stopping cuts may make it less sensitive to a mismatch between the inferred validation cut and the actual test cut. Deep-model selection was restricted to positions up to the inferred cut, although deep training used all valid next-event targets. A controlled cut-strategy comparison would be needed to test this explanation.

The test difference between the Transformer and the combined ensemble is 0.0015. One test set gives little basis for interpreting that gap. Part B scored the test families together after selection. Part C used validation only.

## Where the ensemble loses probability
| Actual transition | Systems | Mean Log Loss | Top-1 accuracy |
| --- | --- | --- | --- |
| Same event again | 526 | 0.588 | 83.7% |
| Changed event | 774 | 1.932 | 35.4% |
| All cuts | 1,300 | 1.388 | 54.9% |

Changes account for about 83% of the total negative log likelihood. RECOVERY was the true class on 409 cuts and ranked first on 93.9% of them. CONTROL_ALERT ranked first on 0 of 10, and LOAD_DECREASE on 0 of 32. The small counts limit estimates for rare classes. MAINTENANCE_CHECK also caused errors despite its 168 examples: 32 were called TEMP_WARNING and 27 VIBRATION_WARNING.

For TR02291 the last event was RECOVERY. The ensemble assigned another RECOVERY 89.1% and the true PRESSURE_WARNING 0.13%, costing 6.65. The largest loss, 7.36 on TR03697, came from assigning SENSOR_RESET just 0.064%, even though the most likely event had only 35.6%. A very small true-class probability can be expensive even when the leading prediction is uncertain.

A 2,000-resample system bootstrap gives a 95% interval of 1.319–1.458 for the fixed ensemble's validation mean. It measures sampling variation across systems and omits training variability.

Source: results/results.csv (including the LightGBM test entry pushed on 4 December 2026), results/part_c/ensemble_summary.json, class_errors.csv, confusion.csv and largest_errors.csv.

---
# Generating 30 events from a held-out prefix
The predictive ensemble expects sensor readings after each event. Future readings are unavailable during simulation. We trained an event-only version of the team's GRU from scratch, using a single 64-unit layer. Every epoch uses one random 33-event crop from each of the 5,200 training histories. The first 32 tokens predict the next 32 shifted tokens. We fixed 16 epochs and used AdamW at 0.003 with gradient clipping at 1.

Starting with the last 32 observed events at each shared cut, we sample one identity from the full softmax at temperature 1, append it, drop the oldest event and repeat. Each of 1,300 prefixes receives five draws of 30 steps, for 6,500 continuations and 195,000 generated events. Each prefix has one real suffix, giving 39,000 reference events. The model consumes neither held-out labels nor future sensor values during sampling.

## Does the generator recover order as well as frequency?
| Diagnostic | Real suffix | GRU samples | Shuffled real suffix |
| --- | --- | --- | --- |
| Event-frequency JS, bits | 0 | 0.0057 | 0 |
| Adjacent ordered-pair JS, bits | 0 | 0.0100 | 0.0639 |
| Lag-10 ordered-pair JS, bits | 0 | 0.0128 | 0.0135 |
| Adjacent events identical | 39.75% | 40.17% | 24.29% |
| Events ten steps apart identical | 22.38% | 23.67% | 24.00% |
| 12-event windows seen in training | 18.91% | 20.48% | 3.06% |
| Duplicate full continuations | 0% | 0% | 0% |

JS is Jensen–Shannon divergence against the real distribution (base 2, range 0–1). For the control, each real suffix is shuffled within its system. This preserves its event counts exactly while disrupting order. The generator beats the control clearly on adjacent pairs. Its advantage nearly disappears at lag 10. These pooled statistics can still hide failures on individual systems.

RECOVERY occurs in 35.62% of sampled events versus 30.11% of real events. COOLING_FAULT falls from 9.41% to 6.71%. The low overall marginal divergence therefore coexists with a five-and-a-half-point error on the most common class. The model generates identity only, so this experiment cannot evaluate event timing.

Source: src/generation.py and results/part_c/generation.json. Reported rollouts use seed 2210 for training and 2211 for sampling.

---
# Sampled futures and their limits
The examples use the first and middle systems in the sorted validation cuts, selected independently of the rollout results. Each row shows the first six of the 30 events. Event names are shortened for readability. The JSON contains their original names and all 30 steps.

## TR00016 • last observed event: temperature warning
| Continuation | First six events, in order |
| --- | --- |
| Real | Maintenance, Temp warning, Temp warning, Replaced, Replaced, Recovery |
| Draw 1 | Load down, Recovery, Temp warning, Recovery, Temp warning, Temp warning |
| Draw 2 | Temp warning, Recovery, Recovery, Replaced, Recovery, Recovery |

The observed suffix moves through maintenance and repeated component replacement. Both samples revisit temperature warnings or recovery. Neither draw reproduces the early maintenance event, and the two draws give different futures from the same observed record.

## TR03264 • last four observed events: recovery
| Continuation | First six events, in order |
| --- | --- |
| Real | Recovery, Recovery, Routine check, Recovery, Vibration, Vibration |
| Draw 1 | Recovery, Recovery, Recovery, Recovery, Maintenance, Load down |
| Draw 2 | Recovery, Recovery, Recovery, Load down, Recovery, Pressure warning |

Both draws continue the recovery run, as the real system initially does. The real routine check interrupts it at step three. The samples leave recovery later and diverge from each other. These examples illustrate why exact agreement with the one observed future is a poor standalone generation metric.

## Diversity, memorization and scope
Every prefix produced five distinct complete samples. Across all 6,500 draws there were zero duplicate 30-event continuations. A generated 12-event window matched some training window 20.48% of the time, compared with 18.91% for genuinely held-out windows. Exact overlap can arise from common motifs. Taken together, the results argue against whole-sequence collapse and show modestly elevated local reuse. They leave near-duplicate sequences and rarer conditional failures unresolved.

For prediction, short-term history helps substantially and class changes drive most remaining loss. For generation, good adjacent transitions coexist with a recovery bias and limited evidence of structure ten events apart. Both analyses concern simulated systems from one release and one validation split.

Reproducibility and disclosure: README.md lists commands, results/results.csv records predictive runs and notes/ai_use_log.md identifies AI-assisted work by team member. Model parameters were trained from scratch on project data.
