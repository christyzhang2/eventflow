# EventFlow
## Can a system's recent history predict what happens next?
Team EventFlow • Rui Gao, Kutbol Almanov and Ziyue Zhang

AI2210 • Deep Learning & Neural Networks

**One event ahead:** score all 14 probabilities. **Thirty events ahead:** test whether sampled futures preserve the patterns of real systems.
---
# One held-out system, one prediction
| Partition | Systems | What it tells us |
| --- | --- | --- |
| Training pool | 5,200 | Fit models and select configurations |
| Shared validation | 1,300 | Score the next event and retain the true 30-event future |
| Common test | 900 | Evaluate finished forecasts once |

A validation history is cut 30 events before its end. Training and validation use disjoint system IDs. Deep tuning reserves 520 systems inside the training pool for early stopping.

**Why history matters:** RECOVERY follows RECOVERY about 73% of the time. The uncertainty in the next event falls further when a second previous event is known.
---
# Three ways to read a prefix
| Model | Representation | Validation Log Loss |
| --- | --- | --- |
| LightGBM, 3 seeds averaged | Explicit recency, counts, timing and sensor trends | 1.4893 |
| GRU, 9 runs averaged | Gated recurrent state updated at every event | 1.3946 |
| Transformer, 9 runs averaged | Causal attention with rotary position encoding in the best configuration | 1.3914 |

The 18-run probability average scored **1.3883 on validation and 1.4356 on test**. The GRU and Transformer families scored 1.4496 and 1.4341 on test. All test results came after model selection.
---
# What made history useful?
| Controlled change | Validation Log Loss increase |
| --- | --- |
| Remove recency from LightGBM | +0.027 |
| Remove time gap from GRU / Transformer | +0.019 / +0.017 |
| Remove sensors from GRU / Transformer | +0.013 / +0.014 |
| Replace rotary encoding with no encoding | +0.054 |
| Shrink attention to eight events per layer | +0.042 |

The 16-, 32-, 64-event and unlimited attention windows scored similarly. A local window was sufficient in this experiment. Stacked attention layers can still convey information across a longer history.
---
# A change of event is harder to predict
| True next event | Systems | Log Loss | Top-1 accuracy |
| --- | --- | --- | --- |
| Repeats the last event | 526 | 0.588 | 83.7% |
| Changes event type | 774 | 1.932 | 35.4% |

**TR02291:** after RECOVERY, the model assigned another RECOVERY 89.1% and the actual PRESSURE_WARNING 0.13%. This single cut cost 6.65 in Log Loss.

Changes contributed about **83% of validation loss**. Rare warnings were particularly difficult, including zero top-1 hits across ten true CONTROL_ALERT events.
---
# Five possible futures per held-out prefix
A reduced GRU sees only event identities. It samples one of 14 events, appends it to the latest 32 events, then samples again. Five draws × 1,300 prefixes × 30 steps produced **195,000 generated events**.

## TR03264 after four consecutive recovery events
| First six steps | Events in order |
| --- | --- |
| Real | Recovery, Recovery, Routine check, Recovery, Vibration, Vibration |
| Sample 1 | Recovery, Recovery, Recovery, Recovery, Maintenance, Load down |
| Sample 2 | Recovery, Recovery, Recovery, Load down, Recovery, Pressure warning |

The samples preserve the early recovery run. They differ in when they leave it and which event interrupts it.
---
# The generator learns adjacent transitions
| Divergence from real suffixes, bits | Sampled GRU | Shuffle real events within each suffix |
| --- | --- | --- |
| Event frequencies | 0.0057 | 0.0000 |
| Adjacent ordered pairs | 0.0100 | 0.0639 |
| Ordered pairs ten steps apart | 0.0128 | 0.0135 |

Lower Jensen–Shannon divergence means closer distributions. Shuffling preserves each system's class counts and disrupts its ordering. The GRU's advantage over shuffling is clear at one step and small at ten.

The aggregate score hides a bias toward **RECOVERY: 35.6% generated versus 30.1% real**.
---
# Distinct futures still reuse familiar fragments
| Diversity diagnostic | Real suffixes | GRU samples |
| --- | --- | --- |
| Exact 30-event duplicates | 0 of 1,300 | 0 of 6,500 |
| 12-event windows seen during training | 18.9% | 20.5% |

All five draws differed for every prefix. Some training overlap is expected even in genuine held-out data. The extra 1.6 percentage points in generated sequences leave room for local copying.

**Conclusion:** the ensemble gains most from recent event history, but often misses transitions. The generator captures local ordering and yields diverse paths. Long-range fidelity and time-gap realism remain open.
