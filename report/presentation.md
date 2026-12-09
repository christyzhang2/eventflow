# Histories repeat themselves, so the hard part is the change
<!-- layout: figure-left -->
![Training event classes and recovery persistence](../results/figures/slides/a1_classes.png)
Read a machine’s history and assign a probability to each of **14 next events**. Score with **Log Loss (cross-entropy)**.

**6,500 training histories**, each 120–250 events long, and **900 test prefixes**.

**RECOVERY → RECOVERY 73%**. Missingness is about 1–1.6% per sensor.

Source: Team EventFlow: Rui Gao, Kutbol Almanov and Ziyue Zhang.
---
# Our validation set imitates the test set
| Training | Validation | Test |
| --- | --- | --- |
| 5,200 | 1,300 | 900 |

Split by whole machine, seed 42. Deep tuning holds out 520 systems within the training pool.

![Observed prefix and the 30-event held-out suffix](../results/figures/slides/a2_cut.png)
**Evidence:** test lengths = training lengths −30, with the same spread (120–250 → 90–220). Median prefix: **159 validation vs 155 test**.

Footnote: the length evidence supports the inferred cut but does not prove the organizers’ procedure.
---
# “How long since…” makes a simple model competitive
![Baseline ladder and LightGBM feature ablations](../results/figures/slides/a3_models.png)
**LightGBM: 1.489 validation / 1.492 test** (3-seed probability average). Exact scores: **1.4893 / 1.4918**.

Footnote: ablations use the single-seed reference 1.4968. Telemetry +0.003: no effect beyond observed seed variation, not a proven zero effect.

---
# Validation gains narrow on test
| Forecast | Validation Log Loss | Test Log Loss |
| --- | --- | --- |
| Uniform / transition table (reference) | 2.6391 / 1.7566 | — |
| Logistic regression (reference) | 1.7086 | — |
| LightGBM, 3-seed probability average | 1.4893 | 1.4918 |
| GRU, 9 runs averaged | 1.3946 | 1.4496 |
| Transformer, 9 runs averaged | 1.3914 | 1.4341 |
| GRU + Transformer, 18 runs averaged | 1.3883 | 1.4356 |

LightGBM rises **+0.0025 (~+0.003)** on test. Deep increases are around +0.045: Transformer +0.0427, combined +0.0473 (GRU +0.0550). The combined advantage falls from 0.1010 on validation to **0.0562 (~0.06) on test**.

Footnote: 1.4968 is the tuned single-seed LightGBM reference, not the 3-seed average. Reference baselines remain unscored on test (—).

---
# Cut strategies and test-label disclosure
LightGBM summarizes recency, counts, timing and sensors. The GRU updates a recurrent state, while the causal Transformer attends to past records.

**Hypothesis:** varied LightGBM cuts may explain its smaller test increase. It fits and early-stops on 20 random cuts per system (prefix ≥90), while deep selection scores positions from 90 events up to the inferred length −30 cut. Deep training still predicts at every valid position.

Disclosure: Test labels were never used for training or model selection. We looked at their overall class mix as part of a sanity check of the validation cut, and scored each model’s test predictions once at the end.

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
