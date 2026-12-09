# Presentation plan: 12 slides, 10:00 (time limit still to confirm)

Drafted 2026-12-04 from the project PDF (section 7.4 and the section 9 checklist), the committed report and slides in `report/`, and the verified result files. Speaker split follows the team split; the team decides. **A = Ziyue Zhang (logged as "Christy"): data, validation split, features, LightGBM. B = Rui Gao: GRU, Transformer, tuning. C = Kutbol Almanov: generation study, error analysis, report and slides.** Slides 5-8 are written from verified results; slides 1-4 and 9-12 are drafts for their owners to correct.

## START HERE (every teammate, about 25 minutes)

**If you use an AI agent (Claude Code, Codex or similar), give it two files: `notes/presentation_agent_rules.md` and this plan. It will first explain your part of the project to you (what we did, results, analysis, what may still need adding) and check that you understood, then ask the decision questions below and record your answers.** If you do it by hand, read the part dossier for your letter in `notes/presentation_agent_rules.md` first, then answer the questions.

This plan is not finished. Each part below ends with **decision questions**. The plan only becomes final once you have answered yours.

0. Have your part explained and pass the three comprehension questions (10 minutes). Do this before answering anything.
1. Read "What the course asks" and "The whole deck" (5 minutes). They are shared by everyone.
2. Go to **your** part (A, B or C) and answer every question. Write your choice on the `Answer:` line. The first option is the recommended one; pick it, pick another, or write your own. A one-line reason is enough.
3. Answer the **Team questions** (T1-T6) with everyone, in chat or in a call.
4. Send the filled doc back to Rui. Rui merges the answers into the final slide list, and then we build the slides.
5. Before the defense, read the "If asked" lines of the other two parts. The oral exam (40%) can ask any of us about any slide.

Rule for all answers: test labels are for final evaluation only. A question that would need a new GPU or Slurm run is marked **[run needed]**; it needs the team's explicit yes first.

## What the course asks (project PDF 7.4 and section 9)

- The presentation (30% of the grade) must cover: problem, data findings, representation and modeling choices, experimental method, quantitative results, controlled analyses, limitations, conclusions.
- It must include the generative study: at least one representative rollout and the main quantitative generation diagnostics (at least three complementary ones, with diversity, ordering and failure modes discussed).
- All team members present. Anyone may be asked about any part in the individual oral exam (40%).
- Deliverables: report PDF (5-8 pages; ours is 7) plus the repository URL. The presentation schedule is announced by the teaching team. The PDF does not state a slot length or a slide deadline.

## Numbers we all quote

Checked 2026-12-04: validation rows recomputed from the saved prediction files; split, RECOVERY and generation rows checked against the data and `generation.json`; baseline rows checked against `results/results.csv`. Test rows come from the log of the one test scoring (not re-scored).

| Item | Value |
| --- | --- |
| Split | 5,200 train / 1,300 shared validation / 900 test systems |
| Validation cut | 30 events before the end of each history; median prefix 159 (test: 155); test lengths 90-220 |
| Uniform / transition table / logistic regression (val) | 2.6391 / 1.7566 / 1.7086 |
| LightGBM (val) | 1.4968 (seed 42); 1.4893 (3-seed probability average); seeds span 1.4941-1.5014 |
| GRU / Transformer (val) | 1.3946 / 1.3914 (9-run probability averages); single-run means about 1.405 |
| GRU + Transformer, 18 runs (val / test) | 1.3883 / 1.4356 |
| GRU / Transformer (test) | 1.4496 / 1.4341 |
| Test minus validation | GRU +0.055, Transformer +0.043, ensemble +0.047 LightGBM +0.0025 (1.4893 to 1.4918); the baselines have no test score of ours; cause of the deep-model gap unknown, so a harder test set is not the whole story |
| Repeat vs change (val, ensemble) | 526 systems, loss 0.588, top-1 83.7% vs 774 systems, loss 1.932, top-1 35.4%; changes are about 83% of total loss |
| Bootstrap 95% interval (val, ensemble) | 1.319-1.458 |
| Generation | 1,300 prefixes x 5 draws x 30 steps = 195,000 generated events; event-only GRU |
| RECOVERY share, real vs generated | 30.1% vs 35.6% |

## Time budget

| Speaker | Slides | Time |
| --- | --- | --- |
| A | 1-4 | 3:00 |
| B | 5-8 | 3:10 |
| C | 9-12 | 3:30 |
| Buffer | | 0:20 |

## The whole deck

| # | Title (as a claim) | PDF topic | Speaker | Time |
| --- | --- | --- | --- | --- |
| 1 | Can recent history predict which of 14 events comes next? | problem | A | 0:30 |
| 2 | Histories are persistent, so persistence alone will miss every change | data findings | A | 0:50 |
| 3 | The split mimics the test: one cut per system, whole systems only | method | A | 0:50 |
| 4 | Explicit recency makes a classical model competitive; it still loses to deep models | representation, classical model | A | 0:50 |
| 5 | Two sequence models read the history: a GRU and a causal Transformer | models | B | 0:50 |
| 6 | Tuning used held-out training systems, never the validation or test labels | method | B | 0:50 |
| 7 | Ablations: event identity carries most of it; rotary position helps; 8 events is too short | controlled analyses | B | 0:55 |
| 8 | Deep models beat LightGBM by 0.10 on validation and about 0.06 on test; the deep models lose 0.04-0.055 from validation to test, LightGBM only 0.0025 | results | B | 0:35 |
| 9 | Changes of event carry 83% of the loss | error analysis | C | 0:55 |
| 10 | Five sampled futures per held-out prefix | generation | C | 0:55 |
| 11 | The generator learns adjacent transitions, with a recovery bias | generation diagnostics | C | 0:55 |
| 12 | Diversity, limitations and conclusion | limitations, conclusions | C | 0:45 |

The current `report/presentation.pdf` has 8 slides written by C. It merges slides 1-3 into one, has no feature slide and a thin deep-model section. The plan above extends it, and slides 9-12 reuse its content.

## Slides 1-4 (A, Ziyue Zhang / Christy, draft)

### 1. Can recent history predict which of 14 events comes next? (0:30)
- **On the slide:** one sentence of the task (prefix ending at event t; probabilities over 14 events at t+1; multiclass Log Loss = mean of -ln p(true event)). Team names. Teaser: best score 1.3883 validation, 1.4356 test; changes of event are the hard part.
- **Say:** a probability of 0.01 on the true event costs 4.61 even if the model usually ranks it first, so calibration matters as much as accuracy.

### 2. Histories are persistent, so persistence alone will miss every change (0:50)
- **On the slide:** one data figure (decision A5) plus four numbers: 6,500 histories of 120-250 events; RECOVERY 27% of events, CONTROL_ALERT 1%; after RECOVERY the next event is RECOVERY 73% of the time; conditional entropy 2.64 bits given one previous event, 2.49 given two.
- **Say:** a model can exploit persistence, but the interesting loss is in the transitions out of frequent states. Sensors: two vibration probes correlate about 0.8; about 1.5% of sensor entries are missing.
- **If asked:** *what is the subsystem?* Determined by the event type. *Why do the sensor features not help much?* Ablations on slides 4 and 7 (+0.013 to +0.015 when dropped).

### 3. The split mimics the test: one cut per system, whole systems only (0:50)
- **On the slide:** table 5,200 / 1,300 / 900 with roles; a picture of a history cut 30 events before its end, rows 0..k-1 visible, row k is the label.
- **Say:** whole system IDs were split with seed 42, so no system appears in two partitions. Cut-length medians 159 (validation) vs 155 (test) support the cut as a proxy; it does not prove how the organisers cut the test. Test labels were read once, at the end. No pretrained models or external data.
- **If asked:** *what would a per-event split do?* It would leak the same system's neighbouring events across train and validation and inflate the score. *Why is test 0.04-0.055 worse than validation for the deep models?* We measured it and did not explain it (see decision B2).

### 4. Explicit recency makes a classical model competitive; it still loses to deep models (0:50)
- **On the slide:** table of baselines (uniform 2.639, transition table 1.757, logistic regression 1.709, LightGBM 1.489) and a short feature list: last 5 event types, counts over 10 and 50 events, steps and elapsed time since each type, recent rates, sensor levels and rolling statistics. Ablation row: drop recency +0.027, timing +0.015, sensors +0.013.
- **Say:** recency distinguishes a warning one step ago from the same warning 30 steps back, which a last-row model cannot. LightGBM was tuned lightly (lr 0.03, 15 leaves, 200 per leaf: 1.5090 to 1.4968).
- **If asked:** *why 20 cuts per fit system?* More training examples per system (93,600 over 4,680 systems); `src/lgbm.py` draws random prefixes of 90 or more events, like the test prefixes. Please check whether this matches the validation cut rule (question A8).

### Decision questions for A (answer these first)

- **A1. Test score for the classical models.** LightGBM now has a test score (1.4918, `src/lgbm_test.py --score`). The table still has dashes for the uniform, transition table and logistic regression rows. Do we score them once on the test set so the table is complete?
  - (a) Yes, once, all four rows, no selection afterwards (recommended: the PDF asks for final results, and nothing is picked from it) [run needed: `src/baselines.py` and `src/lgbm.py` only write validation predictions today, so this means a refit that also predicts the 900 test prefixes, on CPU, plus a one-time scoring script]
  - (b) Only LightGBM
  - (c) No; leave the dashes and say why
  - Answer:
- **A2. Which LightGBM number is the headline?** 1.4968 (seed 42, the logged run) or 1.4893 (3-seed probability average, like-for-like with the 9-run deep averages)?
  - (a) 1.4893 as the headline, 1.4968 in a footnote (recommended)
  - (b) 1.4968 only
  - Answer:
- **A3. Which feature ablations go on slide 4?** Your log has eight groups (telemetry, sensors, timing, recency, counts, last events, missing, context). Slide 4 has room for three or four.
  - (a) The three that mattered (recency, timing, sensors) plus one "no effect" (recommended)
  - (b) All eight in a small bar chart
  - Answer: and list which groups were noise:
- **A4. EDA facts.** Please confirm from `notebooks/01_eda.ipynb` that these slide-2 numbers are right and say which cell produced each: RECOVERY 27% (I recomputed 26.5%), CONTROL_ALERT 1%, P(RECOVERY after RECOVERY) 73% (I recomputed 73.4%), 2.64 and 2.49 bits, vibration correlation 0.8, missing 1.5%.
  - Answer:
- **A5. Which single data figure for slide 2?**
  - (a) Class frequencies as a bar chart, with the transition-from-RECOVERY bars beside it (recommended)
  - (b) A heatmap of the previous-event to next-event transition matrix
  - (c) A sample history with the sensor traces
  - Answer:
- **A6. Evidence for the cut.** The report says the cut at 30 events before the end approximates the test, based on length medians (159 vs 155). Do you have other evidence (the test length range, the class mix at the cut)? What is your answer if asked "how do you know the organisers cut the same way"?
  - Answer:
- **A7. Name.** The README and report say "Ziyue Zhang"; `results.csv` and the AI-use log say "Christy". Which name should appear on the slides, and should we rewrite the log rows?
  - (a) Use one name everywhere and edit the log rows (recommended)
  - (b) Keep as is and say in the oral that they are the same person
  - Answer:

- **A8. Cut rule.** Is the LightGBM training-cut rule (random prefixes of 90 or more events, 20 per system) the same rule that produced the shared validation cuts (30 events before the end)? Say what you would answer if asked why they differ.
  - Answer:

## Slides 5-8 (B, Rui Gao)

### 5. Two sequence models read the history: a GRU and a causal Transformer (0:50)
- **On the slide:** two small diagrams, left a GRU with a hidden state updated at each event, right a causal Transformer where each position attends to itself and earlier ones only (rotary position encoding). Below: the shared input list (event embedding 32 dimensions, severity, context, log(1 + gap), 12 standardised sensors with missing flags) and "trained to predict the next event at every position".
- **Say:** the two models differ in how history is used: the GRU squeezes it through a state; the Transformer looks back directly but pays attention cost. The causality check perturbs future inputs and confirms earlier logits do not move.
- **If asked:** *how do you know there is no leakage from the future?* `python src/deep.py --check`. *Why train at every position?* More supervision per history; selection scores only test-like positions (90 or more events observed).

### 6. Tuning used held-out training systems, never the validation or test labels (0:50)
- **On the slide:** a flow: random search (stage 1) to top 3 configurations x 3 seeds (stage 2) to 18-run ensemble. The 520 held-out training systems score the search. Beside it the chosen configurations (GRU: width 64, 2 layers, dropout 0.003, lr 0.0018; Transformer: width 256, 3 layers, dropout 0.301, RoPE, 8 heads, 32-event window).
- **Say:** default settings scored about 1.420, tuned about 1.405 per run; the shared validation set only scored finished models. Differences below about 0.01 are noise.
- **If asked:** *how many trials?* 60 random-search trials per search, in four searches (GRU and Transformer, each with the base inputs and with recency inputs; logs in `results/tuning/`). *Why not train on the validation systems too?* No supervised refit on the 1,300 validation systems; the models use the 5,200 pool only.

### 7. Ablations: event identity carries most of it; rotary position helps; 8 events is too short (0:55)
- **On the slide:** one table or bar chart of changes in validation Log Loss from the tuned reference (GRU / Transformer): event only +0.027 / +0.030; no gap +0.019 / +0.017; no sensors +0.013 / +0.014; positional encoding sinusoidal +0.032, learned +0.041, none +0.054; window of 8 events +0.042 (16, 32, 64 and unlimited are equal). Severity, context, telemetry and recency: no measurable change.
- **Say:** each row changes one factor and averages three seeds. Event type alone is already better than LightGBM. A window of 16 events is enough, but stacked layers can still pass information further back, so this does not give a memory horizon.
- **If asked:** *noise level?* Differences under about 0.01 are not meaningful.

### 8. Deep models beat LightGBM by 0.10 on validation and about 0.06 on test; the deep models lose 0.04-0.055 from validation to test, LightGBM only 0.0025 (0:35)
- **On the slide:** the results table of the numbers above: validation and test, all models. One honest line: "On test the ensemble does not beat the Transformer alone (0.0015, noise); both deep models score about 1.44."
- **Say:** the test ranking among deep models is a tie. The three deep results are 0.043 to 0.055 worse on test than on validation. Our hypotheses, not tested: a slight generalisation gap to new systems, drift between how validation and test prefixes were cut, and sampling noise (one 900-system test set is noisy). Validation never chose a model, so it is not selection on validation. Nothing was retuned on test.
- **If asked:** *why did you not retrain on all 6,500?* Time and a clean story: the shared validation set stayed a pure held-out set. *Which model would you ship?* The ensemble, for lower validation loss; the Transformer alone is within noise on test.

### Decision questions for B (answer these first)

- **B1. Which deep numbers go in the headline row?**
  - (a) 9-run probability averages (1.3946 / 1.3914), with the single-run mean of about 1.405 in a footnote (recommended: like-for-like with LightGBM's 3-seed average)
  - (b) Single-run means (1.405) as the headline
  - Answer: (a) 9-run averages, single-run mean in a footnote (Rui, 2026-12-04)
- **B2. The 0.04-0.055 test gap.** How do we present it?
  - (a) State it as unexplained and say we did not retune (recommended; matches the report)
  - (b) Also show validation loss by prefix length, a label-free-on-test analysis on validation only, to check if long or short cuts are harder [analysis only, no GPU needed]
  - (c) Offer one hypothesis (the test cut distribution differs) and mark it as a guess
  - Answer: Rui chose to present hypotheses: slight overfitting / distribution drift or similar. Say it as a hypothesis, and add that validation never chose a model and that sampling noise on one 900-system test set is also possible (untested).
- **B3. Test numbers on slide 8.** Show the three test scores (GRU, Transformer, ensemble) or only the ensemble?
  - (a) All three, with "scored once" (recommended)
  - (b) Only the ensemble
  - Answer: (a) all three, marked "scored once" (Rui)
- **B4. Ablation display.** Table (exact, 8 rows) or bar chart (faster to read)?
  - (a) Bar chart for the six headline rows, exact numbers in the report (recommended)
  - (b) Table
  - Answer: (a) bar chart, six rows (Rui)
- **B5. Which architecture do we call "best"?** On validation the Transformer is 1.3914 vs GRU 1.3946; on test 1.4341 vs 1.4496. Do we say "Transformer slightly better" or "tied"?
  - (a) "Tied within noise, Transformer nominally ahead on both sets" (recommended)
  - (b) Transformer is better
  - Answer: (a) tied, Transformer nominally ahead (Rui)
- **B6. More runs before the defense?** Options that need new jobs: a retrain of the final models on all 6,500 systems; more seeds; a GRU window ablation.
  - (a) None; list them as limitations (recommended)
  - (b) One more ablation [run needed]; say which:
  - Answer: (a) none; list as limitations. The validation-only prefix-length analysis stays optional (Rui)

## Slides 9-12 (C, Kutbol Almanov, draft)

### 9. Changes of event carry 83% of the loss (0:55)
- **On the slide:** repeat vs change table (526 systems at loss 0.588 and 83.7% top-1; 774 at 1.932 and 35.4%), a per-class bar chart (RECOVERY 409 systems, loss 0.43, 93.9% top-1; CONTROL_ALERT 0 of 10; LOAD_DECREASE 0 of 32). One example, TR02291: 89.1% on RECOVERY, 0.13% on the true PRESSURE_WARNING, cost 6.65.
- **Say:** a very small true-class probability is expensive even when the leading prediction is uncertain (the worst case, TR03697, cost 7.36 with a top probability of only 35.6%). Bootstrap 95% interval 1.319-1.458 for this fixed ensemble. Rare classes have few examples, so their rates are noisy.
- **If asked:** *how is -ln(0.0013) about 6.65?* ln(1/0.0013). *What would fix rare classes?* Not tested; class weighting or calibration are next steps.

### 10. Five sampled futures per held-out prefix (0:55)
- **On the slide:** the procedure (last 32 observed events, sample one of 14 from the full softmax at temperature 1, append, drop the oldest, repeat 30 steps; 5 draws x 1,300 prefixes) and the TR03264 rollout: real vs two samples, first six events.
- **Say:** the generator sees events only (no future sensors or gaps), so the study makes no claim about timing. The real suffix is used only for diagnostics, never as input.
- **If asked:** *why not use the tuned Transformer?* See decision C1. *Why a fresh GRU?* The best deep models need sensor inputs that do not exist after the first generated step; the project PDF allows a reduced event model.

### 11. The generator learns adjacent transitions, with a recovery bias (0:55)
- **On the slide:** the Jensen-Shannon table: real 0; GRU samples 0.0057 (event frequencies), 0.0100 (adjacent pairs), 0.0128 (pairs ten steps apart); shuffled real suffix 0, 0.0639, 0.0135. A bar for RECOVERY real 30.1% vs generated 35.6%.
- **Say:** the shuffle control keeps every system's counts and destroys order; the GRU beats it clearly at lag 1 and barely at lag 10, so local order is learned and longer-range order is not demonstrated. Pooled statistics can hide per-system failures.
- **If asked:** *three diagnostics?* Frequency JS, ordered-pair JS at two lags, and adjacent-repeat and lag-10 equality rates (39.75% real vs 40.17% sampled; 22.38% vs 23.67%).

### 12. Diversity, limitations and conclusion (0:45)
- **On the slide:** diversity table (duplicate 30-event continuations: 0 of 1,300 real, 0 of 6,500 generated; 12-event windows seen in training: 18.9% real vs 20.5% generated). Three limitations: one test set and one validation split, the 0.04-0.055 test gap unexplained, the generator is event-only. Conclusion: recent history gives the gain, transitions out of frequent states are the hard part; the deep models are about 0.10 better than the classical model on validation.
- **Say:** zero exact duplicates and a small excess of local reuse argue against whole-sequence copying but do not rule out near-copies.

### Decision questions for C (answer these first)

- **C1. Which model do we roll out?** The report rolls out a fresh event-only GRU. The saved tuned checkpoints (`results/ckpt/`) are unused.
  - (a) Keep the event-only GRU (recommended: the study is done, the results are reproducible, the PDF allows it)
  - (b) Add a rollout from an event-only Transformer for comparison [run needed]
  - (c) Roll out the saved tuned GRU with sensors and gaps held at their last observed values (not realistic; mention only)
  - Answer:
- **C2. The recovery bias (35.6% vs 30.1%).** Do we only report it, or try a fix?
  - (a) Report it as the main failure mode (recommended)
  - (b) A small temperature sweep to see if it shifts the bias [run needed]
  - Answer:
- **C3. Time gaps.** The generator makes no time claims. Say so on slide 10, or add a gap model so the PDF's "temporal behaviour" diagnostics apply?
  - (a) State it as scope (recommended)
  - (b) Add a gap head [run needed; likely too late]
  - Answer:
- **C4. Figures.** The current slides are tables only. Which charts do we add?
  - (a) Per-class loss bars (slide 9), RECOVERY real vs generated (slide 11), the ablation bars from B (recommended)
  - (b) Tables only
  - Answer:
- **C5. Rare classes.** CONTROL_ALERT (0 of 10) and LOAD_DECREASE (0 of 32) are never the top choice. Do we only report this, or add one sentence on why (few examples, small share of loss)?
  - (a) Report it with the counts and name it a limitation (recommended; nothing new to run)
  - (b) Check per-class calibration on validation [analysis only]
  - Answer:
- **C6. Report fixes.** The README says the weight files "were absent at the Part C base commit"; they are now in `results/ckpt/` (Part B's commit `1f786cd`). Update that sentence? Anything else in the report you want to revise now that Part B's notes and checkpoints are merged?
  - Answer:
- **C7. Slide tooling.** Keep `report/render.py` (Markdown to PDF), or build the final slides in another tool for charts?
  - Answer:
- **C8. Which two examples for the rollout slide?** Currently TR03264 (a recovery run) and TR00016. The rule that picked them was fixed before looking at rollout results. Keep both on slides or only TR03264?
  - Answer:

## Team questions (everyone)

- **T1. Slot length and date.** What is the time limit and the slide-submission deadline? We assume 10 minutes and a PDF; please confirm with the teaching team.
  - Answer: 10 minutes, PDF slides (Rui's assumption; still to confirm with the teaching team)
- **T2. Speaker split.** A: slides 1-4, B: 5-8, C: 9-12?
  - Answer: yes, as drafted (Rui)
- **T3. One narrative.** Does everyone agree on the closing message: "recent event history gives most of the gain; deep sequence models are about 0.10 better than the classical model on validation; changes of event are the hard part; the generator learns local order but over-produces RECOVERY"?
  - Answer:
- **T4. Test-set statement.** Everyone should say the same thing: "every model was scored on the test set once, at the end; nothing was tuned on it. We also looked at the test class mix during EDA as a cut sanity check." Agreed?
  - Answer:
- **T5. Rehearsal.** One timed full run-through, and one Q&A round where each member answers about a slide that is not theirs. When?
  - Answer:
- **T6. Oral cross-training.** Each of us must be able to explain the other parts. Who teaches whom? Suggested: Rui explains RoPE, causal masking and the log gap to the others; A explains the cut and the recency features; C explains the Jensen-Shannon diagnostics and the shuffle control. Agree or change.
  - Answer:
- **T7. The extra files.** Should the `message.md` hand-off note go into the repo, or stay local? (Suggested: stay local.)
  - Answer:

## To build

| Figure | For slide | Source |
| --- | --- | --- |
| Class and transition bars | 2 | `notebooks/01_eda.ipynb` (A) |
| Cut diagram | 3 | new (A) |
| Baseline and LightGBM table plus feature ablation | 4 | `results/results.csv`, `results/preds/lgbm_*` (A) |
| GRU and Transformer diagrams | 5 | new (B) |
| Search flow and chosen configurations | 6 | `results/tuning/`, `notes/part_B_handoff.md` (B) |
| Ablation bars | 7 | `results/results.csv` rows with notes starting "ablation:" (B) |
| Results table | 8 | numbers above (B) |
| Per-class loss bars and TR02291 box | 9 | `results/part_c/class_errors.csv`, `largest_errors.csv` (C) |
| Rollout table | 10 | `results/part_c/generation.json` (C) |
| JS bars and RECOVERY bars | 11 | `results/part_c/generation.json` (C) |

## Open items for the doc owner

1. Merge the answers above into the slide list and send the final version to everyone.
2. Decide whether `report/presentation.md` is rewritten to match the 12 slides.
3. Update `notes/oral_prep.md` with any answers that change what we say.
