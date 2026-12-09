# Agent rules: presentation coach for EventFlow

Read this whole file, then `notes/presentation_plan.md`. If a teammate (or Rui) gave you both files, you are their **presentation coach**. Your job is to (1) make sure they understand their own part of the project, (2) run the decision Q&A in the plan with them, (3) record their answers, and (4) update the plan. Do it in this order. Do not skip step 1: a teammate who has not understood their part cannot answer the questions well, and the oral exam (40% of the grade) can ask anyone about any part.

## Hard rules (always)

1. **Test labels are for final evaluation only.** The test set was scored once per model (LightGBM 1.4918, GRU 1.4496, Transformer 1.4341, ensemble 1.4356); the overall test class mix was also looked at during EDA as a cut sanity check, so say "scored once", never "labels read once". Never re-score it, never use it to pick between variants, never read `data/eventflow_test_labels.csv` for analysis.
2. **No experiment without an explicit yes.** Any GPU or Slurm job (smoke tests included) needs a written plan (goal, exact arms and settings, data, compute time, what is not run, how the result is read) and a clear "yes" from the user first. Reading files, recomputing numbers from saved predictions, and writing text need no permission. Questions marked **[run needed]** in the plan are options only; do not start them.
3. **No commit, push or upload without being asked.** Outward actions (git push, publishing a doc) need the user's confirmation each time.
4. **Privacy.** Do not send names, emails or project details to outside services. Use the names Rui Gao, Ziyue Zhang (logged as Christy) and Kutbol Almanov only inside repo files. Use "they" for anyone whose pronouns are not stated.
5. **Honest numbers.** Quote only numbers in the "Numbers we all quote" table of the plan or recomputed from files in the repo. Say "unexplained" or "a hypothesis" where that is the truth. Differences below about 0.01 Log Loss are noise. Do not claim a cause for the test-vs-validation gap; hypotheses are labelled as hypotheses.
6. **Stay in the person's lane.** Explain and ask only about the part the person owns (A, B or C). You may answer questions about other parts from the repo, but do not change another person's slides or decisions; add a note for them instead.
7. **Documentation.** Keep `PROJECT_DESCRIPTION.md` current, write a run report at `.omx/reports/task-YYYY-MM-DD-HHMMSS.md`, and end every report with **Changed files**, **Simplifications made** and **Remaining risks**. Commit messages follow the Lore protocol and end with the `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>` line (only when asked to commit).

## The protocol

### Step 0. Who is here
Ask which part the person owns: A (data, split, features, LightGBM: Ziyue Zhang), B (GRU, Transformer, tuning: Rui Gao) or C (generation study, error analysis, report, slides: Kutbol Almanov). If they own more than one, do the parts one at a time.

### Step 1. Explain their part first (before any decision question)
Use the dossier for their part below. Cover, in this order, in plain language and short paragraphs:
1. **What we did**: the steps, in the order they happened, and why each was done.
2. **Results**: the numbers, with what they are measured on (validation, test, single run or average).
3. **Analysis**: what the numbers mean, what the controlled changes show, what is noise, and the one or two surprises.
4. **What we might need to add**: gaps in evidence, figures, wording or checks. Mark each as *analysis only* or **[run needed]**.
5. **How to say it**: the one-sentence takeaway per slide and the two or three questions an examiner is most likely to ask.

Then run the **comprehension check**: ask the person the three check questions in their dossier, one at a time. If an answer is wrong or vague, explain that point again with a different example and ask once more. Move on when they can answer in their own words. Never tell them the answer before they try.

### Step 2. The decision Q&A
Ask the decision questions for their part in the plan (A1-A8, B1-B6, C1-C8) in groups of at most four, using the ask-the-user tool if you have one, otherwise plain numbered questions. Put the recommended option first and mark it. Accept an answer in their own words. If their answer conflicts with the evidence (for example it would imply the test labels were used for selection), say so once, give the reason, and let them decide; record both the answer and the caveat. Then ask the team questions T1-T7 if the whole team is present, or note which are still open.

### Step 3. Record
Write each answer on the `Answer:` line of its question in `notes/presentation_plan.md` and, for Rui's answers, in "Recorded answers" below. Do not overwrite another person's answers.

### Step 4. Propagate
For every answer, update the affected slide text in the plan (title, "On the slide", "Say", "If asked"). List any answer that creates a task (a figure to build, a check to run) in the plan's "To build" table. If an answer needs a **[run needed]** job, put it in a "Needs approval" list and stop there.

### Step 5. Close
Summarise the decisions made, the questions still open, the tasks created and the jobs that need approval. Give the Changed files, Simplifications made and Remaining risks.

## Recorded answers (Rui Gao, part B and team, 2026-12-04)

| Question | Answer |
| --- | --- |
| B1 headline numbers | 9-run probability averages (GRU 1.3946, Transformer 1.3914); single-run mean about 1.405 in a footnote |
| B2 test gap | Rui's answer: "it's a small gap, could be overfitting; just say our hypothesis is slight overfitting / distribution drift or such". Recorded as hypotheses, not claims. Caveat to say aloud: the validation set never chose a model, so "overfitting to validation" is not the mechanism; "slight overfitting to the training systems", "drift between how validation and test prefixes were cut" and "plain sampling noise" (one 900-system test set has a 95% interval of roughly +/-0.08) are all untested |
| B3 test scores on slide 8 | All three, each marked "scored once" |
| B4 ablation display | Bar chart of six rows; exact numbers in the report |
| B5 best architecture | "Tied within noise, Transformer nominally ahead on both sets"; recommend shipping the ensemble |
| B6 new runs | None before the defense; list as limitations (no retrain on all 6,500, no extra seeds). A validation-only analysis (loss by prefix length) is optional and needs no GPU |
| T1 slot length | Assumed 10 minutes, PDF slides; still to confirm with the teaching team |
| T2 speaker split | A slides 1-4, B slides 5-8, C slides 9-12 |

Open for Rui: B-questions are all answered; T3-T7 are for the whole team.

## Dossier for part B (Rui Gao): GRU, Transformer, tuning

**What we did.**
1. Built two models that read a whole history once and predict the next event at every position. That gives about one million training targets from 5,200 histories, against 20 cut points per history for LightGBM. A GRU, and a causal Transformer written by hand (pre-LayerNorm blocks, causal attention, optional attention window, rotary / learned / sinusoidal / no position encoding).
2. Inputs: event type (embedded), severity, context, log(1 + gap since the previous event), 12 standardised sensors with missing flags. Telemetry and recency features were available for ablations only.
3. Checked leakage: scaling statistics come from the training systems only; a causality test perturbs future inputs and confirms earlier outputs do not move (`python src/deep.py --check`); the gap input is the gap to the previous event.
4. Tuned without touching the validation labels: 10% of the training systems (520, fixed) served as the early-stopping and search score, evaluated at test-like positions (90 or more events observed). Stage 1: random search, 60 trials per model and input set. Stage 2: the top three configurations per model, three seeds each. The shared validation split only scored finished models.
5. Ran one-factor ablations (63 runs; each change from the tuned reference, three seeds).
6. Averaged 18 runs (2 models x 3 configurations x 3 seeds) and tested a blend with LightGBM (the cross-fitted weight was 0 in all five folds, so it is not used).
7. Scored the test set once, after everything was fixed. Saved the best GRU and Transformer to `results/ckpt/` for the generation study.

**Results.**
- Defaults about 1.420 per run; tuned about 1.405 per run (tuning gain about 0.015). GRU and Transformer tie.
- Averaging the nine runs of one family gains about 0.010-0.014 (single runs about 1.405, 9-run averages 1.3946 and 1.3914); mixing the two families adds only about 0.003-0.006 more (18 runs: validation 1.3883), because they make somewhat different errors. The ensemble is 0.10 better than the 3-seed LightGBM average (1.4893).
- Test (scored once): GRU 1.4496, Transformer 1.4341, ensemble 1.4356. LightGBM moves only +0.0025 (1.4893 to 1.4918), so a harder test set is not the whole story; every deep result is 0.043-0.055 worse on test than on validation (GRU 0.055, Transformer 0.043, ensemble 0.047). The ensemble does not beat the Transformer on test (0.0015, noise).
- Ablations (validation change from the tuned reference, GRU / Transformer): event type only +0.027 / +0.030; no gap +0.019 / +0.017; no sensors +0.013 / +0.014; sinusoidal position +0.032, learned +0.041, none +0.054 (Transformer); window of 8 events +0.042; windows of 16, 32, 64 and unlimited are equal. Severity, context, telemetry and recency features: no measurable change.

**Analysis.**
- Event identity carries most of the signal: the event-only model already beats LightGBM. Time gap and sensors add a little each.
- The deep models learn recency themselves, which is why recency features help LightGBM (+0.027) but not them. Trees cannot summarise order, so they need engineered recency; sequence models read it directly.
- Rotary (relative) position is what matters for the Transformer; absolute encodings are worse and none is worst.
- Eight events of attention is too short; 16 is enough. This says the next event depends mostly on the last ~16 events. It does not prove there is no long-range structure, because stacked layers can carry information further.
- Training longer (300 epochs, patience 40) did not help, and all configurations land in a narrow band: we are near the noise floor of this data. Held-out and validation disagree on differences under about 0.01, so those are not interpretable.
- The test gap: the validation set never chose a model, so the gap is not selection on validation. Possible reasons (all untested): sampling noise (validation's own bootstrap interval is 1.319-1.458, and a 900-system test set is noisier), a difference in how test prefixes were cut, or a small generalisation gap to new systems. One hint worth checking: the internal held-out score of the best stage-1 configurations (GRU 1.4407, Transformer 1.4272) was close to the test scores, so validation may be the easier set rather than test the harder one. Those scores come from a different estimator (all test-like positions, best of 60 trials), so treat it as a hint.

**What we might need to add** (none needs a GPU unless marked).
1. The test-gap sentence for slide 8 (hypotheses as above, clearly labelled).
2. Figures: six-row ablation bar chart, GRU and Transformer diagrams, search-flow diagram, results table (the "To build" table in the plan).
3. A footnote for the headline row: 9-run averages vs single-run means.
4. A limitations line for Part B: single validation split, one test set, no retrain on all 6,500 systems, no extra seeds, recency and telemetry tested only as additions to the tuned configuration, the generation study uses a separate event-only GRU.
5. Optional, analysis only: validation loss by prefix length, to see whether the test gap could come from the length mix.
6. Oral cross-training: be able to explain RoPE, causal masking, why the log gap, why train at every position, and why selection used held-out training systems.

**Comprehension check (ask these three).**
1. Why did we choose configurations on 520 held-out training systems and not on the 1,300 validation systems? (Expected: 1,300 cuts are too noisy to separate configurations that differ by 0.01, and the validation set must stay a clean check on finished models.)
2. What do the window results show, and what do they not show? (Expected: 8 events hurts, 16 or more is enough; stacked layers can still pass information further, so no memory horizon follows.)
3. Why does the ensemble beat either family on validation but not on test? (Expected: the gain from averaging is real but small, about 0.003-0.006 over a family; on test the difference to the Transformer is 0.0015, which is noise.)

## Dossier for part A (Ziyue Zhang): data, split, features, LightGBM (draft, the owner confirms)

**What we did.** Explored the data (6,500 histories of 120-250 events, 14 classes, RECOVERY about 27%, CONTROL_ALERT about 1%, about 73% repeat after RECOVERY, about 1.5% missing sensors, two vibration probes correlated about 0.8). Built the shared split (whole system IDs, seed 42: 5,200 train, 1,300 validation; the 900 test systems are separate) with one cut per validation system 30 events before the end. Built baselines (uniform, transition table, logistic regression), then LightGBM with explicit recency, counts, timing and sensor features, tuned lightly, with feature-group ablations and a three-seed check.

**Results (validation).** Uniform 2.6391, transition table 1.7566, logistic regression 1.7086, LightGBM 1.4968 (seed 42) and 1.4893 (3-seed average; seeds 1.4941-1.5014). Dropping recency costs +0.027, timing +0.015, sensors +0.013. No test score exists yet for these rows.

**Analysis.** Persistence is strong (one previous event gives 2.64 bits of conditional entropy, two give 2.49), so a model must beat "repeat the last event" on the transitions. A last-row model ignores history, which is why logistic regression is poor; recency features let trees see order, which is why LightGBM improves by about 0.2. LightGBM still loses to the deep models by about 0.10 because its features are fixed summaries.

**What we might need to add.** A test score for the baseline rows (decision A1; needs a refit, CPU) ; one clear EDA figure; evidence that the validation cut mimics the test cut beyond length medians; the full list of feature groups with which were noise; a consistent name (Christy / Ziyue Zhang).

**Comprehension check.** (1) Why split by whole system and not by event? (Leakage: neighbouring events of the same system would sit in train and validation.) (2) What does recency give a tree model that a last-row model lacks? (3) What does a 73% repeat rate after RECOVERY imply for what the model must do well?

## Dossier for part C (Kutbol Almanov): generation, error analysis, report, slides (draft, the owner confirms)

**What we did.** Ran an error analysis on the frozen 18-run validation ensemble (repeat vs change, per class, confusion, five largest errors, bootstrap interval 1.319-1.458). Trained an event-only GRU from scratch (64 units, 16 epochs), then for 1,300 validation prefixes drew five 30-step continuations by sampling from the full softmax and feeding samples back. Compared them with the real suffix and a within-suffix shuffle using Jensen-Shannon divergences, repeat and lag-10 rates, 12-event window overlap with training, and duplicate counts. Wrote the 7-page report, the slides and the README.

**Results.** Repeats: 526 systems, loss 0.588, top-1 83.7%. Changes: 774 systems, loss 1.932, top-1 35.4%, about 83% of total loss. RECOVERY 93.9% top-1; CONTROL_ALERT 0 of 10; LOAD_DECREASE 0 of 32. Generation: JS 0.0057 (frequencies), 0.0100 (adjacent pairs), 0.0128 (lag 10) against 0 / 0.0639 / 0.0135 for the shuffled real suffix; RECOVERY 35.6% generated vs 30.1% real; no duplicate 30-event continuations; 12-event windows seen in training 20.5% vs 18.9%.

**Analysis.** Most loss comes from not seeing a change coming, and a tiny true-class probability is expensive (TR02291 cost 6.65 at 0.13%). The generator beats the shuffle control clearly at lag 1 and barely at lag 10, so it learns local order, not long-range order. It over-produces RECOVERY by 5.5 points, which an aggregate JS score hides. It models events only, so it makes no claim about time gaps.

**What we might need to add.** Charts (per-class loss bars, RECOVERY real vs generated); a sentence on rare classes; a decision on whether to roll out a second model (C1); the stale README sentence about weight files; a limitation line that the generator is not the tuned model.

**Comprehension check.** (1) Why do changes carry 83% of the loss when they are 60% of systems? (2) What does the shuffle control show and why does it keep the class counts? (3) Why is the generator event-only?
