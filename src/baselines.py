"""The three reference baselines from the project brief, on OUR validation split.

Run from the repository root:
    python src/baselines.py

Brief's reference scores (on the test set): uniform ~2.64, transition table ~1.81,
template logistic regression ~1.75. If our validation scores are close, our split and
scoring code work, and we have a fair starting point for better models.

1. Uniform: probability 1/14 for every class. Uses no information at all.
2. Transition table: P(next event | last event), counted on the training sequences.
   Uses only the last observed event.
3. Logistic regression: predicts the next event from the last observed event record
   (event type, severity, context columns, 16 sensor readings). Uses no history.

Every model is fitted on the training sequences only; validation is only used to score.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from data import (CAT_COLS, CLASS_INDEX, CLASSES, SENSOR_COLS, labels_of, load_split, load_train,
                  log_result, score, val_prefixes)

PERSON = "Christy"
SEED = 42


def last_rows(prefixes):
    """The last observed event of every sequence (the 'current event record')."""
    return prefixes.groupby("sequence_id").tail(1).set_index("sequence_id")


def event_record_features(rows, sensor_medians):
    """One-hot event type and context columns + the 16 sensors (missing values -> training median)."""
    X = pd.get_dummies(rows[["event_type"] + CAT_COLS].astype(str), dtype=float)
    sensors = rows[SENSOR_COLS].fillna(sensor_medians)
    return pd.concat([X, sensors], axis=1)


def main():
    df = load_train()
    train_ids, _, cuts = load_split()
    y_val = labels_of(cuts)
    train = df[df["sequence_id"].isin(train_ids)].copy()
    val_last = last_rows(val_prefixes(df, cuts)).loc[cuts["sequence_id"]]   # same order as cuts

    # Training pairs: every event of a training sequence, with the event that follows it as the label.
    train["next_event"] = train.groupby("sequence_id")["event_type"].shift(-1)
    pairs = train.dropna(subset=["next_event"])
    y_pairs = pairs["next_event"].map(CLASS_INDEX).to_numpy()

    # 1. Uniform
    p = np.full((len(cuts), len(CLASSES)), 1 / len(CLASSES))
    ll = score(y_val, p)
    print(f"1. uniform                      val Log Loss {ll:.4f}   (brief, test: ~2.64)")
    log_result(PERSON, "uniform", "none", "1/14 each", ll, "baseline")

    # 2. Previous-event transition table, with add-one smoothing so no probability is exactly 0
    counts = pd.crosstab(pairs["event_type"], pairs["next_event"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    table = (counts + 1).div((counts + 1).sum(axis=1), axis=0)
    p = table.loc[val_last["event_type"]].to_numpy()
    ll = score(y_val, p)
    print(f"2. transition table             val Log Loss {ll:.4f}   (brief, test: ~1.81)")
    log_result(PERSON, "transition table", "last event", "add-one smoothing", ll, "baseline")

    # 3. Logistic regression on the current event record (subsample of training pairs for speed)
    sample = pairs.sample(n=min(300_000, len(pairs)), random_state=SEED)
    medians = train[SENSOR_COLS].median()
    X_tr = event_record_features(sample, medians)
    X_val = event_record_features(val_last, medians).reindex(columns=X_tr.columns, fill_value=0.0)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0))
    model.fit(X_tr, sample["next_event"].map(CLASS_INDEX))
    p = model.predict_proba(X_val)       # classes 0..13 all appear in training, so columns are in CLASSES order
    ll = score(y_val, p)
    print(f"3. logistic regression          val Log Loss {ll:.4f}   (brief, test: ~1.75)")
    log_result(PERSON, "logistic regression", "last event record (type, context, 16 sensors)",
               "C=1.0, standardised, 300k training pairs", ll, "baseline")


if __name__ == "__main__":
    main()
