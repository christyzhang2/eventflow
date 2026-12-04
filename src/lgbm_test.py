"""Final LightGBM test predictions, and the one-time test score.

Run from the repository root:
    python src/lgbm_test.py           # 1. retrain the final LightGBM, save test probabilities (no test labels read)
    python src/lgbm_test.py --score   # 2. score the saved probabilities on the test labels ONCE and log the result

Which model: exactly the LightGBM reported in the report (1.4893 validation) - all feature groups,
lr 0.03, 15 leaves, min 200 samples per leaf, seeds 42, 1 and 2, probabilities averaged. Each seed is
trained with the same steps as src/lgbm.py (same cut points, same early-stopping split), and step 1 checks
that the averaged validation score reproduces 1.4893 before anything is saved. Nothing is tuned on the test set.
"""
import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data import CLASS_INDEX, CLASSES, DATA, ROOT, labels_of, load_split, load_train, log_result, score
from features import CATEGORICAL, FEATURE_GROUPS, features_at
from lgbm import training_rows

PERSON = "Ziyue Zhang"
SEEDS = (42, 1, 2)
REPORTED_VAL = 1.4893
PREDS = ROOT / "results" / "preds"


def train_one(df, train_ids, seed):
    """Same steps as src/lgbm.py with --lr 0.03 --leaves 15 --min_leaf 200 --seed <seed>."""
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(train_ids))
    rng.shuffle(ids)
    stop_ids, fit_ids = set(ids[: len(ids) // 10]), set(ids[len(ids) // 10:])
    fit_rows, stop_rows = training_rows(df, fit_ids, rng), training_rows(df, stop_ids, rng)
    cols = [c for cs in FEATURE_GROUPS.values() for c in cs]
    X_fit, X_stop = (features_at(df, r)[cols] for r in (fit_rows, stop_rows))
    params = dict(objective="multiclass", num_class=len(CLASSES), learning_rate=0.03, num_leaves=15,
                  min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=1.0, seed=seed, num_threads=4, verbose=-1)
    d_fit = lgb.Dataset(X_fit, fit_rows["label"], categorical_feature=CATEGORICAL)
    d_stop = lgb.Dataset(X_stop, stop_rows["label"], categorical_feature=CATEGORICAL, reference=d_fit)
    model = lgb.train(params, d_fit, num_boost_round=3000, valid_sets=[d_stop],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
    return model, cols


def predict():
    df = load_train()
    train_ids, _, cuts = load_split()
    val_rows = pd.DataFrame({"sequence_id": cuts["sequence_id"], "event_index": cuts["prefix_len"] - 1})
    test = load_train("eventflow_test.csv")
    test_rows = test.groupby("sequence_id").tail(1)[["sequence_id", "event_index"]].reset_index(drop=True)
    X_test_all = features_at(test, test_rows)                # features of each test prefix's LAST observed event

    p_val, p_test = [], []
    for seed in SEEDS:
        model, cols = train_one(df, train_ids, seed)
        p_val.append(model.predict(features_at(df, val_rows)[cols], num_iteration=model.best_iteration))
        p_test.append(model.predict(X_test_all[cols], num_iteration=model.best_iteration))
        print(f"seed {seed}: {model.best_iteration} trees, validation Log Loss {score(labels_of(cuts), p_val[-1]):.4f}", flush=True)

    val = score(labels_of(cuts), np.mean(p_val, 0))
    print(f"3 seeds averaged, validation Log Loss {val:.4f} (reported: {REPORTED_VAL})")
    if abs(val - REPORTED_VAL) > 0.002:
        sys.exit("Validation score does not reproduce the reported model - not saving test predictions.")
    np.save(PREDS / "lgbm_final_test.npy", np.mean(p_test, 0))
    test_rows[["sequence_id"]].to_csv(PREDS / "lgbm_final_test_ids.csv", index=False)
    print("saved results/preds/lgbm_final_test.npy (900 x 14). Test labels were NOT read.")


def score_once():
    p = np.load(PREDS / "lgbm_final_test.npy")
    ids = pd.read_csv(PREDS / "lgbm_final_test_ids.csv")["sequence_id"]
    labels = pd.read_csv(DATA / "eventflow_test_labels.csv").set_index("sequence_id").loc[ids, "next_event"]
    ll = score(labels.map(CLASS_INDEX).to_numpy(), p)
    print(f"LightGBM (3 seeds averaged) TEST Log Loss: {ll:.4f}")
    log_result(PERSON, "LightGBM, 3 seeds averaged", "all groups", "lr=0.03, leaves=15, min_leaf=200, seeds 42/1/2",
               ll, "TEST set Log Loss (final evaluation, scored once)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true", help="score the saved test probabilities once")
    score_once() if ap.parse_args().score else predict()
