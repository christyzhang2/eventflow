"""LightGBM on the history features: our classical (shallow) model.

Run from the repository root:
    python src/lgbm.py                         # all features
    python src/lgbm.py --drop sensors          # ablation: remove one feature group
    python src/lgbm.py --lr 0.03 --leaves 63   # try other hyperparameters

How the training data is made:
    A test sample is "a prefix of a history + the event that comes next". From every training
    history we cut CUTS_PER_SEQ random prefixes (90 events or more, like the test prefixes),
    describe each prefix by the features of its last observed event (src/features.py), and use
    the event right after the cut as the label.

Early stopping:
    10% of the TRAINING sequences are set aside to decide when to stop adding trees. The
    validation split is only used to score the final model, so its score stays honest.
"""
import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data import CLASS_INDEX, CLASSES, ROOT, labels_of, load_split, load_train, log_result, score
from features import CATEGORICAL, FEATURE_GROUPS, features_at

PERSON = "Christy"
SEED = 42
CUTS_PER_SEQ = 20
MIN_PREFIX = 90


def training_rows(df, ids, rng):
    """Random cut points in the given training sequences -> (sequence_id, event_index of the last
    observed event, label = index of the next event)."""
    seqs = df[df["sequence_id"].isin(ids)].groupby("sequence_id")["event_type"].agg(list)
    rows = []
    for sid, events in seqs.items():
        ks = rng.choice(np.arange(MIN_PREFIX, len(events)), size=CUTS_PER_SEQ, replace=False)  # observe 0..k-1, predict k
        rows += [(sid, k - 1, CLASS_INDEX[events[k]]) for k in ks]
    return pd.DataFrame(rows, columns=["sequence_id", "event_index", "label"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", nargs="*", default=[], choices=list(FEATURE_GROUPS), help="feature groups to remove")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--min_leaf", type=int, default=50)
    ap.add_argument("--seed", type=int, default=SEED, help="random seed (cut points, early-stopping split, bagging)")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    df = load_train()
    train_ids, _, cuts = load_split()
    train_ids = np.array(sorted(train_ids))
    rng.shuffle(train_ids)
    stop_ids, fit_ids = set(train_ids[: len(train_ids) // 10]), set(train_ids[len(train_ids) // 10:])

    fit_rows, stop_rows = training_rows(df, fit_ids, rng), training_rows(df, stop_ids, rng)
    val_rows = pd.DataFrame({"sequence_id": cuts["sequence_id"], "event_index": cuts["prefix_len"] - 1})
    y_val = labels_of(cuts)

    cols = [c for g, cs in FEATURE_GROUPS.items() if g not in args.drop for c in cs]
    cats = [c for c in CATEGORICAL if c in cols]
    X_fit, X_stop, X_val = (features_at(df, r)[cols] for r in (fit_rows, stop_rows, val_rows))
    print(f"training samples {len(X_fit)}, early-stopping samples {len(X_stop)}, validation {len(X_val)}, "
          f"features {len(cols)}", flush=True)

    params = dict(objective="multiclass", num_class=len(CLASSES), learning_rate=args.lr, num_leaves=args.leaves,
                  min_data_in_leaf=args.min_leaf, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=1.0, seed=args.seed, num_threads=4, verbose=-1)
    d_fit = lgb.Dataset(X_fit, fit_rows["label"], categorical_feature=cats)
    d_stop = lgb.Dataset(X_stop, stop_rows["label"], categorical_feature=cats, reference=d_fit)
    model = lgb.train(params, d_fit, num_boost_round=3000, valid_sets=[d_stop],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)])

    p_val = model.predict(X_val, num_iteration=model.best_iteration)
    ll = score(y_val, p_val)
    dropped = ", ".join(args.drop) if args.drop else "none"
    print(f"\nLightGBM: {model.best_iteration} trees, validation Log Loss {ll:.4f} (dropped: {dropped})")

    preds = ROOT / "results" / "preds"
    preds.mkdir(exist_ok=True)
    tag = "lgbm" + ("_no_" + "_".join(args.drop) if args.drop else "") + ("" if args.seed == SEED else f"_seed{args.seed}")
    np.save(preds / f"{tag}_val.npy", p_val)
    if not args.drop:
        imp = pd.Series(model.feature_importance("gain"), index=cols)
        group_imp = {g: imp[[c for c in cs if c in cols]].sum() for g, cs in FEATURE_GROUPS.items() if g not in args.drop}
        print("importance by feature group (share of total gain):")
        print((pd.Series(group_imp) / imp.sum()).sort_values(ascending=False).round(3).to_string())
    log_result(PERSON, "LightGBM", f"all groups minus: {dropped}",
               f"lr={args.lr}, leaves={args.leaves}, min_leaf={args.min_leaf}, trees={model.best_iteration}, "
               f"{CUTS_PER_SEQ} cuts/seq, seed={args.seed}", ll, args.note)


if __name__ == "__main__":
    main()
