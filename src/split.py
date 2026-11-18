"""Make the shared train/validation split for EventFlow.

Run from the repository root:
    python src/split.py

Outputs (everyone in the team uses these files, so all models are compared fairly):
    splits/train_ids.csv  - sequence_ids used for training (80%)
    splits/val_ids.csv    - sequence_ids used for validation (20%)
    splits/val_cuts.csv   - for each validation sequence: how many events are observed
                            (prefix_len) and the true next event (the label)

Why split by sequence and not by row?
    Rows from the same history are strongly related. If some events of a history were in
    training and the rest in validation, the model would have "seen" the validation system
    already and the validation score would be too optimistic (data leakage).

Why cut the validation histories?
    Test sequences are prefixes: they stop right before the event to predict. To make
    validation look like the test set, we cut each validation history at a random point and
    use the event right after the cut as the label.

    Where to cut: the test prefix lengths (90-220, median 155) are exactly the training
    history lengths (120-250, median 185) minus 30, with the same spread. So the test set
    looks like full histories with their last 30 events removed. We do the same: each
    validation history is cut 30 events before its end. The 30 removed events are also the
    "real continuations" we compare against in the generative analysis.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
VAL_FRACTION = 0.2
HOLDOUT = 30  # events removed from the end of each validation history (matches the test set)
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SPLITS = ROOT / "splits"


def main():
    rng = np.random.default_rng(SEED)
    SPLITS.mkdir(exist_ok=True)

    train = pd.read_csv(DATA / "eventflow_train.csv", usecols=["sequence_id", "event_index", "event_type"])
    test = pd.read_csv(DATA / "eventflow_test.csv", usecols=["sequence_id"])

    # 1. Split the sequence ids 80/20 at random.
    ids = np.sort(train["sequence_id"].unique())
    rng.shuffle(ids)
    n_val = int(len(ids) * VAL_FRACTION)
    val_ids, train_ids = np.sort(ids[:n_val]), np.sort(ids[n_val:])
    pd.DataFrame({"sequence_id": train_ids}).to_csv(SPLITS / "train_ids.csv", index=False)
    pd.DataFrame({"sequence_id": val_ids}).to_csv(SPLITS / "val_ids.csv", index=False)

    # 2. Choose a cut point for every validation sequence.
    test_prefix_lens = test.groupby("sequence_id").size().to_numpy()
    train = train.sort_values(["sequence_id", "event_index"])
    events = train.groupby("sequence_id")["event_type"].apply(list)

    rows = []
    for sid in val_ids:
        seq = events[sid]
        k = len(seq) - HOLDOUT  # observe the first k events, predict event k
        rows.append({"sequence_id": sid, "prefix_len": k, "next_event": seq[k]})
    cuts = pd.DataFrame(rows)
    cuts.to_csv(SPLITS / "val_cuts.csv", index=False)

    print(f"train sequences: {len(train_ids)} | validation sequences: {len(val_ids)}")
    print(f"validation prefix length: min {cuts.prefix_len.min()}, median {cuts.prefix_len.median():.0f}, max {cuts.prefix_len.max()}")
    print(f"test prefix length:       min {test_prefix_lens.min()}, median {np.median(test_prefix_lens):.0f}, max {test_prefix_lens.max()}")


if __name__ == "__main__":
    main()
