"""Final test predictions of part B: the average of the 18 `final_*` runs (GRU + Transformer, 6 configs x 3 seeds).

Run from the repository root, after `python src/stage2.py --final`:
    python src/test_ensemble.py             # writes results/preds/ensemble_gru_tr_test.npy  (900 x 14, no label is read)
    python src/test_ensemble.py --score     # ALSO reads eventflow_test_labels.csv, prints the test Log Loss, logs it once

Row order = sorted test sequence_id (the same order as data/eventflow_test_labels.csv and the cache); columns = CLASSES.
The test labels are only for the final evaluation (project PDF section 2.1): use --score once, for the final table.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data import CLASS_INDEX, DATA, ROOT, log_result, score

PERSON = "Rui Gao"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    P = lambda t: np.load(ROOT / "results" / "preds" / f"{t}_test.npy")
    parts = {m: np.mean([P(f"final_{m}_c{c}_s{s}") for c in (1, 2, 3) for s in (0, 1, 2)], 0) for m in ("gru", "transformer")}
    ens = (parts["gru"] + parts["transformer"]) / 2
    assert ens.shape == (900, 14) and np.allclose(ens.sum(1), 1, atol=1e-4)
    np.save(ROOT / "results" / "preds" / "ensemble_gru_tr_test.npy", ens)
    print("saved results/preds/ensemble_gru_tr_test.npy", ens.shape)
    if a.score:
        ids = np.load(ROOT / "cache" / "deep_data.npz")["test_ids"]
        lab = pd.read_csv(DATA / "eventflow_test_labels.csv").set_index("sequence_id").loc[ids, "next_event"]
        y = lab.map(CLASS_INDEX).to_numpy()
        for name, p in (("GRU (9 runs)", parts["gru"]), ("Transformer (9 runs)", parts["transformer"]), ("GRU + Transformer (18 runs)", ens)):
            print(f"TEST Log Loss, {name}: {score(y, p):.4f}")
        log_result(PERSON, "GRU + Transformer ensemble", "base inputs", "18 final runs averaged, trained on the 5,200 split sequences",
                   score(y, ens), "TEST set Log Loss (final evaluation, scored once)")


if __name__ == "__main__":
    main()
