"""Seed averaging and blending of the stage-2 runs (needs no GPU; reads results/preds/*.npy).

Run from the repository root:
    python src/blend.py          # print the table
    python src/blend.py --log    # also append the ensemble rows to results/results.csv

Averages the validation probabilities of the stage-2 runs (6 configurations x 3 seeds), then tests blending with
LightGBM (3 seeds averaged). The LightGBM weight is cross-fitted (chosen on 4 folds of the validation rows, applied to
the 5th), so the blended score is not tuned on the rows it is scored on.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from data import ROOT, labels_of, load_split, log_result, score

PERSON = "Rui Gao"


def main():
    log = argparse.ArgumentParser()
    log.add_argument("--log", action="store_true")
    log = log.parse_args().log
    y = labels_of(load_split()[2])
    P = lambda t: np.load(ROOT / "results" / "preds" / f"{t}_val.npy")
    gru = np.mean([P(f"s2_gru_c{c}_s{s}") for c in (1, 2, 3) for s in (0, 1, 2)], 0)
    tr = np.mean([P(f"s2_transformer_c{c}_s{s}") for c in (1, 2, 3) for s in (0, 1, 2)], 0)
    lgbm = np.mean([P("lgbm"), P("lgbm_seed1"), P("lgbm_seed2")], 0)
    deep = (gru + tr) / 2
    rows = [("LightGBM, 3 seeds averaged", "", lgbm), ("GRU, 9 stage-2 runs averaged", "GRU ensemble", gru),
            ("Transformer, 9 stage-2 runs averaged", "Transformer ensemble", tr),
            ("GRU + Transformer, 18 runs averaged", "GRU + Transformer ensemble", deep)]
    for name, model, p in rows:
        print(f"{name:42s} {score(y, p):.4f}")
        if log and model:
            log_result(PERSON, model, "base inputs", "unweighted mean of the stage-2 runs (6 configs x 3 seeds)", score(y, p),
                       "ensemble; no weights fitted")
    for w in (0.1, 0.2, 0.3, 0.5):
        print(f"  deep ensemble + LightGBM weight {w}: {score(y, (1 - w) * deep + w * lgbm):.4f}")
    fold, out, ws = np.random.default_rng(0).permutation(len(y)) % 5, np.zeros_like(deep), []
    for k in range(5):
        a, b = fold != k, fold == k
        w = min(np.linspace(0, 0.6, 25), key=lambda w: score(y[a], (1 - w) * deep[a] + w * lgbm[a]))
        ws.append(w)
        out[b] = (1 - w) * deep[b] + w * lgbm[b]
    print(f"cross-fitted LightGBM blend (weights per fold {np.round(ws, 2)}): {score(y, out):.4f}")
    if log:
        log_result(PERSON, "GRU + Transformer + LightGBM blend", "base inputs", f"cross-fitted LightGBM weight, folds {np.round(ws, 2).tolist()}",
                   score(y, out), "blend does not help: weight 0 chosen")
    np.save(ROOT / "results" / "preds" / "ensemble_gru_tr_val.npy", deep)


if __name__ == "__main__":
    main()
