"""Random hyper-parameter search for the GRU and the Transformer.

Run from the repository root (on a GPU node, see slurm/tune.sbatch):
    python src/tune.py --model gru --inputs sev,gap,sens,miss,ctx --trials 60 --name gru_base
    python src/tune.py --model transformer --inputs sev,gap,sens,miss,ctx,rec --trials 60 --name tr_rec

Stage 1 of the tuning procedure. Every trial trains one randomly drawn configuration (one seed) and is
judged ONLY on the held-out training sequences (test-like positions, see src/deep.py). The shared
validation split is never touched here, so choosing among many configurations cannot overfit it.
Stage 2 (re-running the best few configurations with 3 seeds and scoring them on the validation split)
is done with src/deep.py.

All trials are appended to results/tuning/<name>.csv: that file is the tuning log for the report.
The same seed gives the same list of configurations, so a search can be reproduced exactly.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import deep
from deep import Tensors, get_parser, heldout_nll, make_model, train
from deep_data import load_cache


def draw(model, rng):
    """One random configuration. Ranges follow common practice for small sequence models."""
    cfg = dict(
        d_model=int(rng.choice([64, 128, 192, 256])),
        layers=int(rng.choice([1, 2, 3] if model == "gru" else [2, 3, 4, 6])),
        dropout=round(float(rng.uniform(0.0, 0.4)), 3),
        lr=float(f"{10 ** rng.uniform(np.log10(3e-4), np.log10(3e-3)):.2g}"),
        wd=float(f"{10 ** rng.uniform(-3, -1):.2g}"),
        label_smooth=float(rng.choice([0.0, 0.0, 0.05])),
        batch=int(rng.choice([16, 32, 64])),
    )
    if model == "transformer":
        cfg.update(heads=int(rng.choice([2, 4, 8])), pos=str(rng.choice(["rope", "learned", "sin", "none"])),
                   window=int(rng.choice([0, 0, 16, 32, 64])))
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["gru", "transformer"], required=True)
    ap.add_argument("--inputs", default="sev,gap,sens,miss,ctx")
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--search_seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    t = ap.parse_args()

    rng = np.random.default_rng(t.search_seed)
    cache = load_cache()
    inputs = [s for s in t.inputs.split(",") if s]
    D = Tensors(cache, "train", inputs)
    pos_of = {s: i for i, s in enumerate(D.ids)}
    train_ids = sorted(set(__import__("pandas").read_csv(deep.ROOT / "splits" / "train_ids.csv")["sequence_id"]))
    ids = np.array(train_ids)[np.random.default_rng(0).permutation(len(train_ids))]   # same held-out 10% as deep.py
    to_idx = lambda s: torch.tensor(sorted(pos_of[x] for x in s), device=deep.DEV)
    stop_idx, fit_idx = to_idx(ids[:len(ids) // 10]), to_idx(ids[len(ids) // 10:])

    out = deep.ROOT / "results" / "tuning" / f"{t.name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["trial", "model", "inputs", "d_model", "layers", "dropout", "lr", "wd", "label_smooth", "batch",
              "heads", "pos", "window", "params", "best_epoch", "heldout_nll", "seconds"]
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fields)
        if new:
            w.writeheader()
        for k in range(t.trials):
            cfg = draw(t.model, rng)                      # always draw, so a restarted search stays reproducible
            a = get_parser().parse_args([])
            vars(a).update(cfg, model=t.model, inputs=inputs, epochs=t.epochs, patience=t.patience, seed=k)
            torch.manual_seed(k)
            m = make_model(a, cache["cards"], D.num.shape[-1])
            t0 = time.time()
            with open(__import__("os").devnull, "w") as dn, __import__("contextlib").redirect_stdout(dn):
                best, ep = train(m, D, fit_idx, stop_idx, a)
            row = dict(trial=k, model=t.model, inputs=",".join(inputs), **cfg, params=sum(p.numel() for p in m.parameters()),
                       best_epoch=ep, heldout_nll=round(best, 4), seconds=round(time.time() - t0))
            w.writerow({c: row.get(c, "") for c in fields})
            f.flush()
            print(f"trial {k:3d}  held-out {best:.4f}  epoch {ep:2d}  {cfg}", flush=True)


if __name__ == "__main__":
    main()
