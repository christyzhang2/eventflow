"""One-factor-at-a-time ablations of the best tuned GRU and Transformer (project PDF, sections 4.3 / 7.3).

Run from the repository root (on a GPU node, see slurm/ablate.sbatch):
    python src/ablate.py --seed 0        # one seed; the job runs seeds 0, 1, 2 side by side on one GPU

Reference = the rank-1 configuration of the random search (results/tuning/gru_base.csv, tr_base.csv) with the base
inputs sev,gap,sens,miss,ctx; its 3 seeds are the "stage 2: rank 1" rows of results/results.csv. Each arm changes ONE thing:
  inputs       : event only | no gap | no sensors (+missing flags) | no context | no severity | + recency | + telemetry
  Transformer  : positional encoding learned / sin / none (reference: rope);
                 attention window 0 (whole history) / 8 / 16 / 64 (reference: 32)
Hyper-parameters are NOT re-tuned per arm, so each arm measures the loss of removing that piece from the tuned model.
Every run goes through src/deep.py (scored on the validation split, logged in results/results.csv).
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ["sev", "gap", "sens", "miss", "ctx"]
INPUT_ARMS = {
    "event_only": [], "no_gap": ["sev", "sens", "miss", "ctx"], "no_sensors": ["sev", "gap", "ctx"],
    "no_context": ["sev", "gap", "sens", "miss"], "no_severity": ["gap", "sens", "miss", "ctx"],
    "plus_recency": BASE + ["rec"], "plus_telemetry": BASE + ["telem"],
}
TR_ARMS = {"pos_learned": dict(pos="learned"), "pos_sin": dict(pos="sin"), "pos_none": dict(pos="none"),
           "window_0": dict(window=0), "window_8": dict(window=8), "window_16": dict(window=16), "window_64": dict(window=64)}


def best(name):
    return pd.read_csv(ROOT / "results" / "tuning" / f"{name}.csv").sort_values("heldout_nll").iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    seed = ap.parse_args().seed
    arms = [(m, a) for m in ("gru", "transformer") for a in INPUT_ARMS] + [("transformer", a) for a in TR_ARMS]
    for model, arm in arms:
        r = best("gru_base" if model == "gru" else "tr_base")
        inputs = INPUT_ARMS.get(arm, BASE)
        cfg = dict(model=model, inputs=",".join(inputs), d_model=int(r.d_model), layers=int(r.layers), dropout=r.dropout,
                   lr=r.lr, wd=r.wd, label_smooth=r.label_smooth, batch=int(r.batch), epochs=60, patience=8, seed=seed)
        if model == "transformer":
            cfg.update(heads=int(r.heads), pos=r.pos, window=int(r.window))
            cfg.update(TR_ARMS.get(arm, {}))
        cmd = [sys.executable, str(ROOT / "src" / "deep.py"), "--tag", f"abl_{model}_{arm}_s{seed}",
               "--note", f"ablation: {arm} (reference: stage 2 rank 1, trial {int(r.trial)})"]
        for k, v in cfg.items():
            cmd += [f"--{k}", str(v)]
        print("###", model, arm, "seed", seed, flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
