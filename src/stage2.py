"""Stage 2 of the tuning: re-run the best configurations of the random search with several seeds.

Run from the repository root (on a GPU node, see slurm/stage2.sbatch):
    python src/stage2.py                       # top 3 configurations per model, 3 seeds each
    python src/stage2.py --final               # same runs again, also saving the 900 TEST probability vectors
                                               # (tags final_*, not logged again; no test label is read)

The configurations come from results/tuning/gru_base.csv and results/tuning/tr_base.csv (stage 1, ranked by the
held-out TRAINING sequences). Each run goes through src/deep.py, so it is scored on the shared validation split
and logged in results/results.csv. Same epochs / patience as the search, so the settings are the ones that were tuned.
The mean over seeds is what we compare, because one seed is within seed noise of its neighbours.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUTS = "sev,gap,sens,miss,ctx"
TOP, SEEDS = 3, (0, 1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--ckpt", action="store_true", help="only the rank-1 config, seed 0, saved to results/ckpt/ckpt_<model>.pt")
    t = ap.parse_args()
    final = t.final
    for model, name in (("gru", "gru_base"), ("transformer", "tr_base")):
        top = pd.read_csv(ROOT / "results" / "tuning" / f"{name}.csv").sort_values("heldout_nll").head(1 if t.ckpt else TOP)
        for rank, (_, r) in enumerate(top.iterrows(), 1):
            for seed in ((0,) if t.ckpt else SEEDS):
                cmd = [sys.executable, str(ROOT / "src" / "deep.py"), "--model", model, "--inputs", INPUTS,
                       "--d_model", str(int(r.d_model)), "--layers", str(int(r.layers)), "--dropout", str(r.dropout),
                       "--lr", str(r.lr), "--wd", str(r.wd), "--label_smooth", str(r.label_smooth),
                       "--batch", str(int(r.batch)), "--epochs", "60", "--patience", "8", "--seed", str(seed),
                       "--tag", f"ckpt_{model}" if t.ckpt else f"{'final' if final else 's2'}_{model}_c{rank}_s{seed}",
                       "--note", f"stage 2: rank {rank} of search {name} (trial {int(r.trial)}, held-out {r.heldout_nll})"]
                if final:
                    cmd += ["--test_preds", "--no_log"]
                if t.ckpt:
                    cmd += ["--save", "--no_log"]
                if model == "transformer":
                    cmd += ["--heads", str(int(r.heads)), "--pos", r.pos, "--window", str(int(r.window))]
                print("###", " ".join(cmd[2:]), flush=True)
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
