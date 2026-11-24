"""Check that results/ckpt/*.pt reload and reproduce the saved validation probabilities (run on a GPU node)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import deep
from deep_data import load_cache

for n in ("gru", "transformer"):
    m, a = deep.load_model(deep.ROOT / "results" / "ckpt" / f"ckpt_{n}.pt")
    D = deep.Tensors(load_cache(), "train", a.inputs)
    _, _, cuts = deep.load_split()
    pos = {s: i for i, s in enumerate(D.ids)}
    idx = torch.tensor([pos[s] for s in cuts["sequence_id"]], device=deep.DEV)
    L = torch.tensor(cuts["prefix_len"].to_numpy(), device=deep.DEV)
    p = deep.predict_prefixes(m, D, idx, L)
    ref = np.load(deep.ROOT / "results" / "preds" / f"ckpt_{n}_val.npy")
    print(f"{n}: val Log Loss {deep.score(deep.labels_of(cuts), p):.4f}, max |diff| vs saved predictions {np.abs(p - ref).max():.2e}", flush=True)
