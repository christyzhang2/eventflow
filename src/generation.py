"""Train an event-only version of the team's GRU and sample held-out continuations.

Run from the repository root with python src/generation.py. Only the course training
CSV and the committed split are read. The CPU run uses fixed seeds and four threads.
"""
import json

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import jensenshannon
from torch.nn import functional as F

from data import CLASSES, CLASS_INDEX, DATA, ROOT, load_split
from deep import GRUNet

SEED, CONTEXT, HORIZON, DRAWS = 2210, 32, 30, 5
EPOCHS, BATCH = 16, 128
OUT = ROOT / "results" / "part_c"


def histories():
    """Read ordered identities only and verify the split, indices and held-out labels."""
    df = pd.read_csv(DATA / "eventflow_train.csv", usecols=["sequence_id", "event_index", "event_type"])
    df = df.sort_values(["sequence_id", "event_index"])
    if not np.array_equal(df.event_index, df.groupby("sequence_id").cumcount()):
        raise ValueError("Expected consecutive zero-based positions per system")
    df["code"] = df.event_type.map(CLASS_INDEX).astype("uint8")
    seqs = {sid: group.code.to_numpy() for sid, group in df.groupby("sequence_id", sort=False)}
    fit, val, cuts = load_split()
    if fit & val or fit | val != set(seqs) or set(cuts.sequence_id) != val or cuts.sequence_id.duplicated().any():
        raise ValueError("Sequence IDs do not match the shared split")
    prefixes, futures = [], []
    for row in cuts.itertuples():
        seq = seqs[row.sequence_id]
        k = row.prefix_len
        if k < CONTEXT or len(seq) - k != HORIZON or CLASSES[seq[k]] != row.next_event:
            raise ValueError(f"Misaligned cut for {row.sequence_id}")
        prefixes.append(seq[k - CONTEXT:k])
        futures.append(seq[k:])
    return [seqs[s] for s in sorted(fit)], np.stack(prefixes), np.stack(futures), cuts


def batch(events):
    return {"ev": events, "num": torch.empty((*events.shape, 0), device=events.device)}


def fit_generator(train):
    """One random 33-token crop per training system per epoch, with 32 shifted targets."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = GRUNet([], 0, [], d_model=64, layers=1, dropout=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(EPOCHS):
        starts = rng.integers(0, [len(s) - CONTEXT for s in train])
        crops = torch.from_numpy(np.stack([s[k:k + CONTEXT + 1] for s, k in zip(train, starts)])).long()
        for ids in np.array_split(rng.permutation(len(train)), int(np.ceil(len(train) / BATCH))):
            crop = crops[ids]
            logits = model(batch(crop[:, :-1]))
            loss = F.cross_entropy(logits.transpose(1, 2), crop[:, 1:])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def sample(model, prefixes):
    """Recompute from the latest 32 observed/sampled tokens; never pass a true suffix."""
    rng = torch.Generator().manual_seed(SEED + 1)
    histories = torch.from_numpy(prefixes).long().repeat_interleave(DRAWS, dim=0)
    generated = []
    for window in histories.split(BATCH):
        draws = []
        for _ in range(HORIZON):
            probs = model(batch(window))[:, -1].softmax(-1)
            token = torch.multinomial(probs, 1, generator=rng)
            draws.append(token)
            window = torch.cat([window[:, 1:], token], dim=1)
        generated.append(torch.cat(draws, dim=1))
    return torch.cat(generated).numpy().astype(np.uint8).reshape(len(prefixes), DRAWS, HORIZON)


def pairs(rows, distance):
    """Encode ordered event pairs within a continuation, including a possible lag."""
    return rows[:, :-distance].astype(int) * len(CLASSES) + rows[:, distance:]


def js_bits(a, b, bins):
    counts = [np.bincount(x.ravel(), minlength=bins) for x in (a, b)]
    return float(jensenshannon(*counts, base=2) ** 2)


def known_fragments(train, width=12):
    # Bytes encode class IDs losslessly. No fragment crosses a sequence boundary.
    return {s[i:i + width].tobytes() for s in train for i in range(len(s) - width + 1)}


def describe(rows, known):
    n, width = rows.shape
    hits = sum(s[i:i + 12].tobytes() in known for s in rows for i in range(width - 11))
    return {
        "repeated_adjacent_fraction": float((rows[:, 1:] == rows[:, :-1]).mean()),
        "equal_at_lag_10_fraction": float((rows[:, 10:] == rows[:, :-10]).mean()),
        "training_12gram_hit_fraction": hits / (n * (width - 11)),
        "duplicate_30_event_fraction": 1 - len(np.unique(rows, axis=0)) / n,
    }


def study(train, prefixes, real, gen, cuts):
    sampled = gen.reshape(-1, HORIZON)
    # Shuffle inside each real suffix: identical event counts, disrupted order.
    rng = np.random.default_rng(SEED + 2)
    shuffled = np.stack([rng.permutation(row) for row in real])
    known = known_fragments(train)
    summary = {"systems": len(real), "draws_per_system": DRAWS, "steps": HORIZON, "seed": SEED,
               "real": describe(real, known)}
    for name, rows in [("sampled", sampled), ("shuffled_real", shuffled)]:
        summary[name] = dict(describe(rows, known), js_unigram_bits=js_bits(real, rows, len(CLASSES)))
        for lag in [1, 10]:
            summary[name][f"js_lag_{lag}_pair_bits"] = js_bits(pairs(real, lag), pairs(rows, lag), len(CLASSES)**2)
    summary["event_mix"] = {
        name: {key: float((rows == index).mean()) for key, rows in [("real", real), ("sampled", sampled)]}
        for index, name in enumerate(CLASSES)
    }
    summary["unique_draws_per_prefix_mean"] = float(np.mean([len(np.unique(g, axis=0)) for g in gen]))
    summary["examples"] = []
    names = lambda row: [CLASSES[v] for v in row]
    # Fixed positions in the ID-sorted split keep the examples independent of model quality.
    for i in (0, len(real) // 2):
        summary["examples"].append(dict(sequence_id=str(cuts.sequence_id.iloc[i]), last_4=names(prefixes[i, -4:]),
                                        real=names(real[i]), draw_1=names(gen[i, 0]), draw_2=names(gen[i, 1])))
    return summary


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    train, prefixes, real, cuts = histories()
    model = fit_generator(train)
    gen = sample(model, prefixes)
    summary = study(train, prefixes, real, gen, cuts)
    cache = ROOT / "cache"
    cache.mkdir(exist_ok=True)
    np.savez_compressed(cache / "part_c_rollouts.npz", generated=gen, real=real,
                        sequence_id=cuts.sequence_id.to_numpy(dtype=str), classes=np.array(CLASSES))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "generation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k:v for k,v in summary.items() if k != "examples"}, indent=2))


if __name__ == "__main__":
    main()
