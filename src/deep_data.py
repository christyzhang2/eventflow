"""Tensors for the deep models (GRU / Transformer), built once and cached.

Run from the repository root (about a minute; every training job then loads the cache instead of
re-parsing the 440 MB CSV):
    python src/deep_data.py          # writes cache/deep_data.npz

Every sequence becomes a row of a padded array [N sequences, 250 positions, ...]. The row of
position t describes the event at t (the current event record), so a model that has read positions
0..t predicts event t+1.

What is built per position
    ev     event type 0..13 (14 = padding)
    sev    severity
    ctx    shift_code, operator_group, device_family, firmware_channel as small integers
    gap    log(1 + time since the PREVIOUS event), standardised (0 for the first event; never the gap to the next event)
    sens   the 12 main sensors, standardised and clipped to +-5; missing -> 0 (= the training mean)
    miss   1 where a main sensor is missing (12 flags)
    telem  the 4 telemetry channels (the EDA/ablation says they are noise; kept so the ablation can be repeated)
    rec    "steps since each event type last occurred" (14 values, log-scaled; 1.0 = never seen).
           This is the strongest feature group of the LightGBM ablation, so we let the deep models use it optionally.

Leakage rule (project PDF, section 7.6): the means / standard deviations used for standardising are
fitted on the rows of the TRAINING sequences of our split (splits/train_ids.csv) only. The validation
and test sequences are transformed with those same numbers.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data import CLASS_INDEX, CLASSES, DATA, ROOT, SENSOR_COLS, SPLITS

CACHE = ROOT / "cache" / "deep_data.npz"
PAD = len(CLASSES)                     # padding id of the event type
MAXLEN = 250                           # longest history in the data
TELEMETRY = [c for c in SENSOR_COLS if c.startswith("telemetry")]
MAIN = [c for c in SENSOR_COLS if c not in TELEMETRY]
CTX_COLS = ["shift_code", "operator_group", "device_family", "firmware_channel"]


def _read(path):
    df = pd.read_csv(path)
    df = df.sort_values(["sequence_id", "event_index"]).reset_index(drop=True)
    pos = df.groupby("sequence_id").cumcount().to_numpy()
    assert (pos == df["event_index"].to_numpy()).all(), "event_index must be 0,1,2,... inside every sequence"
    df["event"] = df["event_type"].map(CLASS_INDEX)
    assert df["event"].notna().all()
    for c in CTX_COLS[1:]:                                   # "G4" -> 4, "F3" -> 3, "FW3" -> 3
        df[c] = df[c].astype(str).str.extract(r"(\d+)")[0].astype(int)
    return df


def _stats(train_rows):
    """Means / standard deviations of the numeric inputs, from the training rows only."""
    gap = _gap(train_rows)
    s = {"gap": (gap.mean(), gap.std())}
    for name, cols in (("sens", MAIN), ("telem", TELEMETRY)):
        x = train_rows[cols].to_numpy(np.float64)
        s[name] = (np.nanmean(x, 0), np.nanstd(x, 0))
    return s


def _gap(df):
    """log(1 + time since the previous event of the same sequence); 0 for the first event."""
    g = df.groupby("sequence_id")["timestamp"].diff().fillna(0.0).clip(lower=0.0)
    return np.log1p(g)


def _scatter(codes, pos, values, n, fill, dtype):
    out = np.full((n, MAXLEN) + values.shape[1:], fill, dtype)
    out[codes, pos] = values
    return out


def _pack(df, stats, prefix):
    codes, ids = pd.factorize(df["sequence_id"])             # df is sorted, so ids are sorted
    n, pos = len(ids), df["event_index"].to_numpy()
    S = lambda v, fill, dt: _scatter(codes, pos, v, n, fill, dt)
    out = {f"{prefix}_ids": np.asarray(ids, dtype="U8"),
           f"{prefix}_length": np.bincount(codes, minlength=n).astype(np.int16)}
    ev = S(df["event"].to_numpy(), PAD, np.int8)
    out[f"{prefix}_ev"] = ev
    out[f"{prefix}_sev"] = S(df["severity"].to_numpy(), 0, np.int8)
    out[f"{prefix}_ctx"] = S(df[CTX_COLS].to_numpy(), 0, np.int8)
    m, sd = stats["gap"]
    out[f"{prefix}_gap"] = S(((_gap(df) - m) / sd).to_numpy()[:, None], 0.0, np.float32)
    for name, cols in (("sens", MAIN), ("telem", TELEMETRY)):
        m, sd = stats[name]
        x = df[cols].to_numpy(np.float64)
        z = np.clip((x - m) / sd, -5, 5)
        out[f"{prefix}_{name}"] = S(np.nan_to_num(z, nan=0.0), 0.0, np.float32)
        if name == "sens":
            out[f"{prefix}_miss"] = S(np.isnan(x), 0.0, np.float32)
    # steps since each event type last occurred (the current event counts as 0 steps ago)
    t = np.arange(MAXLEN)[None, :]
    rec = np.empty((n, MAXLEN, len(CLASSES)), np.float32)
    for c in range(len(CLASSES)):
        last = np.maximum.accumulate(np.where(ev == c, t, -1), axis=1)
        steps = np.where(last >= 0, t - last, MAXLEN)
        rec[:, :, c] = np.log1p(steps) / np.log1p(MAXLEN)
    out[f"{prefix}_rec"] = rec
    return out


def build():
    train, test = _read(DATA / "eventflow_train.csv"), _read(DATA / "eventflow_test.csv")
    train_ids = set(pd.read_csv(SPLITS / "train_ids.csv")["sequence_id"])
    stats = _stats(train[train["sequence_id"].isin(train_ids)])
    out = {**_pack(train, stats, "train"), **_pack(test, stats, "test")}
    out["cards"] = np.array([train["severity"].max() + 1] +
                            [max(train[c].max(), test[c].max()) + 1 for c in CTX_COLS], dtype=np.int64)
    CACHE.parent.mkdir(exist_ok=True)
    np.savez(CACHE, **out)
    print(f"wrote {CACHE}: train {len(out['train_ids'])} sequences, test {len(out['test_ids'])} sequences, "
          f"cardinalities (severity, {', '.join(CTX_COLS)}) = {out['cards'].tolist()}")


def load_cache():
    if not CACHE.exists():
        build()
    with np.load(CACHE) as z:
        return {k: z[k] for k in z.files}


if __name__ == "__main__":
    build()
