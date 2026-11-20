"""History features for EventFlow (used by LightGBM; also handy for error analysis).

    from features import build_features, FEATURE_GROUPS

`build_features(df)` returns one feature row per event. The row of event t only uses
events 0..t (never the future), so it describes "the history observed so far" if we
cut the sequence right after event t. To predict the next event of a prefix, use the
row of its LAST observed event.

Feature groups (used in the ablation study, where we drop one group at a time):
  last_events : the last 5 event types (categorical) and the last severities
  counts      : how often each event type occurred in the last 10 / last 50 events
  recency     : how many steps since each event type last occurred
  timing      : time gaps (last gap, mean of last 10), events per time unit, time since each type
  sensors     : current reading, mean of last 10, and trend (current minus mean) for each sensor
  missing     : how many sensor readings are missing in the current event and in the last 10
  telemetry   : the 4 telemetry channels (separate group because they looked like noise in the EDA)
  context     : device family, firmware, shift, operator group, position in the sequence
"""
import numpy as np
import pandas as pd

from data import CLASSES, CLASS_INDEX, SENSOR_COLS

TELEMETRY = [c for c in SENSOR_COLS if c.startswith("telemetry")]
MAIN_SENSORS = [c for c in SENSOR_COLS if c not in TELEMETRY]
N_LAST = 5          # how many previous event types to keep
WINDOWS = (10, 50)  # window sizes for event counts


def _window_sum(values, groups, window):
    """Sum of `values` over the last `window` rows of the same group (row itself included)."""
    c = values.groupby(groups).cumsum()
    return c - c.groupby(groups).shift(window).fillna(0)


def build_features(df):
    """df: rows sorted by sequence_id, event_index. Returns a DataFrame of features, same index."""
    g = df["sequence_id"]
    F = {}
    event_code = df["event_type"].map(CLASS_INDEX)

    # last_events: the current event and the 4 before it (as categories; -1 = before the start)
    for k in range(N_LAST):
        F[f"last_event_{k}"] = event_code.groupby(g).shift(k).fillna(-1).astype(int)
    F["severity_0"] = df["severity"]
    F["severity_1"] = df["severity"].groupby(g).shift(1).fillna(-1)
    F["severity_mean_10"] = _window_sum(df["severity"].astype(float), g, 10) / np.minimum(df["event_index"] + 1, 10)

    # counts and recency of every event type
    for c in CLASSES:
        is_c = (df["event_type"] == c).astype(float)
        for w in WINDOWS:
            F[f"count_{w}_{c}"] = _window_sum(is_c, g, w)
        last_pos = df["event_index"].where(is_c == 1).groupby(g).ffill()
        F[f"steps_since_{c}"] = (df["event_index"] - last_pos).fillna(999)
        last_time = df["timestamp"].where(is_c == 1).groupby(g).ffill()
        F[f"time_since_{c}"] = (df["timestamp"] - last_time).fillna(999)

    # timing
    gap = df["timestamp"].groupby(g).diff()
    F["gap_0"] = gap.fillna(gap.median())
    F["gap_mean_10"] = _window_sum(gap.fillna(0), g, 10) / np.minimum(df["event_index"].clip(lower=1), 10)
    t_back10 = df["timestamp"].groupby(g).shift(10)
    F["rate_10"] = 10 / (df["timestamp"] - t_back10)            # events per time unit over the last 10 events
    F["position"] = df["event_index"]

    # sensors: current value, mean of the last 10 readings, trend
    for c in SENSOR_COLS:
        x = df[c]
        n10 = _window_sum(x.notna().astype("float32"), g, 10)
        mean10 = _window_sum(x.fillna(0), g, 10) / n10.replace(0, np.nan)   # mean of the non-missing readings
        F[f"{c}"] = x
        F[f"{c}_mean10"] = mean10
        F[f"{c}_trend"] = x - mean10

    # missing values
    miss = df[SENSOR_COLS].isna().sum(axis=1).astype(float)
    F["n_missing_0"] = miss
    F["n_missing_10"] = _window_sum(miss, g, 10)

    # context (categorical)
    for c in ["device_family", "firmware_channel", "operator_group"]:
        F[c] = df[c].astype(str).str[-1].astype(int)   # "F3" -> 3, "FW3" -> 3, "G4" -> 4
    F["shift_code"] = df["shift_code"]

    out = pd.DataFrame(F, index=df.index)
    return out.astype({k: "float32" for k in out.columns if out[k].dtype == "float64"})


def features_at(df, rows, chunk=400):
    """Features for selected rows only, computed sequence-batch by sequence-batch to save memory.
    rows: DataFrame with columns sequence_id and event_index (the last observed event of each sample).
    Returns the features in the same order as `rows`."""
    ids = rows["sequence_id"].unique()
    parts = []
    for i in range(0, len(ids), chunk):
        part_ids = set(ids[i:i + chunk])
        d = df[df["sequence_id"].isin(part_ids)]
        F = build_features(d)
        F = pd.concat([d[["sequence_id", "event_index"]], F], axis=1)
        want = rows[rows["sequence_id"].isin(part_ids)][["sequence_id", "event_index"]].drop_duplicates()
        parts.append(want.merge(F, on=["sequence_id", "event_index"], how="left"))
    out = pd.concat(parts, ignore_index=True)
    out = rows[["sequence_id", "event_index"]].merge(out, on=["sequence_id", "event_index"], how="left")
    return out.drop(columns=["sequence_id", "event_index"])


CATEGORICAL = [f"last_event_{k}" for k in range(N_LAST)] + ["device_family", "firmware_channel", "operator_group"]

FEATURE_GROUPS = {
    "last_events": [f"last_event_{k}" for k in range(N_LAST)] + ["severity_0", "severity_1", "severity_mean_10"],
    "counts": [f"count_{w}_{c}" for c in CLASSES for w in WINDOWS],
    "recency": [f"steps_since_{c}" for c in CLASSES],
    "timing": ["gap_0", "gap_mean_10", "rate_10"] + [f"time_since_{c}" for c in CLASSES],
    "sensors": [f"{c}{s}" for c in MAIN_SENSORS for s in ("", "_mean10", "_trend")],
    "telemetry": [f"{c}{s}" for c in TELEMETRY for s in ("", "_mean10", "_trend")],
    "missing": ["n_missing_0", "n_missing_10"],
    "context": ["device_family", "firmware_channel", "operator_group", "shift_code", "position"],
}
