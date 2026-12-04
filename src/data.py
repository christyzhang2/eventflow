"""Shared helpers for loading EventFlow data and scoring predictions.

Everyone in the team imports from here, so all models load the data, use the same
validation split and compute Log Loss in exactly the same way.

    from data import load_train, load_split, val_samples, CLASSES, score, log_result
"""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SPLITS = ROOT / "splits"
RESULTS = ROOT / "results" / "results.csv"

# The 14 event classes, in a fixed (alphabetical) order. Every model outputs probabilities in this order.
CLASSES = [
    "COMPONENT_REPLACED", "CONTROL_ALERT", "COOLING_ACTIVATED", "COOLING_FAULT", "EMERGENCY_STOP",
    "LOAD_DECREASE", "LOAD_INCREASE", "MAINTENANCE_CHECK", "PRESSURE_WARNING", "RECOVERY",
    "ROUTINE_CHECK", "SENSOR_RESET", "TEMP_WARNING", "VIBRATION_WARNING",
]
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}

CAT_COLS = ["severity", "shift_code", "operator_group", "device_family", "firmware_channel"]
SENSOR_COLS = [
    "load_reading", "temperature_reading", "temp_probe_b", "vibration_reading", "vibration_probe_b",
    "pressure_reading", "power_draw", "coolant_flow", "control_signal", "ambient_index",
    "efficiency_estimate", "acoustic_level", "telemetry_ch_1", "telemetry_ch_2", "telemetry_ch_3",
    "telemetry_ch_4",
]


def load_train(file="eventflow_train.csv"):
    """All rows of a data file (default: training), sorted by sequence and position (float32 / category
    to save memory). load_train("eventflow_test.csv") loads the test prefixes the same way."""
    dtypes = {c: "float32" for c in SENSOR_COLS}
    dtypes.update({"sequence_id": "category", "event_type": "category", "subsystem": "category",
                   "operator_group": "category", "device_family": "category", "firmware_channel": "category",
                   "severity": "int8", "shift_code": "int8", "event_index": "int16"})
    df = pd.read_csv(DATA / file, dtype=dtypes)
    df["sequence_id"] = df["sequence_id"].astype(str)
    df["event_type"] = df["event_type"].astype(str)
    return df.sort_values(["sequence_id", "event_index"]).reset_index(drop=True)


def load_split():
    """The shared split: train ids, validation ids, and the validation cut points + labels."""
    train_ids = pd.read_csv(SPLITS / "train_ids.csv")["sequence_id"]
    val_ids = pd.read_csv(SPLITS / "val_ids.csv")["sequence_id"]
    cuts = pd.read_csv(SPLITS / "val_cuts.csv")
    return set(train_ids), set(val_ids), cuts


def val_prefixes(df, cuts):
    """The observed part of every validation sequence (its first prefix_len events),
    i.e. what a model is allowed to see. Same format as eventflow_test.csv."""
    d = df[df["sequence_id"].isin(cuts["sequence_id"])].merge(cuts[["sequence_id", "prefix_len"]], on="sequence_id")
    return d[d["event_index"] < d["prefix_len"]].drop(columns="prefix_len").reset_index(drop=True)


def labels_of(cuts):
    """The validation labels as class indices (0..13), in the order of `cuts`."""
    return cuts["next_event"].map(CLASS_INDEX).to_numpy()


def score(y_true, proba):
    """Multiclass Log Loss. y_true: class indices [N]; proba: [N, 14] in CLASSES order."""
    proba = np.clip(proba, 1e-15, 1)
    proba = proba / proba.sum(axis=1, keepdims=True)
    return log_loss(y_true, proba, labels=list(range(len(CLASSES))))


def log_result(person, model, features, settings, val_logloss, notes=""):
    """Append one experiment to results/results.csv (the experiment log used in the report)."""
    row = pd.DataFrame([{
        "date": date.today().isoformat(), "person": person, "model": model, "features": features,
        "settings": settings, "val_logloss": round(val_logloss, 4), "notes": notes,
    }])
    row.to_csv(RESULTS, mode="a", header=False, index=False)
