"""Diagnose the frozen 18-run ensemble on the shared validation cuts only."""
import json

import numpy as np
import pandas as pd

from data import CLASSES, DATA, ROOT, labels_of, load_split, score


def main():
    _, val_ids, cuts = load_split()
    if set(cuts.sequence_id) != val_ids or cuts.sequence_id.duplicated().any():
        raise ValueError("Expected one cut per validation system")
    y = labels_of(cuts)
    p = np.load(ROOT / "results/preds/ensemble_gru_tr_val.npy").astype(float)
    if (p.shape != (len(y), len(CLASSES)) or not np.isfinite(p).all()
            or (p < 0).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-6)):
        raise ValueError("Invalid probability matrix")
    # The saved array uses the CSV order. Check the logged score as an additional
    # guard against a permutation or an accidental change of prediction artifact.
    ll = score(y, p)
    if round(ll, 4) != 1.3883:
        raise ValueError(f"Frozen validation artifact no longer matches its log: {ll:.4f}")
    events = pd.read_csv(DATA / "eventflow_train.csv", usecols=["sequence_id", "event_index", "event_type"])
    frame = cuts.assign(event_index=cuts.prefix_len - 1).merge(
        events, on=["sequence_id", "event_index"], how="left", validate="one_to_one", sort=False)
    if frame.event_type.isna().any() or not frame.sequence_id.equals(cuts.sequence_id):
        raise ValueError("Missing or misaligned observed event at a cut")
    pred = p.argmax(1)
    true_p = p[np.arange(len(y)), y]
    frame = frame.assign(prediction=np.array(CLASSES)[pred], true_probability=true_p, confidence=p.max(1),
                         loss=-np.log(true_p.clip(1e-15, 1)), correct=pred == y)
    frame["transition"] = np.where(frame.event_type == frame.next_event, "repeat", "change")
    out = ROOT / "results/part_c"
    out.mkdir(parents=True, exist_ok=True)
    def aggregate(by):
        return frame.groupby(by, observed=True).agg(systems=("loss", "size"), log_loss=("loss", "mean"),
            accuracy=("correct", "mean"), mean_confidence=("confidence", "mean"))
    aggregate("next_event").to_csv(out / "class_errors.csv", float_format="%.6f")
    aggregate("transition").to_csv(out / "transition_errors.csv", float_format="%.6f")
    cm = pd.crosstab(frame.next_event, frame.prediction).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    cm.to_csv(out / "confusion.csv")
    fields = ["sequence_id", "prefix_len", "event_type", "next_event", "prediction", "true_probability", "confidence", "loss"]
    frame.nlargest(5, "loss")[fields].to_csv(out / "largest_errors.csv", index=False, float_format="%.6f")
    # Resample whole systems to estimate uncertainty in mean loss for this fixed model.
    rng = np.random.default_rng(2210)
    means = [frame.loss.to_numpy()[rng.integers(len(y), size=len(y))].mean() for _ in range(2000)]
    summary = dict(systems=len(y), log_loss=ll, bootstrap_95=np.quantile(means, [.025, .975]).tolist(),
                   accuracy=float(frame.correct.mean()), mean_confidence=float(frame.confidence.mean()))
    (out / "ensemble_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
