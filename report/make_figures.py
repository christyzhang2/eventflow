"""Figures and derived numbers for report/eventflow_report.tex.

Run from the repository root:  python report/make_figures.py
Reads only the training CSV, the committed split, results/ (log, saved validation probabilities,
part C outputs). No model is trained and no test label is read. Writes report/figures/*.pdf and
report/figures/analysis_numbers.json (the paired intervals and breakdowns quoted in the report).
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import CLASSES, DATA, ROOT, labels_of, load_split  # noqa: E402

OUT = ROOT / "report" / "figures"
PREDS = ROOT / "results" / "preds"
BLUE, ORANGE, GRAY, INK = "#2a78d6", "#eb6834", "#9a9a9a", "#222222"
SHORT = {c: c.replace("_", " ").title().replace("Temp Warning", "Temp warn.").replace("Vibration Warning", "Vibr. warn.")
         .replace("Pressure Warning", "Press. warn.").replace("Maintenance Check", "Maintenance")
         .replace("Component Replaced", "Replaced").replace("Cooling Activated", "Cooling on")
         .replace("Emergency Stop", "Emerg. stop") for c in CLASSES}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.edgecolor": GRAY,
                     "axes.linewidth": 0.6, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
                     "legend.frameon": False, "legend.fontsize": 7.5})


def clean(ax, grid="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, color="#e4e4e4", linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def data_figure(events):
    freq = events.event_type.value_counts(normalize=True).reindex(CLASSES)
    order = freq.sort_values(ascending=False).index.tolist()
    nxt = events.groupby("sequence_id").event_type.shift(-1)
    table = pd.crosstab(events.event_type, nxt, normalize="index").reindex(index=order, columns=order)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw={"width_ratios": [1, 1.35], "wspace": 0.55})
    y = np.arange(len(order))
    a.barh(y, 100 * freq[order], color=BLUE, height=0.7)
    a.set_yticks(y, [SHORT[c] for c in order])
    a.invert_yaxis()
    a.set_xlabel("share of all events (%)")
    a.set_title("(a) Event frequencies", loc="left")
    clean(a)
    ramp = LinearSegmentedColormap.from_list("blue", ["#ffffff", BLUE, "#0b2f5c"])
    im = b.imshow(table.to_numpy(), cmap=ramp, vmin=0, vmax=0.75, aspect="auto")
    b.set_xticks(y, [SHORT[c] for c in order], rotation=90)
    b.set_yticks(y, [SHORT[c] for c in order])
    b.set_xlabel("next event")
    b.set_ylabel("current event")
    b.set_title("(b) P(next | current)", loc="left")
    fig.colorbar(im, ax=b, fraction=0.04, pad=0.02)
    save(fig, "data")


def ablation_figure(log):
    rows = log[log.notes.astype(str).str.startswith("ablation:")]
    deep = rows[rows.person == "Rui Gao"].copy()
    deep["arm"] = deep.notes.str.extract(r"ablation: (\w+)")
    deep["fam"] = np.where(deep.model == "GRU", "GRU", "Transformer")
    ref = log[log.notes.astype(str).str.startswith("stage 2: rank 1 ")]
    base = {"GRU": ref[ref.model == "GRU"].val_logloss.mean(),
            "Transformer": ref[ref.model != "GRU"].val_logloss.mean()}
    mean = deep.groupby(["fam", "arm"]).val_logloss.mean()
    sd = deep.groupby(["fam", "arm"]).val_logloss.std()

    lgb = log[(log.person == "Christy") & (log.model == "LightGBM")]
    full = lgb[lgb.notes == "tuning: simpler trees"].val_logloss.iloc[0]
    groups = ["recency", "timing", "sensors", "counts", "last_events", "missing", "context", "telemetry"]
    delta = [lgb[lgb.notes == f"ablation: drop {g}"].val_logloss.iloc[0] - full for g in groups]

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.8, 2.5), gridspec_kw={"wspace": 0.95})
    y = np.arange(len(groups))
    a.barh(y, delta, color=GRAY, height=0.65)
    a.barh(y[:3], delta[:3], color=BLUE, height=0.65)
    a.set_yticks(y, [g.replace("_", " ") for g in groups])
    a.invert_yaxis()
    a.axvline(0.0073, color=INK, linewidth=0.7, linestyle=":")
    a.set_title("(a) LightGBM: drop a group", loc="left")
    clean(a)

    arms = ["event_only", "no_gap", "no_sensors", "no_context", "no_severity", "plus_recency", "plus_telemetry"]
    labels = ["event only", "no time gap", "no sensors", "no context", "no severity", "+ recency", "+ telemetry"]
    y = np.arange(len(arms))
    for off, fam, col in ((-0.2, "GRU", BLUE), (0.2, "Transformer", ORANGE)):
        b.barh(y + off, [mean[fam, k] - base[fam] for k in arms], height=0.36, color=col, label=fam,
               xerr=[sd[fam, k] for k in arms], error_kw={"linewidth": 0.6, "ecolor": INK})
    b.set_yticks(y, labels)
    b.invert_yaxis()
    b.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2)
    b.set_title("(b) Deep inputs", loc="left")
    clean(b)

    arch = ["pos_sin", "pos_learned", "pos_none", "window_8", "window_16", "window_64", "window_0"]
    names = ["sinusoidal", "learned", "no position", "window 8", "window 16", "window 64", "full history"]
    y = np.arange(len(arch))
    c.barh(y, [mean["Transformer", k] - base["Transformer"] for k in arch], color=ORANGE, height=0.65,
           xerr=[sd["Transformer", k] for k in arch], error_kw={"linewidth": 0.6, "ecolor": INK})
    c.set_yticks(y, names)
    c.invert_yaxis()
    c.set_title("(c) Transformer design", loc="left")
    clean(c)
    for ax in (a, b, c):
        ax.set_xlabel(r"$\Delta$ validation Log Loss")
        ax.axvline(0, color=GRAY, linewidth=0.6)
    save(fig, "ablation")


def error_figure(p, y):
    cls = pd.read_csv(ROOT / "results" / "part_c" / "class_errors.csv").sort_values("log_loss")
    conf, hit = p.max(1), p.argmax(1) == y
    bins = np.minimum((conf * 10).astype(int), 9)
    used = [k for k in range(10) if (bins == k).sum() >= 10]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.35})
    yy = np.arange(len(cls))
    a.barh(yy, cls.log_loss, color=BLUE, height=0.68)
    a.set_yticks(yy, [f"{SHORT[c]} ({n})" for c, n in zip(cls.next_event, cls.systems)])
    a.set_xlabel("mean Log Loss when this is the true event (systems)")
    a.set_title("(a) Loss by true class", loc="left")
    clean(a)
    b.plot([0, 1], [0, 1], color=GRAY, linewidth=0.8, linestyle="--")
    b.plot([conf[bins == k].mean() for k in used], [hit[bins == k].mean() for k in used], color=BLUE,
           marker="o", markersize=4, linewidth=1.5)
    b.set_xlim(0, 1)
    b.set_ylim(0, 1)
    b.set_xlabel("top-1 probability")
    b.set_ylabel("top-1 accuracy")
    b.set_title("(b) Reliability of the ensemble", loc="left")
    clean(b, "both")
    save(fig, "errors")


def generation_figure():
    g = json.loads((ROOT / "results" / "part_c" / "generation.json").read_text())["event_mix"]
    order = sorted(CLASSES, key=lambda c: -g[c]["real"])
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(6.6, 1.9))
    ax.bar(x - 0.2, [100 * g[c]["real"] for c in order], width=0.37, color=BLUE, label="real continuations")
    ax.bar(x + 0.2, [100 * g[c]["sampled"] for c in order], width=0.37, color=ORANGE, label="generated")
    ax.set_xticks(x, [SHORT[c] for c in order], rotation=35, ha="right")
    ax.set_ylabel("share of events (%)")
    ax.legend()
    clean(ax, "y")
    save(fig, "generation")


def numbers(events, p_ens, y, cuts):
    fam = {m: np.mean([np.load(f) for f in sorted(glob.glob(str(PREDS / f"s2_{m}_c?_s?_val.npy")))], 0).astype(float)
           for m in ("gru", "transformer")}
    lgbm = np.mean([np.load(PREDS / f"{t}_val.npy") for t in ("lgbm", "lgbm_seed1", "lgbm_seed2")], 0)
    models = {"lightgbm": lgbm, "gru": fam["gru"], "transformer": fam["transformer"], "ensemble": p_ens}
    n = np.arange(len(y))
    nll = {k: -np.log(np.clip(v[n, y] / v.sum(1), 1e-15, 1)) for k, v in models.items()}
    last = events.set_index(["sequence_id", "event_index"]).event_type.loc[
        list(zip(cuts.sequence_id, cuts.prefix_len - 1))].to_numpy()
    repeat = last == cuts.next_event.to_numpy()
    boot = np.random.default_rng(0).integers(len(y), size=(10000, len(y)))
    out = {"models": {}, "paired_differences": {}}
    for k, v in models.items():
        hit = v.argmax(1) == y
        out["models"][k] = dict(log_loss=nll[k].mean(), accuracy=hit.mean(),
                                repeat_log_loss=nll[k][repeat].mean(), repeat_accuracy=hit[repeat].mean(),
                                change_log_loss=nll[k][~repeat].mean(), change_accuracy=hit[~repeat].mean())
    for a, b in (("lightgbm", "ensemble"), ("gru", "transformer"), ("transformer", "ensemble")):
        d = nll[a] - nll[b]
        out["paired_differences"][f"{a}_minus_{b}"] = dict(
            mean=d.mean(), bootstrap_95=np.quantile(d[boot].mean(1), [0.025, 0.975]).tolist())
    conf, hit = p_ens.max(1), p_ens.argmax(1) == y
    bins = np.minimum((conf * 10).astype(int), 9)
    quart = pd.qcut(cuts.prefix_len, 4, labels=False).to_numpy()
    out["ensemble_log_loss_by_prefix_length_quartile"] = [nll["ensemble"][quart == q].mean() for q in range(4)]
    out["feature_note"] = "prefix quartiles are over the 1,300 validation cuts"
    out["expected_calibration_error"] = sum(
        abs(hit[bins == k].mean() - conf[bins == k].mean()) * (bins == k).mean() for k in range(10) if (bins == k).any())
    (OUT / "analysis_numbers.json").write_text(json.dumps(out, indent=2, default=float) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(DATA / "eventflow_train.csv", usecols=["sequence_id", "event_index", "event_type"])
    events = events.sort_values(["sequence_id", "event_index"]).reset_index(drop=True)
    log = pd.read_csv(ROOT / "results" / "results.csv")
    cuts = load_split()[2]
    y = labels_of(cuts)
    p = np.load(PREDS / "ensemble_gru_tr_val.npy").astype(float)
    data_figure(events)
    ablation_figure(log)
    error_figure(p, y)
    generation_figure()
    numbers(events, p, y, cuts)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
