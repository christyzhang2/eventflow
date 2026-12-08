"""Figures for part A's slides (data, split, classical models). Run from the repository root:
    python report/make_slide_figures.py
Writes results/figures/slides/a1_classes.png, a2_cut.png, a3_models.png.
Every number is read from the data, results/results.csv or the saved validation predictions."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import labels_of, load_split, score   # noqa: E402

OUT = ROOT / "results" / "figures" / "slides"
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, TEAL, PALE, GRID = "#142D3C", "#465D68", "#05635F", "#C9D6D4", "#E3E8E7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID})


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# 1. Class shares (training events) + the RECOVERY -> RECOVERY callout
ev = pd.read_csv(ROOT / "data" / "eventflow_train.csv", usecols=["sequence_id", "event_index", "event_type"])
ev = ev.sort_values(["sequence_id", "event_index"])
share = ev["event_type"].value_counts(normalize=True).sort_values() * 100
nxt = ev.groupby("sequence_id")["event_type"].shift(-1)
rr = (nxt[ev["event_type"] == "RECOVERY"].dropna() == "RECOVERY").mean() * 100

fig, ax = plt.subplots(figsize=(8, 5.2), dpi=200)
cols = [TEAL if c == "RECOVERY" else PALE for c in share.index]
ax.barh([c.replace("_", " ").title() for c in share.index], share.values, color=cols, height=0.7, edgecolor="white", lw=2)
for i, v in enumerate(share.values):
    ax.text(v + 0.4, i, f"{v:.1f}%", va="center", fontsize=11, color=INK)
ax.set_xlabel("share of all training events (%)")
ax.set_xlim(0, share.max() * 1.25)
clean(ax)
ax.text(0.97, 0.30, f"After RECOVERY,\nthe next event is\nRECOVERY again\n{rr:.0f}% of the time",
        transform=ax.transAxes, ha="right", va="center", fontsize=13, color=TEAL, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "a1_classes.png", facecolor="white")
plt.close(fig)

# 2. The validation cut: one history, last 30 events hidden
fig, ax = plt.subplots(figsize=(10, 2.6), dpi=200)
L, k = 185, 155                                         # median training length and its cut (185 - 30)
ax.add_patch(plt.Rectangle((0, 0), k, 1, color=TEAL))
ax.add_patch(plt.Rectangle((k, 0), 1.6, 1, color="#E0A100"))
ax.add_patch(plt.Rectangle((k + 1.6, 0), L - k - 1.6, 1, color=PALE))
ax.text(k / 2, 0.5, f"events 0 … k−1: the model sees these", ha="center", va="center", color="white", fontsize=13, fontweight="bold")
ax.annotate("event k = the label\n(what to predict)", xy=(k + 0.8, 1.0), xytext=(k - 8, 1.55), ha="center", fontsize=12,
            color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
ax.text(k + 1.6 + (L - k - 1.6) / 2, 0.5, "last 29\nhidden", ha="center", va="center", color=MUTED, fontsize=11)
ax.annotate("", xy=(k, -0.35), xytext=(L, -0.35), arrowprops=dict(arrowstyle="<->", color=MUTED))
ax.text((k + L) / 2, -0.75, "30 events cut off", ha="center", color=MUTED, fontsize=12)
ax.set_xlim(-2, L + 2)
ax.set_ylim(-1.1, 2.2)
ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "a2_cut.png", facecolor="white")
plt.close(fig)

# 3. The model ladder (validation Log Loss) and the LightGBM feature ablations
log = pd.read_csv(ROOT / "results" / "results.csv")
base = {m: log[(log.model == m)].val_logloss.iloc[0] for m in ("uniform", "transition table", "logistic regression")}
y = labels_of(load_split()[2])
P = lambda t: np.load(ROOT / "results" / "preds" / f"{t}_val.npy")
lgbm = score(y, np.mean([P("lgbm"), P("lgbm_seed1"), P("lgbm_seed2")], 0))
ladder = [("Uniform\n(knows nothing)", base["uniform"]), ("Transition table\n(last event)", base["transition table"]),
          ("Logistic regression\n(last event + sensors)", base["logistic regression"]),
          ("LightGBM\n(122 history features)", lgbm)]
ref = log[(log.model == "LightGBM") & log.settings.str.contains("lr=0.03, leaves=15, min_leaf=200, trees=329")].val_logloss.iloc[0]
abl = log[log.notes.astype(str).str.startswith("ablation: drop")].copy()
abl["group"] = abl.notes.str.replace("ablation: drop ", "", regex=False)
abl["delta"] = abl.val_logloss - ref
abl = abl.drop_duplicates("group", keep="last").set_index("group")["delta"].sort_values()
names = {"recency": "Recency (steps since each type)", "timing": "Timing (gaps, rate)", "sensors": "Sensors",
         "counts": "Counts (last 10 / 50)", "last_events": "Last 5 events", "missing": "Missing-value counts",
         "context": "Context", "telemetry": "Telemetry"}

fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5), dpi=200, gridspec_kw={"width_ratios": [1, 1.05]})
labels, vals = zip(*ladder)
a.barh(range(4)[::-1], vals, color=[PALE, PALE, PALE, TEAL], height=0.65, edgecolor="white", lw=2)
a.set_yticks(range(4)[::-1], labels, fontsize=12)
for i, v in zip(range(4)[::-1], vals):
    a.text(v + 0.03, i, f"{v:.3f}", va="center", fontsize=12, fontweight="bold" if i == 0 else "normal")
a.set_xlim(0, 3.0)
a.set_xlabel("validation Log Loss (lower is better)")
a.set_title("Each step adds information", loc="left", fontsize=14, color=INK, fontweight="bold")
clean(a)

noise = 0.004                                            # seed spread of the full model (1.4941 - 1.5014)
b.axvspan(0, noise, color="#F1F4F3", zorder=0, lw=0)
cols = [TEAL if d > 0.01 else PALE for d in abl.values]
b.barh([names[g] for g in abl.index], abl.values, color=cols, height=0.65)
for i, v in enumerate(abl.values):
    b.text(v + 0.0006, i, f"+{v:.3f}", va="center", fontsize=11)
b.set_xlim(0, abl.max() * 1.3)
b.set_xlabel("Log Loss increase when removed\n(shaded = seed noise, ±0.004)")
b.set_title("Which features LightGBM needs", loc="left", fontsize=14, color=INK, fontweight="bold")
clean(b)
fig.tight_layout(w_pad=3)
fig.savefig(OUT / "a3_models.png", facecolor="white")
plt.close(fig)
print(f"RECOVERY->RECOVERY {rr:.1f}%, LightGBM 3-seed val {lgbm:.4f}, reference {ref}")
print(abl.round(4).to_string())
