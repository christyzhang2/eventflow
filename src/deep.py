"""GRU and causal Transformer for next-event prediction (our two deep models).

Run from the repository root (on a GPU node, see slurm/deep_run.sbatch):
    python src/deep.py --check                                   # causality / alignment tests, no training
    python src/deep.py --model gru --d_model 128 --layers 2
    python src/deep.py --model transformer --pos rope --layers 3 --heads 4
    python src/deep.py --model gru --inputs sev,ctx              # ablation: only event + severity + context (no gap, no sensors)

How it learns
    Every history is fed once. At EVERY position t the model must predict event t+1 from events 0..t
    (a GRU is causal by construction; the Transformer uses a causal attention mask). That gives about 1M
    training targets from the 5,200 training histories instead of one target per cut point.

    Test prefixes are cut 30 events before the end of a history (see src/split.py). So model selection
    (early stopping, hyper-parameter choice) uses the positions of the held-out TRAINING sequences that look
    like that: at least 90 events observed, and not later than the real cut. The shared validation split
    (1,300 cuts, splits/val_cuts.csv) is only used to score the finished model, never to select anything.

Inputs (--inputs, comma list; the event type is always used)
    sev gap sens miss ctx rec telem      default: sev,gap,sens,miss,ctx   (see src/deep_data.py)
Positional encodings of the Transformer (--pos): rope | learned | sin | none
"""
import argparse
import copy
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from data import CLASSES, ROOT, labels_of, load_split, log_result, score
from deep_data import MAXLEN, PAD, load_cache

PERSON = "Rui Gao"
NC = len(CLASSES)
MIN_POS = 89          # index of the last observed event of the shortest test prefix (90 events)
HOLDOUT = 30          # test prefixes stop 30 events before the end of a history
NUM_GROUPS = ["gap", "sens", "miss", "telem", "rec"]   # numeric inputs (see deep_data.py)
OPTIONAL = ["sev", "ctx"] + NUM_GROUPS
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- data on the device
class Tensors:
    """All sequences of one split as padded tensors on the GPU, with the chosen input groups."""

    def __init__(self, cache, split, inputs):
        c = lambda k: cache[f"{split}_{k}"]
        self.ids = list(c("ids"))
        self.length = torch.as_tensor(c("length")).long().to(DEV)
        self.ev = torch.as_tensor(c("ev")).long().to(DEV)
        self.sev = torch.as_tensor(c("sev")).long().to(DEV)
        self.ctx = torch.as_tensor(c("ctx")).long().to(DEV)
        parts = [c(g) for g in NUM_GROUPS if g in inputs]
        n = len(self.ids)
        self.num = torch.as_tensor(np.concatenate(parts, -1) if parts else np.zeros((n, MAXLEN, 0), np.float32)).float().to(DEV)

    def get(self, idx, T, prefix=None):
        """Inputs of sequences `idx`, first T positions. With `prefix` (observed lengths) everything from
        position prefix onward is replaced by padding, so a model can never see the part to be predicted."""
        b = dict(ev=self.ev[idx, :T], sev=self.sev[idx, :T], ctx=self.ctx[idx, :T], num=self.num[idx, :T])
        if prefix is not None:
            keep = torch.arange(T, device=DEV)[None] < prefix[:, None]
            b["ev"] = torch.where(keep, b["ev"], torch.full_like(b["ev"], PAD))
            b["sev"], b["ctx"], b["num"] = b["sev"] * keep, b["ctx"] * keep[..., None], b["num"] * keep[..., None]
        return b


# ----------------------------------------------------------------------------- models
class Encoder(nn.Module):
    """Turns one event record into a vector: embeddings of the categorical parts + the numeric parts."""

    def __init__(self, inputs, n_num, d_model, dropout, cards):
        super().__init__()
        self.use_sev, self.use_ctx = "sev" in inputs, "ctx" in inputs
        self.ev = nn.Embedding(NC + 1, 32, padding_idx=PAD)
        d = 32
        if self.use_sev:
            self.sev = nn.Embedding(int(cards[0]), 4)
            d += 4
        if self.use_ctx:
            self.ctx = nn.ModuleList(nn.Embedding(int(k), 4) for k in cards[1:])
            d += 4 * len(self.ctx)
        self.proj, self.drop = nn.Linear(d + n_num, d_model), nn.Dropout(dropout)

    def forward(self, b):
        parts = [self.ev(b["ev"])]
        if self.use_sev:
            parts.append(self.sev(b["sev"]))
        if self.use_ctx:
            parts += [e(b["ctx"][..., i]) for i, e in enumerate(self.ctx)]
        parts.append(b["num"])
        return self.drop(self.proj(torch.cat(parts, -1)))


class GRUNet(nn.Module):
    def __init__(self, inputs, n_num, cards, d_model, layers, dropout, **_):
        super().__init__()
        self.enc = Encoder(inputs, n_num, d_model, dropout, cards)
        self.rnn = nn.GRU(d_model, d_model, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, NC))

    def forward(self, b):
        return self.out(self.rnn(self.enc(b))[0])


def rope_tables(T, dh, device):
    inv = 1.0 / (10000 ** (torch.arange(0, dh, 2, device=device).float() / dh))
    f = torch.outer(torch.arange(T, device=device).float(), inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    """Rotary position embedding: rotate each (even, odd) pair of q/k channels by an angle ~ position."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, heads, dropout, rope):
        super().__init__()
        self.h, self.rope, self.p = heads, rope, dropout
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if self.rope:
            cos, sin = (t.to(x.dtype) for t in rope_tables(T, D // self.h, x.device))
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None,
                                           dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.o(y.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.mlp(self.ln2(x)))


class TransformerNet(nn.Module):
    def __init__(self, inputs, n_num, cards, d_model, layers, dropout, heads=4, pos="rope", window=0, **_):
        super().__init__()
        assert d_model % heads == 0 and (d_model // heads) % 2 == 0
        self.pos, self.window = pos, window
        self.enc = Encoder(inputs, n_num, d_model, dropout, cards)
        if pos == "learned":
            self.pe = nn.Embedding(MAXLEN, d_model)
        if pos == "sin":
            t = torch.arange(MAXLEN)[:, None].float()
            w = torch.exp(-math.log(10000.0) * torch.arange(0, d_model, 2).float() / d_model)
            pe = torch.zeros(MAXLEN, d_model)
            pe[:, 0::2], pe[:, 1::2] = torch.sin(t * w), torch.cos(t * w)
            self.register_buffer("pe_sin", pe)
        self.blocks = nn.ModuleList(Block(d_model, heads, dropout, pos == "rope") for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, NC))

    def forward(self, b):
        x = self.enc(b)
        T = x.shape[1]
        if self.pos == "learned":
            x = x + self.pe(torch.arange(T, device=x.device))
        elif self.pos == "sin":
            x = x + self.pe_sin[:T]
        mask = None                                     # None = plain causal attention
        if self.window > 0:                             # causal and only the last `window` events
            i = torch.arange(T, device=x.device)
            mask = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < self.window)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.out(x)


def make_model(a, cards, n_num):
    kw = dict(inputs=a.inputs, n_num=n_num, cards=cards, d_model=a.d_model, layers=a.layers, dropout=a.dropout)
    if a.model == "gru":
        return GRUNet(**kw).to(DEV)
    return TransformerNet(heads=a.heads, pos=a.pos, window=a.window, **kw).to(DEV)


def load_model(path):
    """Load a model saved with --save. Returns (model, args): model is in eval mode on DEV, args.inputs is the input list.
    Build tensors with Tensors(load_cache(), split, args.inputs); the model outputs next-event logits at every position."""
    ck = torch.load(path, map_location=DEV, weights_only=False)   # our own file: contains the args and card sizes
    a = argparse.Namespace(**ck["args"])
    m = make_model(a, ck["cards"], ck["n_num"])
    m.load_state_dict(ck["state"])
    return m.eval(), a


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def heldout_nll(model, D, idx, bs=256):
    """Mean next-event log loss at the test-like positions: at least 90 events observed and not later than
    the real cut (30 events before the end). Used for early stopping and for choosing hyper-parameters."""
    model.eval()
    tot, cnt = 0.0, 0
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        T = int(D.length[b].max())
        lp = F.log_softmax(model(D.get(b, T)).float(), -1)[:, :T - 1]
        tgt = D.ev[b, 1:T].clamp(max=NC - 1)
        t = torch.arange(T - 1, device=DEV)[None]
        ok = (t >= MIN_POS) & (t <= D.length[b][:, None] - HOLDOUT - 1)
        nll = -lp.gather(-1, tgt[..., None])[..., 0]
        tot += (nll * ok).sum().item()
        cnt += ok.sum().item()
    return tot / cnt


@torch.no_grad()
def predict_prefixes(model, D, idx, prefix_len, bs=256):
    """Next-event probabilities after observing the first prefix_len events of each sequence
    (the model only ever sees those events; the rest is padding)."""
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        b, pl = idx[i:i + bs], prefix_len[i:i + bs]
        T = int(pl.max())
        logits = model(D.get(b, T, prefix=pl)).float()
        out.append(F.softmax(logits[torch.arange(len(b), device=DEV), pl - 1], -1).cpu())
    return torch.cat(out).numpy()


# ----------------------------------------------------------------------------- training
def train(model, D, fit_idx, stop_idx, a):
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = math.ceil(len(fit_idx) / a.batch)
    total, warm = a.epochs * steps_per_epoch, max(1, int(0.05 * a.epochs * steps_per_epoch))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    best, best_state, best_epoch, bad = float("inf"), None, 0, 0
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, run, nrun = time.time(), 0.0, 0
        perm = fit_idx[torch.randperm(len(fit_idx), device=DEV)]
        for i in range(0, len(perm), a.batch):
            b = perm[i:i + a.batch]
            T = int(D.length[b].max())
            with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                logits = model(D.get(b, T))[:, :T - 1]
            t = torch.arange(T - 1, device=DEV)[None]
            valid = t < (D.length[b][:, None] - 1)                       # target event t+1 exists
            w = valid * torch.where(t < MIN_POS, a.early_w, 1.0)         # early positions count less (if early_w < 1)
            nll = F.cross_entropy(logits.float().reshape(-1, NC), D.ev[b, 1:T].clamp(max=NC - 1).reshape(-1),
                                  reduction="none", label_smoothing=a.label_smooth).view_as(w)
            loss = (nll * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run, nrun = run + loss.item(), nrun + 1
        score_ = heldout_nll(model, D, stop_idx) if len(stop_idx) else run / nrun
        print(f"epoch {epoch:3d}  train {run / nrun:.4f}  held-out {score_:.4f}  ({time.time() - t0:.1f}s)", flush=True)
        if a.final_all:                                   # no held-out set: just train for the chosen number of epochs
            continue
        if score_ < best - 1e-4:
            best, best_state, best_epoch, bad = score_, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= a.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return best, best_epoch


# ----------------------------------------------------------------------------- self-tests
@torch.no_grad()
def check(cache, cards):
    """1. causality: changing events AFTER position t must not change the output at t.
       2. sensitivity: changing events BEFORE t must change it (so test 1 is able to fail)."""
    torch.manual_seed(0)
    cfgs = [dict(model="gru"), dict(model="transformer", pos="rope"), dict(model="transformer", pos="learned"),
            dict(model="transformer", pos="sin"), dict(model="transformer", pos="none"),
            dict(model="transformer", pos="rope", window=8)]
    inputs = ["sev", "gap", "sens", "miss", "ctx", "rec", "telem"]
    D = Tensors(cache, "train", inputs)
    idx, t = torch.arange(8, device=DEV), 100
    for cfg in cfgs:
        a = argparse.Namespace(model="gru", pos="rope", window=0, heads=4, d_model=64, layers=2, dropout=0.0, inputs=inputs)
        vars(a).update(cfg)
        m = make_model(a, cache["cards"], D.num.shape[-1]).eval()
        b = D.get(idx, 150)
        ref = m(b)
        for name, lo, hi in (("future", t + 1, 150), ("past", 0, t)):
            b2 = {k: v.clone() for k, v in b.items()}
            b2["ev"][:, lo:hi] = torch.randint(0, NC, b2["ev"][:, lo:hi].shape, device=DEV)
            b2["num"][:, lo:hi] += torch.randn_like(b2["num"][:, lo:hi])
            diff = (m(b2)[:, t] - ref[:, t]).abs().max().item()
            ok = diff < 1e-5 if name == "future" else diff > 1e-4
            print(f"{cfg}: output at t={t} after changing the {name}: max diff {diff:.2e}  {'ok' if ok else 'FAIL'}")
            assert ok
    print("all checks passed")


# ----------------------------------------------------------------------------- main
def get_parser():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--model", choices=["gru", "transformer"], default="gru")
    ap.add_argument("--inputs", default="sev,gap,sens,miss,ctx", help=f"comma list from {OPTIONAL} ('' = event type only)")
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--pos", choices=["rope", "learned", "sin", "none"], default="rope")
    ap.add_argument("--window", type=int, default=0, help="Transformer attention window in events (0 = all history)")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--label_smooth", type=float, default=0.0)
    ap.add_argument("--early_w", type=float, default=1.0, help="loss weight of positions before the 90th event")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split_seed", type=int, default=0, help="which 10%% of the training sequences are held out (keep fixed)")
    ap.add_argument("--final_all", action="store_true", help="train on all 6,500 sequences for exactly --epochs epochs")
    ap.add_argument("--test_preds", action="store_true", help="also save probabilities for the 900 test prefixes")
    ap.add_argument("--save", action="store_true", help="save the trained weights to results/ckpt/<tag>.pt (see load_model)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--no_log", action="store_true", help="do not append to results/results.csv (smoke tests)")
    ap.add_argument("--check", action="store_true", help="run the causality tests and exit")
    return ap


def main():
    a = get_parser().parse_args()
    a.inputs = [s for s in a.inputs.split(",") if s]
    assert all(s in OPTIONAL for s in a.inputs), f"--inputs must be from {OPTIONAL}"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    print(f"device {DEV}" + (f" ({torch.cuda.get_device_name(0)})" if DEV.type == "cuda" else ""), flush=True)

    cache = load_cache()
    if a.check:
        return check(cache, cache["cards"])

    D = Tensors(cache, "train", a.inputs)
    pos_of = {s: i for i, s in enumerate(D.ids)}
    train_ids, val_ids, cuts = load_split()
    # alignment: the label of a validation cut is event number prefix_len of the full history
    v_idx = torch.tensor([pos_of[s] for s in cuts["sequence_id"]], device=DEV)
    v_len = torch.tensor(cuts["prefix_len"].to_numpy(), device=DEV)
    y_val = labels_of(cuts)
    assert (D.ev[v_idx, v_len].cpu().numpy() == y_val).all(), "validation label misaligned"
    assert (D.length[v_idx] - v_len == HOLDOUT).all()

    ids = np.array(sorted(train_ids))
    ids = ids[np.random.default_rng(a.split_seed).permutation(len(ids))]
    n_stop = len(ids) // 10
    to_idx = lambda s: torch.tensor(sorted(pos_of[x] for x in s), device=DEV)
    stop_idx, fit_idx = to_idx(ids[:n_stop]), to_idx(ids[n_stop:])
    if a.final_all:
        fit_idx, stop_idx = to_idx(ids), to_idx([])

    model = make_model(a, cache["cards"], D.num.shape[-1])
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{a.model}: {n_par:,} parameters, inputs = event,{','.join(a.inputs)}; fit {len(fit_idx)} / held-out "
          f"{len(stop_idx)} sequences", flush=True)
    best, best_epoch = train(model, D, fit_idx, stop_idx, a)

    p_val = predict_prefixes(model, D, v_idx, v_len)
    ll = score(y_val, p_val)
    name = "GRU" if a.model == "gru" else f"Transformer ({a.pos}" + (f", window {a.window})" if a.window else ")")
    print(f"\n{name}: validation Log Loss {ll:.4f}   (held-out train sequences {best:.4f} at epoch {best_epoch})")

    tag = a.tag or f"{a.model}{'_' + a.pos if a.model == 'transformer' else ''}_s{a.seed}"
    out = ROOT / "results" / "preds"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{tag}_val.npy", p_val)
    if a.save:
        ck = ROOT / "results" / "ckpt"
        ck.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state=model.state_dict(), args=vars(a), cards=cache["cards"], n_num=D.num.shape[-1]), ck / f"{tag}.pt")
    if a.test_preds:                       # order = sorted test sequence_id; no test label is read anywhere in this file
        T = Tensors(cache, "test", a.inputs)
        idx = torch.arange(len(T.ids), device=DEV)
        np.save(out / f"{tag}_test.npy", predict_prefixes(model, T, idx, T.length))
    if not a.no_log:
        settings = (f"d={a.d_model}, layers={a.layers}, dropout={a.dropout}, lr={a.lr}, wd={a.wd}, "
                    f"label_smooth={a.label_smooth}, early_w={a.early_w}, batch={a.batch}, seed={a.seed}, "
                    f"epochs={best_epoch if not a.final_all else a.epochs}, params={n_par}"
                    + (f", heads={a.heads}" if a.model == "transformer" else "")
                    + (", trained on all 6500 sequences" if a.final_all else f", held-out={best:.4f}"))
        log_result(PERSON, name, "event" + "".join("," + s for s in a.inputs), settings, ll, a.note)


if __name__ == "__main__":
    main()
