"""I11: train a learned range forecaster (CPU only) on data/i11/feat_train, select the epoch on feat_val.

  kind snn : terrain_snn2.DirectSNN (the S_star recipe): direct-current input, current-based LIF 2 x 256,
             T = 2 ticks, no state carried between decisions, membrane readout of 96 leaky integrators
             (3 horizons x 32 rays), learnable leaks / thresholds, fast-sigmoid surrogate.
  kind mlp : the same-size non-spiking control, 198-256-256-96 ReLU.
Both output the residual (y - r_t) / 4 m per ray and horizon; forecast = clip(r_t + 4 * out, 0, 8).
Loss: weighted MSE, weight = valid * (1 + LAMBDA * mover-ray), LAMBDA fixed in PLAN.md.
Epoch selection: lowest validation RMSE on mover-bearing rays at 1 s (the primary metric, never the test set).

  PYTHONPATH=src python scripts/i11_train.py --kind snn --seed 0 --epochs 30 --threads 2
Output: data/i11/models/<kind>_s<seed>.pt (+ history json in archive/.../results/train_<kind>_s<seed>.json).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from nmc.forecast.data import DATA  # noqa: E402
from nmc.forecast.range_forecast import OUT_SCALE, RMAX  # noqa: E402
from nmc.locomotion.terrain_snn2 import DirectSNN  # noqa: E402

ARCH = ROOT / "archive" / "I11_spiking_range_forecaster"
IN_DIM, OUT_DIM, HID = 198, 96, (256, 256)
LAMBDA = 4.0


class MLP(nn.Module):
    def __init__(self, in_dim=IN_DIM, hidden=HID, out=OUT_DIM):
        super().__init__()
        dims = [in_dim] + list(hidden)
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers.append(nn.Linear(dims[-1], out))
        self.f = nn.Sequential(*layers)

    def forward(self, x):
        return self.f(x)


class SNN(nn.Module):
    def __init__(self, in_dim=IN_DIM, hidden=HID, out=OUT_DIM, T=2):
        super().__init__()
        self.net = DirectSNN(in_dim, act_dim=out, hidden=hidden, T=T, readout="mem", carry=False)

    def forward(self, x, record=False):
        if record:
            a, _st, _act, _enc, counts = self.net.step(x, None, record=True)
            return a, counts
        a, _st, _act, _enc = self.net.step(x, None)
        return a


def build(kind):
    return SNN() if kind == "snn" else MLP()


def load_split(split):
    d = DATA / f"feat_{split}"
    z = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ("X", "R", "Y", "valid", "mover", "meta")}
    return z


def predict(model, X, R, mu, sd, bs=8192):
    """Forecast (F, 3, 32) in metres."""
    out = np.empty((len(X), 3, 32), np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = (torch.from_numpy(np.asarray(X[i:i + bs], np.float32)) - mu) / sd
            a = model(x).numpy().reshape(-1, 3, 32)
            out[i:i + bs] = np.clip(np.asarray(R[i:i + bs])[:, None, :] + OUT_SCALE * a, 0.0, RMAX)
    return out


def val_metrics(pred, z):
    Y = np.asarray(z["Y"]); v = np.asarray(z["valid"])[:, :, None]; m = np.asarray(z["mover"])
    e = (pred - Y) ** 2
    res = {}
    for hi, hn in enumerate(("0.5s", "1s", "2s")):
        va = np.broadcast_to(v[:, hi], e[:, hi].shape)
        res[f"all_{hn}"] = float(np.sqrt(e[:, hi][va].mean()))
        mm = va & m[:, hi]
        res[f"mover_{hn}"] = float(np.sqrt(e[:, hi][mm].mean()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("snn", "mlp"), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--frac", type=float, default=1.0, help="fraction of training frames (pilots)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--val", default="val", help="split for epoch selection (pilots only may use another)")
    ap.add_argument("--val_max", type=int, default=0, help="pilots: score only the first N val frames")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    tr, va = load_split("train"), load_split(a.val)
    if a.val_max:
        va = {k: v[-a.val_max:] for k, v in va.items()}
    meta = np.asarray(tr["meta"])
    idx = np.where((meta[:, 3] % a.stride == 0) & np.asarray(tr["valid"]).any(1))[0]
    if a.frac < 1:
        idx = idx[: int(len(idx) * a.frac)]
    Xs = np.asarray(tr["X"][idx[:: max(1, len(idx) // 200000)]], np.float32)
    mu = torch.from_numpy(Xs.mean(0))
    sd = torch.from_numpy(np.maximum(Xs.std(0), 1e-3))
    # training tensors (float16 storage, cast per batch)
    X = torch.from_numpy(np.asarray(tr["X"][idx]))
    R = np.asarray(tr["R"][idx]); Y = np.asarray(tr["Y"][idx])
    Tg = torch.from_numpy(((Y - R[:, None, :]) / OUT_SCALE).reshape(len(idx), -1).astype(np.float16))
    W = (np.asarray(tr["valid"][idx])[:, :, None] * (1.0 + LAMBDA * np.asarray(tr["mover"][idx])))
    W = torch.from_numpy(W.reshape(len(idx), -1).astype(np.float16))
    del R, Y
    vidx = np.where(np.asarray(va["meta"])[:, 3] >= 0)[0]
    model = build(a.kind)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    n_b = math.ceil(len(idx) / a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * n_b, pct_start=0.1)
    name = f"{a.kind}_s{a.seed}{a.tag}"
    mdir = DATA / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    hist, best = [], (1e9, -1)
    t0 = time.time()
    print(f"{name}: {len(idx)} train frames, {n_b} batches/epoch, params "
          f"{sum(p.numel() for p in model.parameters())}", flush=True)
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(idx))
        tot = 0.0
        for b in range(n_b):
            j = perm[b * a.bs:(b + 1) * a.bs]
            x = (X[j].float() - mu) / sd
            out = model(x)
            w = W[j].float()
            loss = (w * (out - Tg[j].float()) ** 2).sum() / w.sum().clamp_min(1.0)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss)
        pv = predict(model, va["X"], va["R"], mu, sd)
        m = val_metrics(pv, va)
        rec = {"epoch": ep, "loss": tot / n_b, **m, "t": round(time.time() - t0, 1)}
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if m["mover_1s"] < best[0]:
            best = (m["mover_1s"], ep)
            torch.save({"kind": a.kind, "state": model.state_dict(), "mu": mu, "sd": sd, "epoch": ep,
                        "val": m, "args": vars(a), "lambda": LAMBDA}, mdir / f"{name}.pt")
    res = {"name": name, "best_epoch": best[1], "best_val_mover_1s": best[0], "history": hist, "args": vars(a)}
    (ARCH / "results").mkdir(parents=True, exist_ok=True)
    (ARCH / "results" / f"train_{name}.json").write_text(json.dumps(res, indent=1))
    print("done", name, best, flush=True)


if __name__ == "__main__":
    main()
