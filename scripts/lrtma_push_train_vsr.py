"""Train Wake-on-Impact Brainstem Vestibulospinal Spiking Reflex (VSR) for seeds 0, 1, 2.

Trains VestibularSpikingReflex (54 -> 128 -> 128 -> 12, T=2 bipolar ternary LIF, 0 online writes)
with weighted MSE + mild sparsity regularization, and verifies INT8 parity offline.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from nmc.locomotion.lrtma import VSR_IN_DIM, VestibularSpikingReflex


def train_seed(wseed: int, data_path: Path, out_path: Path, epochs: int = 35,
               batch_size: int = 1024, lr: float = 2e-3, lam_spk: float = 0.015,
               hidden: int = 128, T: int = 2):
    t0 = time.time()
    torch.manual_seed(9000 + wseed)
    np.random.seed(9000 + wseed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = np.load(data_path)
    X = d["X"].astype(np.float32)
    Y = d["Y"].astype(np.float32)
    W = d["W"].astype(np.float32)

    N = len(X)
    perm = np.random.permutation(N)
    n_val = max(2048, int(0.10 * N))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    x_mean = X[tr_idx].mean(axis=0)
    x_std = X[tr_idx].std(axis=0)

    net = VestibularSpikingReflex(in_dim=VSR_IN_DIM, hidden=hidden, out_dim=12, T=T).to(dev)
    with torch.no_grad():
        net.x_mean.copy_(torch.from_numpy(x_mean).to(dev))
        net.x_std.copy_(torch.from_numpy(x_std).to(dev))

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_tr = torch.from_numpy(X[tr_idx]).to(dev)
    Y_tr = torch.from_numpy(Y[tr_idx]).to(dev)
    W_tr = torch.from_numpy(W[tr_idx]).to(dev)
    X_va = torch.from_numpy(X[va_idx]).to(dev)
    Y_va = torch.from_numpy(Y[va_idx]).to(dev)
    W_va = torch.from_numpy(W[va_idx]).to(dev)

    best_loss, best_sd = 1e9, None
    n_tr = len(X_tr)
    for ep in range(1, epochs + 1):
        net.train()
        order = torch.randperm(n_tr, device=dev)
        for i in range(0, n_tr, batch_size):
            b = order[i:i + batch_size]
            pred, rate = net(X_tr[b])
            mse = ((pred - Y_tr[b]) ** 2).mean(dim=-1)
            loss = (mse * W_tr[b]).mean() + lam_spk * rate.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

        net.eval()
        with torch.no_grad():
            pv, rv = net(X_va)
            vmse = float((((pv - Y_va) ** 2).mean(dim=-1) * W_va).mean().item())
            if vmse < best_loss:
                best_loss = vmse
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ep in (1, 10, 20, 35):
            r2 = 1.0 - float(((pv - Y_va) ** 2).mean().item()) / max(float(Y_va.var().item()), 1e-6)
            print(f"  s{wseed} ep {ep:2d}/{epochs} | val_wmse={vmse:.4f} R2={r2:.3f} rate={float(rv.mean()):.3f} ({time.time()-t0:.1f}s)", flush=True)

    net.load_state_dict(best_sd)
    net.eval()
    with torch.no_grad():
        pv, rv = net(X_va)
        r2_fl = 1.0 - float(((pv - Y_va) ** 2).mean().item()) / max(float(Y_va.var().item()), 1e-6)
        rate_fl = float(rv.mean().item())

        net_q = copy.deepcopy(net)
        net_q.quantize_int8_()
        pq, rq = net_q(X_va)
        r2_q = 1.0 - float(((pq - Y_va) ** 2).mean().item()) / max(float(Y_va.var().item()), 1e-6)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_sd,
        "in_dim": VSR_IN_DIM,
        "hidden": hidden,
        "T": T,
        "val_r2_float": round(r2_fl, 4),
        "val_r2_int8": round(r2_q, 4),
        "val_rate": round(rate_fl, 4),
    }, out_path)
    print(f"Saved {out_path} | R2 float={r2_fl:.4f} int8={r2_q:.4f} active_rate={rate_fl:.3f} ({time.time()-t0:.1f}s)\n", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--data-dir", default="data/lrtma/push_vsr")
    ap.add_argument("--out-dir", default="assets/lrtma")
    ap.add_argument("--epochs", type=int, default=35)
    args = ap.parse_args()
    for s in args.seeds:
        train_seed(s, ROOT / args.data_dir / f"vsr_data_s{s}.npz",
                   ROOT / args.out_dir / f"vsr_s{s}.pt", epochs=args.epochs)


if __name__ == "__main__":
    main()
