"""T2 step 3 -- train the spiking student (same ALIF 512x512 population-vote network and
spike encoding as M3) on the MPC-teacher T2 dataset, on the GPU (WSL isaac env).

Differences from M3 (scripts/train_snn_go2.py), each one a T2 design choice:
  * data: MPC-teacher rounds (data/t2/round*.npz), fault-corrupted student inputs with
    clean teacher labels (scripts/t2_data.py);
  * labels: soft (KL to the MPC's per-action softmin, + 0.1 CE) or hard (class-weighted CE);
  * optional ON/OFF LiDAR motion channels, rate-encoded as 64 extra input channels.

Usage (WSL):  python scripts/t2_train_snn.py --rounds 0,1,2 --labels soft --faults \
                  --out assets/t2/snn_soft_faults_seed0.pt --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
import torch.nn.functional as F

from nmc.controllers.snn import LIFNet
from nmc.encoding.spike_encoding import encode_nav_obs_dim
from train_snn_go2 import _encode_batch, logits_from_net, MAX_RATE_P
import t2_data

N_LIDAR = 32


def encode(xb, T, rng, motion):
    r = _encode_batch(xb[:, :37], T, rng)                             # (T,B,73)
    if not motion:
        return r
    p = xb[:, 37:] * MAX_RATE_P
    m = (rng.random((T, xb.shape[0], p.shape[1])) < p[None]).astype(np.float32)
    return np.concatenate([r, m], axis=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", default="0")
    ap.add_argument("--labels", choices=["hard", "soft"], default="soft")
    ap.add_argument("--faults", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--motion", action="store_true")
    ap.add_argument("--families", default="dropout,sensor_bias,sensor_range,goal_drift",
                    help="fault families used for re-corruption (leave one out for the "
                         "plasticity study's held-out design)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--tsteps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    fams = tuple(args.families.split(","))
    X, yh, ys, E, R = t2_data.build([int(r) for r in args.rounds.split(",")], faults=args.faults,
                                    motion=args.motion, seed=args.seed, families=fams)
    eps = np.unique(E)
    val_eps = set(rng.choice(eps, max(1, len(eps) // 10), replace=False).tolist())
    va = np.array([e in val_eps for e in E])
    Xtr, Xva = X[~va], X[va]
    yhtr, yhva, ystr = yh[~va], yh[va], ys[~va]
    counts = np.bincount(yhtr, minlength=4)
    dev = torch.device(args.device)
    w = torch.as_tensor(counts.sum() / np.maximum(counts, 1), dtype=torch.float32)
    w = (w / w.mean()).to(dev)
    in_dim = encode_nav_obs_dim(N_LIDAR) + (64 if args.motion else 0)
    net = LIFNet(in_dim=in_dim, hidden=(512, 512), n_pops=4, pop_size=16, neuron="alif").to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    print(f"samples {len(X)} (train {len(Xtr)}, val {len(Xva)}) in_dim {in_dim} T {args.tsteps} "
          f"labels {args.labels} faults {args.faults} motion {args.motion} families {fams}", flush=True)
    hist = {"epoch": [], "loss": [], "val_acc": []}
    t0 = time.time()
    for ep in range(args.epochs):
        net.train()
        order = rng.permutation(len(Xtr))
        tot = 0.0
        for k in range(0, len(order), args.batch):
            b = order[k:k + args.batch]
            x = torch.from_numpy(encode(Xtr[b], args.tsteps, rng, args.motion)).to(dev)
            logits = logits_from_net(net, x)
            yb = torch.from_numpy(yhtr[b]).to(dev)
            if args.labels == "soft":
                loss = F.kl_div(F.log_softmax(logits, -1), torch.from_numpy(ystr[b]).to(dev),
                                reduction="batchmean") + 0.1 * F.cross_entropy(logits, yb)
            else:
                loss = F.cross_entropy(logits, yb, weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(b)
        sched.step()
        net.eval()
        correct = 0
        with torch.no_grad():
            for k in range(0, len(Xva), 1024):
                x = torch.from_numpy(encode(Xva[k:k + 1024], args.tsteps, rng, args.motion)).to(dev)
                correct += int((logits_from_net(net, x).argmax(-1).cpu().numpy() == yhva[k:k + 1024]).sum())
        acc = correct / len(Xva)
        hist["epoch"].append(ep); hist["loss"].append(tot / len(Xtr)); hist["val_acc"].append(acc)
        print(f"epoch {ep:3d}: loss {tot / len(Xtr):.4f}  val_acc {acc:.3f}  [{time.time() - t0:.0f}s]", flush=True)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                "in_dim": in_dim, "hidden": [512, 512], "n_pops": 4, "pop_size": 16,
                "tsteps": args.tsteps, "neuron": "alif", "motion": args.motion,
                "labels": args.labels, "faults": args.faults, "families": list(fams),
                "rounds": args.rounds, "hist": hist}, out)
    print(json.dumps({"out": args.out, "val_acc": acc}), flush=True)


if __name__ == "__main__":
    main()
