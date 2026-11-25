"""T2 step 2 -- train an MLP student (DAgger collection policy and fast ablation bed) on
the MPC-teacher data.

Variants (flags): --labels hard|soft, --faults/--no-faults, --motion.
Loss: soft -> KL(teacher soft || student) (+ 0.1 CE on the hard label for stability);
hard -> class-weighted CE (the M2 recipe). Episode-level 10% validation split.

Usage: python scripts/t2_train_mlp.py --rounds 0 --labels soft --faults --out assets/t2/mlp_r0.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from nmc.controllers.mlp import MLPPolicy  # noqa: E402
import t2_data  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", default="0")
    ap.add_argument("--labels", choices=["hard", "soft"], default="soft")
    ap.add_argument("--faults", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--motion", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rounds = [int(r) for r in args.rounds.split(",")]
    X, yh, ys, E, R = t2_data.build(rounds, faults=args.faults, motion=args.motion, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    eps = np.unique(E)
    val_eps = set(rng.choice(eps, max(1, len(eps) // 10), replace=False).tolist())
    va = np.array([e in val_eps for e in E])
    Xt, Xv = torch.as_tensor(X[~va]), torch.as_tensor(X[va])
    yht, yhv = torch.as_tensor(yh[~va]), torch.as_tensor(yh[va])
    yst = torch.as_tensor(ys[~va])
    counts = np.bincount(yh[~va], minlength=4)
    w = torch.as_tensor(counts.sum() / np.maximum(counts, 1), dtype=torch.float32)
    w = w / w.mean()
    pol = MLPPolicy(obs_dim=X.shape[1], n_actions=4)
    opt = torch.optim.Adam(pol.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    print(f"samples {len(X)} (train {len(Xt)}, val {len(Xv)}) in_dim {X.shape[1]} "
          f"class counts {counts.tolist()}", flush=True)
    for ep in range(args.epochs):
        pol.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for k in range(0, len(Xt), args.batch):
            b = perm[k:k + args.batch]
            logits, _ = pol(Xt[b])
            if args.labels == "soft":
                logp = F.log_softmax(logits, -1)
                loss = F.kl_div(logp, yst[b], reduction="batchmean") + 0.1 * F.cross_entropy(logits, yht[b])
            else:
                loss = F.cross_entropy(logits, yht[b], weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(b)
        sched.step()
        if ep % 10 == 0 or ep == args.epochs - 1:
            pol.eval()
            with torch.no_grad():
                acc = float((pol(Xv)[0].argmax(-1) == yhv).float().mean())
            print(f"epoch {ep}: loss {tot / len(Xt):.4f} val_acc {acc:.3f}", flush=True)
    pol.eval()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": pol.state_dict(), "obs_dim": X.shape[1], "hidden": (512, 512),
                "motion": args.motion, "labels": args.labels, "faults": args.faults,
                "rounds": rounds, "val_acc": acc}, out)
    meta = {"out": args.out, "val_acc": acc, "n": int(len(X)), **{k: v for k, v in vars(args).items()}}
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
