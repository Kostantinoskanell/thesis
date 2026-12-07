"""Stage 1 training: Frozen-Synapse Threshold Manifold (ThresholdManifoldSNNv2 + PrivEncoder).

Trains ONLY the low-rank neuron-operating-point manifold U (2.5% - 5% of SNN v2 params) and
bias-free PrivEncoder(e_phys) -> z* via surrogate-gradient distillation from ShiftAwareMPCTeacher,
keeping all 317,952 synaptic weights of SNN v2 100% FROZEN.

Usage (WSL GPU):
  /home/hapos/nmc-snn/bin/python scripts/rtma_train_stage1.py \
      --data data/rtma/train_r0.npz --net 0 --mode film --latent 8 \
      --epochs 25 --out assets/rtma/s1_film_net0.pt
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

import numpy as np
import torch
import torch.nn.functional as F

from nmc.controllers.rtma import PrivEncoder, ThresholdManifoldSNNv2
from nmc.controllers.snn_v2 import snn_v2_path

KINDS = ("none", "steer_bias", "cmd_latency", "lidar_yaw")


def load_datasets(paths: list[str]):
    snn_in, q, a_t, e_phys, ep_id, ep_kind = [], [], [], [], [], []
    ep_off = 0
    for p in paths:
        z = np.load(ROOT / p if not Path(p).is_absolute() else Path(p))
        snn_in.append(z["snn_in"])
        q.append(z["q"])
        a_t.append(z["a_teacher"])
        e_phys.append(z["e_phys"])
        lens = z["lengths"]
        ks = z["kinds"]
        ids = np.repeat(np.arange(ep_off, ep_off + len(lens), dtype=np.int64), lens)
        ep_id.append(ids)
        ep_kind.append(np.repeat(ks, lens))
        ep_off += len(lens)
    return (
        np.concatenate(snn_in, 0),
        np.concatenate(q, 0),
        np.concatenate(a_t, 0).astype(np.int64),
        np.concatenate(e_phys, 0),
        np.concatenate(ep_id, 0),
        np.concatenate(ep_kind, 0),
    )


def soft_targets(q: np.ndarray, temp: float = 0.5) -> np.ndarray:
    x = -q / float(temp)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return (e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--net", type=int, default=0)
    ap.add_argument("--mode", choices=["threshold", "film", "film_in"], default="film")
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--th-max", type=float, default=0.6)
    ap.add_argument("--g-max", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--motor-manifold", action="store_true",
                    help="Dual-pathway mode: mask e_phys[2] (lidar_yaw) to 0 for TM-FiLM so sensory realignment handles lidar_yaw")
    ap.add_argument("--latency-manifold", action="store_true",
                    help="J-RTMA mode: mask e_phys[0] and e_phys[2] to 0 so Jacobian trim handles steer_bias and sensory realignment handles lidar_yaw")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device(args.device)

    X, Q, Yh, E_phys, EpId, EpKind = load_datasets(args.data)
    if args.latency_manifold:
        E_phys = E_phys.copy()
        E_phys[:, 0] = 0.0
        E_phys[:, 2] = 0.0
    elif args.motor_manifold:
        E_phys = E_phys.copy()
        E_phys[:, 2] = 0.0
    Ys = soft_targets(Q, args.temp)

    # Split 90/10 by episode (deterministic on seed=0 so all nets/modes share the same val episodes)
    split_rng = np.random.default_rng(12345)
    all_eps = np.unique(EpId)
    val_eps = set(split_rng.choice(all_eps, max(1, len(all_eps) // 10), replace=False).tolist())
    is_val = np.isin(EpId, list(val_eps))
    is_shifted = np.linalg.norm(E_phys, axis=1) > 1e-6

    # Train only on shifted frames (nominal frames have e_phys==0 => z==0 => bit-identical to Frozen!)
    tr_idx = np.flatnonzero((~is_val) & is_shifted)
    va_idx = np.flatnonzero(is_val & is_shifted)

    # Inverse-sqrt class weights prevent dominant-turn collapse (e.g. Right-only under steer_bias)
    counts = np.bincount(Yh[tr_idx], minlength=4).astype(np.float64)
    cw = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    cw = torch.from_numpy((cw / cw.mean()).astype(np.float32)).to(dev)

    ckpt = snn_v2_path(args.net)
    tm = ThresholdManifoldSNNv2(
        ckpt, latent_dim=args.latent, mode=args.mode, th_max=args.th_max, g_max=args.g_max
    ).to(dev)
    priv = PrivEncoder(3, 32, args.latent).to(dev)

    # Pre-check Frozen baseline accuracy on val by shift kind
    def eval_val(use_z: bool):
        tm.eval(); priv.eval()
        preds = np.empty(len(va_idx), dtype=np.int64)
        with torch.no_grad():
            for k in range(0, len(va_idx), 1024):
                idx = va_idx[k:k + 1024]
                xb = torch.from_numpy(X[idx]).to(dev).unsqueeze(0).repeat(tm.T, 1, 1)
                zb = priv(torch.from_numpy(E_phys[idx]).to(dev)) if use_z else None
                logits = tm.forward_logits(xb, zb)
                preds[k:k + 1024] = logits.argmax(-1).cpu().numpy()
        out = {"all": float(np.mean(preds == Yh[va_idx]))}
        for ki in (1, 2, 3):
            m = EpKind[va_idx] == ki
            if m.any():
                out[KINDS[ki]] = float(np.mean(preds[m] == Yh[va_idx[m]]))
        return out

    frozen_val = eval_val(use_z=False)
    print(f"Stage 1 [{args.mode}, net={args.net}, params={tm.manifold_param_count()}] "
          f"train_frames={len(tr_idx)} val_frames={len(va_idx)} dev={dev}", flush=True)
    print("Frozen val acc:", {k: round(v, 4) for k, v in frozen_val.items()}, flush=True)

    params = [p for p in tm.parameters() if p.requires_grad] + list(priv.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    best_acc = -1.0
    best_state = None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        tm.train(); priv.train()
        order = rng.permutation(tr_idx)
        tot_loss = 0.0
        for k in range(0, len(order), args.batch):
            idx = order[k:k + args.batch]
            xb = torch.from_numpy(X[idx]).to(dev).unsqueeze(0).repeat(tm.T, 1, 1)
            eb = torch.from_numpy(E_phys[idx]).to(dev)
            ysb = torch.from_numpy(Ys[idx]).to(dev)
            yhb = torch.from_numpy(Yh[idx]).to(dev)

            z = priv(eb)
            logits = tm.forward_logits(xb, z)
            loss_kl = F.kl_div(F.log_softmax(logits, -1), ysb, reduction="batchmean")
            loss_ce = F.cross_entropy(logits, yhb, weight=cw)
            # Mild regularization on readout bias u_bo so steering comes from state-dependent hidden modulation
            loss_reg = 0.02 * tm.u_bo.weight.pow(2).mean()
            # Mild latent smoothness / compositional linearity regularizer
            half = len(idx) // 2
            if half > 4:
                ea, eb2 = eb[:half], eb[half:2 * half]
                z_sum = priv(torch.clamp(ea + eb2, -1.5, 1.5))
                loss_comp = 0.02 * F.mse_loss(z_sum, torch.clamp(priv(ea) + priv(eb2), -1.0, 1.0))
            else:
                loss_comp = 0.0
            loss = loss_kl + 0.25 * loss_ce + loss_comp + loss_reg

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            tot_loss += float(loss.detach().item()) * len(idx)
        sched.step()

        va = eval_val(use_z=True)
        if va["all"] > best_acc:
            best_acc = va["all"]
            best_state = {
                "tm": {k: v.detach().cpu().clone() for k, v in tm.state_dict().items() if not k.startswith("net.")},
                "priv": {k: v.detach().cpu().clone() for k, v in priv.state_dict().items()},
                "val": va,
                "epoch": ep,
            }
        if ep % 5 == 0 or ep == 1 or ep == args.epochs:
            print(f"ep {ep:2d}/{args.epochs} loss={tot_loss/len(tr_idx):.4f} "
                  f"val={ {k: round(v, 4) for k, v in va.items()} } [{time.time()-t0:.1f}s]", flush=True)

    out_path = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "net": args.net,
        "mode": args.mode,
        "latent_dim": args.latent,
        "th_max": args.th_max,
        "g_max": args.g_max,
        "motor_manifold": bool(args.motor_manifold),
        "latency_manifold": bool(args.latency_manifold),
        "priv_hidden": 32,
        "tm_state_dict": best_state["tm"],
        "priv_state_dict": best_state["priv"],
        "frozen_val": frozen_val,
        "best_val": best_state["val"],
        "best_epoch": best_state["epoch"],
        "manifold_params": tm.manifold_param_count(),
        "data": args.data,
        "seed": args.seed,
    }, out_path)
    print(json.dumps({"out": str(out_path), "frozen_val": frozen_val, "best_val": best_state["val"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
