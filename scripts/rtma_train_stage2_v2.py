"""Stage 2 v2 training: ReS-RMA v2 (dual-bank bipolar ALIF) & Re-SMA v2 (decoupled 704-synapse 3-factor SMA).

Uses ONLY the exact same single-shift training episodes (train_r0, train_r1, train_r2; env seeds 11_000_000+).
ZERO OOD leakage: compound shifts, mid-episode flips, onset-offset-onset, and extreme severities (+45 deg, +0.95 rad/s)
are NEVER seen during training.
"""
from __future__ import annotations

import argparse
import copy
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

from nmc.controllers.rtma import (
    PrivEncoder,
    REAFF_DIM,
    ReSMAv2,
    ReSRMAv2,
    ThresholdManifoldSNNv2,
)
from nmc.controllers.snn_v2 import snn_v2_path

KINDS = ("none", "steer_bias", "cmd_latency", "lidar_yaw")


def load_episodes(paths: list[str], temp: float = 0.5):
    eps = []
    for p in paths:
        z = np.load(ROOT / p if not Path(p).is_absolute() else Path(p))
        offs = z["offsets"]
        snn_in, reaff, q, a_t, e_phys = (
            z["snn_in"], z["reaff"], z["q"], z["a_teacher"], z["e_phys"]
        )
        kinds = z["kinds"]
        for i in range(len(offs) - 1):
            a, b = int(offs[i]), int(offs[i + 1])
            if b - a < 20:
                continue
            qi = q[a:b]
            x = -qi / float(temp)
            x = x - x.max(axis=1, keepdims=True)
            ex = np.exp(x)
            ys = (ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
            eps.append({
                "snn_in": snn_in[a:b],
                "reaff": reaff[a:b],
                "ys": ys,
                "yh": a_t[a:b].astype(np.int64),
                "e_phys": e_phys[a:b],
                "kind": int(kinds[i]),
                "L": b - a,
            })
    return eps


def sample_batch_seqs(eps: list[dict], batch_size: int, seq_len: int, rng: np.random.Generator):
    X = np.zeros((batch_size, seq_len, REAFF_DIM), dtype=np.float32)
    SNN = np.zeros((batch_size, seq_len, 105), dtype=np.float32)
    YS = np.zeros((batch_size, seq_len, 4), dtype=np.float32)
    E = np.zeros((batch_size, seq_len, 3), dtype=np.float32)
    M = np.zeros((batch_size, seq_len), dtype=np.float32)

    idxs = rng.integers(0, len(eps), size=batch_size)
    for bi, ei in enumerate(idxs):
        ep = eps[int(ei)]
        L = ep["L"]
        if L <= seq_len:
            s0, take = 0, L
        else:
            s0 = 0 if rng.random() < 0.70 else int(rng.integers(0, L - seq_len + 1))
            take = seq_len
        X[bi, :take] = ep["reaff"][s0:s0 + take]
        SNN[bi, :take] = ep["snn_in"][s0:s0 + take]
        YS[bi, :take] = ep["ys"][s0:s0 + take]
        E[bi, :take] = ep["e_phys"][s0:s0 + take]
        M[bi, :take] = 1.0
    return X, SNN, YS, E, M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--kind", choices=["res_rma_v2", "re_sma_v2"], required=True)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--deadzone", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--steps-per-epoch", type=int, default=35)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=220)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--lambda-kl", type=float, default=0.35)
    ap.add_argument("--lambda-nom", type=float, default=1.5)
    ap.add_argument("--lambda-spk", type=float, default=0.06)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device(args.device)

    s1_path = ROOT / args.stage1 if not Path(args.stage1).is_absolute() else Path(args.stage1)
    s1 = torch.load(s1_path, map_location="cpu", weights_only=False)
    net_id = int(s1["net"])
    ldim = int(s1["latent_dim"])

    tm = ThresholdManifoldSNNv2(
        snn_v2_path(net_id), latent_dim=ldim, mode=str(s1["mode"]),
        th_max=float(s1["th_max"]), g_max=float(s1["g_max"])
    ).to(dev)
    tm.load_state_dict(s1["tm_state_dict"], strict=False)
    for p in tm.parameters():
        p.requires_grad_(False)
    tm.eval()

    priv = PrivEncoder(3, int(s1["priv_hidden"]), ldim).to(dev)
    priv.load_state_dict(s1["priv_state_dict"])
    for p in priv.parameters():
        p.requires_grad_(False)
    priv.eval()
    latency_manifold = bool(s1.get("latency_manifold", False))

    def priv_z(eb_t: torch.Tensor) -> torch.Tensor:
        if latency_manifold:
            em = eb_t.clone()
            em[..., 0] = 0.0
            em[..., 2] = 0.0
            return priv(em)
        return priv(eb_t)

    if args.kind == "res_rma_v2":
        model = ReSRMAv2(in_dim=REAFF_DIM, hidden=args.hidden, latent_dim=ldim, deadzone=args.deadzone).to(dev)
    else:
        model = ReSMAv2(in_dim=REAFF_DIM, hidden=args.hidden, latent_dim=ldim).to(dev)

    eps = load_episodes(args.data)
    split_rng = np.random.default_rng(12345)
    val_ids = set(split_rng.choice(len(eps), max(1, len(eps) // 10), replace=False).tolist())
    tr_eps = [ep for i, ep in enumerate(eps) if i not in val_ids]
    va_eps = [ep for i, ep in enumerate(eps) if i in val_ids]

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Stage 2 v2 [{args.kind}, net={net_id}, H={args.hidden}, params={n_params}] "
          f"tr={len(tr_eps)} va={len(va_eps)} dev={dev}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    e_weights = torch.tensor([1.5, 1.0, 1.5], device=dev, dtype=torch.float32)

    va_maxL = max(ep["L"] for ep in va_eps)
    va_B = len(va_eps)
    va_X = np.zeros((va_B, va_maxL, REAFF_DIM), dtype=np.float32)
    va_E = np.zeros((va_B, va_maxL, 3), dtype=np.float32)
    va_M = np.zeros((va_B, va_maxL), dtype=np.bool_)
    for bi, ep in enumerate(va_eps):
        L = ep["L"]
        va_X[bi, :L] = ep["reaff"]
        va_E[bi, :L] = ep["e_phys"]
        va_M[bi, :L] = True
    va_Xt = torch.from_numpy(va_X).to(dev)
    va_Et = torch.from_numpy(va_E).to(dev)
    va_Mt = torch.from_numpy(va_M).to(dev)
    with torch.no_grad():
        va_Zstar = priv_z(va_Et)

    def eval_val(m_eval=None):
        mm = model if m_eval is None else m_eval
        mm.eval()
        with torch.no_grad():
            z_hat, e_hat, spk = mm.forward_seq(va_Xt)
            is_sh = (va_Et.norm(dim=-1) > 1e-6) & va_Mt
            is_nm = (va_Et.norm(dim=-1) <= 1e-6) & va_Mt
            z_mse = float(((z_hat - va_Zstar) ** 2).mean(dim=-1)[va_Mt].mean().item())
            nom_z_rms = float(torch.sqrt((z_hat[is_nm] ** 2).mean()).item()) if is_nm.any() else 0.0
            nom_e_rms = float(torch.sqrt((e_hat[is_nm] ** 2).mean()).item()) if is_nm.any() else 0.0
            spk_nom = float(spk[is_nm].abs().mean().item()) if is_nm.any() else 0.0
            spk_sh = float(spk[is_sh].abs().mean().item()) if is_sh.any() else 0.0
            e_t = va_Et[is_sh].cpu().numpy() if is_sh.any() else np.zeros((1, 3))
            e_p = e_hat[is_sh].cpu().numpy() if is_sh.any() else np.zeros((1, 3))
        r2 = {}
        for j, nm in enumerate(("steer", "lat", "yaw")):
            var = float(np.var(e_t[:, j]))
            mse = float(np.mean((e_t[:, j] - e_p[:, j]) ** 2))
            r2[nm] = round(1.0 - mse / max(var, 1e-6), 4)
        return {
            "z_mse": round(z_mse, 5),
            "nom_z_rms": round(nom_z_rms, 4),
            "nom_e_rms": round(nom_e_rms, 4),
            "r2": r2,
            "spk_nom": round(spk_nom, 4),
            "spk_sh": round(spk_sh, 4),
        }

    best_score = -1e9
    best_state = None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for _ in range(args.steps_per_epoch):
            X, SNN, YS, E, M = sample_batch_seqs(tr_eps, args.batch, args.seq_len, rng)
            xb = torch.from_numpy(X).to(dev)
            snnb = torch.from_numpy(SNN).to(dev)
            ysb = torch.from_numpy(YS).to(dev)
            eb = torch.from_numpy(E).to(dev)
            mb = torch.from_numpy(M).to(dev)

            with torch.no_grad():
                z_star = priv_z(eb)

            z_hat, e_hat, spk = model.forward_seq(xb)
            denom = mb.sum().clamp_min(1.0)
            loss_z = (((z_hat - z_star) ** 2).mean(dim=-1) * mb).sum() / denom
            loss_e = ((((e_hat - eb) ** 2) * e_weights).mean(dim=-1) * mb).sum() / denom

            # Zero-harm anchor on BOTH z_hat and e_hat + wake-on-shift sparsity on nominal timesteps
            is_nom = (eb.norm(dim=-1) < 1e-6).float() * mb
            nom_denom = is_nom.sum().clamp_min(1.0)
            loss_nom_z = ((z_hat ** 2).mean(dim=-1) * is_nom).sum() / nom_denom
            loss_nom_e = ((e_hat ** 2).mean(dim=-1) * is_nom).sum() / nom_denom
            loss_spk = (spk.abs().mean(dim=-1) * is_nom).sum() / nom_denom

            loss_kl = 0.0
            if args.lambda_kl > 0.0:
                t_sub = torch.linspace(15, args.seq_len - 1, 24, dtype=torch.long, device=dev)
                m_sub = mb[:, t_sub].reshape(-1) > 0.5
                if latency_manifold:
                    eb_sub = eb[:, t_sub].reshape(-1, 3)
                    m_sub = m_sub & (eb_sub[:, 0].abs() < 1e-6) & (eb_sub[:, 2].abs() < 1e-6)
                if m_sub.any():
                    x_s = snnb[:, t_sub].reshape(-1, 105)[m_sub].unsqueeze(0).repeat(tm.T, 1, 1)
                    z_s = z_hat[:, t_sub].reshape(-1, ldim)[m_sub]
                    y_s = ysb[:, t_sub].reshape(-1, 4)[m_sub]
                    logits = tm.forward_logits(x_s, z_s)
                    loss_kl = F.kl_div(F.log_softmax(logits, -1), y_s, reduction="batchmean")

            loss = (loss_z + 2.5 * loss_e + args.lambda_kl * loss_kl
                    + args.lambda_nom * (loss_nom_z + loss_nom_e)
                    + args.lambda_spk * loss_spk)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            tot_loss += float(loss.detach().item())
        sched.step()

        if ep % 10 == 0 or ep == 1 or ep == args.epochs:
            va = eval_val()
            r2_mean = float(np.mean(list(va["r2"].values())))
            sc = r2_mean - 2.0 * va["z_mse"] - 0.5 * va["nom_e_rms"]
            if sc > best_score:
                best_score = sc
                best_state = {
                    "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "val": va,
                    "epoch": ep,
                }
            print(f"ep {ep:2d}/{args.epochs} loss={tot_loss/args.steps_per_epoch:.4f} "
                  f"z_mse={va['z_mse']:.4f} nom_e={va['nom_e_rms']:.3f} r2={va['r2']} "
                  f"spk={va['spk_nom']}/{va['spk_sh']} [{time.time()-t0:.1f}s]", flush=True)

    # Check INT8 offline parity for ReSRMAv2
    val_int8 = None
    if args.kind == "res_rma_v2":
        m_q = copy.deepcopy(model)
        m_q.load_state_dict({k: v.to(dev) for k, v in best_state["state_dict"].items()})
        m_q.quantize_int8_()
        val_int8 = eval_val(m_q)
        be, bz = m_q._out_betas()
        print(f"  INT8 offline parity: r2={val_int8['r2']} z_mse={val_int8['z_mse']} "
              f"nom_e={val_int8['nom_e_rms']} learned_beta_e={np.round(be.detach().cpu().numpy(), 3).tolist()}",
              flush=True)

    out_path = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "kind": args.kind,
        "net": net_id,
        "in_dim": REAFF_DIM,
        "hidden": args.hidden,
        "latent_dim": ldim,
        "use_raw": False,
        "deadzone": args.deadzone,
        "w_max": 2.0,
        "state_dict": best_state["state_dict"],
        "best_val": best_state["val"],
        "best_val_int8": val_int8,
        "best_epoch": best_state["epoch"],
        "n_params": n_params,
        "stage1": str(args.stage1),
        "data": args.data,
        "seed": args.seed,
    }, out_path)
    print(json.dumps({"out": str(out_path), "best_val": best_state["val"], "best_val_int8": val_int8}, indent=2), flush=True)


if __name__ == "__main__":
    main()
