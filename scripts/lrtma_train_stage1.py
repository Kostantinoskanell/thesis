"""L-RTMA Stage 1 training: Privileged Frozen-Synapse PopSAN Threshold-Manifold (0 base weight writes).

Freezes 100% of the PopSAN spiking walker weights and trains ONLY:
  - LocoPrivEncoder (6 -> 32 -> 8, bias-free => E(0)==0)
  - ThresholdManifoldPopSAN low-rank projections u_th, u_g, u_dec (bias-free => bit-identical at z==0)
using teacher-compensated action distillation on weak-leg, ice, and payload sequences.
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

from nmc.locomotion.lrtma import (
    ACT2OBS,
    ACTION_SCALE,
    E_BODY_DIM,
    KD_NOM,
    KP_NOM,
    LocoPrivEncoder,
    ThresholdManifoldPopSAN,
)


def physics_comp_torch(a_nom: torch.Tensor, obs: torch.Tensor, e_body: torch.Tensor,
                       phys_scale: float = 0.85, clip_d: float = 1.2) -> torch.Tensor:
    """Differentiable torch equivalent of Pathway A so Stage-1 learns the exact residual ON TOP of Pathway A!"""
    w_leg = torch.where(e_body[:, :4] >= 0.08, e_body[:, :4].clamp(0.0, 0.72), torch.zeros_like(e_body[:, :4]))
    g_leg = (1.0 - w_leg).clamp(0.28, 1.0)
    mult = phys_scale * (1.0 / g_leg - 1.0)
    mult_j = mult.repeat_interleave(3, dim=1)
    q_act = obs[:, 9:21][:, ACT2OBS]
    qd_act = obs[:, 21:33][:, ACT2OBS]
    err_act = a_nom - (q_act / ACTION_SCALE) - (KD_NOM / (KP_NOM * ACTION_SCALE)) * qd_act
    a_out = a_nom + (mult_j * err_act).clamp(-clip_d, clip_d)
    ice_lvl = torch.where(e_body[:, 4] >= 0.30, ((e_body[:, 4] - 0.30) / 0.70).clamp(0.0, 1.0),
                          torch.zeros_like(e_body[:, 4]))
    a_out = a_out * (1.0 - 0.35 * ice_lvl.unsqueeze(-1))
    return a_out.clamp(-2.5, 2.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--latent-dim", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps-per-epoch", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device(args.device)

    tm = ThresholdManifoldPopSAN(ROOT / args.base, latent_dim=args.latent_dim).to(dev)
    priv = LocoPrivEncoder(E_BODY_DIM, 32, args.latent_dim).to(dev)

    # Load step-major arrays (S, E, ...)
    obs_list, lab_list, e_list, f_list = [], [], [], []
    for p in args.data:
        z = np.load(ROOT / p if not Path(p).is_absolute() else Path(p))
        obs_list.append(z["obs"].astype(np.float32))
        lab_list.append(z["label"].astype(np.float32))
        e_list.append(z["e_body"].astype(np.float32))
        f_list.append(z["first"].astype(np.float32))
    obs_all = np.concatenate(obs_list, axis=1)   # (S, E_tot, 48)
    lab_all = np.concatenate(lab_list, axis=1)
    e_all = np.concatenate(e_list, axis=1)
    f_all = np.concatenate(f_list, axis=1)
    S, E_tot, _ = obs_all.shape

    # 90/10 split by env column
    n_val = max(16, E_tot // 10)
    tr_envs = np.arange(0, E_tot - n_val)
    va_envs = np.arange(E_tot - n_val, E_tot)

    mean_t = torch.from_numpy(tm.obs_mean).to(dev)
    std_t = torch.from_numpy(tm.obs_std + np.float32(0.01)).to(dev)

    params = [p for p in tm.parameters() if p.requires_grad] + list(priv.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    print(f"L-RTMA Stage 1 [base={args.base}, manifold_params={tm.manifold_param_count()}, "
          f"tr_envs={len(tr_envs)}, va_envs={len(va_envs)}, dev={dev}]", flush=True)

    def run_windows(envs_pool, B, L):
        ev = rng.choice(envs_pool, size=B, replace=True)
        st0 = rng.integers(0, S - L, size=B)
        it = st0[:, None] + np.arange(L)[None, :]
        ob = torch.from_numpy(obs_all[it, ev[:, None]]).to(dev)
        yb = torch.from_numpy(lab_all[it, ev[:, None]]).to(dev)
        eb = torch.from_numpy(e_all[it, ev[:, None]]).to(dev)
        fb = torch.from_numpy(f_all[it, ev[:, None]]).to(dev)

        state = None
        mse_sum = ob.new_zeros(())
        burn = 10
        for t in range(L):
            if state is not None and t > 0:
                keep = (1.0 - fb[:, t]).unsqueeze(-1)
                state = {"v_enc": state["v_enc"] * keep,
                         "cur": [c * keep for c in state["cur"]],
                         "volt": [v * keep for v in state["volt"]],
                         "spk": [s * keep for s in state["spk"]]}
            xn = (ob[:, t] - mean_t) / std_t
            z = priv(eb[:, t])
            a_man, state = tm.step_norm(xn, state, z=z)
            if t >= burn:
                a_full = physics_comp_torch(a_man, ob[:, t], eb[:, t])
                mse_sum = mse_sum + ((a_full - yb[:, t]) ** 2).mean()
        return mse_sum / float(L - burn)

    best_val = 1e9
    best_ck = None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        tm.train(); priv.train()
        tr_loss = 0.0
        for _ in range(args.steps_per_epoch):
            loss = run_windows(tr_envs, args.batch, args.seq_len)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            tr_loss += float(loss.detach().item())
        sched.step()
        if ep % 5 == 0 or ep == 1 or ep == args.epochs:
            tm.eval(); priv.eval()
            with torch.no_grad():
                vl = float(np.mean([run_windows(va_envs, 64, args.seq_len).item() for _ in range(4)]))
            if vl < best_val:
                best_val = vl
                # Save only manifold weights (base PopSAN stays frozen in base ckpt)
                m_sd = {k: v.detach().cpu().clone() for k, v in tm.state_dict().items() if not k.startswith("net.")}
                best_ck = {
                    "base": str(args.base),
                    "latent_dim": args.latent_dim,
                    "priv_hidden": 32,
                    "th_max": tm.th_max,
                    "g_max": tm.g_max,
                    "dec_max": tm.dec_max,
                    "tm_state_dict": m_sd,
                    "priv_state_dict": {k: v.detach().cpu().clone() for k, v in priv.state_dict().items()},
                    "val_mse": round(vl, 5),
                    "epoch": ep,
                }
            print(f"  ep {ep:2d}/{args.epochs} tr_mse={tr_loss/args.steps_per_epoch:.5f} "
                  f"val_mse={vl:.5f} [{time.time()-t0:.1f}s]", flush=True)

    out_p = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_ck, out_p)
    print(f"Saved {out_p} (best val_mse={best_val:.5f})", flush=True)


if __name__ == "__main__":
    main()
