"""L-RTMA Stage 2 training: Online Locomotion Neuromorphic Adapters (L-ReS-RMA, L-Re-SMA, L-CNN-RMA, L-Raw-S-RMA).

Trains strictly causal online shift estimators from onboard-only proprioceptive reafference (32 dims)
or raw ablation (18 dims) to infer BOTH physical body shifts e_body (6,) and Stage-1 latent z* (8,).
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

from nmc.locomotion.lrtma import (
    E_BODY_DIM,
    L_RAW_DIM,
    L_REAFF_DIM,
    LocoCNNRMA,
    LocoPrivEncoder,
    LocoReSMA,
    LocoReSRMA,
)

E_NAMES = ("FR", "FL", "RR", "RL", "ice", "pay")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--kind", choices=["res_rma", "re_sma", "cnn_rma", "raw_s_rma"], required=True)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps-per-epoch", type=int, default=25)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--seq-len", type=int, default=250)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lambda-nom", type=float, default=1.5)
    ap.add_argument("--lambda-spk", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device(args.device)

    s1 = torch.load(ROOT / args.stage1, map_location="cpu", weights_only=False)
    ldim = int(s1["latent_dim"])
    priv = LocoPrivEncoder(E_BODY_DIM, int(s1["priv_hidden"]), ldim).to(dev)
    priv.load_state_dict(s1["priv_state_dict"])
    for p in priv.parameters():
        p.requires_grad_(False)
    priv.eval()

    use_raw = (args.kind == "raw_s_rma")
    in_dim = L_RAW_DIM if use_raw else L_REAFF_DIM
    if args.kind in ("res_rma", "raw_s_rma"):
        model = LocoReSRMA(in_dim=in_dim, hidden=args.hidden, latent_dim=ldim).to(dev)
    elif args.kind == "re_sma":
        model = LocoReSMA(in_dim=in_dim, hidden=args.hidden, latent_dim=ldim).to(dev)
    else:
        model = LocoCNNRMA(in_dim=in_dim, latent_dim=ldim, win=25).to(dev)

    fkey = "raw" if use_raw else "reaff"
    x_list, e_list, f_list = [], [], []
    for p in args.data:
        z = np.load(ROOT / p if not Path(p).is_absolute() else Path(p))
        x_list.append(z[fkey].astype(np.float32))
        e_list.append(z["e_body"].astype(np.float32))
        f_list.append(z["first"].astype(np.float32))
    X_all = np.concatenate(x_list, axis=1)   # (S, E_tot, F)
    E_all = np.concatenate(e_list, axis=1)   # (S, E_tot, 6)
    F_all = np.concatenate(f_list, axis=1)   # (S, E_tot)
    S, E_tot, _ = X_all.shape

    n_val = max(32, E_tot // 10)
    tr_envs = np.arange(0, E_tot - n_val)
    va_envs = np.arange(E_tot - n_val, E_tot)

    # Pre-pack full validation sequences on GPU (fast batched eval)
    va_Xt = torch.from_numpy(np.transpose(X_all[:, va_envs], (1, 0, 2))).to(dev)  # (Bv, S, F)
    va_Et = torch.from_numpy(np.transpose(E_all[:, va_envs], (1, 0, 2))).to(dev)
    va_Ft = torch.from_numpy(np.transpose(F_all[:, va_envs], (1, 0))).to(dev)
    with torch.no_grad():
        va_Zstar = priv(va_Et)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"L-RTMA Stage 2 [{args.kind}, H={args.hidden}, params={n_params}, "
          f"tr={len(tr_envs)}, va={len(va_envs)}, dev={dev}]", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    # Emphasize the 4 legs + ice
    e_w = torch.tensor([1.5, 1.5, 1.5, 1.5, 1.5, 0.8], device=dev, dtype=torch.float32)

    def eval_val(m_ev=None):
        mm = model if m_ev is None else m_ev
        mm.eval()
        with torch.no_grad():
            zh, eh, spk = mm.forward_seq(va_Xt, va_Ft)
            # Skip first 25 steps (0.5s settling)
            zh, eh, spk = zh[:, 25:], eh[:, 25:], spk[:, 25:]
            et, zt = va_Et[:, 25:], va_Zstar[:, 25:]
            is_nm = et.norm(dim=-1) < 1e-5
            is_sh = ~is_nm
            z_mse = float(((zh - zt) ** 2).mean().item())
            nom_e = float(torch.sqrt((eh[is_nm] ** 2).mean()).item()) if is_nm.any() else 0.0
            spk_nom = float(spk[is_nm].abs().mean().item()) if (is_nm.any() and spk.shape[-1] > 1) else 0.0
            spk_sh = float(spk[is_sh].abs().mean().item()) if (is_sh.any() and spk.shape[-1] > 1) else 0.0
            et_np = et.reshape(-1, E_BODY_DIM).cpu().numpy()
            ep_np = eh.reshape(-1, E_BODY_DIM).cpu().numpy()
        r2 = {}
        for j, nm in enumerate(E_NAMES):
            var = float(np.var(et_np[:, j]))
            mse = float(np.mean((et_np[:, j] - ep_np[:, j]) ** 2))
            r2[nm] = round(1.0 - mse / max(var, 1e-6), 4)
        return {"z_mse": round(z_mse, 5), "nom_e_rms": round(nom_e, 4),
                "r2": r2, "spk_nom": round(spk_nom, 4), "spk_sh": round(spk_sh, 4)}

    best_sc = -1e9
    best_ck = None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for _ in range(args.steps_per_epoch):
            ev = rng.choice(tr_envs, size=args.batch, replace=True)
            st0 = np.where(rng.random(args.batch) < 0.65, 0, rng.integers(0, S - args.seq_len, size=args.batch))
            it = st0[:, None] + np.arange(args.seq_len)[None, :]
            xb = torch.from_numpy(X_all[it, ev[:, None]]).to(dev)
            eb = torch.from_numpy(E_all[it, ev[:, None]]).to(dev)
            fb = torch.from_numpy(F_all[it, ev[:, None]]).to(dev)
            with torch.no_grad():
                zs = priv(eb)

            zh, eh, spk = model.forward_seq(xb, fb)
            loss_z = ((zh - zs) ** 2).mean()
            loss_e = (((eh - eb) ** 2) * e_w).mean()

            is_nm = (eb.norm(dim=-1) < 1e-5).float()
            nd = is_nm.sum().clamp_min(1.0)
            loss_nom = (((zh ** 2).mean(dim=-1) + (eh ** 2).mean(dim=-1)) * is_nm).sum() / nd
            loss_spk = (spk.abs().mean(dim=-1) * is_nm).sum() / nd if spk.shape[-1] > 1 else 0.0

            loss = loss_z + 3.0 * loss_e + args.lambda_nom * loss_nom + args.lambda_spk * loss_spk
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            tot_loss += float(loss.detach().item())
        sched.step()

        if ep % 10 == 0 or ep == 1 or ep == args.epochs:
            va = eval_val()
            r2_legs = float(np.mean([va["r2"][k] for k in ("FR", "FL", "RR", "RL", "ice")]))
            sc = r2_legs - 2.0 * va["z_mse"] - 0.5 * va["nom_e_rms"]
            if sc > best_sc:
                best_sc = sc
                best_ck = {
                    "kind": args.kind,
                    "in_dim": in_dim,
                    "hidden": args.hidden,
                    "latent_dim": ldim,
                    "use_raw": use_raw,
                    "win": 25,
                    "w_max": 2.0,
                    "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "best_val": va,
                    "best_epoch": ep,
                    "n_params": n_params,
                    "stage1": str(args.stage1),
                }
            print(f"  ep {ep:2d}/{args.epochs} loss={tot_loss/args.steps_per_epoch:.4f} "
                  f"z_mse={va['z_mse']:.4f} nom_e={va['nom_e_rms']:.3f} r2={va['r2']} "
                  f"spk={va['spk_nom']}/{va['spk_sh']} [{time.time()-t0:.1f}s]", flush=True)

    if args.kind == "res_rma":
        mq = copy.deepcopy(model)
        mq.load_state_dict({k: v.to(dev) for k, v in best_ck["state_dict"].items()})
        mq.quantize_int8_()
        va_q = eval_val(mq)
        best_ck["best_val_int8"] = va_q
        print(f"  INT8 offline parity: r2={va_q['r2']} z_mse={va_q['z_mse']} nom_e={va_q['nom_e_rms']}", flush=True)

    out_p = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_ck, out_p)
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
