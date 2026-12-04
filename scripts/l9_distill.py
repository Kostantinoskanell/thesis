"""L9: distil the MuJoCo MLP teacher into a spiking (PopSAN) walker, an MLP student, or a
CPG + spiking residual walker (GPU, torch). Port of scripts/l8_distill_tshrink.py.

Differences to L8 (all forced by the MuJoCo data format, not tuning):
  * data are (S, E) step-major sequences from scripts/l9_collect.py with an explicit `first`
    flag (episode start after a fall-reset); in carry mode the membrane state is zeroed inside a
    window wherever first is set, exactly as at deployment;
  * there is no Isaac-lineage warm start (different teacher / observation layout); stage 1 trains
    from scratch, later stages warm-start from the previous stage via --init;
  * observation normalisation statistics are computed once (stage 1) and inherited by every
    warm-started stage, so the learned encoder fields stay valid.
Kinds: snn (48 -> 12, PopSAN 480-128-128-128-120), mlp (48-128-128-128-12 ELU),
cpg_snn (50 -> 17: obs + [sin phi, cos phi] -> residual, df, alpha; labels from l9_cpg_labels.py).

Run: .venv/bin/python scripts/l9_distill.py --kind snn --T 2 --carry --lam 0.015 --seed 0 \
        --data data/l9_data/teacher_0.npz,... --epochs 30 --out data/l9_ckpt/x.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import torch
import torch.nn as nn

from nmc.locomotion.popsan_actor import PopSpikingActorNet


def make_mlp(n_in, n_out, hidden=(128, 128, 128)):
    dims = [n_in, *hidden]
    layers = []
    for i, o in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(i, o), nn.ELU()]
    layers.append(nn.Linear(dims[-1], n_out))
    return nn.Sequential(*layers)


def load_data(paths, label_key, use_phi):
    seqs = []
    for p in paths:
        d = np.load(p)
        o = d["obs"].astype(np.float32)
        y = d[label_key].astype(np.float32)
        f = d["first"].astype(np.float32)
        ph = d["phi_lab"].astype(np.float32) if use_phi else None
        m = d["mask"].astype(np.float32) if "mask" in d.files else np.ones(f.shape, np.float32)
        seqs.append(dict(o=o, y=y, f=f, ph=ph, m=m))
        print(f"  {p}: {o.shape[0]} steps x {o.shape[1]} envs (label mask {m.mean():.1%})", flush=True)
    return seqs


def featurise(seqs, mean, std, use_phi):
    for s in seqs:
        x = (s["o"] - mean) / (std + 1e-2)
        if use_phi:
            x = np.concatenate([x, np.sin(s["ph"])[..., None], np.cos(s["ph"])[..., None]], -1)
        s["x"] = x.astype(np.float32)


def make_windows(seqs, frac_lo, frac_hi, L, rng, offset=None):
    """Non-overlapping windows of L steps from the env columns in [frac_lo, frac_hi)."""
    X, Y, F, M = [], [], [], []
    for s in seqs:
        S, E = s["x"].shape[:2]
        envs = np.arange(int(E * frac_lo), int(E * frac_hi))
        off = int(rng.integers(0, L)) if offset is None else offset
        starts = np.arange(off, S - L + 1, L)
        st, ev = np.meshgrid(starts, envs, indexing="ij")
        st, ev = st.ravel(), ev.ravel()
        it = st[:, None] + np.arange(L)[None, :]
        X.append(s["x"][it, ev[:, None]]); Y.append(s["y"][it, ev[:, None]])
        F.append(s["f"][it, ev[:, None]]); M.append(s["m"][it, ev[:, None]])
    return [np.concatenate(a) for a in (X, Y, F, M)]


def seq_loss(net, X, Y, F, M, burn_in, lam, enc_lam):
    """X (B, L, D); F (B, L) first flags -> state zeroed there; M (B, L) label mask."""
    state = None
    mse_sum = X.new_zeros(()); act_sum = X.new_zeros(()); n = 0
    for t in range(X.shape[1]):
        if state is not None:
            keep = (1.0 - F[:, t]).unsqueeze(-1)
            state = {"v_enc": state["v_enc"] * keep, "cur": [c * keep for c in state["cur"]],
                     "volt": [v * keep for v in state["volt"]], "spk": [s * keep for s in state["spk"]]}
        a, state, activity = net.step(X[:, t], state)
        if t >= burn_in:
            w = M[:, t]
            mse_sum = mse_sum + (((a - Y[:, t]) ** 2).mean(1) * w).sum() / w.sum().clamp(min=1.0)
            act_sum = act_sum + activity
            if enc_lam > 0:
                act_sum = act_sum + (enc_lam / lam if lam > 0 else 0.0) * net._last_enc_activity
            n += 1
    mse = mse_sum / n
    return mse + lam * act_sum / n, mse, act_sum / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["snn", "mlp", "cpg_snn"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--label-key", default="label")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="")
    ap.add_argument("--T", type=int, default=2)
    ap.add_argument("--carry", action="store_true")
    ap.add_argument("--lam", type=float, default=0.015, help="firing penalty on hidden/output activity")
    ap.add_argument("--enc-lam", type=float, default=0.0, help="penalty on encoder firing")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr-final", type=float, default=None,
                    help="cosine decay of the learning rate from --lr to this value over the epochs (default: constant)")
    ap.add_argument("--win-batch", type=int, default=32)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--burn-in", type=int, default=8)
    ap.add_argument("--batch", type=int, default=512, help="pairs per step (mlp / reset mode)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"refusing to overwrite {args.out}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = args.device
    torch.set_num_threads(1)
    os.chdir(ROOT)
    use_phi = args.kind == "cpg_snn"
    seqs = load_data(args.data.split(","), args.label_key, use_phi)
    D_in = 48 + (2 if use_phi else 0)
    A = seqs[0]["y"].shape[-1]

    init = torch.load(args.init, map_location="cpu", weights_only=False) if args.init else None
    if init is not None:
        if init["kind"] != args.kind:
            raise SystemExit(f"init kind {init['kind']} != {args.kind}")
        mean, std = init["obs_mean"].numpy(), init["obs_std"].numpy()
    else:
        allo = np.concatenate([s["o"].reshape(-1, 48) for s in seqs])
        mean, std = allo.mean(0).astype(np.float32), allo.std(0).astype(np.float32)
        std[45:48] = np.maximum(std[45:48], 0.3)     # command dims: avoid tiny std if data are narrow
    featurise(seqs, mean, std, use_phi)

    if args.kind == "mlp":
        net = make_mlp(D_in, A).to(dev)
    else:
        net = PopSpikingActorNet(obs_dim=D_in, act_dim=A, hidden=(128, 128, 128), in_pop=10, out_pop=10,
                                 T=args.T, decoder_tanh=False, actor_lr_scale=1.0).to(dev)
    if init is not None:
        net.load_state_dict(init["state_dict"])
        print(f"warm-started from {args.init}", flush=True)
    seq_mode = args.kind != "mlp" and args.carry

    Xv, Yv, Fv, Mv = make_windows(seqs, 0.9, 1.0, args.window, rng, offset=0)
    Xv_t, Yv_t, Fv_t, Mv_t = (torch.as_tensor(a, device=dev) for a in (Xv, Yv, Fv, Mv))
    if not seq_mode:
        Xtr = np.concatenate([s["x"][:, : int(s["x"].shape[1] * 0.9)].reshape(-1, D_in) for s in seqs])
        Ytr = np.concatenate([s["y"][:, : int(s["y"].shape[1] * 0.9)].reshape(-1, A) for s in seqs])
        Mtr = np.concatenate([s["m"][:, : int(s["m"].shape[1] * 0.9)].reshape(-1) for s in seqs])
        keep = Mtr > 0
        Xtr_t, Ytr_t = torch.as_tensor(Xtr[keep], device=dev), torch.as_tensor(Ytr[keep], device=dev)
        print(f"pair mode: {int(keep.sum())} train pairs", flush=True)

    def fwd_pairs(x):
        if args.kind == "mlp":
            return net(x), x.new_zeros(()), x.new_zeros(())
        a, _, act = net.step(x)
        return a, act, net._last_enc_activity

    def validate():
        net.eval()
        with torch.no_grad():
            if seq_mode:
                _, mse, act = seq_loss(net, Xv_t, Yv_t, Fv_t, Mv_t, args.burn_in, 0.0, 0.0)
            else:
                xb = Xv_t[:, args.burn_in:].reshape(-1, D_in); yb = Yv_t[:, args.burn_in:].reshape(-1, A)
                mb = Mv_t[:, args.burn_in:].reshape(-1)
                a, act, _ = fwd_pairs(xb)
                mse = (((a - yb) ** 2).mean(1) * mb).sum() / mb.sum()
        net.train()
        return float(mse), float(act)

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    if seq_mode:
        sx = torch.zeros(args.win_batch, args.window, D_in, device=dev)
        sy = torch.zeros(args.win_batch, args.window, A, device=dev)
        sf = torch.zeros(args.win_batch, args.window, device=dev)
        sm = torch.ones(args.win_batch, args.window, device=dev)
    else:
        sx = torch.zeros(args.batch, D_in, device=dev); sy = torch.zeros(args.batch, A, device=dev)

    def train_step():
        if seq_mode:
            loss, mse, act = seq_loss(net, sx, sy, sf, sm, args.burn_in, args.lam, args.enc_lam)
        else:
            a, act, enc = fwd_pairs(sx)
            mse = ((a - sy) ** 2).mean()
            loss = mse + args.lam * act + args.enc_lam * enc
        loss.backward()
        opt.step()
        return mse.detach(), act.detach()

    use_graph = dev.startswith("cuda") and not args.no_graph
    if use_graph:
        opt = torch.optim.Adam(net.parameters(), lr=torch.tensor(args.lr, device=dev), capturable=True)
        side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
        snap = {k: v.clone() for k, v in net.state_dict().items()}
        with torch.cuda.stream(side):
            for _ in range(3):
                opt.zero_grad(set_to_none=True); train_step()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph):
            g_mse, g_act = train_step()
        with torch.no_grad():
            for k, v in net.state_dict().items():
                v.copy_(snap[k])
            for st in opt.state.values():
                for t in st.values():
                    if torch.is_tensor(t):
                        t.zero_()

    log = []
    t0 = time.time()
    import math as _m
    for ep in range(args.epochs):
        if args.lr_final is not None:
            lr_ep = args.lr_final + 0.5 * (args.lr - args.lr_final) * (1 + _m.cos(_m.pi * ep / max(args.epochs - 1, 1)))
            for g in opt.param_groups:
                if torch.is_tensor(g["lr"]):
                    g["lr"].fill_(lr_ep)
                else:
                    g["lr"] = lr_ep
        tot = torch.zeros((), device=dev); tot_act = torch.zeros((), device=dev); nb = 0
        if seq_mode:
            Xw, Yw, Fw, Mw = make_windows(seqs, 0.0, 0.9, args.window, rng)
            src = [torch.as_tensor(a, device=dev) for a in (Xw, Yw, Fw, Mw)]
            perm = torch.as_tensor(rng.permutation(Xw.shape[0]), device=dev)
            bs = args.win_batch
        else:
            perm = torch.randperm(Xtr_t.shape[0], device=dev)
            bs = args.batch
        for i in range(0, perm.shape[0] - bs + 1, bs):
            b = perm[i:i + bs]
            if seq_mode:
                sx.copy_(src[0][b]); sy.copy_(src[1][b]); sf.copy_(src[2][b]); sm.copy_(src[3][b])
            else:
                sx.copy_(Xtr_t[b]); sy.copy_(Ytr_t[b])
            if use_graph:
                graph.replay(); mse, act = g_mse, g_act
            else:
                opt.zero_grad(set_to_none=True); mse, act = train_step()
            tot += mse; tot_act += act; nb += 1
        vmse, vact = validate()
        log.append(dict(epoch=ep, train_mse=float(tot) / nb, activity=float(tot_act) / nb, val_mse=vmse, val_activity=vact))
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"epoch {ep:3d}: train_mse {float(tot)/nb:.5f} act {float(tot_act)/nb:.3f} val_mse {vmse:.5f} "
                  f"val_act {vact:.3f} ({time.time()-t0:.0f}s, {nb} steps)", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    blob = dict(kind=args.kind, T=args.T, carry=bool(args.carry), name=args.name or os.path.basename(args.out),
                state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()},
                obs_mean=torch.as_tensor(mean), obs_std=torch.as_tensor(std),
                meta=dict(vars(args), final_val_mse=log[-1]["val_mse"]))
    if use_phi and init is not None and "cpg" in init:
        blob["cpg"] = init["cpg"]
    if use_phi and "cpg" not in blob:
        cpg_path = os.path.join(ROOT, "data", "l9_data", "cpg.pt")
        blob["cpg"] = torch.load(cpg_path, map_location="cpu", weights_only=False)
    torch.save(blob, args.out)
    with open(os.path.splitext(args.out)[0] + "_train.json", "w") as f:
        json.dump(dict(meta=blob["meta"], log=log, seconds=time.time() - t0), f, indent=1)
    print(f"saved -> {args.out} (val_mse {log[-1]['val_mse']:.5f}, {time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
