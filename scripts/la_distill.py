"""L-A: distil the MLP teacher into a CPG-residual policy (spiking PopSAN or MLP control).

Data: step-major sequences (S, E, .) from
  data/la_bc.npz        teacher rollouts, phase = teacher's Hilbert phase (la_fit_cpg.py)
  data/la_dagger_*.npz  student rollouts labelled by the teacher (la_collect.py --mode dagger),
                        phase = the student's own CPG phase
Input  = [standardised 48-d obs, sin phi, cos phi]; target = 17-d (residual, df, alpha) in
the scaled units of nmc.locomotion.cpg_residual.

SNN (default): the L8 recipe -- PopSAN 3x128 LIF, population in/out (10 per dim), carried
membrane state (--carry; truncated BPTT over --window control steps, first --burn-in only
warm the state; state zeroed where an episode starts inside a window), firing penalty
--firing-penalty on hidden activity, optional --enc-penalty on encoder firing, Adam, CUDA
graph capture. MLP (--kind mlp): 50-128-128-128-17 ELU on shuffled pairs.
Validation: last 10% of env columns of every dataset.

Run (WSL isaac env):
  python scripts/la_distill.py --kind snn --T 3 --carry --out data/la_snn_t3c.pt
  python scripts/la_distill.py --kind mlp --out data/la_mlp.pt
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

from nmc.locomotion.cpg import load_cpg
from nmc.locomotion.cpg_residual import make_mlp, make_snn, save_policy


def load_sets(paths, mean=None, std=None):
    sets = []
    for p in paths:
        d = np.load(p)
        obs, phi, lab = d["obs"].astype(np.float32), d["phi"].astype(np.float32), d["label"].astype(np.float32)
        done = d["done"].astype(bool)
        mask = d["mask"].astype(bool) if "mask" in d.files else np.ones(obs.shape[:2], bool)
        rst = np.zeros_like(done); rst[1:] = done[:-1]          # episode starts at t
        sets.append(dict(obs=obs, phi=phi, lab=lab, mask=mask, rst=rst, name=os.path.basename(p)))
        print(f"  {p}: {obs.shape[0]} steps x {obs.shape[1]} envs, mask {mask.mean():.1%}", flush=True)
    if mean is None:
        allo = np.concatenate([s["obs"].reshape(-1, 48) for s in sets])
        mean, std = allo.mean(0).astype(np.float32), allo.std(0).astype(np.float32)
    for s in sets:
        x = (s["obs"] - mean) / (std + 1e-2)
        s["x"] = np.concatenate([x, np.sin(s["phi"])[..., None], np.cos(s["phi"])[..., None]], -1).astype(np.float32)
        del s["obs"]
    return sets, mean, std


def split_envs(E):
    nv = max(E // 10, 1)
    return np.arange(E - nv), np.arange(E - nv, E)


def make_windows(sets, L, rng, val=False, offset=None):
    X, Y, M, R = [], [], [], []
    for s in sets:
        S, E = s["x"].shape[:2]
        tr, va = split_envs(E)
        envs = va if val else tr
        off = int(rng.integers(0, L)) if offset is None else offset
        starts = np.arange(off, S - L + 1, L)
        st, ev = np.meshgrid(starts, envs, indexing="ij")
        st, ev = st.ravel(), ev.ravel()
        it = st[:, None] + np.arange(L)[None, :]
        X.append(s["x"][it, ev[:, None]]); Y.append(s["lab"][it, ev[:, None]])
        M.append(s["mask"][it, ev[:, None]]); R.append(s["rst"][it, ev[:, None]])
    return [np.concatenate(z) for z in (X, Y, M, R)]


def pairs(sets, val=False):
    X, Y = [], []
    for s in sets:
        tr, va = split_envs(s["x"].shape[1])
        envs = va if val else tr
        m = s["mask"][:, envs]
        X.append(s["x"][:, envs][m]); Y.append(s["lab"][:, envs][m])
    return np.concatenate(X), np.concatenate(Y)


def mask_state(state, keep):
    """keep (B, 1): 0 where an episode starts -> zero the carried state."""
    return {"v_enc": state["v_enc"] * keep, "cur": [c * keep for c in state["cur"]],
            "volt": [v * keep for v in state["volt"]], "spk": [s * keep for s in state["spk"]]}


def seq_loss(net, X, Y, M, R, burn_in, fp, ep_):
    state = None
    se, cnt, act_sum, n = 0.0, 0.0, 0.0, 0
    for t in range(X.shape[1]):
        if state is not None:
            state = mask_state(state, 1.0 - R[:, t:t + 1])
        a, state, activity = net.step(X[:, t], state)
        if t >= burn_in:
            w = M[:, t:t + 1]
            se = se + (((a - Y[:, t]) ** 2) * w).sum()
            cnt = cnt + w.sum() * Y.shape[-1]
            act_sum = act_sum + activity + (ep_ / fp if fp > 0 else 0.0) * net._last_enc_activity
            n += 1
    mse = se / cnt.clamp(min=1.0)
    return mse + fp * (act_sum / n), mse, act_sum / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/la_bc.npz")
    ap.add_argument("--cpg", default="data/la_cpg.pt")
    ap.add_argument("--kind", choices=["snn", "mlp"], default="snn")
    ap.add_argument("--init", default=None, help="warm start from an L-A checkpoint (same kind)")
    ap.add_argument("--transplant", default=None,
                    help="SNN only: warm start from an L8 PopSAN walker (48-d in, 12 out): copies its encoder "
                         "fields, hidden layers and the 12 action-dim output/decoder rows, and uses its obs "
                         "normalisation; the 2 phase inputs and the 5 modulation outputs start fresh")
    ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=int, default=3)
    ap.add_argument("--carry", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--win-batch", type=int, default=32)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--burn-in", type=int, default=8)
    ap.add_argument("--firing-penalty", type=float, default=0.015)
    ap.add_argument("--enc-penalty", type=float, default=0.0)
    ap.add_argument("--fb-k", type=float, default=None,
                    help="CPG sensory phase-feedback gain stored in the checkpoint (rad/s; 0 = pure oscillator); "
                         "default: inherit from --init, else 0")
    ap.add_argument("--fb-offset", type=float, default=0.08)
    ap.add_argument("--hidden", default="128,128,128")
    ap.add_argument("--in-pop", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(2)
    dev = args.device
    os.chdir(ROOT)
    hidden = tuple(int(h) for h in args.hidden.split(","))

    init_blob = torch.load(args.init, map_location="cpu", weights_only=False) if args.init else None
    mean = init_blob["obs_mean"].numpy() if init_blob else None
    std = init_blob["obs_std"].numpy() if init_blob else None
    tp_blob = torch.load(args.transplant, map_location="cpu", weights_only=True) if args.transplant else None
    if tp_blob is not None:
        mean, std = tp_blob.pop("_obs_mean").numpy(), tp_blob.pop("_obs_std").numpy()
    sets, mean, std = load_sets(args.data.split(","), mean, std)
    cpg = load_cpg(args.cpg)
    cpg.fb_k = float(init_blob["cpg"].get("fb_k", 0.0)) if init_blob else 0.0
    cpg.fb_offset = float(init_blob["cpg"].get("fb_offset", 0.0)) if init_blob else 0.0
    if args.fb_k is not None:
        cpg.fb_k, cpg.fb_offset = args.fb_k, args.fb_offset

    if args.kind == "snn":
        net = make_snn(args.T, hidden=hidden, in_pop=args.in_pop).to(dev)
    else:
        net = make_mlp(hidden=hidden).to(dev)
    if init_blob:
        net.load_state_dict(init_blob["state_dict"])
        print(f"warm-started from {args.init}", flush=True)
    if tp_blob is not None:
        with torch.no_grad():
            sd = net.state_dict()
            n_old_in = tp_blob["mu"].shape[0] * net.in_pop          # 480
            n_old_out = tp_blob["fc.3.weight"].shape[0]              # 120
            sd["mu"][:48] = tp_blob["mu"]; sd["_raw_sigma"][:48] = tp_blob["_raw_sigma"]
            w0 = tp_blob["fc.0.weight"]
            sd["fc.0.weight"][:, :n_old_in] = w0
            sd["fc.0.weight"][:, n_old_in:] = torch.randn_like(sd["fc.0.weight"][:, n_old_in:]) * w0.std()
            for k in ("fc.1.weight", "fc.2.weight", "bias.0", "bias.1", "bias.2"):
                sd[k].copy_(tp_blob[k])
            w3 = tp_blob["fc.3.weight"]
            sd["fc.3.weight"][:n_old_out] = w3
            sd["fc.3.weight"][n_old_out:] = torch.randn_like(sd["fc.3.weight"][n_old_out:]) * w3.std()
            sd["bias.3"][:n_old_out] = tp_blob["bias.3"]
            sd["dec_w"][:12] = tp_blob["dec_w"]; sd["dec_b"][:12] = tp_blob["dec_b"]
            net.load_state_dict(sd)
        print(f"transplanted L8 walker {args.transplant}", flush=True)
    fp = args.firing_penalty if args.kind == "snn" else 0.0
    seq_mode = args.kind == "snn" and args.carry

    # validation
    if seq_mode:
        Xv, Yv, Mv, Rv = [torch.as_tensor(z.astype(np.float32), device=dev)
                          for z in make_windows(sets, args.window, rng, val=True, offset=0)]
    else:
        xv, yv = pairs(sets, val=True)
        Xv, Yv = torch.as_tensor(xv, device=dev), torch.as_tensor(yv, device=dev)
        xt, yt = pairs(sets)
        Xt, Yt = torch.as_tensor(xt, device=dev), torch.as_tensor(yt, device=dev)
        print(f"pair mode: {xt.shape[0]} train pairs", flush=True)

    def fwd(x):
        if args.kind == "snn":
            return net.step(x)
        return net(x), None, torch.zeros((), device=dev)

    def validate():
        net.eval()
        with torch.no_grad():
            if seq_mode:
                _, mse, act = seq_loss(net, Xv, Yv, Mv, Rv, args.burn_in, 0.0, 0.0)
                mres = None
            else:
                outs = [fwd(Xv[i:i + 8192]) for i in range(0, Xv.shape[0], 8192)]
                a = torch.cat([o[0] for o in outs])
                act = torch.stack([o[2] for o in outs]).mean()
                mse = ((a - Yv) ** 2).mean()
        net.train()
        return float(mse), float(act)

    if seq_mode:
        sx = torch.zeros(args.win_batch, args.window, 50, device=dev)
        sy = torch.zeros(args.win_batch, args.window, 17, device=dev)
        sm = torch.zeros(args.win_batch, args.window, device=dev)
        sr = torch.zeros(args.win_batch, args.window, device=dev)
    else:
        sx = torch.zeros(args.batch, 50, device=dev)
        sy = torch.zeros(args.batch, 17, device=dev)

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    def train_step():
        if seq_mode:
            loss, mse, act = seq_loss(net, sx, sy, sm, sr, args.burn_in, fp, args.enc_penalty)
        else:
            a, _, act = fwd(sx)
            mse = ((a - sy) ** 2).mean()
            loss = mse + fp * act
            if args.kind == "snn":
                loss = loss + args.enc_penalty * net._last_enc_activity
        loss.backward()
        opt.step()
        return mse.detach(), act.detach()

    use_graph = dev.startswith("cuda") and not args.no_graph and args.kind == "snn"
    if use_graph:
        opt = torch.optim.Adam(net.parameters(), lr=args.lr, capturable=True)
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
    for ep in range(args.epochs):
        tot = torch.zeros((), device=dev); tot_act = torch.zeros((), device=dev); nb = 0
        if seq_mode:
            Xw, Yw, Mw, Rw = make_windows(sets, args.window, rng)
            Xs, Ys = torch.as_tensor(Xw, device=dev), torch.as_tensor(Yw, device=dev)
            Ms = torch.as_tensor(Mw.astype(np.float32), device=dev)
            Rs = torch.as_tensor(Rw.astype(np.float32), device=dev)
            perm = torch.as_tensor(rng.permutation(Xw.shape[0]), device=dev)
            bs = args.win_batch
        else:
            perm = torch.randperm(Xt.shape[0], device=dev)
            bs = args.batch
        for i in range(0, perm.shape[0] - bs + 1, bs):
            b = perm[i:i + bs]
            if seq_mode:
                sx.copy_(Xs[b]); sy.copy_(Ys[b]); sm.copy_(Ms[b]); sr.copy_(Rs[b])
            else:
                sx.copy_(Xt[b]); sy.copy_(Yt[b])
            if use_graph:
                graph.replay(); mse, act = g_mse, g_act
            else:
                opt.zero_grad(set_to_none=True); mse, act = train_step()
            tot += mse; tot_act += act; nb += 1
        tot, tot_act = float(tot), float(tot_act)
        vmse, vact = validate()
        log.append(dict(epoch=ep, train_mse=tot / nb, activity=tot_act / nb, val_mse=vmse, val_activity=vact))
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"epoch {ep:3d}: train_mse {tot/nb:.5f}  act {tot_act/nb:.3f}  val_mse {vmse:.5f}  "
                  f"val_act {vact:.3f} ({time.time()-t0:.0f}s, {nb} steps/epoch)", flush=True)

    save_policy(args.out, net, args.kind, args.T if args.kind == "snn" else 0, mean, std, cpg,
                hidden=list(hidden), in_pop=args.in_pop, carry=bool(args.carry))
    meta = dict(vars(args), final_val_mse=log[-1]["val_mse"], final_val_activity=log[-1]["val_activity"],
                train_seconds=time.time() - t0, log=log)
    with open(os.path.splitext(args.out)[0] + "_train.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"saved -> {args.out}  (val_mse {log[-1]['val_mse']:.5f}, {time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
