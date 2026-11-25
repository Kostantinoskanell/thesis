"""L8 -- temporal shrinking of the distilled spiking Go2 walker (T sweep, +/- carried state).

Same recipe as the L5 energy-positive walker (`data/l4_sparse_t5_v3.pt`): warm-start
from the dense T=8 DAgger walker `data/l4_dagger_v3_spiking.pt`, behaviour-clone the
v3 upright MLP teacher on its BC + DAgger data (`l4_distill_data_v3.npz` +
`l4_dagger_data_v3.npz`, 281.6k pairs), firing-rate penalty lambda, Adam, fixed epochs.
Only T (and optionally the carry mode) changes between runs.

Two modes
  default (reset)  : every control step starts from zero membrane state -- the L4/L5
                     setup. Trained on shuffled (obs, action) pairs exactly as
                     l4_distill_spiking.py does.
  --carry          : CRPI-style (Xu et al. ICML 2026): membrane/current/encoder state is
                     carried from one control step to the next. Needs sequences, so the
                     step-major collection buffers are reshaped to (steps, envs, 48) and the
                     net is trained with truncated BPTT over windows of --window control
                     steps, the first --burn-in of which only warm the state (no loss).

Validation: both modes hold out the same env columns (last 10% of the 256 parallel envs
in each buffer), so val-MSE is comparable across modes. (L4 used a random pair split;
the env split is stricter -- no near-duplicate neighbouring frames in train and val.)

Run (WSL isaac env, GPU):
  python scripts/l8_distill_tshrink.py --T 3 --out data/l8_t3.pt
  python scripts/l8_distill_tshrink.py --T 1 --carry --out data/l8_t1_carry.pt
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

from nmc.locomotion.popsan_actor import PopSpikingActorNet

N_ENVS = 256


def load_seq(paths):
    seqs = []
    for p in paths:
        d = np.load(p)
        o, a = d["obs"].astype(np.float32), d["act"].astype(np.float32)
        S = o.shape[0] // N_ENVS
        seqs.append((o.reshape(S, N_ENVS, -1), a.reshape(S, N_ENVS, -1)))
        print(f"  {p}: {S} steps x {N_ENVS} envs", flush=True)
    return seqs


def make_windows(seqs, envs, L, rng, offset=None):
    """Cut each (dataset, env) sequence into non-overlapping windows of L steps,
    starting at a random offset (fresh each epoch). Returns (nW, L, D) arrays."""
    Xw, Yw = [], []
    for o, a in seqs:
        S = o.shape[0]
        off = int(rng.integers(0, L)) if offset is None else offset
        starts = np.arange(off, S - L + 1, L)
        st, ev = np.meshgrid(starts, envs, indexing="ij")
        st, ev = st.ravel(), ev.ravel()
        idx_t = st[:, None] + np.arange(L)[None, :]
        Xw.append(o[idx_t, ev[:, None]])
        Yw.append(a[idx_t, ev[:, None]])
    return np.concatenate(Xw), np.concatenate(Yw)


def seq_loss(net, X, Y, burn_in, fp, ep_=0.0):
    """X (B, L, D) -> mean MSE over steps >= burn_in, carrying state through the window."""
    state = None
    mse_sum, act_sum, n = 0.0, 0.0, 0
    for t in range(X.shape[1]):
        a, state, activity = net.step(X[:, t], state)
        if t >= burn_in:
            mse_sum = mse_sum + ((a - Y[:, t]) ** 2).mean()
            act_sum = act_sum + activity + (ep_ / fp if fp > 0 else 0.0) * net._last_enc_activity
            n += 1
    mse = mse_sum / n
    return mse + fp * (act_sum / n), mse, act_sum / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/l4_distill_data_v3.npz,data/l4_dagger_data_v3.npz")
    ap.add_argument("--init-weights", default="data/l4_dagger_v3_spiking.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=int, required=True)
    ap.add_argument("--carry", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch", type=int, default=512, help="pairs per step (reset mode)")
    ap.add_argument("--win-batch", type=int, default=32, help="windows per step (carry mode)")
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--burn-in", type=int, default=8)
    ap.add_argument("--firing-penalty", type=float, default=0.015)
    ap.add_argument("--enc-penalty", type=float, default=0.0,
                    help="coefficient on encoder-population firing (the 480x128 input layer dominates SynOps)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-graph", action="store_true", help="disable CUDA-graph capture")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(1)
    dev = args.device
    os.chdir(ROOT)

    seqs = load_seq(args.data.split(","))
    all_obs = np.concatenate([o.reshape(-1, o.shape[-1]) for o, _ in seqs])
    mean, std = all_obs.mean(0).astype(np.float32), all_obs.std(0).astype(np.float32)
    seqs = [((o - mean) / (std + 1e-2), a) for o, a in seqs]   # same normalize() as deploy
    n_val_env = N_ENVS // 10
    tr_envs, va_envs = np.arange(N_ENVS - n_val_env), np.arange(N_ENVS - n_val_env, N_ENVS)

    net = PopSpikingActorNet(obs_dim=48, act_dim=12, hidden=(128, 128, 128), in_pop=10,
                             out_pop=10, T=args.T, decoder_tanh=False, actor_lr_scale=1.0).to(dev)
    if args.init_weights:
        blob = torch.load(args.init_weights, map_location=dev, weights_only=True)
        blob.pop("_obs_mean", None); blob.pop("_obs_std", None)
        net.load_state_dict(blob)
        print(f"warm-started from {args.init_weights}", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    fp = args.firing_penalty

    # validation windows (fixed): carry mode uses them as sequences, reset mode as pairs
    Xv, Yv = make_windows(seqs, va_envs, args.window, rng, offset=0)
    Xv_t, Yv_t = torch.as_tensor(Xv, device=dev), torch.as_tensor(Yv, device=dev)
    if not args.carry:
        Xtr = np.concatenate([o[:, tr_envs].reshape(-1, 48) for o, _ in seqs])
        Ytr = np.concatenate([a[:, tr_envs].reshape(-1, 12) for _, a in seqs])
        Xtr_t, Ytr_t = torch.as_tensor(Xtr, device=dev), torch.as_tensor(Ytr, device=dev)
        print(f"reset mode: {Xtr.shape[0]} train pairs, T={args.T}", flush=True)

    def validate():
        net.eval()
        with torch.no_grad():
            if args.carry:
                _, mse, act = seq_loss(net, Xv_t, Yv_t, args.burn_in, 0.0)
            else:
                xb = Xv_t[:, args.burn_in:].reshape(-1, 48)
                yb = Yv_t[:, args.burn_in:].reshape(-1, 12)
                a, _, act = net.step(xb)
                mse = ((a - yb) ** 2).mean()
        net.train()
        return float(mse), float(act)

    # one training step as a function of static input buffers, so it can be captured in
    # a CUDA graph (the WSL VM's CPU is shared with other jobs; eager kernel launches made
    # a T=8 step take ~150 ms, the captured graph ~9 ms -- identical maths)
    if args.carry:
        sx = torch.zeros(args.win_batch, args.window, 48, device=dev)
        sy = torch.zeros(args.win_batch, args.window, 12, device=dev)
    else:
        sx = torch.zeros(args.batch, 48, device=dev)
        sy = torch.zeros(args.batch, 12, device=dev)

    def train_step():
        if args.carry:
            loss, mse, act = seq_loss(net, sx, sy, args.burn_in, fp, args.enc_penalty)
        else:
            a, _, act = net.step(sx)
            mse = ((a - sy) ** 2).mean()
            loss = mse + fp * act + args.enc_penalty * net._last_enc_activity
        loss.backward()
        opt.step()
        return mse.detach(), act.detach()

    use_graph = dev.startswith("cuda") and not args.no_graph
    if use_graph:
        opt = torch.optim.Adam(net.parameters(), lr=args.lr, capturable=True)
        side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
        snap = {k: v.clone() for k, v in net.state_dict().items()}
        with torch.cuda.stream(side):        # warm-up iterations required before capture
            for _ in range(3):
                opt.zero_grad(set_to_none=True); train_step()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph):        # capture records only, nothing executes
            g_mse, g_act = train_step()
        # undo the warm-up (zero-input) updates IN PLACE so the graph's buffers stay valid:
        # weights back to the warm-start snapshot, Adam moments and step counters to zero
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
        if args.carry:
            Xw, Yw = make_windows(seqs, tr_envs, args.window, rng)
            perm = rng.permutation(Xw.shape[0])
            Xsrc, Ysrc = torch.as_tensor(Xw, device=dev), torch.as_tensor(Yw, device=dev)
            perm = torch.as_tensor(perm, device=dev)
            bs = args.win_batch
        else:
            Xsrc, Ysrc = Xtr_t, Ytr_t
            perm = torch.randperm(Xtr_t.shape[0], device=dev)
            bs = args.batch
        for i in range(0, perm.shape[0] - bs + 1, bs):   # full batches only (static shapes)
            b = perm[i:i + bs]
            sx.copy_(Xsrc[b]); sy.copy_(Ysrc[b])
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
                  f"({time.time()-t0:.0f}s, {nb} steps/epoch)", flush=True)

    blob = dict(net.state_dict())
    blob["_obs_mean"] = torch.as_tensor(mean)
    blob["_obs_std"] = torch.as_tensor(std)
    torch.save(blob, args.out)
    meta = dict(vars(args), final_val_mse=log[-1]["val_mse"], final_val_activity=log[-1]["val_activity"],
                train_seconds=time.time() - t0, log=log)
    with open(os.path.splitext(args.out)[0] + "_train.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"saved -> {args.out}  (val_mse {log[-1]['val_mse']:.5f}, {time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
