"""T2 carry study -- offline readout diagnostics on the held-out validation episodes (GPU).

For every checkpoint, runs the validation episodes of the T2 split (same split as
t2_train_snn*.py) in the checkpoint's own mode (carry / membrane-only carry / reset), whole
episodes from their first decision, and reports:
  * val accuracy (argmax of the population vote, ties -> lowest index, as LIFNet.decode),
  * output-layer firing rate and mean total votes per decision,
  * fraction of decisions whose 4 population votes are all zero, and with a tied maximum,
  * per-layer hidden rates.
Usage (WSL):  NMC_T2_DATA=~/t2data NMC_T2_CACHE=~/t2cache python scripts/t2_carry_diag.py \
                  assets/t2/snn_nomotion_seed0.pt assets/t2/carry/seq_*.pt
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch

import t2_data
from t2_train_snn_seq import torch_encode
from nmc.controllers.snn import LIFNet
from nmc.controllers.alif_fused import FusedALIF


def load_split(seed=0):
    cdir = os.environ.get("NMC_T2_CACHE", "")
    fams = ("dropout", "sensor_bias", "sensor_range", "goal_drift")
    cfile = Path(cdir) / f"t2_r0123456789_f1_m0_s{seed}_{'-'.join(fams)}.npz" if cdir else None
    if cfile is not None and cfile.exists():
        z = np.load(cfile)
        X, yh, E = z["X"], z["yh"], z["E"]
    else:
        X, yh, _, E, _ = t2_data.build(list(range(10)), faults=True, motion=False, seed=seed)
    rng = np.random.default_rng(seed)
    eps = np.unique(E)
    val_eps = set(rng.choice(eps, max(1, len(eps) // 10), replace=False).tolist())
    ids, st, ln = np.unique(E, return_index=True, return_counts=True)
    va = np.array([e in val_eps for e in ids])
    return X, yh, st[va], ln[va]


@torch.no_grad()
def diag(path, X, yh, st, ln, dev="cuda", chunk=16, seed=0):
    ck = torch.load(path, weights_only=False, map_location="cpu")
    net = LIFNet(ck["in_dim"], hidden=tuple(ck["hidden"]), n_pops=ck["n_pops"], pop_size=ck["pop_size"],
                 neuron=ck.get("neuron", "alif"), readout=ck.get("readout", "vote")).to(dev)
    import t2_train_snn_seq as tss
    tss.ENCODING = ck.get("encoding", "rate")
    memb = net.readout == "membrane"
    net.load_state_dict(ck["state_dict"])
    T = ck["tsteps"]
    carry = bool(ck.get("carry", False))
    cadapt = bool(ck.get("carry_adapt", True))
    period, aperiod = (0, 0 if cadapt else T) if carry else (T, 0)
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    xg = torch.from_numpy(X).to(dev)
    yg = torch.from_numpy(yh).to(dev)
    Lmax = int(ln.max())
    idx = np.full((len(st), Lmax), -1, dtype=np.int64)
    for j, (s, n) in enumerate(zip(st, ln)):
        idx[j, :n] = np.arange(s, s + n)
    idx = torch.as_tensor(idx, device=dev)
    B = len(st)
    state = [None] * (len(net.lif) + (1 if memb else 0))
    tot = dict(n=0, correct=0, zero=0, tie=0, votes=0.0)
    hid = np.zeros(len(net.fc))
    for l0 in range(0, Lmax, chunk):
        cols = idx[:, l0:l0 + chunk]
        c = cols.shape[1]
        v = cols >= 0
        enc = tss.torch_encode(xg[cols.clamp(min=0).reshape(-1)], T, False, gen=gen) * v.reshape(1, -1, 1).float()
        cur = enc.view(T, B, c, -1).permute(2, 0, 1, 3).reshape(c * T, B, -1)
        n_t = cur.shape[0]
        for li, (fc, cell) in enumerate(zip(net.fc, net.lif)):
            N = fc.out_features  # (hidden layers; + vote output layer when readout = vote)
            I = fc(cur.reshape(n_t * B, -1)).view(n_t, B * N)
            if state[li] is None:
                m0 = torch.zeros(B * N, device=dev); a0 = torch.zeros_like(m0)
            else:
                m0, a0 = state[li]
            S, mT, aT = FusedALIF.apply(I, m0, a0, period, cell.beta, cell.rho, cell.beta_adapt,
                                        cell.v_th, 25.0, 0, 0, aperiod)
            state[li] = (mT, aT)
            cur = S.view(n_t, B, N)
            spk = cur.view(c, T, B, N).permute(0, 2, 1, 3)               # (c, B, T, N)
            hid[li] += float(spk[v.T].sum())                              # valid decisions only
        if memb:                                                          # leaky-integrator readout
            I = net.fc[-1](cur.reshape(n_t * B, -1)).view(n_t, B, -1)
            m = state[-1] if state[-1] is not None else torch.zeros_like(I[0])
            mems = []
            for t in range(n_t):
                if period > 0 and t % period == 0:
                    m = torch.zeros_like(m)
                m = net.out_beta * m + I[t]
                mems.append(m)
            state[-1] = m
            votes = torch.stack(mems).view(c, T, B, -1).mean(1)          # logits (c, B, 4)
        else:
            out = cur.view(c, T, B, -1).sum(1)                            # (c, B, 64)
            votes = out.view(c, B, net.n_pops, net.pop_size).sum(-1)      # (c, B, 4)
        vv = v.T
        mx = votes.max(-1, keepdim=True).values
        pred = votes.argmax(-1)
        tot["n"] += int(vv.sum())
        tot["correct"] += int(((pred == yg[cols.clamp(min=0)].T) & vv).sum())
        tot["zero"] += int(((votes.sum(-1) == 0) & vv).sum())
        tot["tie"] += int((((votes == mx).sum(-1) > 1) & vv).sum())
        tot["votes"] += float(votes.sum(-1)[vv].sum())
    n = tot["n"]
    rates = [hid[i] / (n * T * net.fc[i].out_features) for i in range(len(net.lif))]
    mode = ("carry" if cadapt else "carry-mem") if carry else "reset"
    return dict(name=Path(path).stem, T=T, mode=mode + ("/direct+membrane" if memb else ""),
                acc=tot["correct"] / n, zero=float("nan") if memb else tot["zero"] / n,
                tie=tot["tie"] / n, votes=float("nan") if memb else tot["votes"] / n, rates=rates)


def main():
    X, yh, st, ln = load_split()
    print("| checkpoint | T | mode | val acc (whole episodes) | votes / decision | all-zero votes | "
          "tied max | rate per spiking layer (L1 / L2 / vote-out) |")
    print("|---|---|---|---|---|---|---|---|")
    for p in sys.argv[1:]:
        r = diag(p, X, yh, st, ln)
        print(f"| {r['name']} | {r['T']} | {r['mode']} | {r['acc']:.3f} | {r['votes']:.2f} | "
              f"{100 * r['zero']:.1f}% | {100 * r['tie']:.1f}% | "
              + " / ".join(f"{x:.4f}" for x in r["rates"]) + " |", flush=True)


if __name__ == "__main__":
    main()
