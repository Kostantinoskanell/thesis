"""P2: check the SNN v2 e-prop eligibilities against autograd (BPTT through one decision).

For real observations (closed-loop Student episodes on faulted evaluation seeds), compare the
e-prop weight gradient of log pi(a) (pi = softmax of the membrane logits, a = argmax; delta = 1)
of EPropSNNv2 with the exact BPTT gradient of the same objective, computed by autograd in
float64 through the same T = 5 ticks with the trainer's fast-sigmoid surrogate (slope 25) and
the reset term detached (as the trainer's --detach-reset). Two settings:
  adapt_trace=True  vs BPTT with the adaptation path kept     (Bellec ALIF e-prop)
  adapt_trace=False vs BPTT with the adaptation spikes detached too
Expected: readout and LAST hidden layer exact (cosine 1, rel. error ~1e-12); input layer
approximate (e-prop drops the path through layer 1's future membrane; reported as cosine).
-> archive/P2_snn_v2/eprop_gradcheck.txt
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch

torch.set_num_threads(1)
OUT = ROOT / "archive" / "P2_snn_v2"


class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v > 0).to(v.dtype)

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g / (25.0 * v.abs() + 1.0) ** 2


def bptt_grads(net, x_np, a, adapt_detach):
    Ws = [fc.weight.detach().double().clone().requires_grad_(True) for fc in net.fc]
    x = torch.as_tensor(x_np, dtype=torch.float64)           # (T, F)
    T = x.shape[0]
    nh = len(net.lif)
    m = [torch.zeros(W.shape[0], dtype=torch.float64) for W in Ws[:nh]]
    ad = [torch.zeros(W.shape[0], dtype=torch.float64) for W in Ws[:nh]]
    mo = torch.zeros(Ws[nh].shape[0], dtype=torch.float64)
    out = 0
    for t in range(T):
        cur = x[t]
        for i in range(nh):
            c = net.lif[i]
            u = c.beta * m[i] + Ws[i] @ cur
            th = c.v_th + c.beta_adapt * ad[i]
            z = Spike.apply(u - th)
            m[i] = u - (z * th).detach()                      # reset detached
            ad[i] = c.rho * ad[i] + (z.detach() if adapt_detach else z)
            cur = z
        mo = net.out_beta * mo + Ws[nh] @ cur
        out = out + mo
    y = out / T
    logp = torch.log_softmax(y, -1)[a]
    g = torch.autograd.grad(logp, Ws)
    return [gi.numpy() for gi in g], int(torch.argmax(y))


def eprop_grads(ctrl, obs):
    """e-prop dW / eta with delta = 1 for every layer (readout, both hidden layers)."""
    a = ctrl.act(obs)
    ctrl.eta_l = {l: 1.0 for l in ctrl.plastic_layers}
    ctrl.anchor = 0.0
    W_before = {l: ctrl.W[l].copy() for l in ctrl.plastic_layers}
    wb = dict(ctrl.wb)
    ctrl.wb = {l: 1e30 for l in ctrl.plastic_layers}       # no clipping
    ctrl._update(1.0)
    g = {l: ctrl.W[l] - W_before[l] for l in ctrl.plastic_layers}
    ctrl._reset_weights()
    ctrl.wb = wb
    return g, a


def main():
    from p2_verify_controllers import record_episodes
    from nmc.controllers.snn_v2 import EPropSNNv2, snn_v2_path
    lines = ["# e-prop (EPropSNNv2) vs autograd BPTT of log pi(a) over one decision (float64, reset detached)",
             "# cos = cosine similarity of the flattened weight gradients, rel = ||g_eprop - g_bptt|| / ||g_bptt||"]
    for net_idx in (0,):
        eps = record_episodes(net_idx, [30000])
        obs_list = [s[0] for s in eps[0]["steps"]][::3][:60]
        for adapt in (True, False):
            ctrl = EPropSNNv2(snn_v2_path(net_idx), eta=1.0, anchor=0.0, plastic_layers=(0, 1, 2),
                              adapt_trace=adapt, hidden_feedback="pd")
            stats = {0: [], 1: [], 2: []}
            for o in obs_list:
                ctrl.reset_episode()                 # encoder state irrelevant here: feed x directly
                g_e, a = eprop_grads(ctrl, o)
                x = ctrl._last["rec"]["pre"][0]
                x_np = np.stack([xt[0].double().numpy() for xt in x])
                g_b, a_b = bptt_grads(ctrl.net, x_np, a, adapt_detach=not adapt)
                assert a_b == a
                for l in (0, 1, 2):
                    ge, gb = g_e[l].ravel(), g_b[l].ravel()
                    nb = np.linalg.norm(gb)
                    if nb < 1e-14:
                        continue
                    stats[l].append((float(ge @ gb / (np.linalg.norm(ge) * nb + 1e-300)),
                                     float(np.linalg.norm(ge - gb) / nb)))
            for l, name in ((2, "readout (leaky integrator)"), (1, "hidden layer 2 (last ALIF)"),
                            (0, "hidden layer 1 (input ALIF)")):
                s = np.array(stats[l])
                lines.append(f"net {net_idx} | adapt_trace={adapt!s:5s} | {name:28s} | n {len(s)} | "
                             f"cos median {np.median(s[:, 0]):.6f} min {s[:, 0].min():.6f} | "
                             f"rel err median {np.median(s[:, 1]):.2e} max {s[:, 1].max():.2e}")
                print(lines[-1], flush=True)
    (OUT / "eprop_gradcheck.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
