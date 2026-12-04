"""L9b follow-up 2: device-aware (memristive-programming-aware) fine-tuning of a distilled
spiking walker (GPU, torch). Warm-starts from an l9_distill.py checkpoint (kind snn, carry).

Forward pass: every synaptic layer fc.k (the layers that scripts/l9_variants.py `device()`
programs at deployment) uses the weights as a memristive crossbar would hold them after
write-and-verify programming (D-A DeviceArray model, src/nmc/controllers/eprop_device.py):
    Wr = max|W| (per layer, range_scale 1), g* = round(((W/Wr + 1)/2) (L-1)) / (L-1)
    g  = clip(g* + N(0, c2c), a, b),  a ~ N(0, d2d), b ~ 1 + N(0, d2d), b >= a + 0.5
    W_dev = Wr (2 g - 1)
with fresh noise / device-to-device draws at every optimiser step (noise injection: the chip
is unknown at training time), and a straight-through estimator W_eff = W + sg(W_dev - W)
(gradients flow to the float shadow weights). Decoder weights, biases and encoder fields are
not device-programmed (as at deployment). Loss = L9's seq_loss (BC MSE to the teacher +
firing penalties lambda, enc_lambda of the parent), truncated BPTT 32 / burn-in 8, CUDA graph.
Data/windows/loss helpers are imported unchanged from scripts/l9_distill.py.

Run: .venv/bin/python scripts/l9b_qat.py --init data/l9_final/t2c_sp_s0.pt --levels 16 --c2c 0.02 --d2d 0.05 \
        --data a.npz,b.npz --epochs 4 --lr 2e-4 --lr-final 2e-5 --seed 0 --out data/l9b_qat/x.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np
import torch
import torch.nn.functional as F

from l9_distill import featurise, load_data, make_windows, seq_loss
from nmc.locomotion.popsan_actor import PopSpikingActorNet


def fake_device(W: torch.Tensor, levels: int, c2c: float, d2d: float) -> torch.Tensor:
    Wr = W.detach().abs().max().clamp(min=1e-8)
    g = torch.round((W.detach() / Wr + 1.0) / 2.0 * (levels - 1)) / (levels - 1)
    if c2c > 0:
        g = g + c2c * torch.randn_like(g)
    if d2d > 0:
        a = d2d * torch.randn_like(g)
        b = 1.0 + d2d * torch.randn_like(g)
        b = torch.maximum(b, a + 0.5)
        g = torch.minimum(torch.maximum(g, a), b)
    else:
        g = g.clamp(0.0, 1.0)
    Wd = Wr * (2.0 * g - 1.0)
    return W + (Wd - W).detach()


def install(net, levels, c2c, d2d):
    for fc in net.fc:
        def fwd(x, fc=fc):
            return F.linear(x, fake_device(fc.weight, levels, c2c, d2d))
        fc.forward = fwd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--levels", type=int, required=True)
    ap.add_argument("--c2c", type=float, default=0.02)
    ap.add_argument("--d2d", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-final", type=float, default=2e-5)
    ap.add_argument("--win-batch", type=int, default=32)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--burn-in", type=int, default=8)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"refusing to overwrite {args.out}")
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    torch.set_num_threads(1)
    dev = args.device
    init = torch.load(args.init, map_location="cpu", weights_only=False)
    assert init["kind"] == "snn" and init["carry"], "QAT implemented for carried-state PopSAN"
    T, lam, enc_lam = int(init["T"]), float(init["meta"]["lam"]), float(init["meta"]["enc_lam"])
    seqs = load_data(args.data.split(","), "label", False)
    mean, std = init["obs_mean"].numpy(), init["obs_std"].numpy()
    featurise(seqs, mean, std, False)
    net = PopSpikingActorNet(obs_dim=48, act_dim=12, hidden=(128, 128, 128), in_pop=10, out_pop=10, T=T,
                             decoder_tanh=False, actor_lr_scale=1.0).to(dev)
    net.load_state_dict(init["state_dict"])
    install(net, args.levels, args.c2c, args.d2d)
    Xv, Yv, Fv, Mv = make_windows(seqs, 0.9, 1.0, args.window, rng, offset=0)
    val = [torch.as_tensor(a, device=dev) for a in (Xv, Yv, Fv, Mv)]

    def validate():
        net.eval()
        with torch.no_grad(), torch.random.fork_rng(devices=[torch.device(dev)]):
            torch.manual_seed(12345)          # same device draws for every validation
            _, mse, act = seq_loss(net, *val, args.burn_in, 0.0, 0.0)
        net.train()
        return float(mse), float(act)

    v0 = validate()
    print(f"init (device-programmed forward) val_mse {v0[0]:.5f} act {v0[1]:.3f}", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=torch.tensor(args.lr, device=dev), capturable=True)
    B, L = args.win_batch, args.window
    sx = torch.zeros(B, L, 48, device=dev); sy = torch.zeros(B, L, 12, device=dev)
    sf = torch.zeros(B, L, device=dev); sm = torch.ones(B, L, device=dev)

    def train_step():
        loss, mse, act = seq_loss(net, sx, sy, sf, sm, args.burn_in, lam, enc_lam)
        loss.backward(); opt.step()
        return mse.detach(), act.detach()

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
    log = [dict(epoch=-1, val_mse=v0[0], val_activity=v0[1])]
    t0 = time.time()
    for ep in range(args.epochs):
        lr_ep = args.lr_final + 0.5 * (args.lr - args.lr_final) * (1 + math.cos(math.pi * ep / max(args.epochs - 1, 1)))
        for g in opt.param_groups:
            g["lr"].fill_(lr_ep)
        Xw, Yw, Fw, Mw = make_windows(seqs, 0.0, 0.9, L, rng)
        src = [torch.as_tensor(a, device=dev) for a in (Xw, Yw, Fw, Mw)]
        perm = torch.as_tensor(rng.permutation(Xw.shape[0]), device=dev)
        tot = torch.zeros((), device=dev); nb = 0
        for i in range(0, perm.shape[0] - B + 1, B):
            b = perm[i:i + B]
            sx.copy_(src[0][b]); sy.copy_(src[1][b]); sf.copy_(src[2][b]); sm.copy_(src[3][b])
            graph.replay(); tot += g_mse; nb += 1
        del src
        vm, va = validate()
        log.append(dict(epoch=ep, lr=lr_ep, train_mse=float(tot) / nb, val_mse=vm, val_activity=va))
        print(f"epoch {ep}: train_mse {float(tot)/nb:.5f} val_mse(dev) {vm:.5f} act {va:.3f} ({time.time()-t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    blob = dict(init)
    blob["state_dict"] = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    blob["name"] = os.path.basename(args.out)
    blob["meta"] = dict(init["meta"], qat=vars(args), qat_final_val_mse=log[-1]["val_mse"])
    torch.save(blob, args.out)
    json.dump(dict(args=vars(args), log=log, seconds=time.time() - t0), open(os.path.splitext(args.out)[0] + "_qat.json", "w"), indent=1)
    print(f"saved {args.out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
