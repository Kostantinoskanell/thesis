"""L9c experiment 3 (EXPLORATORY): on-chip (D-A style) adaptation of a device-programmed walker.

One walker checkpoint (e.g. dq16_s{k}) is programmed into ONE simulated chip exactly as L9's
'dev:<spec>@<chip>' (same DeviceArray seeds, so the chip is identical to the evaluation chip of
that instance). Then, in situ:
  * data: a DAgger round collected with the walker running ON THAT CHIP (teacher labels; produced by
    scripts/l9b_collect_dev.py --variant 'dev:<spec>@<chip>', collection seeds >= 10_000_000);
  * learning: L9's sequence BC loss (+ the parent's firing penalties) on that data; the gradient is taken
    w.r.t. the weights the chip actually holds; an off-chip digital Adam turns it into a desired update
    dW, which is WRITTEN TO THE DEVICES with D-A's pulse model (DeviceArray.update: dW quantised to
    pulses of one level step with stochastic rounding, cycle-to-cycle write noise c2c * sqrt|n|, clipped
    to the device's own window). The network then reads the devices back. Only the four crossbar weight
    matrices learn; encoder, biases and decoder stay frozen (digital periphery untouched -> a pure
    device-learning test).
The output checkpoint holds the chip's final conductances as float weights, so evaluating it with the
EMPTY variant ('') evaluates the adapted chip (no re-programming). Hyper-parameters fixed a priori
(QAT lr 2e-4, 4 epochs); nothing here is pre-registered -> results are EXPLORATORY.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np
import torch

from l9_distill import featurise, load_data, make_windows, seq_loss
from nmc.locomotion.popsan_actor import PopSpikingActorNet


def program_chip_arrays(weights_out_in, spec, inst):
    """Identical to scripts/l9_variants.device (same seeding); weights as (out, in) float arrays."""
    from nmc.controllers.eprop_device import DeviceArray, parse_device_name
    _, cfg = parse_device_name(f"Frozen dev {spec} SNN")
    ss = np.random.SeedSequence([7919, int(inst)])
    arrays = []
    for k, w in enumerate(weights_out_in):
        r = [np.random.default_rng(s) for s in ss.spawn(4)]
        ss = np.random.SeedSequence([7919, int(inst), k + 1])
        arrays.append(DeviceArray(np.asarray(w, np.float64), cfg, *r))
    return arrays, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--spec", default="L16 s2 d5")
    ap.add_argument("--chip", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--win-batch", type=int, default=32)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--burn-in", type=int, default=8)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"refusing to overwrite {args.out}")
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    torch.set_num_threads(1)
    dev = args.device
    init = torch.load(args.init, map_location="cpu", weights_only=False)
    T, lam, enc_lam = int(init["T"]), float(init["meta"]["lam"]), float(init["meta"]["enc_lam"])
    net = PopSpikingActorNet(obs_dim=48, act_dim=12, hidden=(128, 128, 128), in_pop=10, out_pop=10, T=T,
                             decoder_tanh=False, actor_lr_scale=1.0).to(dev)
    net.load_state_dict(init["state_dict"])
    W0 = [init["state_dict"][f"fc.{k}.weight"].numpy() for k in range(4)]
    arrays, cfg = program_chip_arrays(W0, args.spec, args.chip)
    # parity with L9's dev: variant
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from l9_walktest import build_policy
    ref, _ = build_policy("ref", args.init, f"dev:{args.spec}@{args.chip}")
    for k in range(4):
        assert np.array_equal(arrays[k].read().T.astype(np.float32), ref.W[k]), "chip differs from dev: variant"
    for p in net.parameters():
        p.requires_grad_(False)
    ws = [net.fc[k].weight for k in range(4)]
    for k in range(4):
        ws[k].data.copy_(torch.as_tensor(arrays[k].read().astype(np.float32)))
        ws[k].requires_grad_(True)
    opt = torch.optim.Adam(ws, lr=args.lr)
    seqs = load_data(args.data.split(","), "label", False)
    featurise(seqs, init["obs_mean"].numpy(), init["obs_std"].numpy(), False)
    Xv, Yv, Fv, Mv = make_windows(seqs, 0.9, 1.0, args.window, rng, offset=0)
    val = [torch.as_tensor(a, device=dev) for a in (Xv, Yv, Fv, Mv)]

    def validate():
        with torch.no_grad():
            _, mse, act = seq_loss(net, *val, args.burn_in, 0.0, 0.0)
        return float(mse), float(act)

    v0 = validate()
    print(f"chip {args.spec}@{args.chip}: val_mse before adaptation {v0[0]:.5f} act {v0[1]:.3f}", flush=True)
    log = [dict(epoch=-1, val_mse=v0[0], val_act=v0[1])]
    t0 = time.time()
    B = args.win_batch
    for ep in range(args.epochs):
        Xw, Yw, Fw, Mw = make_windows(seqs, 0.0, 0.9, args.window, rng)
        perm = rng.permutation(Xw.shape[0])
        tot, nb = 0.0, 0
        for i in range(0, perm.size - B + 1, B):
            b = perm[i:i + B]
            x, y, f, m = (torch.as_tensor(a[b], device=dev) for a in (Xw, Yw, Fw, Mw))
            loss, mse, _ = seq_loss(net, x, y, f, m, args.burn_in, lam, enc_lam)
            opt.zero_grad(); loss.backward()
            old = [w.detach().clone() for w in ws]
            opt.step()                                   # desired update (digital controller)
            with torch.no_grad():
                for k in range(4):
                    dW = (ws[k] - old[k]).cpu().numpy().astype(np.float64)
                    arrays[k].update(dW)                 # written as device pulses (D-A model)
                    ws[k].copy_(torch.as_tensor(arrays[k].read().astype(np.float32)))
            tot += float(mse); nb += 1
        vm, va = validate()
        log.append(dict(epoch=ep, train_mse=tot / nb, val_mse=vm, val_act=va,
                        pulses_per_device=float(sum(a.n_pulses for a in arrays) / sum(a.g.size for a in arrays)),
                        write_events_per_device=float(sum(a.n_events for a in arrays) / sum(a.g.size for a in arrays))))
        print(json.dumps(log[-1]), f"({time.time()-t0:.0f}s)", flush=True)
    blob = dict(init)
    sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    for k in range(4):
        sd[f"fc.{k}.weight"] = torch.as_tensor(arrays[k].read().astype(np.float32))
    blob["state_dict"] = sd
    blob["name"] = os.path.basename(args.out)
    blob["meta"] = dict(init["meta"], onchip=vars(args))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(blob, args.out)
    json.dump(dict(args=vars(args), log=log, seconds=time.time() - t0), open(os.path.splitext(args.out)[0] + "_onchip.json", "w"), indent=1)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
