"""M12f step 1: recipe grid for imitation fidelity (archive/M12f_imitation_fidelity, pre-registered grid).

One process = one (input, training seed): the dataset is built ONCE with scripts/t2_data.build (unchanged; T2 rounds
0-9 with their fault re-corruption + all M12p mover-world rounds 1200, 1211-1262 [+ M12f extra rounds]), then every
requested recipe is trained from the warm start and saved. The forward pass is t2_train_snn_seq.run_windows
(unchanged; fused Triton ALIF loop, detach-reset surrogate, direct input, membrane readout, T = 5, reset per decision).

Recipe factors (name = S<short|long>_W<1|4>_L<soft|sharp>):
  S  short = 4 epochs, Adam lr 2e-4 cosine (= M12p / P4 fine-tune);  long = 16 epochs, lr 5e-4 cosine
  W  per-sample loss weight of mover-world samples (rounds >= 1200): 1 or 4 (base rounds 0-9 weight 1)
  L  soft  = KL to T1's soft labels (temperature 0.5) + 0.1 CE (T2 loss)
     sharp = the same, but on CRITICAL states the soft target is re-tempered to 0.05 (ys ** 10, renormalised;
             near-hard). Critical = T1's per-first-action costs span > 23 (some first action is predicted to collide:
             w_collision 100), recovered from the stored soft labels as min(ys) < 1e-20.
Input: --events sd:... (SNN v2 input, init assets/snn_v2/snn_v2_seed<s>.pt) or sdtrace:... (init
assets/m12p/init_motion_seed<s>.pt, new columns zero). No internal validation split; the LAST epoch is saved
(selection happens only on the external validation set). Batch 512 decisions, grad-norm clip 1.0.

  NMC_T2_DATA=data/m12p python scripts/m12f_train.py --seed 0 --events sd:theta=0.01,nmax=3,leak=1.0 \
      --recipes all --out-dir assets/m12f/A
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from nmc.encoding.lidar_events_trace import install_dispatch, is_trace_spec  # noqa: E402

install_dispatch()
import t2_data  # noqa: E402
import t2_train_snn_seq as T2  # noqa: E402
from nmc.controllers.snn import LIFNet  # noqa: E402

BASE = list(range(10))
M12P_ROUNDS = [1200] + [1200 + 10 * (1 + 3 * ai + s) + k for ai in (0, 1) for s in (0, 1, 2) for k in (1, 2)]
SCHED = {"short": (4, 2e-4), "long": (16, 5e-4)}
ALL = [f"S{s}_W{w}_L{l}" for s in ("short", "long") for w in (1, 4) for l in ("soft", "sharp")]
CRIT_YS = 1e-20
SHARP_POW = 0.5 / 0.05


def parse(name):
    s, w, l = name.split("_")
    return {"S": s[1:], "W": int(w[1:]), "L": l[1:]}


def build(seed, events, extra_rounds, cache=True):
    """Stage-A rounds are built once per (input, seed) and cached (data/m12f/cache). Extra (stage-B) rounds are
    student-driven, no_resample rounds: t2_data draws no random numbers for them, so build(A + extra) ==
    build(A) ++ build(extra) exactly (asserted on the no_resample flag)."""
    rounds_a = BASE + M12P_ROUNDS
    tag = ("trace" if is_trace_spec(events) else "sd") + f"_seed{seed}_r{len(rounds_a)}"
    cf = ROOT / "data/m12f/cache" / f"{tag}.npz"
    if cache and cf.exists():
        z = np.load(cf)
        X, yh, ys, R = z["X"], z["yh"], z["ys"], z["R"]
    else:
        X, yh, ys, E, R = t2_data.build(rounds_a, faults=True, seed=seed, events=events)
        if cache:
            cf.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cf, X=X, yh=yh, ys=ys, R=R)
    if extra_rounds:
        ddir = Path(os.environ.get("NMC_T2_DATA", ROOT / "data/t2"))
        for r in extra_rounds:
            assert bool(np.load(ddir / f"round{r}.npz", allow_pickle=True)["no_resample"]), r
        X2, yh2, ys2, _, R2 = t2_data.build(list(extra_rounds), faults=True, seed=seed, events=events)
        X, yh, ys, R = (np.concatenate([X, X2]), np.concatenate([yh, yh2]), np.concatenate([ys, ys2]),
                        np.concatenate([R, R2]))
    return rounds_a + list(extra_rounds), X, yh, ys, R


def train_one(name, X_g, yh_g, ys_g, mover_g, crit_g, init_sd, in_dim, seed, dev, log):
    cfg = parse(name)
    epochs, lr = SCHED[cfg["S"]]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = LIFNet(in_dim=in_dim, hidden=(512, 512), n_pops=4, pop_size=16, neuron="alif", readout="membrane").to(dev)
    net.load_state_dict(init_sd)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    w_all = torch.where(mover_g, float(cfg["W"]), 1.0)
    tgt = ys_g
    if cfg["L"] == "sharp":
        sh = ys_g.clamp_min(0) ** SHARP_POW
        sh = sh / sh.sum(1, keepdim=True).clamp_min(1e-30)
        tgt = torch.where(crit_g[:, None], sh, ys_g)
    N, B = len(yh_g), 512
    steps = math.ceil(N / B)
    hist = []
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.as_tensor(rng.permutation(N), device=dev)
        tot = 0.0
        for k in range(steps):
            g = lr * 0.5 * (1 + math.cos(math.pi * (ep + k / steps) / epochs))
            for pg in opt.param_groups:
                pg["lr"] = g
            ii = perm[k * B:(k + 1) * B]
            logits, _, _ = T2.run_windows(net, X_g, ii[:, None], 5, True, False)
            lg = logits[:, 0]
            w = w_all[ii]
            kl = (tgt[ii] * (torch.log(tgt[ii].clamp_min(1e-30)) - F.log_softmax(lg, -1))).sum(1)
            ce = F.cross_entropy(lg, yh_g[ii], reduction="none")
            loss = ((kl + 0.1 * ce) * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += float(loss)
        hist.append({"epoch": ep, "loss": tot / steps, "time": time.time() - t0})
        print(f"  {name} epoch {ep}: loss {tot / steps:.4f} [{time.time() - t0:.0f}s]", file=log, flush=True)
    return {k: v.detach().cpu() for k, v in net.state_dict().items()}, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--recipes", default="all")
    ap.add_argument("--extra-rounds", default="", help="comma-separated M12f DAgger rounds (stage B)")
    ap.add_argument("--init", default="", help="override warm start (stage B: the stage-A net)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--smoke", action="store_true", help="pipeline test only: rounds 0 + 1200, 1 epoch, scratch out")
    a = ap.parse_args()
    torch.set_num_threads(1)
    T2.FUSED, T2.ENCODING = True, "direct"
    T2.GRAD_OPTS.update(cut=False, detach_reset=True, carry_adapt=True)
    dev = torch.device("cuda")
    trace = is_trace_spec(a.events)
    init = a.init or (f"assets/m12p/init_motion_seed{a.seed}.pt" if trace else f"assets/snn_v2/snn_v2_seed{a.seed}.pt")
    ick = torch.load(ROOT / init, weights_only=False)
    in_dim = 169 if trace else 105
    assert ick["in_dim"] == in_dim
    extra = [int(r) for r in a.extra_rounds.split(",") if r]
    t0 = time.time()
    from nmc.encoding.lidar_events import canonical as _canon
    assert _canon(a.events) == ick["events"], (a.events, ick["events"])
    if a.smoke:
        global BASE, M12P_ROUNDS
        BASE, M12P_ROUNDS = [0], [1200]
        SCHED["short"] = (1, 2e-4)
    rounds, X, yh, ys, R = build(a.seed, a.events, extra, cache=not a.smoke)
    print(f"built {len(X)} samples, in_dim {X.shape[1] - 37 + 41 - 0} rounds {len(rounds)} in {time.time() - t0:.0f}s",
          flush=True)
    assert X.shape[1] == 37 + (128 if trace else 64)
    X_g = torch.from_numpy(X).to(dev)
    yh_g = torch.from_numpy(yh).to(dev)
    ys_g = torch.from_numpy(ys).to(dev)
    mover_g = torch.from_numpy(R >= 1200).to(dev)
    crit_g = torch.from_numpy(ys.min(1) < CRIT_YS).to(dev)
    print(f"mover samples {int(mover_g.sum())}, critical {int(crit_g.sum())} "
          f"(mover-critical {int((mover_g & crit_g).sum())})", flush=True)
    names = ALL if a.recipes == "all" else a.recipes.split(",")
    od = ROOT / a.out_dir
    od.mkdir(parents=True, exist_ok=True)
    inp = "trace" if trace else "sd"
    for nm in names:
        sd, hist = train_one(nm, X_g, yh_g, ys_g, mover_g, crit_g, ick["state_dict"], in_dim, a.seed, dev, sys.stdout)
        out = od / f"{inp}_{nm}{a.tag}_seed{a.seed}.pt"
        ck = {k: v for k, v in ick.items() if k not in ("state_dict", "hist", "m12p", "m12p_init")}
        ck.update(state_dict=sd, in_dim=in_dim, events=ick["events"], carry=False, encoding="direct",
                  readout="membrane", tsteps=5,
                  m12f={"recipe": nm, "input": inp, "seed": a.seed, "init": init, "rounds": rounds, "hist": hist,
                        "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
        torch.save(ck, out)
        print(json.dumps({"out": str(out), "recipe": nm, "final_loss": hist[-1]["loss"],
                          "train_s": round(hist[-1]["time"], 1)}), flush=True)


if __name__ == "__main__":
    main()
