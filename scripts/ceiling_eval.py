"""Ceiling test, step 2: how much of the sensor-dropout loss can a network
recover if it is simply RETRAINED offline on the shifted sensor?

If a retrained network recovers most of the pre-shift success, headroom exists
and the failure of online plasticity is about its learning signal/speed. If it
recovers little, the dropout removes information and no learner could recover it.

Same shift and episode seeding as M5 (seed*100+ep resets, dropout 0.20 block at
beam 8, shift at t=0.5 s), screen-level size (default 5 seeds x 15 eps).

Variants:
  Frozen MLP (orig)        assets/mlp_frozen_go2.pt
  Frozen SNN (orig)        assets/snn_seeds/snn_seed0.pt
  MLP retrained on shift   assets/ceiling/mlp_masked020.pt
  SNN retrained on shift   assets/ceiling/snn_masked020.pt
Conditions: shifted (all variants) and unshifted (retrained variants + originals).

Run:  PYTHONPATH=src python scripts/ceiling_eval.py
"""
from __future__ import annotations
import argparse
import concurrent.futures
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import scipy.stats

from nmc.controllers.snn import LIFNet, SNNNavController
from nmc.controllers.mlp import MLPPolicy, OnlineMLP
from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig

OUT = ROOT / "archive" / "ceiling_test"
VARIANTS = {
    "Frozen MLP (original)": ("mlp", ROOT / "assets" / "mlp_frozen_go2.pt"),
    "Frozen SNN (original)": ("snn", ROOT / "assets" / "snn_seeds" / "snn_seed0.pt"),
    "MLP retrained on shifted sensor": ("mlp", ROOT / "assets" / "ceiling" / "mlp_masked020.pt"),
    "SNN retrained on shifted sensor": ("snn", ROOT / "assets" / "ceiling" / "snn_masked020.pt"),
}


def build(kind, path, seed):
    ckpt = torch.load(path, weights_only=True)
    if kind == "mlp":
        pol = MLPPolicy(ckpt["obs_dim"], ckpt["n_actions"], hidden=tuple(ckpt.get("hidden", (512, 512))))
        pol.load_state_dict(ckpt["state_dict"]); pol.eval()
        return OnlineMLP(pol, frozen=True)
    net = LIFNet(in_dim=ckpt["in_dim"], hidden=tuple(ckpt["hidden"]), n_pops=ckpt["n_pops"],
                 pop_size=ckpt["pop_size"], neuron=ckpt.get("neuron", "lif"))
    net.load_state_dict(ckpt["state_dict"]); net.eval()
    return SNNNavController(net, n_steps=ckpt["tsteps"], plasticity_enabled=False, seed=seed)


def run(name, seed, shifted, n_eps, dropout):
    kind, path = VARIANTS[name]
    if shifted:
        cfg = Go2NavConfig(shift_type="sensor", shift_time_s=0.5, sensor_dropout_frac=dropout,
                           sensor_dropout_start=8, episode_len_s=60.0)
    else:
        cfg = Go2NavConfig(shift_time_s=1e9, episode_len_s=60.0)
    env = Go2NavEnv(cfg)
    ctrl = build(kind, path, seed)
    succ = []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=seed * 100 + ep)
        while True:
            a = ctrl.act(obs)
            nobs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, nobs, term or trunc)
            obs = nobs
            if term or trunc:
                break
        succ.append(int(info["reached"]))
    env.close()
    return name, seed, shifted, float(np.mean(succ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--eps", type=int, default=15)
    ap.add_argument("--dropout", type=float, default=0.20)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    seeds = list(range(6000, 6000 + args.seeds))
    tasks = [(n, s, sh, args.eps, args.dropout) for n in VARIANTS for sh in (True, False) for s in seeds]
    print(f"{len(tasks)} tasks ({len(VARIANTS)} variants x 2 conditions x {len(seeds)} seeds x {args.eps} eps)", flush=True)
    res = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run, *t) for t in tasks]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            n, s, sh, r = f.result()
            res.setdefault((n, sh), {})[s] = r
            if (i + 1) % 5 == 0:
                print(f"  {i+1}/{len(tasks)}", flush=True)

    def arr(n, sh):
        return np.array([res[(n, sh)][s] for s in seeds])

    lines = ["# Ceiling test: can a network retrained offline on the shifted sensor recover?\n",
             f"Sensor dropout {args.dropout:.2f} (contiguous block from beam 8, onset t=0.5 s), "
             f"{len(seeds)} seeds x {args.eps} episodes per cell, same seeding as M5. "
             "Screen-level only (detects large effects, not small ones).\n",
             "| variant | shifted: success (mean +/- SD over seeds) | unshifted: success |",
             "|---|---|---|"]
    for n in VARIANTS:
        a, b = arr(n, True), arr(n, False)
        lines.append(f"| {n} | {a.mean():.1%} +/- {a.std(ddof=1):.1%} | {b.mean():.1%} +/- {b.std(ddof=1):.1%} |")
    lines.append("")
    for orig, new in (("Frozen MLP (original)", "MLP retrained on shifted sensor"),
                      ("Frozen SNN (original)", "SNN retrained on shifted sensor")):
        a, b = arr(orig, True), arr(new, True)
        t, p = scipy.stats.ttest_ind(b, a, equal_var=False)
        lines.append(f"- {new} vs {orig}, shifted: {b.mean() - a.mean():+.1%} (Welch p = {p:.3f}, uncorrected, screen-level)")
    text = "\n".join(lines)
    (OUT / "ceiling_result.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nwrote {OUT / 'ceiling_result.md'}")


if __name__ == "__main__":
    main()
