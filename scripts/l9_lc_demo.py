"""L9 / L-C (exploratory): the frozen SNN v2 navigator commanding a SPIKING walker in the D3 nav arena.

The navigator and arena are unchanged (scripts/p2_shifts.make_env('none'), Go2NavEnv, frozen
SNN v2 net 0); only the walker's policy object on this env instance is swapped
(env.bot.policy = adapter), so the navigator's discrete actions -> velocity commands ->
spiking walker -> PD servos. Compared against the stock MLP walker on the same episode seeds.
Outputs a JSON summary and (optionally) a GIF of one episode with the spiking walker.

Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/l9_lc_demo.py --walker data/l9_final/<arm>_s0.pt \
        --eps 10 --gif archive/L9_mujoco_spiking_walker/lc_demo.gif
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np


class WalkerAdapter:
    """Go2RLWalker calls policy(obs (48,)) -> (12,); batch-of-one spiking walker with carried state."""

    def __init__(self, pol):
        self.pol = pol
        self.pol.reset(1)

    def reset(self):
        self.pol.reset(1)

    def __call__(self, obs):
        return self.pol.act(np.asarray(obs)[None])[0]


def run(walker_path, eps, seed0, gif=None, gif_ep=0):
    import torch
    torch.set_num_threads(1)
    from p2_shifts import make_env, make_env_cfg
    from nmc.controllers.snn_v2 import build_controller, snn_v2_path
    from nmc.locomotion.l9_io import load_policy
    env = make_env("none", make_env_cfg("none", 0.0))
    adapter = None
    if walker_path != "teacher":
        adapter = WalkerAdapter(load_policy(walker_path))
        env.bot.policy = adapter
    ctrl = build_controller("Frozen SNNv2", snn_v2_path(0), seed=0)
    rows, frames = [], []
    for ep in range(eps):
        obs, _ = env.reset(seed=seed0 + ep)
        if adapter is not None:
            adapter.reset()
        ctrl.reset_episode()
        steps, coll = 0, False
        while True:
            a = ctrl.act(obs)
            obs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, obs, term or trunc)
            steps += 1
            coll |= bool(info.get("collision"))
            if gif and ep == gif_ep and steps % 4 == 0 and len(frames) < 180:
                frames.append(env.render(w=320, h=240, cam_dist=3.0, azimuth=90, elevation=-55))
            if term or trunc:
                break
        rows.append(dict(ep=ep, env_seed=seed0 + ep, reached=int(info["reached"]), collision=int(coll),
                         fell=int(info.get("fell", False)), steps=steps))
        print(rows[-1], flush=True)
    env.close()
    if gif and frames:
        import imageio.v2 as imageio
        imageio.mimsave(gif, frames[::2], duration=0.16, loop=0)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walker", required=True, help="l9 checkpoint or 'teacher'")
    ap.add_argument("--eps", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=77000)
    ap.add_argument("--gif", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"refusing to overwrite {args.out}")
    rows = run(args.walker, args.eps, args.seed0, args.gif)
    summ = dict(walker=args.walker, eps=args.eps, reached=float(np.mean([r["reached"] for r in rows])),
                collision=float(np.mean([r["collision"] for r in rows])), fell=float(np.mean([r["fell"] for r in rows])),
                rows=rows)
    with open(args.out, "w") as f:
        json.dump(summ, f, indent=1)
    print({k: v for k, v in summ.items() if k != "rows"})


if __name__ == "__main__":
    main()
