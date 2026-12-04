"""L-C3 (descriptive/pilot): isolated walking under the NAVIGATOR command process (no arena, no navigator).

B Go2 envs (Go2Batch, L9 reset distribution) receive commands from the navigator Markov chain of scripts/lc3_ppo.py
(NAV_P at 25 Hz over the 4 SNN v2 actions). After a 2 s settle, the body-frame forward speed, lateral speed and yaw
rate are averaged per command, plus the fall count. Used for pilots and as a descriptive mechanism table; never for a
verdict. Reset seeds: 5_000_000 + i (B envs), chain seed --seed (default 777).

Run: .venv/bin/python scripts/lc3_navchain_walk.py --walker teacher --walker data/l9_final/t2c_sp_s0.pt ... --out x.json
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

CMD_NAMES = ("forward", "left", "right", "brake")


def run(pol, B=32, S=1500, settle=100, seed=777):
    from lc3_ppo import NAV_CMDS, NAV_P, NAV_PI
    from nmc.locomotion.mujoco_walker import FALL_HEIGHT, FALL_UPZ, Go2Batch
    rng = np.random.default_rng([4242, seed])
    env = Go2Batch(B)
    for i in range(B):
        env.reset_env(i, np.random.default_rng(5_000_000 + i))
    pol.reset(B)
    st = rng.choice(4, size=B, p=NAV_PI)
    alive = np.ones(B, bool)
    acc = {k: [] for k in range(4)}
    falls = 0
    for t in range(S):
        if t % 2 == 0:
            u = rng.random(B)
            st = np.minimum((u[:, None] > np.cumsum(NAV_P[st], axis=1)).sum(1), 3)
        env.cmd[:] = NAV_CMDS[st]
        env.step(pol.act(env.obs()))
        h, upz, _, vb, wz = env.base_quantities()
        f = (upz < FALL_UPZ) | (h < FALL_HEIGHT)
        falls += int((f & alive).sum())
        alive &= ~f
        if t >= settle:
            for k in range(4):
                m = alive & (st == k)
                if m.any():
                    acc[k].append(np.c_[vb[m], wz[m]])
    out = {"falls": falls, "B": B, "steps": S}
    for k in range(4):
        a = np.concatenate(acc[k]) if acc[k] else np.zeros((0, 3))
        out[CMD_NAMES[k]] = {"n": int(len(a)), "vx": float(a[:, 0].mean()) if len(a) else None,
                             "vy": float(a[:, 1].mean()) if len(a) else None,
                             "wz": float(a[:, 2].mean()) if len(a) else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walker", action="append", required=True, help="'teacher' or a checkpoint path")
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from nmc.locomotion.l9_io import load_policy
    from nmc.locomotion.mujoco_walker import TeacherPolicy
    res = {}
    for w in a.walker:
        t0 = time.time()
        pol = TeacherPolicy() if w == "teacher" else load_policy(os.path.join(ROOT, w) if not os.path.isabs(w) else w)
        res[w] = run(pol, a.B, a.steps, seed=a.seed)
        r = res[w]
        print(f"{w}: fwd vx {r['forward']['vx']:.3f} | left vx {r['left']['vx']:.3f} wz {r['left']['wz']:.3f} | "
              f"right vx {r['right']['vx']:.3f} wz {r['right']['wz']:.3f} | falls {r['falls']} ({time.time() - t0:.0f}s)", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
