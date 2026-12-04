"""L-B design probe (EXPLORATORY, screening seeds only): does any FIXED per-leg modulation of the weak
leg help? (An upper-bound check for the parameter families before any rule is tuned.)

For the walker given, the weak leg's own parameters are set to fixed values (the other legs stay at 0)
and the screening episodes (10 canonical commands x seeds --seeds) are run under the weak-leg shift.
Families: t2c (LegModulator amp / phase / off) or cpg (CPGModulator d_alpha / d_phi).
Writes one JSON with per-config summaries (falls, task failures, heading drift, speed error).
Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/lb_probe_oracle.py --walker data/l9_final/t2c_sp_s0.pt \
        --family t2c --out archive/LB_weak_leg/results/design/oracle_t2c_s0.json
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np

from nmc.locomotion.l9_io import load_policy
from nmc.locomotion.l9_protocol import CANONICAL
from nmc.locomotion.lb_adapt import CPGModulator, LegModulator, LEGS
from nmc.locomotion.mujoco_walker import Episode, Shift, run_episodes

TASK_FAIL_XY = 0.35


def summ(rows):
    fell = np.array([r["fell"] for r in rows])
    tf = np.array([r["fell"] or (r["xy_err"] > TASK_FAIL_XY) for r in rows])
    drift = np.array([abs(r["wz_mean"] - r["cmd"][2]) for r in rows if not r["fell"]])
    tr = [r for r in rows if not r["fell"] and abs(r["cmd"][0]) > 0.2 and r["cmd"][1] == 0]
    sp = np.array([abs(r["vx_body"] - r["cmd"][0]) for r in tr])
    return dict(n=len(rows), falls=float(fell.mean()), taskfail=float(tf.mean()),
                drift_surv=float(drift.mean()) if drift.size else None, speed_err_surv=float(sp.mean()) if sp.size else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walker", required=True)
    ap.add_argument("--family", choices=["t2c", "cpg"], required=True)
    ap.add_argument("--leg", default="RL")
    ap.add_argument("--gain", type=float, default=0.6)
    ap.add_argument("--seeds", default="23000,23001,23002")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"refusing to overwrite {args.out}")
    seeds = [int(s) for s in args.seeds.split(",")]
    base_eps = [(k, c, s) for k, c in CANONICAL.items() for s in seeds]
    li = LEGS.index(args.leg)
    if args.family == "t2c":
        grid = dict(amp=[0.0, 0.2, 0.4], phase=[-0.3, 0.0, 0.3], off=[-0.2, -0.1, 0.0, 0.1, 0.2])
        kinds = ("amp", "phase", "off")
    else:
        grid = dict(d_alpha=[-0.3, 0.0, 0.3, 0.6], d_phi=[-0.4, -0.2, 0.0, 0.2, 0.4])
        kinds = ("d_alpha", "d_phi")
    configs = list(itertools.product(*[grid[k] for k in kinds]))
    shift = Shift(weak_leg=args.leg, weak_gain=args.gain)
    eps, theta = [], []
    for ci, cfg in enumerate(configs):
        for k, c, s in base_eps:
            eps.append(Episode(cmd=c, seed=s, tag=f"{ci}|{k}"))
            th = np.zeros((4, len(kinds)))
            th[li] = cfg
            theta.append(th)
    theta = np.array(theta)
    pol = load_policy(args.walker)
    mod = LegModulator(pol, kinds) if args.family == "t2c" else CPGModulator(pol)
    t0 = time.time()
    mod.reset(len(eps))
    mod.theta = theta

    class Fixed:  # keep theta fixed through run_episodes' reset()
        def __getattr__(self, a):
            return getattr(mod, a)

        def reset(self, n, mask=None):
            mod.pol.reset(n, mask)
            if hasattr(mod, "a_prev"):
                mod.a_prev = None

        def act(self, obs):
            return mod.act(obs)

    res, _ = run_episodes(Fixed(), eps, shift=shift)
    out = dict(walker=args.walker, family=args.family, leg=args.leg, gain=args.gain, seeds=seeds, kinds=kinds,
               seconds=time.time() - t0, configs=[])
    for ci, cfg in enumerate(configs):
        rows = [r for r in res if r["tag"].split("|")[0] == str(ci)]
        out["configs"].append(dict(theta=dict(zip(kinds, cfg)), **summ(rows)))
    nom, _ = run_episodes(load_policy(args.walker), [Episode(cmd=c, seed=s, tag=k) for k, c, s in base_eps])
    out["no_shift"] = summ(nom)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    best = sorted(out["configs"], key=lambda d: d["taskfail"])
    zero = [d for d in out["configs"] if all(v == 0 for v in d["theta"].values())][0]
    print(f"{args.walker} {args.family}: zero {zero}  ({time.time()-t0:.0f}s)")
    for d in best[:8]:
        print("  ", d)
    gc.collect()


if __name__ == "__main__":
    main()
