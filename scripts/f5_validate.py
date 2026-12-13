"""F5 task 1: closed-loop MuJoCo validation of the integer (FPGA-equivalent) walker against the float `t2c_sp`
and L9's int8 variants (q8 = int8 weights, float state; q8+s16 = int8 weights + int16 state grid).

Walkers: assets/lrtma/t2c_sp_s{0,1,2}.pt (the L9-recipe t2c_sp walkers present on this PC; L9's own
data/l9_final/ checkpoints are not on this PC, see README caveats).
Episode set (F5, disjoint from every L9 seed range 100-199 / 9000-9199 / >= 1e7 and from LRTMA 71000-72014 and X2
75000-): canonical 10 commands x seeds 95000-95004, the 6 L9 novel commands x seeds 95100-95102, the L9 switch
schedule x seeds 95150-95153 -> 72 episodes per walker.
Arms: float, q8, q8+s16, int (nmc.fpga.walker_int, M / FZ from the CLI).
Agreement: every non-float arm runs with shadow policies fed the SAME observation stream (the acting arm's own
closed-loop trajectory): float (and q8+s16 for the int arm). Per alive env-step: mean and max over the 12 joints
of |a_arm - a_shadow|, and per-layer spike agreement (fraction of neurons whose spike count this step is equal).
Run: OMP_NUM_THREADS=1 python scripts/f5_validate.py --workers 2 --out archive/F5_walker_fpga/results
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

WALKERS = [os.path.join(ROOT, "assets", "lrtma", f"t2c_sp_s{s}.pt") for s in range(3)]


def f5_set():
    from nmc.locomotion.l9_protocol import CANONICAL, NOVEL, SWITCH
    from nmc.locomotion.mujoco_walker import Episode
    eps = [Episode(cmd=c, seed=95000 + s, tag=k) for k, c in CANONICAL.items() for s in range(5)]
    eps += [Episode(cmd=c, seed=95100 + s, tag=k) for k, c in NOVEL.items() for s in range(3)]
    eps += [Episode(cmd=SWITCH[0][1], seed=95150 + s, tag="switch", schedule=SWITCH) for s in range(4)]
    return eps


def make_arm(arm: str, ckpt: str, M: int, FZ: int):
    from l9_variants import apply_variant
    from nmc.fpga.walker_int import WalkerInt, build_params
    from nmc.locomotion.l9_io import load_policy
    if arm == "float":
        return load_policy(ckpt)
    if arm in ("q8", "q8+s16"):
        return apply_variant(load_policy(ckpt), arm)[0]
    if arm == "int":
        return WalkerInt(build_params(load_policy(ckpt), M=M, FZ=FZ), name="int")
    raise ValueError(arm)


class Shadowed:
    """Acts with `main`; every shadow sees the same observations (own carried state)."""

    def __init__(self, main, shadows: dict):
        self.main, self.shadows = main, shadows
        self.name, self.kind = getattr(main, "name", "x"), "snn"
        self.stats = {k: dict(dmean=[], dmax=[], spk=[]) for k in shadows}

    def reset(self, n, mask=None):
        self.main.reset(n, mask)
        for s in self.shadows.values():
            s.reset(n, mask)
        self.alive = np.ones(n, bool)

    def on_dead(self, dead):
        self.main.on_dead(dead)
        for s in self.shadows.values():
            s.on_dead(dead)
        self.alive = ~dead

    def rates(self):
        return self.main.rates()

    def act(self, obs):
        a = self.main.act(obs)
        al = self.alive
        for k, s in self.shadows.items():
            b = s.act(obs)
            d = np.abs(a - b)[al]
            st = self.stats[k]
            st["dmean"].append(d.mean(1)); st["dmax"].append(d.max(1))
            st["spk"].append(np.stack([(self.main.last_layer_rates[l][al] == s.last_layer_rates[l][al]).mean(1)
                                       for l in range(4)], 1))
        return a

    def summary(self):
        out = {}
        for k, st in self.stats.items():
            dm = np.concatenate(st["dmean"]); dx = np.concatenate(st["dmax"]); sp = np.concatenate(st["spk"])
            out[k] = dict(n_steps=int(dm.size), mean_abs_da=float(dm.mean()), p50_mean_abs_da=float(np.median(dm)),
                          p99_max_abs_da=float(np.percentile(dx, 99)), max_abs_da=float(dx.max()),
                          frac_steps_max_da_lt_0p05=float((dx < 0.05).mean()),
                          frac_steps_max_da_lt_0p1=float((dx < 0.1).mean()),
                          spike_agree_layer=[float(x) for x in sp.mean(0)],
                          spike_agree_all_equal_frac=[float(x) for x in (sp == 1.0).mean(0)])
        return out


def job(args):
    arm, wi, M, FZ, outdir = args
    from nmc.locomotion.mujoco_walker import run_episodes
    t0 = time.time()
    ckpt = WALKERS[wi]
    main = make_arm(arm, ckpt, M, FZ)
    shadows = {}
    if arm != "float":
        shadows["float"] = make_arm("float", ckpt, M, FZ)
    if arm == "int":
        shadows["q8+s16"] = make_arm("q8+s16", ckpt, M, FZ)
    pol = Shadowed(main, shadows) if shadows else main
    res, _ = run_episodes(pol, f5_set())
    rec = dict(arm=arm, walker=os.path.relpath(ckpt, ROOT).replace("\\", "/"), walker_seed=wi, M=M, FZ=FZ,
               episodes=res, rates=[float(x) for x in pol.rates()], seconds=time.time() - t0)
    if shadows:
        rec["agreement"] = pol.summary()
    if arm == "int":
        rec["int_ranges"] = main.ranges
        rec["int_saturations"] = int(main.sat[0])
        rec["obs_saturations"] = int(main.obs_sat)
    tag = arm.replace("+", "") + ("" if arm != "int" else f"_M{M}_FZ{FZ}")
    path = os.path.join(outdir, f"validate_{tag}_s{wi}.json")
    with open(path, "w") as f:
        json.dump(rec, f)
    falls = sum(e["fell"] for e in res)
    return f"{tag} s{wi}: falls {falls}/{len(res)} xy {np.nanmean([e['xy_err'] for e in res]):.3f} " \
           f"({time.time() - t0:.0f} s) -> {path}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="float,q8,q8+s16,int")
    ap.add_argument("--walkers", default="0,1,2")
    ap.add_argument("--M", type=int, default=3)
    ap.add_argument("--FZ", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "archive", "F5_walker_fpga", "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(arm, int(w), a.M, a.FZ, a.out) for w in a.walkers.split(",") for arm in a.arms.split(",")]
    with ProcessPoolExecutor(a.workers) as ex:
        for msg in ex.map(job, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
