"""I3 stage 1 (c1 + c2): CMA-ES search of the privileged hand-designed cross-leg posture / command shift.

Search space (9-d, CROSS_KEYS in deadleg_core): CoM shift away from the faulty side / end, per-role leg shortening
(contra / ipsi / diagonal), stance width, faulty-leg extend-or-tuck, a yaw command bias away from the faulty side and
a speed-command scale. True fault (privileged) sizes everything; Oracle Pathway A is always on.

Tuning seeds only: 78000-78001 (2 blocks x 16 commands x 3 walkers = 96 episodes, 600 steps) for the search;
the top candidates are re-scored on 78000-78003 at 1000 steps; the winner per fault is written to
results/specs/c1_best.json (one arm per fault). The confirmation set 78100-78107 is never touched here.

Resumable: CMA state pickled every generation; every evaluated candidate appended to tune_cross.jsonl.
Usage: python scripts/i3_tune_cross.py --targets RL_0.35,RL_0.2,RL_0.1,RL_0,FL_0.35,FL_0 --gens 25 --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from nmc.locomotion.deadleg_cma import CMAES  # noqa: E402
from nmc.locomotion.deadleg_core import CROSS_KEYS, episode_fitness, progress_score, run_cell  # noqa: E402

ARCH = ROOT / "archive/I3_dead_leg"
OUT = ARCH / "results/tune_cross"
TUNE_SEED = 78000
SCALE = {"lat": 0.3, "fa": 0.3, "sh_contra": 0.3, "sh_ipsi": 0.3, "sh_diag": 0.3, "width": 0.3, "weak": 0.4,
         "wz_bias": 0.5, "vscale": 0.3}


def x_to_params(x) -> dict:
    p = {k: float(SCALE[k] * x[i]) for i, k in enumerate(CROSS_KEYS)}
    p["vscale"] = float(np.clip(1.0 - p["vscale"], 0.2, 1.2))    # x = 0 -> no speed change
    return p


def spec_of(x) -> dict:
    return {"kind": "cross", "pathA": "oracle", "params": x_to_params(x)}


def _eval(task):
    spec, fault, ws, s0, nb, T, mode = task
    rows = run_cell(spec, fault, ws, s0, nb, T, arm="tune", light=True)
    if mode == "walk":
        sc = float(np.mean([progress_score(r)[1] for r in rows]))
    else:
        sc = float(np.mean([r["success_up"] for r in rows]))
    return episode_fitness(rows, T, mode), sc, len(rows)


def heartbeat(msg):
    with open(ARCH / "logs/heartbeat.json", "w") as f:
        json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "msg": msg, "pid": os.getpid()}, f)


MODE = "succ"


def score(ex, specs_faults, s0, nb, T):
    """specs_faults: list of (spec, fault) -> list of (fitness, success_up) pooled over walkers 0-2 and blocks."""
    tasks, idx = [], []
    for j, (spec, fault) in enumerate(specs_faults):
        for ws in (0, 1, 2):
            for b in range(nb):
                tasks.append((spec, fault, ws, s0 + b, 1, T, MODE)); idx.append(j)
    res = list(ex.map(_eval, tasks, chunksize=1))
    out = []
    for j in range(len(specs_faults)):
        rr = [r for r, i in zip(res, idx) if i == j]
        n = sum(r[2] for r in rr)
        out.append((sum(r[0] * r[2] for r in rr) / n, sum(r[1] * r[2] for r in rr) / n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="RL_0.35,RL_0.2,RL_0.1,RL_0,FL_0.35,FL_0")
    ap.add_argument("--gens", type=int, default=25)
    ap.add_argument("--popsize", type=int, default=10)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--select-only", action="store_true")
    ap.add_argument("--fitness", default="succ", choices=["succ", "walk"])
    ap.add_argument("--tag", default="", help="'' -> tune_cross/ + Cross-c1; 'w' -> tune_cross_w/ + Cross-c1w")
    ap.add_argument("--warm", default="", help="spec json whose per-fault params give the CMA start point")
    ap.add_argument("--sigma0", type=float, default=0.6)
    a = ap.parse_args()
    global MODE, OUT
    MODE = a.fitness
    OUT = ARCH / f"results/tune_cross{('_' + a.tag) if a.tag else ''}"
    warm = {}
    if a.warm:
        for _, sp in json.load(open(a.warm)).items():
            p = sp["params"]
            x = np.array([p[k] / SCALE[k] for k in CROSS_KEYS])
            x[CROSS_KEYS.index("vscale")] = (1.0 - p["vscale"]) / SCALE["vscale"]
            warm[sp["_faults"][0]] = x
    OUT.mkdir(parents=True, exist_ok=True)
    (ARCH / "results/specs").mkdir(parents=True, exist_ok=True)
    targets = a.targets.split(",")
    st_path = OUT / "state.pkl"
    if st_path.exists():
        state = pickle.load(open(st_path, "rb"))
        print(f"resumed: gens done {[state[t].gen for t in targets if t in state]}", flush=True)
    else:
        state = {}
    for k, t in enumerate(targets):
        if t not in state:
            state[t] = CMAES(warm.get(t, np.zeros(len(CROSS_KEYS))), a.sigma0, popsize=a.popsize, seed=1000 + k)
    from concurrent.futures import ProcessPoolExecutor
    log = open(OUT / "tune_cross.jsonl", "a")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        while not a.select_only and min(state[t].gen for t in targets) < a.gens:
            t0 = time.time()
            active = [t for t in targets if state[t].gen < a.gens]
            asked = {t: state[t].ask() for t in active}
            # candidate 0 of generation 0 is replaced by the mean (x = 0: Oracle-A alone) as a reference
            jobs = [(spec_of(x), t) for t in active for x in asked[t]]
            sc = score(ex, jobs, TUNE_SEED, 2, a.steps)
            k = 0
            for t in active:
                fs = np.array([s[0] for s in sc[k:k + len(asked[t])]])
                for x, s in zip(asked[t], sc[k:k + len(asked[t])]):
                    log.write(json.dumps({"target": t, "gen": state[t].gen, "x": [round(v, 5) for v in x],
                                          "fit": round(s[0], 5), "succ_up": round(s[1], 4)}) + "\n")
                k += len(asked[t])
                state[t].tell(asked[t], fs)
                print(f"{t} gen {state[t].gen}: best {fs.max():.3f} mean {fs.mean():.3f} "
                      f"succ_up(max) {max(s[1] for s in sc[k - len(asked[t]):k]):.3f} "
                      f"sigma {state[t].sigma:.3f} best_ever {state[t].best_f:.3f}", flush=True)
            log.flush()
            pickle.dump(state, open(st_path.with_suffix(".tmp"), "wb"))
            os.replace(st_path.with_suffix(".tmp"), st_path)
            heartbeat(f"i3_tune_cross gen {min(state[t].gen for t in targets)}/{a.gens} ({time.time() - t0:.0f}s/gen)")
        # ---- selection on 78000-78003, 1000 steps: CMA mean, best-ever and the top-3 logged candidates per target
        rows = [json.loads(l) for l in open(OUT / "tune_cross.jsonl")]
        cands = []
        for t in targets:
            rt = sorted([r for r in rows if r["target"] == t], key=lambda r: -r["fit"])[:3]
            xs = [state[t].x, state[t].best_x] + [np.array(r["x"]) for r in rt] + [np.zeros(len(CROSS_KEYS))]
            if t in warm:
                xs.append(warm[t])
            for j, x in enumerate(xs):
                cands.append((t, j, x))
        print(f"selection: {len(cands)} candidates on 78000-78003 x 1000 steps", flush=True)
        sc = score(ex, [(spec_of(x), t) for t, j, x in cands], TUNE_SEED, 4, 1000)
    sel, best = [], {}
    for (t, j, x), s in zip(cands, sc):
        sel.append({"target": t, "cand": j, "x": [float(v) for v in x], "params": x_to_params(x),
                    "fit": s[0], "succ_up": s[1]})
        key = (s[1], s[0])
        if t not in best or key > best[t][0]:
            best[t] = (key, x, j)
    json.dump(sel, open(OUT / "selection.json", "w"), indent=1)
    specs = {}
    for t, (key, x, j) in best.items():
        sp = spec_of(x)
        sp["_faults"] = [t]
        specs[f"Cross-c1{a.tag}@{t}"] = sp
        print(f"chosen {t}: cand {j} score({MODE}) {key[0]:.3f} fit {key[1]:.3f} params {x_to_params(x)}", flush=True)
    json.dump(specs, open(ARCH / f"results/specs/c1{a.tag}_best.json", "w"), indent=1)


if __name__ == "__main__":
    main()
