"""I3 stage 1 (c3): privileged residual MLP on top of the frozen walker (+ optional per-fault c1 base), trained with
sep-CMA-ES on CPU. The residual sees the walker's normalised 48-d observation and the TRUE per-leg severity (1 - g)
and adds max_off * tanh(MLP) to all 12 joint targets (action units).

Training seeds 78200-78899 (one block per generation, rotating), validation of the CMA mean every `--val-every`
generations on 78900-78901 (1000 steps, all target faults, 3 walkers). The checkpoint with the best validation
success_up (then fitness) is exported to results/specs/c3_<name>.json (one arm per target fault).
The confirmation set 78100-78107 is never touched here. Resumable (state pickled every generation).

Usage: python scripts/i3_train_resid.py --name RL --targets RL_0.35,RL_0.2,RL_0.1,RL_0 --base c1 --gens 150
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
from nmc.locomotion.deadleg_core import ResidualMLP, episode_fitness, progress_score, run_cell  # noqa: E402

ARCH = ROOT / "archive/I3_dead_leg"
TRAIN_SEED0, N_TRAIN_SEEDS, VAL_SEED = 78200, 700, 78900


def _eval(task):
    spec, fault, ws, s0, nb, T, mode = task
    rows = run_cell(spec, fault, ws, s0, nb, T, arm="train", light=True)
    sc = (np.mean([progress_score(r)[1] for r in rows]) if mode == "walk"
          else np.mean([r["success_up"] for r in rows]))
    return episode_fitness(rows, T, mode), float(sc), len(rows)


def make_spec(theta, a, base):
    return {"kind": "resid", "theta": [float(v) for v in theta], "hidden": a.hidden, "max_off": a.max_off,
            "base": base}


MODE = "succ"


def score(ex, specs, faults, s0, nb, T):
    tasks, idx = [], []
    for j, sp in enumerate(specs):
        for f in faults:
            for ws in (0, 1, 2):
                tasks.append((sp, f, ws, s0, nb, T, MODE)); idx.append(j)
    res = list(ex.map(_eval, tasks, chunksize=1))
    out = []
    for j in range(len(specs)):
        rr = [r for r, i in zip(res, idx) if i == j]
        n = sum(r[2] for r in rr)
        out.append((sum(r[0] * r[2] for r in rr) / n, sum(r[1] * r[2] for r in rr) / n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="RL")
    ap.add_argument("--targets", default="RL_0.35,RL_0.2,RL_0.1,RL_0")
    ap.add_argument("--base", default="c1", choices=["c1", "c1w", "none", "oracleA"])
    ap.add_argument("--fitness", default="succ", choices=["succ", "walk"])
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--max-off", type=float, default=0.6)
    ap.add_argument("--gens", type=int, default=150)
    ap.add_argument("--popsize", type=int, default=24)
    ap.add_argument("--sigma0", type=float, default=0.15)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--faults-per-gen", type=int, default=2)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    global MODE
    MODE = a.fitness
    out = ARCH / f"results/resid_{a.name}"
    out.mkdir(parents=True, exist_ok=True)
    targets = a.targets.split(",")
    if a.base in ("c1", "c1w"):
        c1 = json.load(open(ARCH / f"results/specs/{a.base}_best.json"))
        by = {}
        for arm, sp in c1.items():
            f = sp["_faults"][0]
            by[f] = {k: v for k, v in sp.items() if k != "_faults"}
        base = {"by_fault": {f: by.get(f) for f in targets}}
    elif a.base == "oracleA":
        base = {"by_fault": {f: {"kind": "cross", "pathA": "oracle", "params": {}} for f in targets}}
    else:
        base = None
    net = ResidualMLP(a.hidden, a.max_off)
    st_path = out / "state.pkl"
    if st_path.exists():
        st = pickle.load(open(st_path, "rb"))
        print(f"resumed at gen {st['es'].gen}", flush=True)
    else:
        rng = np.random.default_rng(4242)
        x0 = np.zeros(net.n_params)
        x0[: net.IN * a.hidden] = rng.standard_normal(net.IN * a.hidden) / np.sqrt(net.IN)   # W1 random, W2 = 0
        st = {"es": CMAES(x0, a.sigma0, popsize=a.popsize, seed=4243, diagonal=True), "val": [], "best": None,
              "args": vars(a)}
    es = st["es"]
    from concurrent.futures import ProcessPoolExecutor
    log = open(out / "train.jsonl", "a")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        if es.gen == 0 and not st["val"]:
            v = score(ex, [make_spec(es.x, a, base)], targets, VAL_SEED, 2, 1000)[0]
            st["val"].append({"gen": 0, "fit": v[0], "succ_up": v[1]})
            st["best"] = {"gen": 0, "fit": v[0], "succ_up": v[1], "theta": es.x.copy()}
            print(f"val gen 0 (= base): succ_up {v[1]:.3f} fit {v[0]:.3f}", flush=True)
        while es.gen < a.gens:
            t0 = time.time()
            g = es.gen
            s0 = TRAIN_SEED0 + (g % N_TRAIN_SEEDS)
            k = a.faults_per_gen
            faults = [targets[(g * k + j) % len(targets)] for j in range(k)]
            X = es.ask()
            sc = score(ex, [make_spec(x, a, base) for x in X], faults, s0, 1, a.steps)
            f = np.array([s[0] for s in sc])
            es.tell(X, f)
            log.write(json.dumps({"gen": g, "faults": faults, "seed": s0, "fit_max": float(f.max()),
                                  "fit_mean": float(f.mean()), "succ_up_max": max(s[1] for s in sc),
                                  "sigma": es.sigma, "wall_s": round(time.time() - t0, 1)}) + "\n")
            log.flush()
            print(f"gen {es.gen} {faults} seed {s0}: fit max {f.max():.3f} mean {f.mean():.3f} "
                  f"succ_up max {max(s[1] for s in sc):.3f} sigma {es.sigma:.4f} ({time.time() - t0:.0f}s)",
                  flush=True)
            if es.gen % a.val_every == 0 or es.gen == a.gens:
                v = score(ex, [make_spec(es.x, a, base)], targets, VAL_SEED, 2, 1000)[0]
                st["val"].append({"gen": es.gen, "fit": v[0], "succ_up": v[1]})
                if (v[1], v[0]) > (st["best"]["succ_up"], st["best"]["fit"]):
                    st["best"] = {"gen": es.gen, "fit": v[0], "succ_up": v[1], "theta": es.x.copy()}
                print(f"val gen {es.gen}: succ_up {v[1]:.3f} fit {v[0]:.3f} (best gen {st['best']['gen']} "
                      f"{st['best']['succ_up']:.3f})", flush=True)
                np.save(out / f"theta_gen{es.gen:04d}.npy", es.x)
            pickle.dump(st, open(st_path.with_suffix(".tmp"), "wb"))
            os.replace(st_path.with_suffix(".tmp"), st_path)
            with open(ARCH / "logs/heartbeat.json", "w") as fh:
                json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid(),
                           "msg": f"i3_train_resid {a.name} gen {es.gen}/{a.gens}"}, fh)
    b = st["best"]
    specs = {}
    for f in targets:
        sp = make_spec(b["theta"], a, base)
        sp["_faults"] = [f]
        specs[f"Resid-c3@{f}"] = sp
    (ARCH / "results/specs").mkdir(parents=True, exist_ok=True)
    json.dump(specs, open(ARCH / f"results/specs/c3_{a.name}.json", "w"))
    json.dump({"best_gen": b["gen"], "val_succ_up": b["succ_up"], "val_fit": b["fit"], "val": st["val"],
               "args": st["args"]}, open(out / "summary.json", "w"), indent=1)
    print(f"exported best gen {b['gen']} val succ_up {b['succ_up']:.3f}", flush=True)


if __name__ == "__main__":
    main()
