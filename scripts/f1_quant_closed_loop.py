"""F1 -- closed-loop success of the integer SNN v2 golden model (int8 / int6 / int4) vs float.

Additive companion of scripts/quant_check.py (old nets, fake-quantised weights only) and
scripts/p2_runner.py (same paired design, same CSV columns, same env registry): the
quantised arms run the BIT-EXACT integer model of src/nmc/fpga/fixed_point.py (integer
weights, inputs, membranes, thresholds, sigma-delta encoder) -- i.e. what the FPGA core
computes -- not a fake-quantised float net. The float reference arm is the frozen
SNNv2Controller ("Frozen SNNv2"), run here on the same machine / MuJoCo build so the pairing
is valid (never paired with archived rows from another PC).

Units = net (0,1,2) x evaluation seed (7000+), 30 episodes, env seed = seed*100 + ep,
shift = sensor dropout 0.20 (P1 / P2 fault: beams 8-13 dead from 0.5 s). Resumable per
(controller, net, seed).

Run (repo root):
  OMP_NUM_THREADS=1 python scripts/f1_quant_closed_loop.py --seeds 10 --workers 2
Analysis (P1 statistics: paired t + Holm, Wilcoxon, bootstrap CI, TOST +-5, MDE):
  python scripts/p2_analysis.py --csv archive/F1_fixed_point/episodes_sensor_0.2_quant.csv
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

OUT = ROOT / "archive" / "F1_fixed_point"
FIELDS = ["controller", "net", "seed", "ep", "reached", "collision", "collision_kind", "fell", "steps",
          "shift", "severity", "onset_s", "shift_params", "layout", "env_seed"]
# controller name -> integer preset (None = float reference). Fixed BEFORE any closed-loop run.
ARMS = {"Frozen SNNv2": None, "FxP int8 SNNv2": "int8", "FxP int6 SNNv2": "int6",
        "FxP int4 SNNv2": "int4"}


def build(name, net, seed):
    from nmc.controllers.snn_v2 import SNNv2Controller, snn_v2_path
    from nmc.fpga.fixed_point import FxpSNNv2Controller
    if ARMS[name] is None:
        return SNNv2Controller(snn_v2_path(net), seed=seed)
    return FxpSNNv2Controller(snn_v2_path(net), ARMS[name], seed=seed)


def run_task(name, net, seed, shift, severity, onset, n_eps):
    import torch
    torch.set_num_threads(1)
    from p2_shifts import make_env_cfg, make_env
    env = make_env(shift, make_env_cfg(shift, severity, onset))
    ctrl = build(name, net, seed)
    rows = []
    for ep in range(n_eps):
        es = seed * 100 + ep
        obs, _ = env.reset(seed=es)
        ctrl.reset_episode()
        steps, coll, kind = 0, False, ""
        while True:
            a = ctrl.act(obs)
            nobs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, nobs, term or trunc)
            obs = nobs
            steps += 1
            if info.get("collision"):
                coll, kind = True, info.get("collision_kind") or ""
            if term or trunc:
                break
        rows.append({"controller": name, "net": net, "seed": seed, "ep": ep,
                     "reached": int(info["reached"]), "collision": int(coll), "collision_kind": kind,
                     "fell": int(info.get("fell", False)), "steps": steps, "shift": shift,
                     "severity": severity, "onset_s": onset, "shift_params": "", "layout": "random",
                     "env_seed": es})
    env.close()
    return rows


def main():
    import mujoco
    ap = argparse.ArgumentParser()
    ap.add_argument("--shift", default="sensor")
    ap.add_argument("--severity", type=float, default=0.20)
    ap.add_argument("--onset", type=float, default=0.5)
    ap.add_argument("--nets", default="0,1,2")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=7000)
    ap.add_argument("--eps", type=int, default=30)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--controllers", default=",".join(ARMS))
    ap.add_argument("--tag", default="_quant")
    args = ap.parse_args()
    ctrls = args.controllers.split(",")
    for c in ctrls:
        if c not in ARMS:
            raise SystemExit(f"unknown arm {c!r}")
    nets = [int(x) for x in args.nets.split(",")]
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"{args.shift}_{args.severity:g}{args.tag}"
    out_csv = OUT / f"episodes_{stem}.csv"
    done = set()
    if out_csv.exists():
        per = {}
        with open(out_csv, newline="") as f:
            for r in csv.DictReader(f):
                k = (r["controller"], int(r["net"]), int(r["seed"]))
                per[k] = per.get(k, 0) + 1
        done = {k for k, n in per.items() if n >= args.eps}
    else:
        with open(out_csv, "w", newline="") as f:
            csv.DictWriter(f, FIELDS).writeheader()
    run_json = OUT / f"run_{stem}.json"
    info = json.loads(run_json.read_text()) if run_json.exists() else {}
    if info.get("mujoco") and info["mujoco"] != mujoco.__version__:
        raise SystemExit(f"{out_csv} was started with MuJoCo {info['mujoco']}, now {mujoco.__version__}: "
                         "do not mix builds in one paired CSV")
    run_json.write_text(json.dumps({"shift": args.shift, "severity": args.severity, "onset_s": args.onset,
                                    "arms": {c: ARMS[c] for c in ctrls}, "nets": nets,
                                    "seeds": [seeds[0], seeds[-1]], "eps": args.eps,
                                    "mujoco": mujoco.__version__, "numpy": np.__version__}, indent=1))
    tasks = [(c, n, s) for s in seeds for n in nets for c in ctrls if (c, n, s) not in done]
    print(f"{out_csv.name}: {len(done)} done, {len(tasks)} to run, MuJoCo {mujoco.__version__}", flush=True)
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_task, c, n, s, args.shift, args.severity, args.onset, args.eps): (c, n, s)
                for c, n, s in tasks}
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            rows = f.result()
            with open(out_csv, "a", newline="") as fh:
                w = csv.DictWriter(fh, FIELDS)
                w.writerows(rows)
            c, n, s = futs[f]
            el = time.time() - t0
            print(f"  [{i + 1}/{len(tasks)}] {c} net{n} seed{s}: {np.mean([r['reached'] for r in rows]):.2f}  "
                  f"elapsed {el / 60:.1f} min, eta {el / (i + 1) * (len(tasks) - i - 1) / 60:.1f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
