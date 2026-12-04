"""S4b (archive/S4b_gate_heldout) -- held-out-shift test of the S4' homeostatic gate (D30).

Additive: the episode loop is scripts/p2_runner.run_task (imported, unchanged). Arms, units and
shifts come from archive/S4b_gate_heldout/preregistration.json (sha256-locked); the gate
parameters must equal archive/S4_homeostatic_gate/gate_choice.json (sha256-checked, no retuning).

  python scripts/s4b_runner.py --exp bitcheck --workers 1          # S4' unit, must be 30/30 identical
  python scripts/s4b_runner.py --exp actuator_asym,torque_loss,payload,terrain,lidar_stale --workers 8
Output: archive/S4b_gate_heldout/runs/<exp>/episodes_<exp>.csv (+ run_<exp>.json, weightlog/).
Resumable (re-issue the same command).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import platform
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

from p2_runner import FIELDS, run_task  # noqa: E402

OUT = ROOT / "archive" / "S4b_gate_heldout"
PREREG = OUT / "preregistration.json"
PREREG_SHA = OUT / "preregistration.sha256"
GATE_CHOICE = ROOT / "archive" / "S4_homeostatic_gate" / "gate_choice.json"
GATE_CHOICE_SHA = "8974246d9ad4ca1d62c567fba0eb21e92f29ec66ab3952f1136d984892d8af57"
NETS = (0, 1, 2)
SEEDS = list(range(9200, 9220))
ONSET_S = 3.0
EPS = 30
GATE = "ThreshAdapt gated SNNv2"


def prereg() -> dict:
    h = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    want = PREREG_SHA.read_text().split()[0]
    if h != want:
        raise SystemExit(f"preregistration.json changed! sha256 {h} != recorded {want}")
    g = hashlib.sha256(GATE_CHOICE.read_bytes()).hexdigest()
    if g != GATE_CHOICE_SHA:
        raise SystemExit(f"gate_choice.json changed! sha256 {g}")
    pr = json.loads(PREREG.read_text())
    gc = json.loads(GATE_CHOICE.read_text())
    if pr["arms"][GATE] != gc["params"]:
        raise SystemExit("gate parameters differ from gate_choice.json")
    return pr


def experiment(name: str) -> dict:
    from p3_runner import spec_of
    pr = prereg()
    arms = pr["arms"]
    if name == "bitcheck":
        from p2_shifts import R4_CHOSEN
        return {"units": [(0, 8000, spec_of("steer_bias", R4_CHOSEN["steer_bias"]))],
                "arms": {GATE: arms[GATE]}, "eps": EPS}
    shifts = {**pr["shifts"]["primary"], **pr["shifts"]["secondary"]}
    if name not in shifts:
        raise SystemExit(f"unknown experiment {name}")
    sh = shifts[name]
    units = [(n, s, spec_of(name, sh["severity"], ONSET_S, sh["params"])) for s in SEEDS for n in NETS]
    return {"units": units, "arms": arms, "eps": EPS}


def _task(exp, name, net, seed, spec, n_eps, params, wlog_dir):
    t0 = time.time()
    rows = run_task(name, net, seed, spec, n_eps, params, True, wlog_dir)
    return exp, name, net, seed, rows, time.time() - t0


def done_tasks(csv_path: Path, n_eps: int) -> set:
    if not csv_path.exists():
        return set()
    per = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            k = (r["controller"], int(r["net"]), int(r["seed"]))
            per[k] = per.get(k, 0) + 1
    return {k for k, n in per.items() if n >= n_eps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    if args.workers > 8:
        raise SystemExit("at most 8 workers")
    import mujoco
    env_meta = {"mujoco": mujoco.__version__, "python": platform.python_version(),
                "platform": platform.platform(), "host": platform.node(),
                "prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest()}
    tasks, files, wdirs = [], {}, {}
    for exp in args.exp.split(","):
        ex = experiment(exp)
        arms = ex["arms"]
        od = OUT / ("bitcheck" if exp == "bitcheck" else "runs") / exp
        od.mkdir(parents=True, exist_ok=True)
        csv_path = od / f"episodes_{exp}.csv"
        files[exp], wdirs[exp] = csv_path, od / "weightlog"
        if not csv_path.exists():
            with open(csv_path, "w", newline="") as f:
                csv.DictWriter(f, FIELDS).writeheader()
        done = done_tasks(csv_path, ex["eps"])
        meta_p = od / f"run_{exp}.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {"experiment": exp, "eps": ex["eps"],
                                                                       "arms": arms, "launches": []}
        meta["units"] = [[n, s, sp["shift"], sp["severity"], sp["onset_s"]] for n, s, sp in ex["units"]]
        meta["launches"].append({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **env_meta})
        meta_p.write_text(json.dumps(meta, indent=1))
        # seed-major order so that complete (all-arm) units accumulate early
        todo = [(exp, a, n, s, sp, ex["eps"]) for n, s, sp in ex["units"] for a in arms if (a, n, s) not in done]
        print(f"{exp}: {len(ex['units'])} units x {len(arms)} arms, {len(done)} tasks done, {len(todo)} to run",
              flush=True)
        tasks += [(t, arms[t[1]]) for t in todo]
    if args.dry or not tasks:
        return
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_task, exp, a, n, s, sp, eps, p, str(wdirs[exp]))
                for (exp, a, n, s, sp, eps), p in tasks]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            exp, a, n, s, rows, dt = f.result()
            with open(files[exp], "a", newline="") as fh:
                csv.DictWriter(fh, FIELDS).writerows(rows)
            el = time.time() - t0
            print(f"  [{i + 1}/{len(tasks)}] {exp} | {a} net{n} seed{s}: "
                  f"{np.mean([r['reached'] for r in rows]):.2f} ({dt / 60:.1f} min)  elapsed {el / 60:.1f} min, "
                  f"eta {el / (i + 1) * (len(tasks) - i - 1) / 60:.0f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
