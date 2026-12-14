"""I3 stage 1: resumable grid evaluation (controller x fault x walker) on the confirmation set.

Usage:
  python scripts/i3_run.py --arms baseline --out archive/I3_dead_leg/results/confirm.jsonl [--workers 8]
  python scripts/i3_run.py --arms-json archive/I3_dead_leg/results/specs/c1_best.json --out ...confirm.jsonl
Each job = (arm, fault, walker seed): 16 commands x 8 blocks (seeds 78100-78107), 1000 steps.
Rows are appended per finished job; finished jobs are skipped on restart.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from nmc.locomotion.deadleg_core import append_rows, load_rows, run_cell  # noqa: E402

CONFIRM_SEED, CONFIRM_BLOCKS = 78100, 8
ARCH = ROOT / "archive/I3_dead_leg"
GRID_FAULTS = ["none", "RL_0.6", "RL_0.35", "RL_0.2", "RL_0.1", "RL_0", "FL_0.6", "FL_0.35", "FL_0.2", "FL_0.1",
               "FL_0", "RL_0.35+ice0.15", "RL_0+ice0.15"]
BASELINE = {
    "Frozen": {"kind": "frozen"},
    "Heuristic-A": {"kind": "pathA", "mode": "heur", "k_w": 1.5, "k_i": 0.6},
    "Oracle-A": {"kind": "pathA", "mode": "oracle"},
}


def _job(task):
    arm, spec, fault, ws, s0, nb, T = task
    return run_cell(spec, fault, ws, s0, nb, T, arm=arm)


def key_of(task):
    arm, spec, fault, ws, s0, nb, T = task
    return f"{arm}|{fault}|{ws}|{s0}|{nb}|{T}"


def heartbeat(msg: str):
    (ARCH / "logs").mkdir(parents=True, exist_ok=True)
    with open(ARCH / "logs/heartbeat.json", "w") as f:
        json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "msg": msg, "pid": os.getpid()}, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="")
    ap.add_argument("--arms-json", default="")
    ap.add_argument("--faults", default=",".join(GRID_FAULTS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=CONFIRM_SEED)
    ap.add_argument("--blocks", type=int, default=CONFIRM_BLOCKS)
    ap.add_argument("--steps", type=int, default=1000)
    a = ap.parse_args()
    arms = {}
    if a.arms == "baseline":
        arms.update(BASELINE)
    if a.arms_json:
        for p in a.arms_json.split(","):
            arms.update(json.load(open(p)))
    faults = a.faults.split(",")
    tasks = []
    for arm, spec in arms.items():
        flist = spec.get("_faults", faults) if isinstance(spec, dict) else faults
        sp = {k: v for k, v in spec.items() if k != "_faults"}
        for fault in flist:
            for ws in (0, 1, 2):
                tasks.append((arm, sp, fault, ws, a.seed, a.blocks, a.steps))
    done = {r["job_key"] for r in load_rows(a.out)}
    todo = [t for t in tasks if key_of(t) not in done]
    print(f"{len(tasks)} jobs, {len(tasks) - len(todo)} done, {len(todo)} to run, workers {a.workers}", flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_job, t): t for t in todo}
        for k, f in enumerate(as_completed(futs), 1):
            t = futs[f]
            rows = f.result()
            append_rows(a.out, rows, key_of(t))
            su = 100 * np.mean([r["success_up"] for r in rows]); fl = 100 * np.mean([r["fell"] for r in rows])
            msg = (f"[{k}/{len(todo)} {time.time() - t0:.0f}s] {t[0]} {t[2]} w{t[3]} success_up {su:.1f} "
                   f"fell {fl:.1f} ({rows[0]['job_wall_s']}s)")
            print(msg, flush=True)
            heartbeat(f"i3_run {a.out}: {msg}")
    print("done", flush=True)


if __name__ == "__main__":
    main()
