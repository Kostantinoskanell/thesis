"""L-C runner: arms x nets x env seeds in a process pool -> one JSON line per episode (resumable).

Seeds: net k uses env seeds base + 1000 k + i, i in [0, n). Pre-registered evaluation: base 12000,
n 400 (archive/LC_full_stack/preregistration.json). Pilot: base 11900, small n (never analysed as data).

Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/lc_run.py --base 12000 --n 400 --workers 8 \
        --out archive/LC_full_stack/results/episodes.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

from lc_core import ARMS, run_episode  # noqa: E402

N_TRAJ = 5          # keep decision-rate trajectories + layout for the first N_TRAJ seeds of each net


def task(arm, net, seed, keep):
    return run_episode(arm, net, seed, keep_traj=keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--nets", default="0,1,2")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.workers > 8:
        raise SystemExit("at most 8 workers on PC 2 for this track")
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add((r["arm"], r["net"], r["seed"]))
    nets = [int(x) for x in a.nets.split(",")]
    tasks = [(arm, n, a.base + 1000 * n + i, i < N_TRAJ) for n in nets for i in range(a.n)
             for arm in a.arms.split(",") if (arm, n, a.base + 1000 * n + i) not in done]
    print(f"{len(tasks)} episodes to run ({len(done)} already in {a.out})", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "a") as fh:
        futs = [ex.submit(task, *t) for t in tasks]
        for i, fu in enumerate(as_completed(futs)):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if (i + 1) % 100 == 0 or i + 1 == len(tasks):
                print(f"[{i + 1}/{len(tasks)}] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
