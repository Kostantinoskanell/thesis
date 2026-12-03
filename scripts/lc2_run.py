"""L-C2 evaluation runner: arms x nets x env seeds -> one JSON line per episode (resumable).

Same task layout as the hash-locked scripts/lc_run.py (net k uses env seeds base + 1000 k + i, i < n;
decision-rate trajectories kept for i < 5), the L-C2 arm set (scripts/lc2_core.py), and a gc.collect()
after every episode in the worker (lc_core leak, D33). Max 4 workers (L-C2 CPU budget).

Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/lc2_run.py --base 86000 --n 1000 --workers 4 \
        --out archive/LC2_closed_loop_dagger/results/episodes.jsonl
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

from lc2_core import ARMS2, task_gc  # noqa: E402

N_TRAJ = 5


def task(arm, net, seed, keep):
    return task_gc(arm, net, seed, keep_traj=keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--nets", default="0,1,2")
    ap.add_argument("--arms", default=",".join(ARMS2))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.workers > 4:
        raise SystemExit("at most 4 workers for L-C2")
    for arm in a.arms.split(","):
        if arm not in ARMS2:
            raise SystemExit(f"unknown arm {arm}")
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
            if (i + 1) % 200 == 0 or i + 1 == len(tasks):
                print(f"[{i + 1}/{len(tasks)}] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
