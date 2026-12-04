"""L-C4 full-stack runner (with the in-stack turn recorder, scripts/lc4_core.py): (arm or spec) x nets x env seeds -> one JSON line per episode (resumable).

Same task layout as scripts/lc_run.py / lc2_run.py: net k uses env seeds base + 1000 k + i, i < n; decision-rate
trajectories kept for i < 5. gc.collect() after every episode in the worker (D33 leak). Max 3 workers (L-C4 budget).

Two ways to name what runs:
  --arms b_teacher,c_snn,...    evaluation arms of scripts/lc4_core.py (y_lc4 reads archive/LC4_turn_tracking/choice.json)
  --spec LABEL=BASE,CKPT,SCALE  ad-hoc arm (calibration / screening): BASE in {b_teacher, c_snn}, CKPT a checkpoint
                                pattern with {k} (or '-' for the teacher), SCALE the forward-command scale
                                (repeatable)

Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/lc4_run.py --base 103000 --n 1000 --workers 3 \
        --arms b_teacher,c_snn,e_lc2,y_lc4,g_tslow --out archive/LC4_turn_tracking/results/episodes.jsonl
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

from lc4_core import ARMS4, run_episode4, run_raw4, task_gc  # noqa: E402

N_TRAJ = 5
MAX_WORKERS = 3


def parse_spec(s: str):
    label, rest = s.split("=", 1)
    base, ckpt, scale = rest.split(",")
    if base not in ("b_teacher", "c_snn"):
        raise SystemExit(f"bad spec base {base}")
    ckpt = None if ckpt == "-" else (ckpt if os.path.isabs(ckpt) else os.path.join(ROOT, ckpt))
    return label, dict(base=base, walker_ckpt=ckpt, cmd_scale=float(scale))


def task(kind, arm, net, seed, keep, spec):
    if kind == "arm":
        return task_gc(run_episode4, arm, net, seed, keep_traj=keep)
    return task_gc(run_raw4, spec["base"], net, seed, spec["walker_ckpt"], spec["cmd_scale"], keep, None, arm)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--offset", type=int, default=0, help="first i (seeds base + 1000k + offset + i)")
    ap.add_argument("--nets", default="0,1,2")
    ap.add_argument("--arms", default="")
    ap.add_argument("--spec", action="append", default=[])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--no-traj", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.workers > MAX_WORKERS:
        raise SystemExit(f"at most {MAX_WORKERS} workers for L-C4")
    jobs = []
    for arm in [x for x in a.arms.split(",") if x]:
        if arm not in ARMS4:
            raise SystemExit(f"unknown arm {arm}")
        jobs.append(("arm", arm, None))
    for s in a.spec:
        lab, sp = parse_spec(s)
        jobs.append(("spec", lab, sp))
    if not jobs:
        raise SystemExit("nothing to run")
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add((r["arm"], r["net"], r["seed"]))
    nets = [int(x) for x in a.nets.split(",")]
    tasks = [(kind, lab, n, a.base + 1000 * n + a.offset + i, (i < N_TRAJ) and not a.no_traj, sp)
             for n in nets for i in range(a.n) for kind, lab, sp in jobs
             if (lab, n, a.base + 1000 * n + a.offset + i) not in done]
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
