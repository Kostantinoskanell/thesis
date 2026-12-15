"""L-C5 resumable runner. Unit = (arm, net, block of 25 consecutive env seeds); one JSONL file per finished unit in
<out>/units/, written to a .part file and renamed only when all 25 episodes are done (a killed worker or a laptop
sleep loses at most the unfinished units, which are simply re-run: every episode is self-contained and
deterministic). Seeds: net k uses BASE + 1000 k + i (L-C scheme), block b = seeds i in [25 b, 25 b + 25).

  python scripts/lc5_run.py --arms a_kin,b_l9,c_sstar --nets 0,1,2 --blocks 0-11 --workers 6 \
      --out archive/LC5_terrain_walker_stack/results
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "src"))

BASE, BLOCK = 170000, 25


def unit_path(out, arm, net, b):
    return os.path.join(out, "units", f"{arm}_n{net}_b{b:02d}.jsonl")


def run_unit(job):
    import lc5_core as L
    arm, net, b, out, base = job
    p = unit_path(out, arm, net, b)
    t0 = time.time()
    rows = []
    for i in range(BLOCK * b, BLOCK * (b + 1)):
        seed = base + 1000 * net + i
        r = L.run_episode(arm, net, seed)
        r["block"] = b
        rows.append(r)
        gc.collect()
    tmp = p + ".part"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, p)
    try:
        import psutil
        rss = psutil.Process().memory_info().rss / 2**20
    except Exception:
        rss = -1
    return arm, net, b, time.time() - t0, sum(r["reached"] for r in rows), rss


def parse_blocks(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True)
    ap.add_argument("--nets", default="0,1,2")
    ap.add_argument("--blocks", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", type=int, default=BASE)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "units"), exist_ok=True)
    nets = [int(n) for n in a.nets.split(",")]
    blocks = parse_blocks(a.blocks)
    jobs = []
    # block-major order: every arm advances together, so a stopped run leaves complete paired blocks
    for b in blocks:
        for net in nets:
            for arm in a.arms.split(","):
                if not os.path.exists(unit_path(a.out, arm, net, b)):
                    jobs.append((arm, net, b, a.out, a.base))
    print(f"[lc5_run] {len(jobs)} units to run ({BLOCK} episodes each), {a.workers} workers", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for k, (arm, net, b, dt, nsucc, rss) in enumerate(pool.imap_unordered(run_unit, jobs), 1):
            print(f"[lc5_run] {time.strftime('%H:%M:%S')} {k}/{len(jobs)} {arm} n{net} b{b:02d}: {nsucc}/{BLOCK} reached, "
                  f"{dt:.0f} s, rss {rss:.0f} MB, elapsed {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
