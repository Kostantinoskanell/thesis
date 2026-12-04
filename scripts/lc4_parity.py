"""L-C4 parity: re-run archived L-C3 rows (arms b, c, e, g; env seeds 93000+) and L-C rows (b, c; 14000+) through
scripts/lc4_core.py WITH the turn recorder and compare every archived field except wall_s (the recorder's extra
turn_* fields are new and ignored). Proves the recorder does not change the episode.

Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/lc4_parity.py --per-net 3 --out archive/LC4_turn_tracking/parity
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

from lc4_core import run_episode4, task_gc  # noqa: E402


def job(arm, net, seed, keep):
    return task_gc(run_episode4, arm, net, seed, keep_traj=keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-net", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    refs = []
    src3 = os.path.join(ROOT, "archive", "LC3_speed_tracking", "results", "episodes.jsonl.gz")
    for line in gzip.open(src3, "rt"):
        r = json.loads(line)
        if r["arm"] in ("b_teacher", "c_snn", "e_lc2", "g_tslow") and r["seed"] - 93000 - 1000 * r["net"] < a.per_net:
            r["_src"] = "LC3"; refs.append(r)
    for line in open(os.path.join(ROOT, "archive", "LC_full_stack", "results", "episodes.jsonl")):
        r = json.loads(line)
        if r["arm"] in ("b_teacher", "c_snn") and r["seed"] - 14000 - 1000 * r["net"] < 2:
            r["_src"] = "LC"; refs.append(r)
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, [r["arm"] for r in refs], [r["net"] for r in refs], [r["seed"] for r in refs],
                          ["traj" in r for r in refs]))
    out, same = [], 0
    for ref, row in zip(refs, res):
        row = json.loads(json.dumps(row))
        keys = set(ref) - {"wall_s", "_src"}
        d = sorted(k for k in keys if row.get(k) != ref.get(k))
        same += not d
        out.append({"src": ref["_src"], "arm": ref["arm"], "net": ref["net"], "seed": ref["seed"], "differing": d,
                    "turn_ticks": row["turn_ticks"]})
    os.makedirs(a.out, exist_ok=True)
    json.dump({"compared": len(out), "identical_except_wall_s": same, "rows": out},
              open(os.path.join(a.out, "parity.json"), "w"), indent=1)
    print(f"parity: {same}/{len(out)} identical on all archived fields except wall_s")


if __name__ == "__main__":
    main()
