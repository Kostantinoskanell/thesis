"""L-C4 determinism check: re-run a sample of logged L-C4 evaluation rows (all 5 arms, with the turn recorder
nets 0-2; the first --per-net seeds, which include trajectory rows) and compare every field except wall_s.

Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/lc3_rerun_check.py --per-net 3 --out archive/LC4_turn_tracking/determinism
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

from lc4_core import D4 as D3, run_episode4, task_gc  # noqa: E402

def job(arm, net, seed, keep):
    return task_gc(run_episode4, arm, net, seed, keep_traj=keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-net", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    refs = []
    for f in ("episodes.jsonl",):
        for line in open(os.path.join(D3, "results", f)):
            r = json.loads(line)
            if r["seed"] - 103000 - 1000 * r["net"] < a.per_net:
                refs.append(r)
    refs.sort(key=lambda r: (r["arm"], r["net"], r["seed"]))
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, [r["arm"] for r in refs], [r["net"] for r in refs], [r["seed"] for r in refs],
                          ["traj" in r for r in refs]))
    out, same = [], 0
    for ref, row in zip(refs, res):
        row = json.loads(json.dumps(row))
        d = sorted(k for k in (set(row) | set(ref)) - {"wall_s"} if row.get(k) != ref.get(k))
        same += not d
        out.append({"arm": ref["arm"], "net": ref["net"], "seed": ref["seed"], "traj": "traj" in ref, "differing_fields": d})
    os.makedirs(a.out, exist_ok=True)
    json.dump({"compared": len(out), "identical_except_wall_s": same, "rows": out}, open(os.path.join(a.out, "rerun_check.json"), "w"), indent=1)
    print(f"rerun: {same}/{len(out)} identical except wall_s")


if __name__ == "__main__":
    main()
