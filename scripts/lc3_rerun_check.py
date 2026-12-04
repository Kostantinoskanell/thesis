"""L-C3 determinism check: re-run a sample of logged L-C3 evaluation rows (all 5 confirmatory arms + the exploratory
arms; nets 0-2; the first --per-net seeds, which include trajectory rows) and compare every field except wall_s.

Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/lc3_rerun_check.py --per-net 3 --out archive/LC3_speed_tracking/determinism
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

from lc3_core import D3, run_episode3, run_raw, task_gc  # noqa: E402

X_CKPT = {"x_s2a": os.path.join(ROOT, "assets/lc3/s2a_ppo_w2/lc3_ppo_w2_s{k}.pt"),
          "x_s1": os.path.join(ROOT, "assets/lc3/s1_gain/lc3_gain_s{k}.pt")}


def job(arm, net, seed, keep):
    if arm in X_CKPT:
        return task_gc(run_raw, "c_snn", net, seed, X_CKPT[arm], 1.0, keep, None, arm)
    return task_gc(run_episode3, arm, net, seed, keep_traj=keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-net", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    refs = []
    for f in ("episodes.jsonl", "episodes_exploratory.jsonl"):
        for line in open(os.path.join(D3, "results", f)):
            r = json.loads(line)
            if r["seed"] - 93000 - 1000 * r["net"] < a.per_net:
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
