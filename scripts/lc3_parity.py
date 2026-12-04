"""L-C3 parity: re-run archived L-C2 (arms b, c, e; env seeds 86000+) and L-C (arms b, c; 14000+) episodes through
scripts/lc3_core.py and compare every logged field except wall_s (and the L-C3-only field cmd_scale).
Also checks the spec path (run_raw with cmd_scale 1.0 and an explicit checkpoint) against the same rows.

Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/lc3_parity.py --per-net 4 --out archive/LC3_speed_tracking/parity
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

from lc3_core import LC2_CKPT, ORIG_CKPT, run_episode3, run_raw, task_gc  # noqa: E402

IGNORE = {"wall_s", "cmd_scale"}          # + walker_ckpt when the reference row has none (L-C)


def job(kind, arm, net, seed, keep):
    if kind == "arm":
        return task_gc(run_episode3, arm, net, seed, keep_traj=keep)
    base, ck = {"b_teacher": ("b_teacher", None), "c_snn": ("c_snn", ORIG_CKPT), "e_lc2": ("c_snn", LC2_CKPT)}[arm]
    return task_gc(run_raw, base, net, seed, ck, 1.0, keep, None, arm)


def diff(a, b):
    keys = (set(a) | set(b)) - IGNORE
    if "walker_ckpt" not in b:
        keys.discard("walker_ckpt")
    return sorted(k for k in keys if a.get(k) != b.get(k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-net", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    refs = []
    for src, arms, base in (("LC2_closed_loop_dagger", ("b_teacher", "c_snn", "e_lc2"), 86000),
                            ("LC_full_stack", ("b_teacher", "c_snn"), 14000)):
        want = {(arm, n, base + 1000 * n + i) for arm in arms for n in range(3) for i in range(a.per_net)}
        for line in open(os.path.join(ROOT, "archive", src, "results", "episodes.jsonl")):
            r = json.loads(line)
            if (r["arm"], r["net"], r["seed"]) in want:
                r["_src"] = src
                refs.append(r)
    refs.sort(key=lambda r: (r["_src"], r["arm"], r["net"], r["seed"]))
    tasks = [(kind, r["arm"], r["net"], r["seed"], "traj" in r) for r in refs for kind in ("arm", "spec")]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, *zip(*tasks)))
    out, n_same = [], 0
    for (kind, arm, net, seed, keep), row in zip(tasks, res):
        ref = next(r for r in refs if (r["arm"], r["net"], r["seed"]) == (arm, net, seed))
        row = json.loads(json.dumps(row))              # tuples -> lists, as in the archived JSONL
        d = diff(row, {k: v for k, v in ref.items() if k != "_src"})
        n_same += not d
        out.append({"src": ref["_src"], "path": kind, "arm": arm, "net": net, "seed": seed, "traj": keep,
                    "identical_except_wall": not d, "differing_fields": d})
    os.makedirs(a.out, exist_ok=True)
    rep = {"compared": len(out), "identical": n_same, "ignored_fields": sorted(IGNORE), "rows": out}
    json.dump(rep, open(os.path.join(a.out, "parity.json"), "w"), indent=1)
    print(f"parity: {n_same}/{len(out)} identical (ignoring {sorted(IGNORE)})")
    for o in out:
        if not o["identical_except_wall"]:
            print("  MISMATCH", o)


if __name__ == "__main__":
    main()
