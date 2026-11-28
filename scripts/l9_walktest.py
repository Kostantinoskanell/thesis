"""L9 walk test in MuJoCo: run policies on a protocol episode set, write per-episode JSON.

Spec format: NAME=PATH (l9_distill checkpoint) or NAME=teacher. Optional per-run transforms
(--quant, --device-cfg, --adapt) are applied by scripts/l9_variants.py through --variant.

Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/l9_walktest.py --set selection --workers 3 \
        --spec teacher=teacher --spec t2c_s0=data/l9_ckpt/t2c_s0.pt --out archive/L9_.../walk_sel.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np


def build_policy(name, path, variant=None):
    from nmc.locomotion.l9_io import load_policy
    from nmc.locomotion.mujoco_walker import TeacherPolicy
    pol = TeacherPolicy() if path == "teacher" else load_policy(path, name=name)
    pol.name = name
    pol._ckpt_path = path
    adapt_cb = None
    if variant:
        from l9_variants import apply_variant
        pol, adapt_cb = apply_variant(pol, variant)
    return pol, adapt_cb


def job(args):
    name, path, set_name, shift_kw, variant, n_steps = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from nmc.locomotion.l9_protocol import SETS
    from nmc.locomotion.mujoco_walker import Shift, run_episodes
    eps = SETS[set_name]()
    shift = Shift(**shift_kw) if shift_kw else None
    pol, adapt_cb = build_policy(name, path, variant)
    t0 = time.time()
    res, _ = run_episodes(pol, eps, n_steps=n_steps, shift=shift, adapt_cb=adapt_cb)
    out = dict(name=name, path=path, set=set_name, shift=shift_kw or {}, variant=variant or "",
               seconds=time.time() - t0, episodes=res)
    if hasattr(pol, "rates"):
        out["layer_rates"] = pol.rates()
        out["layer_sizes"] = pol.sizes
        out["T"] = pol.T
        out["fc_dims"] = pol.fc_dims()
    if hasattr(pol, "extra_stats"):
        out["extra"] = pol.extra_stats()
    falls = sum(e["fell"] for e in res)
    print(f"[{name}{'/' + variant if variant else ''}] {set_name} shift={shift_kw or 'none'}: falls {falls}/{len(res)}, "
          f"xy_err {np.nanmean([e['xy_err'] for e in res]):.3f}, {time.time()-t0:.0f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["selection", "heldout", "screening"])
    ap.add_argument("--spec", action="append", required=True)
    ap.add_argument("--variant", action="append", default=None,
                    help="variant string(s) applied to every spec (see l9_variants.py); '' = none")
    ap.add_argument("--shift", action="append", default=None, help="json dict for Shift(**kw)")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.workers > 3:
        raise SystemExit("CPU budget: at most 3 workers unless the lead says otherwise")
    if os.path.exists(args.out):
        raise SystemExit(f"refusing to overwrite {args.out}")
    variants = args.variant or [""]
    shifts = [json.loads(s) for s in args.shift] if args.shift else [None]
    jobs = []
    for spec in args.spec:
        name, path = spec.split("=", 1)
        for v in variants:
            for sh in shifts:
                jobs.append((name, path, args.set, sh, v, args.steps))
    t0 = time.time()
    if args.workers <= 1 or len(jobs) == 1:
        results = [job(j) for j in jobs]
    else:
        with get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
            results = pool.map(job, jobs, chunksize=1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f)
    print(f"saved {args.out} ({len(jobs)} jobs, {time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
