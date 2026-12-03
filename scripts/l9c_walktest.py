"""L9c walk test: scripts/l9b_walktest.py with (i) the L9c sets (src/nmc/locomotion/l9c_protocol.py:
heldout_c = fresh verdict set, pilot_c = smoke tests; L9/L9b sets re-exported unchanged), (ii) at most 6
worker processes (L9c CPU budget) recycled after every job (maxtasksperchild=1, against RSS growth), and
(iii) the write-verify variant token 'devwv:<spec> k<K>@<inst>' (scripts/l9c_device.py). Everything else --
policy building, transforms (scripts/l9_variants.py), metrics (mujoco_walker.run_episodes), output format --
is L9's, imported unchanged. 'fdev:' is accepted as an alias of 'dev:' (as in L9b).
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from multiprocessing import get_context

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np


def job(args):
    name, path, set_name, shift_kw, variant, n_steps = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from l9_walktest import build_policy
    from l9c_device import apply_l9c_variant
    from nmc.locomotion.l9c_protocol import SETS
    from nmc.locomotion.mujoco_walker import Shift, run_episodes
    eps = SETS[set_name]()
    shift = Shift(**shift_kw) if shift_kw else None
    v = (variant or "").replace("fdev:", "dev:")
    pol, _ = build_policy(name, path, "")
    pol, adapt_cb = apply_l9c_variant(pol, v) if v else (pol, None)
    t0 = time.time()
    res, _ = run_episodes(pol, eps, n_steps=n_steps, shift=shift, adapt_cb=adapt_cb)
    out = dict(name=name, path=path, set=set_name, shift=shift_kw or {}, variant=variant or "",
               seconds=time.time() - t0, episodes=res,
               maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    if hasattr(pol, "rates"):
        out["layer_rates"] = pol.rates()
        out["layer_sizes"] = pol.sizes
        out["T"] = pol.T
        out["fc_dims"] = pol.fc_dims()
    if hasattr(pol, "extra_stats"):
        out["extra"] = pol.extra_stats()
    falls = sum(e["fell"] for e in res)
    print(f"[{name}{'/' + variant if variant else ''}] {set_name}: falls {falls}/{len(res)}, "
          f"xy_err {np.nanmean([e['xy_err'] for e in res]):.3f}, {time.time()-t0:.0f}s, rss {out['maxrss_mb']:.0f} MB", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["selection", "heldout", "screening", "heldout_b", "heldout_c", "pilot_c"])
    ap.add_argument("--spec", action="append", required=True)
    ap.add_argument("--variant", action="append", default=None)
    ap.add_argument("--shift", action="append", default=None, help="json dict for Shift(**kw)")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.workers > 6:
        raise SystemExit("L9c CPU budget: at most 6 workers")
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
        with get_context("spawn").Pool(min(args.workers, len(jobs)), maxtasksperchild=1) as pool:
            results = pool.map(job, jobs, chunksize=1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f)
    print(f"saved {args.out} ({len(jobs)} jobs, {time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
