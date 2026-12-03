"""E7 -- held-out-family evaluation runner (archive/E7_heldout_family/).

Additive; imports (does not modify) scripts/bl_runner.py (DeadlockBreaker, StillTracker, _episode) and the
P3/P4 unit definitions. The episode loop is bl_runner.run_task's SNN v2 branch plus a per-arm checkpoint
template (as p3_runner's P4 "_ckpt") and the E7 meta-plastic arm. With no breaker and the SNN v2 checkpoint
the calls are exactly those of scripts/p2_runner.run_task, so rows are bit-identical to the P4 ref_pc2 rows
(checked: archive/E7_heldout_family/eval/bitcheck.json).

Units (held-out family = steer_bias; identical to P3/P4/BL/S4): 3 nets x unit seeds 8000-8039, steer_bias
0.7 rad/s (R4_CHOSEN, sign +), onset 3 s, 30 episodes per unit, plastic state carried, env seed = seed*100+ep.
Every arm's net n uses training seed n.

  python scripts/e7_runner.py --arms-json archive/E7_heldout_family/eval_arms.json --exp steer_bias --workers 4
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from bl_runner import FIELDS as BL_FIELDS, DeadlockBreaker, StillTracker, _episode  # noqa: E402

OUT = ROOT / "archive" / "E7_heldout_family" / "eval"
FIELDS = BL_FIELDS + ["drift"]
EPS = 30


def units(exp):
    import p3_runner as P3
    from p2_shifts import R4_CHOSEN
    if exp in ("steer_bias", "cmd_latency"):     # cmd_latency: bit-identity check units only
        return P3.units_e23(P3.E23_SEEDS, exp, R4_CHOSEN[exp])
    if exp == "none":                             # E7 sanity (exploratory): DR3 nets with no shift
        return [(n, s, P3.spec_of("none", 0.0)) for s in P3.NONE_SEEDS for n in P3.NETS]
    raise SystemExit(f"unknown exp {exp}")


def run_task(arm, a, net, seed, spec, n_eps):
    import torch
    torch.set_num_threads(1)
    from p2_shifts import make_env_cfg, make_env, format_params
    from p2_runner import env_seed_of
    from nmc.controllers.snn_v2 import build_controller, snn_v2_path
    from nmc.controllers.meta_plastic_v2 import register
    register()
    params = dict(a.get("params", {}))
    if "theta_file" in params:
        params["theta"] = json.loads((ROOT / params.pop("theta_file")).read_text())["theta"]
    ck = a.get("ckpt")
    ckpt = snn_v2_path(net) if ck is None else ROOT / ck.format(net=net)
    if not Path(ckpt).exists():
        raise FileNotFoundError(ckpt)
    cfg = make_env_cfg(spec["shift"], spec["severity"], spec["onset_s"], **spec["params"])
    env = make_env(spec["shift"], cfg)
    ctrl = build_controller(a["base"].split("@")[0], ckpt, seed=seed, **params)
    brk, trk = DeadlockBreaker(ctrl, a.get("breaker", {"mode": "none"}), env.dt, net, seed), StillTracker(env.dt)
    rows = []
    for ep in range(n_eps):
        es = env_seed_of(seed, ep, spec["layout"], spec["layout_id"], spec["layout_map"])
        info, coll, kind, steps, extra = _episode(env, ctrl, brk, trk, es, True)
        rows.append({"controller": arm, "net": net, "seed": seed, "ep": ep,
                     "reached": int(info["reached"]), "collision": int(coll),
                     "collision_kind": kind, "fell": int(info.get("fell", False)),
                     "steps": steps, "shift": spec["shift"], "severity": spec["severity"],
                     "onset_s": spec["onset_s"], "shift_params": format_params(spec["params"]),
                     "layout": spec["layout"], "env_seed": es, **extra,
                     "drift": round(float(ctrl.drift()), 6) if hasattr(ctrl, "drift") else ""})
    env.close()
    del env, ctrl, brk
    gc.collect()
    return rows


def _task(arm, a, net, seed, spec, n_eps):
    t0 = time.time()
    return arm, net, seed, run_task(arm, a, net, seed, spec, n_eps), time.time() - t0


def done_tasks(path, n_eps):
    if not path.exists():
        return set()
    per = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            k = (r["controller"], int(r["net"]), int(r["seed"]))
            per[k] = per.get(k, 0) + 1
    return {k for k, n in per.items() if n >= n_eps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="steer_bias")
    ap.add_argument("--arms-json", required=True, help='{"<arm>": {"base": ..., "ckpt": ..., "params": {...}, "breaker": {...}}}')
    ap.add_argument("--arms", default="", help="subset")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--csv", default="", help="output csv name (default episodes_<exp>.csv)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eps", type=int, default=EPS)
    ap.add_argument("--units", default="", help="subset 'net:seed,...'")
    args = ap.parse_args()
    out = Path(args.out)
    if "E7_heldout_family" not in str(out.resolve()):
        raise SystemExit("--out must be inside archive/E7_heldout_family")
    arms = json.loads(Path(args.arms_json).read_text())
    if args.arms:
        arms = {k: arms[k] for k in args.arms.split(",")}
    for k, a in arms.items():
        for p, v in a.get("params", {}).items():
            if p == "frozen" and not isinstance(v, bool):
                raise SystemExit(f"{k}: 'frozen' must be a JSON bool")
    want = {tuple(int(x) for x in u.split(":")) for u in args.units.split(",") if u}
    us = units(args.exp)
    out.mkdir(parents=True, exist_ok=True)
    path = out / (args.csv or f"episodes_{args.exp}.csv")
    if not path.exists():
        with open(path, "w", newline="") as f:
            csv.DictWriter(f, FIELDS).writeheader()
    done = done_tasks(path, args.eps)
    todo = [(name, arms[name], n, s, sp) for n, s, sp in us for name in arms
            if (name, n, s) not in done and (not want or (n, s) in want)]
    import mujoco, platform
    (out / f"run_{path.stem}.json").write_text(json.dumps(
        {"exp": args.exp, "arms": arms, "eps": args.eps, "mujoco": mujoco.__version__,
         "python": platform.python_version(), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
         "n_units": len(us), "units_subset": sorted(want)}, indent=1))
    print(f"{args.exp}: {len(us)} units x {len(arms)} arms, {len(done)} done, {len(todo)} to run", flush=True)
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_task, name, a, n, s, sp, args.eps) for name, a, n, s, sp in todo]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            name, n, s, rows, dt = f.result()
            with open(path, "a", newline="") as fh:
                csv.DictWriter(fh, FIELDS).writerows(rows)
            el = time.time() - t0
            print(f"  [{i + 1}/{len(todo)}] {name} net{n} seed{s}: {np.mean([r['reached'] for r in rows]):.2f} "
                  f"({dt / 60:.1f} min) elapsed {el / 60:.1f} min, eta {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min",
                  flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
