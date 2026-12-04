"""M12p (archive/M12p_motion_input) -- evaluation runner: motion-aware SNN v2 vs same-recipe control on E4's units.

Additive: every SNN episode goes through scripts/e4_runner.run_task UNCHANGED (same env construction, same
controller construction via e4_runner.build -> nmc.controllers.snn_v2.build_controller, same call order, same
read-only WorldProbe, same row fields). The two new arms are just new (name, checkpoint) pairs:
  "Motion SNNv2@M12p"       MotionSNNv2Controller (registered by nmc.controllers.snn_v2_motion), ckpt
                            assets/m12p/motion_seed{net}.pt
  "Frozen SNNv2@M12p-ctrl"  SNNv2Controller (the frozen SNN v2 class), ckpt assets/m12p/ctrl_seed{net}.pt
Frozen SNN v2 and T1 are NOT re-run: their rows come from E4 (runs/ev_*) and AV (runs/pv_*), after the bit-check
below shows that they reproduce. T1 (pv_* MPC-exact rows on none / fast / crowd; MPC-T1 rows on pursuer).
Execution-only: gc.collect() after every episode (inside e4_runner.run_task) and every task; <= 4 workers.

  OMP_NUM_THREADS=1 .venv/bin/python scripts/m12p_runner.py --exp bitcheck --workers 4
  OMP_NUM_THREADS=1 .venv/bin/python scripts/m12p_runner.py --exp screen --workers 4
  OMP_NUM_THREADS=1 .venv/bin/python scripts/m12p_runner.py --exp ev_none,ev_fast_movers,ev_crowd,ev_pursuer --workers 4
Output: archive/M12p_motion_input/runs/<exp>/episodes_<exp>.csv (+ run_<exp>.json, weightlog/). Resumable.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import e4_runner as E4  # noqa: E402
import nmc.controllers.snn_v2_motion  # noqa: E402,F401  (registers "Motion SNNv2")

OUT = ROOT / "archive" / "M12p_motion_input"
PREREG, PREREG_SHA = OUT / "preregistration.json", OUT / "preregistration.sha256"
CHOICE, CHOICE_SHA = OUT / "choice.json", OUT / "choice.sha256"
E4_CHOICE_SHA = "43c38c05"
EPS = 30
F = E4.F
MOT, CTL = "Motion SNNv2@M12p", "Frozen SNNv2@M12p-ctrl"
MOT0 = "Motion SNNv2@init"                     # zero-init warm start (bit-check only)
ARMS = {MOT: {"_ckpt": "assets/m12p/motion_seed{net}.pt"},
        CTL: {"_ckpt": "assets/m12p/ctrl_seed{net}.pt"},
        MOT0: {"_ckpt": "assets/m12p/init_motion_seed{net}.pt"},
        F: {}}
CONDS = ("none", "fast_movers", "crowd", "pursuer")
IN_DIST = ("none", "fast_movers", "crowd")
EVAL_SEEDS = E4.EVAL_SEEDS                     # 53000-53039 (E4 / AV evaluation units, paired)
SCREEN_SEEDS = list(range(56000, 56010))       # fresh (seed_scan.json); env seeds 5,600,000-5,600,929
E4_KEYS = [k for k in E4.FIELDS if k not in ("controller",)]


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def severities() -> dict:
    if not E4.CHOICE_SHA.read_text().startswith(E4_CHOICE_SHA) or sha(E4.CHOICE) != E4.CHOICE_SHA.read_text().split()[0]:
        raise SystemExit("E4 choice.json changed")
    ch = json.loads(E4.CHOICE.read_text())["chosen"]
    return {"none": 0.0, **{k: float(v["severity"]) for k, v in ch.items()}}


def spec(cond):
    return E4.spec_of(cond, severities()[cond])


def prereg() -> dict:
    if not PREREG.exists() or sha(PREREG) != PREREG_SHA.read_text().split()[0]:
        raise SystemExit("preregistration.json missing or changed after it was hash-locked")
    return json.loads(PREREG.read_text())


def choice() -> dict:
    if not CHOICE.exists() or sha(CHOICE) != CHOICE_SHA.read_text().split()[0]:
        raise SystemExit("choice.json missing or changed after it was hash-locked")
    return json.loads(CHOICE.read_text())


def check_ckpts(arms):
    """The evaluated checkpoints must be the ones whose sha256 was hash-locked in trained.json after training."""
    tj = OUT / "trained.json"
    if not tj.exists() or sha(tj) != (OUT / "trained.sha256").read_text().split()[0]:
        raise SystemExit("trained.json missing or changed after it was hash-locked")
    want = json.loads(tj.read_text())["ckpt_sha256"]
    for a in arms:
        for n in E4.NETS:
            p = ROOT / ARMS[a]["_ckpt"].format(net=n)
            if a in (MOT, CTL) and want.get(str(p.relative_to(ROOT))) != sha(p):
                raise SystemExit(f"{p} does not match the sha256 recorded in choice.json")


def tasks_of(exp):
    """[(arm, net, seed, cond)]"""
    if exp == "screen":
        prereg()
        return [(a, n, s, c) for c in IN_DIST for s in SCREEN_SEEDS for n in E4.NETS for a in (MOT, CTL, F)]
    if exp.startswith("ev_"):
        prereg()
        ch = choice()
        c = exp[3:]
        if c not in CONDS:
            raise SystemExit(f"unknown condition {c}")
        seeds = EVAL_SEEDS[:int(ch["n_eval_seeds"])]
        return [(a, n, s, c) for s in seeds for n in E4.NETS for a in (MOT, CTL)]
    raise SystemExit(f"unknown experiment {exp}")


def _task(exp, arm, net, seed, cond, wdir):
    t0 = time.time()
    rows = E4.run_task(arm, net, seed, spec(cond), EPS, ARMS[arm], wdir)
    gc.collect()
    return exp, arm, net, seed, cond, rows, time.time() - t0


# ------------------------------------------------------------------ bit-identity checks
def _rows_e4(cond, net, seed):
    p = E4.OUT / "runs" / f"ev_{cond}" / f"episodes_ev_{cond}.csv"
    return {int(r["ep"]): r for r in csv.DictReader(open(p))
            if r["controller"] == F and int(r["net"]) == net and int(r["seed"]) == seed}


def _cmp(mine, ref, keys):
    per = []
    for a in mine:
        b = ref.get(int(a["ep"]))
        ok = b is not None and all(str(a[k]) == str(b[k]) for k in keys if k in b)
        per.append({"ep": a["ep"], "identical": bool(ok),
                    "diff": None if ok else {k: (a.get(k), b.get(k) if b else None) for k in keys
                                             if b is None or str(a.get(k)) != str(b.get(k))}})
    return per


def _bit_e4unit(arm, net, seed, cond, keys):
    """arm through e4_runner.run_task vs E4's archived Frozen rows (all E4 columns except the controller)."""
    t0 = time.time()
    rows = E4.run_task(arm, net, seed, spec(cond), EPS, ARMS[arm], None)
    per = _cmp(rows, _rows_e4(cond, net, seed), keys)
    return {"check": f"{arm} vs E4 archived Frozen", "arm": arm, "net": net, "seed": seed, "cond": cond,
            "n": len(per), "identical": sum(p["identical"] for p in per), "keys": keys,
            "rows": [p for p in per if not p["identical"]][:10], "wall_s": round(time.time() - t0, 1)}


def _bit_t1(arm, seed, cond):
    """T1 through av_runner.run_task vs AV's archived pv_<cond> rows (all AV columns except timing)."""
    import av_runner as AV
    t0 = time.time()
    rows = AV.run_task(arm, -1, seed, spec(cond), EPS)
    p = ROOT / "archive/AV_avoidability/runs" / f"pv_{cond}" / f"episodes_pv_{cond}.csv"
    ref = {int(r["ep"]): r for r in csv.DictReader(open(p)) if r["controller"] == arm and int(r["seed"]) == seed}
    keys = [k for k in AV.FIELDS if k not in ("controller", "ms_per_dec")]
    per = _cmp(rows, ref, keys)
    return {"check": f"{arm} vs AV archived", "arm": arm, "net": -1, "seed": seed, "cond": cond, "n": len(per),
            "identical": sum(p["identical"] for p in per), "keys": keys,
            "rows": [p for p in per if not p["identical"]][:10], "wall_s": round(time.time() - t0, 1)}


def bitcheck(workers):
    P4 = ROOT / "archive/P4_dr_ceiling"
    DA = ROOT / "archive/DA_device_plasticity/grid_t1/episodes_grid_t1.csv"
    arms = E4.locked_arms()
    outcome = ["reached", "collision", "collision_kind", "fell", "steps", "env_seed"]
    jobs = [
        # (1) the archived frozen SNN v2 unit and the P1 unit, exactly as E4's bitcheck
        ("e4bit", (F, 0, 8000, E4.spec_of("none", 0.0), 30, arms[F], P4 / "ref_pc2/none/episodes_none.csv")),
        ("e4bit", (E4.PF, 0, 7000, E4.spec_of("sensor", 0.2, onset=0.5), 30, arms[E4.PF], DA)),
        ("e4bit", (E4.PE, 0, 7000, E4.spec_of("sensor", 0.2, onset=0.5), 30, arms[E4.PE], DA)),
        # (2) Frozen through e4_runner on E4 evaluation units vs E4's rows (all columns)
        ("unit", (F, 0, 53000, "fast_movers", E4_KEYS)),
        ("unit", (F, 1, 53001, "crowd", E4_KEYS)),
        ("unit", (F, 2, 53002, "pursuer", E4_KEYS)),
        # (3) the motion controller with the zero-init warm start == Frozen (outcome columns + E4 extras)
        ("unit", (MOT0, 0, 53000, "fast_movers", E4_KEYS)),
        ("unit", (MOT0, 1, 53001, "none", E4_KEYS)),
        # (4) T1 re-runs vs AV's archived rows
        ("t1", ("MPC-exact", 53000, "none")),
        ("t1", ("MPC-exact", 53001, "fast_movers")),
        ("t1", ("MPC-exact", 53002, "crowd")),
        ("t1", ("MPC-T1", 53003, "pursuer")),
    ]
    res = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futs = []
        for kind, args in jobs:
            if kind == "e4bit":
                futs.append(pool.submit(E4._bit_task, *args))
            elif kind == "unit":
                futs.append(pool.submit(_bit_e4unit, *args))
            else:
                futs.append(pool.submit(_bit_t1, *args))
        for f in concurrent.futures.as_completed(futs):
            r = f.result()
            r.setdefault("check", "e4_runner bitcheck unit vs archived rows")
            r.setdefault("cond", r.get("shift"))
            res.append(r)
            print(f"  {r['check']}: {r['arm']} net{r['net']} seed{r['seed']} {r['cond']}: "
                  f"{r['identical']}/{r['n']} identical", flush=True)
    ok = all(r["identical"] == r["n"] and r["n"] == 30 for r in res)
    od = OUT / "bitcheck"
    od.mkdir(parents=True, exist_ok=True)
    (od / "bitcheck_result.json").write_text(json.dumps(
        {"all_ok": ok, "n_rows": sum(r["n"] for r in res), "n_identical": sum(r["identical"] for r in res),
         "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "checks": res}, indent=1, default=str))
    print("BITCHECK", "ALL OK" if ok else "FAILED", sum(r["identical"] for r in res), "/", sum(r["n"] for r in res))


def done_tasks(csv_path: Path) -> set:
    if not csv_path.exists():
        return set()
    per = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            k = (r["controller"], int(r["net"]), int(r["seed"]), r["shift"])
            per[k] = per.get(k, 0) + 1
    return {k for k, n in per.items() if n >= EPS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    if args.workers > 4:
        raise SystemExit("at most 4 workers (shared PC)")
    if args.exp == "bitcheck":
        bitcheck(args.workers)
        return
    import mujoco
    meta_env = {"mujoco": mujoco.__version__, "python": platform.python_version(), "host": platform.node(),
                "m12p_runner_sha256": sha(Path(__file__)), "e4_runner_sha256": sha(ROOT / "scripts/e4_runner.py"),
                "go2_nav_env_sha256": sha(ROOT / "src/nmc/envs/go2_nav_env.py"),
                "snn_v2_sha256": sha(ROOT / "src/nmc/controllers/snn_v2.py"),
                "snn_v2_motion_sha256": sha(ROOT / "src/nmc/controllers/snn_v2_motion.py"),
                "lidar_events_trace_sha256": sha(ROOT / "src/nmc/encoding/lidar_events_trace.py"),
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prereg_sha256": sha(PREREG)}
    files, todo = {}, []
    for exp in args.exp.split(","):
        tl = tasks_of(exp)
        check_ckpts({t[0] for t in tl} & {MOT, CTL})
        od = OUT / "runs" / exp
        od.mkdir(parents=True, exist_ok=True)
        p = od / f"episodes_{exp}.csv"
        files[exp] = p
        if not p.exists():
            with open(p, "w", newline="") as f:
                csv.DictWriter(f, E4.FIELDS).writeheader()
        done = done_tasks(p)
        mp = od / f"run_{exp}.json"
        meta = json.loads(mp.read_text()) if mp.exists() else {"experiment": exp, "eps": EPS, "launches": []}
        meta["launches"].append(meta_env)
        mp.write_text(json.dumps(meta, indent=1))
        t = [(exp, *x) for x in tl if (x[0], x[1], x[2], x[3]) not in done]
        print(f"{exp}: {len(tl)} tasks, {len(tl) - len(t)} done, {len(t)} to run", flush=True)
        todo += t
    todo.sort(key=lambda t: (t[3], t[2], CONDS.index(t[4])))      # seed-major
    if args.dry or not todo:
        return
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_task, exp, a, n, s, c, str(OUT / "runs" / exp / "weightlog")) for exp, a, n, s, c in todo]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            exp, a, n, s, c, rows, dt = f.result()
            with open(files[exp], "a", newline="") as fh:
                csv.DictWriter(fh, E4.FIELDS).writerows(rows)
            el = time.time() - t0
            print(f"  [{i + 1}/{len(todo)}] {exp} | {a} {c} net{n} seed{s}: "
                  f"succ {np.mean([r['reached'] for r in rows]):.2f} "
                  f"dyn {np.mean([r['collision_kind'] == 'dynamic' for r in rows]):.2f} ({dt / 60:.1f} min) "
                  f"elapsed {el / 60:.1f} min, eta {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
