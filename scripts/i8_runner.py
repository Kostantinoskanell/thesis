"""I8 (archive/I8_observable_velocity_mpc) -- observable-velocity MPC: can the moving-obstacle gap be closed from
what the robot senses?

Additive script. Every arm runs through scripts/av_runner.run_task UNCHANGED (same env construction, same loop,
same row fields as AV / E4). Three things are patched at runtime in this process only (no file is edited):
  * av_runner.severities: E4's choice.json hash is checked on LF-normalised bytes (the Windows checkout has CRLF;
    debug-log 2026-12-15_i8-crlf-hash-check.md); the values are read from the same file.
  * av_runner.PRIV / build_priv: the new MPC arms (MPC-obs, MPC-PA, MPC-vis, MPC-oracle) are added as "privileged"
    arms, i.e. act(obs, env) controllers; they are nmc.controllers.observable_mpc.ObservableMPC.
  * nothing else; AV's arms (MPC-exact, MPC-pos, MPC-T1, Frozen SNN v2, Frozen + loom) are AV's code paths.

Units: (arm, net, seed, condition), 30 episodes, env seed = seed * 100 + ep (E4 / AV design). Rows go to
archive/I8_observable_velocity_mpc/results/<exp>/episodes.jsonl (one JSON object per episode, written per unit by
the parent process -> a restart skips finished units). Tracker records (per decision, near movers) go to
results/<exp>/track/<arm>_<cond>_s<seed>.npz.

  OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src python scripts/i8_runner.py --exp eval --workers 6
"""
from __future__ import annotations

import argparse
import concurrent.futures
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

import av_runner as AV  # noqa: E402

OUT = ROOT / "archive" / "I8_observable_velocity_mpc"
PLAN, PLAN_SHA = OUT / "PLAN.md", OUT / "PLAN.sha256"
TRACKER_JSON = OUT / "tracker_params.json"
EPS = 30
F, LOOM, MX, MP, MT = AV.F, AV.LOOM, AV.MX, AV.MP, AV.MT
OBS, PA, VIS, ORC = "MPC-obs", "MPC-PA", "MPC-vis", "MPC-oracle"
NEW = {OBS: "obs", PA: "pa", VIS: "vis", ORC: "oracle"}
CONDS = ("none", "fast_movers", "pursuer", "crowd")
EVAL_SEEDS = list(range(113000, 113040))          # env seeds 11,300,000-11,303,929 (fresh; seed_scan.json)
PILOT_SEEDS = list(range(84900, 84910))           # pilot / tracker tuning only (not fresh: LC2 walker runs used 84xxx; never evaluation)
NETS = (0, 1, 2)
MPC_ARMS = (MX, MP, OBS, PA, VIS)                 # all 4 conditions; MT on pursuer only
SNN_ARMS = (F, LOOM)


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_lf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def severities() -> dict:
    want = AV.E4.CHOICE_SHA.read_text().split()[0]
    if sha_lf(AV.E4.CHOICE) != want or not want.startswith(AV.E4_CHOICE_SHA):
        raise SystemExit("E4 choice.json changed (LF-normalised hash)")
    ch = json.loads(AV.E4.CHOICE.read_bytes())["chosen"]
    return {"none": 0.0, **{k: float(v["severity"]) for k, v in ch.items()}}


def loom_cfg() -> dict:
    want = AV.CHOICE_SHA.read_text().split()[0]
    if sha_lf(AV.CHOICE) != want:
        raise SystemExit("AV choice.json changed (LF-normalised hash)")
    return json.loads(AV.CHOICE.read_bytes())["chosen_cfg"]


def tracker_params() -> dict:
    if not TRACKER_JSON.exists():
        return {}
    return json.loads(TRACKER_JSON.read_text())["params"]


_REG = []          # controllers built in this process (to read their per-episode diagnostics)


def _install():
    AV.severities = severities
    if OBS not in AV.PRIV:
        AV.PRIV = tuple(AV.PRIV) + tuple(NEW)
    orig = AV.build_priv

    def build_priv(arm):
        if arm in NEW:
            from nmc.controllers.observable_mpc import ObservableMPC
            c = ObservableMPC(NEW[arm], tracker_params=tracker_params())
            _REG.append(c)
            return c
        return orig(arm)
    AV.build_priv = build_priv


# ------------------------------------------------------------------ experiments
def check_plan():
    """The locked part of PLAN.md (everything before '## Amendments', plus the empty Amendments stub it was locked
    with) must hash to PLAN.sha256's first line; dated amendments may follow (PLAN A1)."""
    if not PLAN.exists() or not PLAN_SHA.exists():
        raise SystemExit("PLAN.md or PLAN.sha256 missing")
    b = PLAN.read_bytes()
    i = b.index(b"## Amendments")
    base = b[:i] + b"## Amendments\n\n_(none yet)_\n"
    if hashlib.sha256(base).hexdigest() != PLAN_SHA.read_text().split()[0]:
        raise SystemExit("PLAN.md changed after it was hash-locked (outside the Amendments section)")


def tasks_of(exp):
    """[(arm, net, seed, cond)] in seed-major order (an interim look sees complete seeds across all arms).
    Phase 1 = every arm except the exploratory MPC-vis; phase 2 = MPC-vis (runs last)."""
    if exp == "eval":
        check_plan()
        t = []
        for s in EVAL_SEEDS:
            for c in CONDS:
                t += [(a, -1, s, c) for a in MPC_ARMS if a != VIS]
                if c == "pursuer":
                    t.append((MT, -1, s, c))
                t += [(a, n, s, c) for a in SNN_ARMS for n in NETS]
        t += [(VIS, -1, s, c) for s in EVAL_SEEDS for c in CONDS]
        return t
    if exp == "oracle_check":        # MPC-oracle must equal MPC-T1 row by row (no pursuer: T1 == MPC-exact)
        return [(a, -1, s, c) for s in PILOT_SEEDS[:1] for c in ("none", "fast_movers", "crowd") for a in (ORC, MT)]
    if exp == "pilot":               # closed-loop smoke on pilot seeds (outside the evaluation range)
        return [(a, -1, s, c) for s in PILOT_SEEDS[2:3] for c in CONDS for a in (MX, MP, OBS, PA)]
    raise SystemExit(f"unknown experiment {exp}")


def _task(exp, arm, net, seed, cond, n_eps):
    _install()
    t0 = time.time()
    _REG.clear()
    lc = loom_cfg() if arm == LOOM else None
    base = F if arm in (F, LOOM) else arm
    rows = AV.run_task(base, net, seed, AV.spec(cond), n_eps, lc)
    for r in rows:
        r["controller"] = arm
        r["cond"] = cond
    if arm in NEW and _REG:
        from nmc.controllers.observable_mpc import episode_summary
        ctrl = _REG[-1]
        recs = []
        for r, d in zip(rows, ctrl.episodes):
            r.update(episode_summary(d))
            r["trk_ms"] = round(1000 * d["t_track"] / max(1, r["steps"]), 3)
            r["range_mismatch_m"] = round(d["range_mismatch"], 6)
            rec = np.array(d["rec"], np.float32).reshape(-1, 9)
            recs.append(np.concatenate([np.full((len(rec), 1), r["ep"], np.float32), rec], axis=1))
        td = OUT / "results" / exp / "track"
        td.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(td / f"{arm}_{cond}_s{seed}.npz",
                            rec=np.concatenate(recs) if recs else np.zeros((0, 10), np.float32),
                            cols=np.array(["ep", "k", "dist", "n_rays", "confirmed", "pos_err", "vel_err",
                                           "speed_true", "closing_true", "closing_est"]))
    _REG.clear()
    gc.collect()
    return exp, arm, net, seed, cond, rows, time.time() - t0


def done_units(path: Path, n_eps: int) -> set:
    per = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue          # a torn last line after a crash: its unit is re-run
                k = (r["controller"], int(r["net"]), int(r["seed"]), r["cond"])
                per[k] = per.get(k, 0) + 1
    return {k for k, n in per.items() if n >= n_eps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eps", type=int, default=EPS)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    if args.workers > 6:
        raise SystemExit("at most 6 workers (shared laptop)")
    import mujoco
    od = OUT / "results" / args.exp
    od.mkdir(parents=True, exist_ok=True)
    path = od / "episodes.jsonl"
    meta_p = od / "run.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {"experiment": args.exp, "launches": []}
    meta["launches"].append({
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "mujoco": mujoco.__version__,
        "python": platform.python_version(), "platform": platform.platform(), "workers": args.workers,
        "sha256": {p: sha(ROOT / p) for p in (
            "scripts/i8_runner.py", "scripts/av_runner.py", "scripts/e4_runner.py",
            "src/nmc/controllers/observable_mpc.py", "src/nmc/controllers/scan_tracker.py",
            "src/nmc/controllers/mpc_teacher.py", "src/nmc/controllers/mpc_variants.py",
            "src/nmc/controllers/looming_reflex.py", "src/nmc/envs/go2_nav_env.py")},
        "plan_sha256": sha(PLAN) if PLAN.exists() else None,
        "tracker_params": tracker_params()})
    meta_p.write_text(json.dumps(meta, indent=1))
    ts = tasks_of(args.exp)
    done = done_units(path, args.eps)
    todo = [t for t in ts if t not in done]
    print(f"{args.exp}: {len(ts)} units, {len(ts) - len(todo)} done, {len(todo)} to run", flush=True)
    if args.dry or not todo:
        return
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_task, args.exp, *t, args.eps) for t in todo]
        for i, fu in enumerate(concurrent.futures.as_completed(futs)):
            exp, arm, net, seed, cond, rows, dt = fu.result()
            with open(path, "a") as fh:
                fh.write("".join(json.dumps(r, default=float) + "\n" for r in rows))
                fh.flush()
                os.fsync(fh.fileno())
            el = time.time() - t0
            mc = np.mean([r["collision_kind"] == "dynamic" for r in rows])
            print(f"  [{i + 1}/{len(todo)}] {arm} {cond} net{net} seed{seed}: succ "
                  f"{np.mean([r['reached'] for r in rows]):.2f} mov {mc:.2f} ({dt / 60:.1f} min) "
                  f"elapsed {el / 60:.1f} min, eta {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
