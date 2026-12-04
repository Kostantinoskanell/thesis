"""S4' (archive/S4_homeostatic_gate) -- resumable queue for the homeostatic-gate and adaptive
sigma-delta encoder experiments. Additive: the episode loop is scripts/p2_runner.run_task and the
units are those of scripts/p3_runner (imported, not modified; Track B edits p3_runner in
parallel, so the S4' experiment table lives here). Parameters come from
archive/S4_homeostatic_gate/preregistration.json (sha256-locked) and, for the evaluation, from
gate_choice.json / asd_choice.json (written by scripts/s4_choose.py from screening data only).

  python scripts/s4_runner.py --exp scr_trap,scr_none,scr_steer,scr_lat --workers 2
  python scripts/s4_runner.py --exp ev_e1,ev_cmd_latency,ev_steer_bias,ev_lidar_yaw,ev_none
  python scripts/s4_runner.py --exp ev_e1 --arms "Frozen SNNv2,ThreshAdapt SNNv2"   (own reference)
Output: archive/S4_homeostatic_gate/runs/<exp>/episodes_<exp>.csv (+ run_<exp>.json, weightlog/).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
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

import numpy as np

from p2_runner import FIELDS, run_task  # noqa: E402

S4 = ROOT / "archive" / "S4_homeostatic_gate"
PREREG = S4 / "preregistration.json"
PREREG_SHA = S4 / "preregistration.sha256"
GATE_CHOICE = S4 / "gate_choice.json"
ASD_CHOICE = S4 / "asd_choice.json"
NETS = (0, 1, 2)
TA = "ThreshAdapt SNNv2"
GATE = "ThreshAdapt gated SNNv2"
ASD = "Frozen ASD SNNv2"


def prereg() -> dict:
    h = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    want = PREREG_SHA.read_text().split()[0]
    if h != want:
        raise SystemExit(f"preregistration.json changed! sha256 {h} != recorded {want}")
    return json.loads(PREREG.read_text())


def experiment(name: str) -> dict:
    from p3_runner import spec_of, units_e1, SCREEN_TRAP, SCREEN_TRAP_SEED0, E23_SEEDS, NONE_SEEDS
    from p2_shifts import R4_CHOSEN
    pr = prereg()
    eta = pr["eta_threshadapt"]
    gfix = pr["gate"]["fixed"]
    ta = {"eta": eta}
    gate_arms = {f"{GATE}@{k.split('@')[1]}": {**ta, **gfix, **v}
                 for k, v in pr["gate"]["screen_variants"].items()}
    scr_gate_arms = {"Frozen SNNv2": {}, TA: ta, **gate_arms}
    afix = pr["encoder_arm"]["fixed"]
    asd_ref = {f"{ASD}@a1": {"a": 1.0, **afix}}
    asd_arms = {f"{ASD}@{k.split('@')[1]}": {**afix, **v}
                for k, v in pr["encoder_arm"]["screen_variants"].items()}

    def e23(seeds, shift, sev):
        return [(n, s, spec_of(shift, sev)) for s in seeds for n in NETS]
    # ---------------- screening (never evaluated)
    if name == "scr_trap":
        return {"units": [(n, SCREEN_TRAP_SEED0 + i, spec_of("trap", L)) for i, (L, n) in enumerate(SCREEN_TRAP)],
                "arms": scr_gate_arms, "eps": 15}
    if name == "scr_none":
        return {"units": e23(range(50000, 50004), "none", 0.0), "arms": scr_gate_arms, "eps": 15}
    if name == "scr_steer":
        return {"units": e23(range(50004, 50008), "steer_bias", R4_CHOSEN["steer_bias"]),
                "arms": scr_gate_arms, "eps": 15}
    if name == "scr_lat":
        return {"units": e23(range(50004, 50008), "cmd_latency", R4_CHOSEN["cmd_latency"]),
                "arms": scr_gate_arms, "eps": 15}
    if name == "scr_asd_yaw":
        return {"units": e23(range(50004, 50008), "lidar_yaw", R4_CHOSEN["lidar_yaw"]),
                "arms": {**asd_ref, **asd_arms}, "eps": 15}
    if name == "scr_asd_none":
        return {"units": e23(range(50000, 50004), "none", 0.0), "arms": {**asd_ref, **asd_arms}, "eps": 15}
    # ---------------- evaluation
    if name.startswith("ev_"):
        if not GATE_CHOICE.exists():
            raise SystemExit("gate_choice.json missing: run the screening + scripts/s4_choose.py gate first")
        gc = json.loads(GATE_CHOICE.read_text())
        arms = {"Frozen SNNv2": {}, TA: ta, GATE: dict(gc["params"])}
        base = name[3:]
        if base == "e1":
            units = units_e1()
        elif base == "none":
            units = e23(NONE_SEEDS, "none", 0.0)
        elif base in ("steer_bias", "cmd_latency", "lidar_yaw"):
            units = e23(E23_SEEDS, base, R4_CHOSEN[base])
        else:
            raise SystemExit(f"unknown experiment {name}")
        return {"units": units, "arms": arms, "eps": 30, "default_arms": [GATE]}
    if name.startswith("asd_"):
        if not ASD_CHOICE.exists():
            raise SystemExit("asd_choice.json missing: run scripts/s4_choose.py asd first")
        ac = json.loads(ASD_CHOICE.read_text())
        arms = {**asd_ref, ASD: dict(ac["params"])}
        base = name[4:]
        if base == "lidar_yaw":
            units = e23(E23_SEEDS, "lidar_yaw", R4_CHOSEN["lidar_yaw"])
            dflt = [ASD]                       # Frozen reference: the PC-2 Frozen rows (Track B / own)
        elif base == "sensor_bias":
            units = e23(NONE_SEEDS, "sensor_bias", 3.0)
            dflt = list(arms)
        elif base == "range_noise":
            units = e23(NONE_SEEDS, "range_noise", R4_CHOSEN["range_noise"])
            dflt = list(arms)
        else:
            raise SystemExit(f"unknown experiment {name}")
        return {"units": units, "arms": arms, "eps": 30, "default_arms": dflt}
    raise SystemExit(f"unknown experiment {name}")


def _task(exp, name, net, seed, spec, n_eps, params, wlog_dir):
    t0 = time.time()
    rows = run_task(name, net, seed, spec, n_eps, params, True, wlog_dir)
    return exp, name, net, seed, rows, time.time() - t0


def done_tasks(csv_path: Path, n_eps: int) -> set:
    if not csv_path.exists():
        return set()
    per = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            k = (r["controller"], int(r["net"]), int(r["seed"]))
            per[k] = per.get(k, 0) + 1
    return {k for k, n in per.items() if n >= n_eps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--arms", default="", help="subset of arms (default: the experiment's default arms)")
    ap.add_argument("--out", default=str(S4 / "runs"))
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    out_base = Path(args.out)
    if not out_base.is_absolute():
        out_base = ROOT / out_base
    for bad in ("P3_adaptation", "P4_dr_ceiling"):
        if bad in out_base.resolve().parts:
            raise SystemExit(f"--out must not be inside archive/{bad}")
    import mujoco
    env_meta = {"mujoco": mujoco.__version__, "python": platform.python_version(),
                "platform": platform.platform(), "host": platform.node(),
                "prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest()}
    tasks, files, wdirs = [], {}, {}
    for exp in args.exp.split(","):
        ex = experiment(exp)
        want = [a for a in args.arms.split(",") if a] if args.arms else ex.get("default_arms", list(ex["arms"]))
        bad = [a for a in want if a not in ex["arms"]]
        if bad:
            raise SystemExit(f"{exp}: unknown arms {bad}; has {list(ex['arms'])}")
        arms = {a: ex["arms"][a] for a in want}
        od = out_base / exp
        od.mkdir(parents=True, exist_ok=True)
        csv_path = od / f"episodes_{exp}.csv"
        files[exp], wdirs[exp] = csv_path, od / "weightlog"
        if not csv_path.exists():
            with open(csv_path, "w", newline="") as f:
                csv.DictWriter(f, FIELDS).writeheader()
        done = done_tasks(csv_path, ex["eps"])
        meta_p = od / f"run_{exp}.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {"experiment": exp, "eps": ex["eps"],
                                                                       "arms": {}, "launches": []}
        meta["arms"].update(arms)
        meta["units"] = [[n, s, sp["shift"], sp["severity"], sp["onset_s"]] for n, s, sp in ex["units"]]
        meta["launches"].append({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "arms": want, **env_meta})
        meta_p.write_text(json.dumps(meta, indent=1))
        todo = [(exp, a, n, s, sp, ex["eps"]) for n, s, sp in ex["units"] for a in arms if (a, n, s) not in done]
        print(f"{exp}: {len(ex['units'])} units x {len(arms)} arms, {len(done)} tasks done, {len(todo)} to run",
              flush=True)
        tasks += [(t, arms[t[1]]) for t in todo]
    if args.dry or not tasks:
        return
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_task, exp, a, n, s, sp, eps, p, str(wdirs[exp]))
                for (exp, a, n, s, sp, eps), p in tasks]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            exp, a, n, s, rows, dt = f.result()
            with open(files[exp], "a", newline="") as fh:
                csv.DictWriter(fh, FIELDS).writerows(rows)
            el = time.time() - t0
            print(f"  [{i + 1}/{len(tasks)}] {exp} | {a} net{n} seed{s}: "
                  f"{np.mean([r['reached'] for r in rows]):.2f} ({dt / 60:.1f} min)  elapsed {el / 60:.1f} min, "
                  f"eta {el / (i + 1) * (len(tasks) - i - 1) / 60:.0f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
