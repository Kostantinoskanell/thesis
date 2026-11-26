"""R4 phase 0' severity screen of the new shifts with the frozen SNN v2 (+ MLP r9 reference).

Every (shift, severity) cell runs the 3 SNN v2 nets and the MLP r9 on the same screening seeds
(50000 + i; never the evaluation seeds 30000-30149 or the P1 7000-range), one episode per seed,
env built by scripts/p2_shifts.make_env_cfg(shift, severity, onset_s). The episode layout
depends on the seed only, so cells are paired. Rows are appended per task (resumable).

  python scripts/r4_screen.py --preset e23 --seeds 20 --workers 8
  python scripts/r4_screen.py --cells "lidar_yaw:5,10" --seeds 20

Output: archive/R4_shifts/screen_<tag>.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np

OUT = ROOT / "archive" / "R4_shifts"
SNN_V2 = [f"snn:assets/t2/s3/s5/seq_T5_reset_dm_sd{s}_s5r2.pt" for s in ("", "_seed1", "_seed2")]
MLP_R9 = "mlp:assets/t2/mlp_r9_motion.pt"
MPC = "mpc"
FIELDS = ["shift", "severity", "params", "onset", "student", "seed", "reached", "collision", "kind",
          "fell", "steps", "t", "final_dist", "path_len", "disp_post"]

PRESETS = {
    "e23": [
        ("none", [0]),
        ("actuator_asym", [0.9, 0.8, 0.7, 0.6, 0.5]),
        ("torque_loss", [0.8, 0.7, 0.6, 0.55, 0.5]),
        ("payload", [3, 5, 7, 9, 12]),
        ("cmd_latency", [3, 6, 10, 15, 25]),
        ("terrain", [0.08, 0.15, 0.2, 0.28, 1.6]),
        ("lidar_yaw", [5, 10, 15, 25, 40]),
        ("range_noise", [0.1, 0.25, 0.5, 1.0, 2.0]),
        ("lidar_stale", [2, 5, 10, 20, 40]),
        ("scan_rate", [2, 3, 5, 8, 12]),
    ],
}


def short(spec: str) -> str:
    if spec == MPC:
        return "MPC"
    if spec == MLP_R9:
        return "MLP r9"
    return "SNN v2 " + ("s0" if "_sd_s5" in spec else spec.split("_sd_")[1].split("_")[0])


def run_task(shift, sev, params, onset, spec, seeds, mpc_cfg=None):
    import torch
    torch.set_num_threads(1)
    from p2_shifts import make_env_cfg, make_env
    from t2_eval_students import Student
    cfg = make_env_cfg(shift, sev, onset, **params)
    env = make_env(shift, cfg)
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        if spec == MPC:
            from nmc.controllers.mpc_teacher import MPCTeacher, MPCConfig
            pol = MPCTeacher(MPCConfig(**(mpc_cfg or {})))
            pol.reset(seed)
            act = lambda o: pol.act(o, env)
        else:
            st = Student(spec, seed)
            act = st.act
        k, coll, kind, path, info = 0, 0, "", 0.0, {}
        p_prev, p_on = env._robot_pose()[0].copy(), None
        while True:
            obs, r, term, trunc, info = env.step(act(obs))
            k += 1
            p = env._robot_pose()[0].copy()
            path += float(np.linalg.norm(p - p_prev)); p_prev = p
            if p_on is None and env.t >= cfg.shift_time_s:
                p_on = p
            if info.get("collision"):
                coll, kind = 1, info.get("collision_kind") or ""
            if term or trunc:
                break
        disp = float(np.linalg.norm(p - p_on)) if p_on is not None else ""
        rows.append({"shift": shift, "severity": sev, "params": ",".join(f"{a}={b}" for a, b in sorted(params.items())),
                     "onset": onset, "student": short(spec), "seed": seed,
                     "reached": int(bool(info.get("reached"))), "collision": coll, "kind": kind,
                     "fell": int(bool(info.get("fell"))), "steps": k, "t": round(env.t, 2),
                     "final_dist": round(env._goal_distance(), 3), "path_len": round(path, 2),
                     "disp_post": round(disp, 2) if disp != "" else ""})
    env.close()
    return rows


def parse_cells(s):
    cells = []
    for part in s.split(";"):
        name, sevs = part.split(":")
        cells.append((name, [float(x) for x in sevs.split(",")]))
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="")
    ap.add_argument("--cells", default="", help="'shift:s1,s2;shift2:s1'")
    ap.add_argument("--params", default="", help="k=v,... passed to every cell's builder")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=50000)
    ap.add_argument("--onset", type=float, default=3.0)
    ap.add_argument("--students", default="snn,mlp", help="snn,mlp,mpc")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=10, help="seeds per task")
    ap.add_argument("--tag", default="e23")
    ap.add_argument("--mpc-cfg", default="", help="MPCConfig overrides k=v,... (student label 'MPC')")
    args = ap.parse_args()
    assert args.seed0 >= 50000, "screening seeds must be 50000+"
    from p2_shifts import parse_params
    params = parse_params(args.params)
    mpc_cfg = parse_params(args.mpc_cfg)
    cells = PRESETS.get(args.preset, []) + (parse_cells(args.cells) if args.cells else [])
    specs = []
    for s in args.students.split(","):
        specs += {"snn": SNN_V2, "mlp": [MLP_R9], "mpc": [MPC]}[s]
    path = OUT / f"screen_{args.tag}.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    pstr = ",".join(f"{a}={b}" for a, b in sorted(params.items()))
    done = set()
    if path.exists():
        with open(path) as fh:
            done = {(r["shift"], float(r["severity"]), r["params"], r["student"], int(r["seed"]))
                    for r in csv.DictReader(fh)}
    tasks = []
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    for shift, sevs in cells:
        for sev in sevs:
            for spec in specs:
                todo = [s for s in seeds if (shift, float(sev), pstr, short(spec), s) not in done]
                for i in range(0, len(todo), args.chunk):
                    tasks.append((shift, float(sev), params, args.onset, spec, todo[i:i + args.chunk],
                                  mpc_cfg))
    print(f"{path.name}: {len(tasks)} tasks", flush=True)
    new = not path.exists()
    t0 = time.time()
    with open(path, "a", newline="") as fh, ProcessPoolExecutor(args.workers) as ex:
        w = csv.DictWriter(fh, FIELDS)
        if new:
            w.writeheader()
        futs = {ex.submit(run_task, *t): t for t in tasks}
        for i, f in enumerate(as_completed(futs)):
            rows = f.result()
            w.writerows(rows); fh.flush()
            t = futs[f]
            if (i + 1) % 10 == 0 or i + 1 == len(tasks):
                print(f"[{i + 1}/{len(tasks)}] {t[0]} {t[1]:g} {short(t[4])}: "
                      f"{np.mean([r['reached'] for r in rows]):.2f}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
