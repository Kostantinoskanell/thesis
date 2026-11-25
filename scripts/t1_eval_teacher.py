"""T1 step 2 -- paired evaluation of the A* teacher (PrivilegedExpert, D3 config) vs the
MPC teacher (MPCTeacher) on identical episodes (env.reset(seed) identical per pair).

Base distribution (shift disabled) as in D3's demo collection (seeds 1000+), and
optionally the obstacle-density-doubling shift. Writes a per-episode CSV
archive/T1_teacher_v2/teacher_eval_<tag>.csv (appends; resumes).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "archive" / "T1_teacher_v2"
FIELDS = ["teacher", "seed", "reached", "collision", "collision_kind", "fell", "steps", "t",
          "ms_per_step"]


def make_teacher(name, mpc_kw=None):
    if name == "astar":
        from nmc.controllers.privileged_expert import PrivilegedExpert, PrivilegedConfig
        return PrivilegedExpert(PrivilegedConfig(inflate_m=0.9, fallback_inflations_m=(0.9, 0.7, 0.55)))
    from nmc.controllers.mpc_teacher import MPCTeacher, MPCConfig
    return MPCTeacher(MPCConfig(**(mpc_kw or {})))


def run(name, seed, shift, mpc_kw=None):
    import numpy as np
    from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig
    cfg = Go2NavConfig(shift_time_s=(30.0 if shift == "obstacles" else 1e9),
                       shift_type="obstacles", episode_len_s=60.0)
    env = Go2NavEnv(cfg)
    teacher = make_teacher(name, mpc_kw)
    obs = env.reset(seed=seed)
    if isinstance(obs, tuple):
        obs = obs[0]
    if hasattr(teacher, "reset"):
        teacher.reset(seed) if name == "mpc" else teacher.reset()
    steps, info, tt = 0, {}, 0.0
    while True:
        t0 = time.perf_counter()
        a = teacher.act(obs, env)
        tt += time.perf_counter() - t0
        obs, r, term, trunc, info = env.step(a)
        steps += 1
        if term or trunc:
            break
    env.close()
    return {"teacher": name, "seed": seed, "reached": int(bool(info.get("reached"))),
            "collision": int(bool(info.get("collision"))),
            "collision_kind": info.get("collision_kind") or "",
            "fell": int(bool(info.get("fell"))), "steps": steps, "t": round(info.get("t", 0), 2),
            "ms_per_step": round(1000 * tt / steps, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teachers", default="astar,mpc")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--shift", default="none", choices=["none", "obstacles"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--tag", default="base")
    args = ap.parse_args()
    path = OUT / f"teacher_eval_{args.tag}.csv"
    done = set()
    if path.exists():
        with open(path) as f:
            for row in csv.DictReader(f):
                done.add((row["teacher"], int(row["seed"])))
    tasks = [(t, args.seed0 + i) for i in range(args.episodes) for t in args.teachers.split(",")
             if (t, args.seed0 + i) not in done]
    print(f"{len(done)} done, {len(tasks)} to run", flush=True)
    new = not path.exists()
    with open(path, "a", newline="") as f, ProcessPoolExecutor(args.workers) as ex:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        futs = {ex.submit(run, t, s, args.shift): (t, s) for t, s in tasks}
        for i, fu in enumerate(as_completed(futs)):
            row = fu.result()
            w.writerow(row)
            f.flush()
            print(f"[{i + 1}/{len(tasks)}] {row}", flush=True)


if __name__ == "__main__":
    main()
