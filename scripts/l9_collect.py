"""L9: teacher / DAgger data collection in MuJoCo (CPU, one process, batched envs).

Every step the MLP teacher labels the state; the applied action is the teacher's (--student
none) or, per env and step, the teacher's with probability --beta and the student's otherwise
(DAgger). Commands follow the collection distribution (l9_io.sample_command), re-drawn after
exponential holding times (mean 4 s, clipped to [1, 10] s). Random pushes (horizontal force
on the trunk, 0.05-0.2 s, velocity change up to --push-max m/s, every 2-6 s) widen the state
distribution. A fallen env (same fall rule as the walk test) is reset with the Playground
reset distribution and flagged `first` at its next step.

Output npz (step-major): obs (S, E, 48) f32, label (S, E, 12) f32 teacher action,
applied (S, E, 12) f32, first (S, E) bool, [phi (S, E) f32 for CPG students], meta json.
Seeds: collection seeds are >= 10_000_000 (disjoint from walk-test seeds).

Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/l9_collect.py --out data/l9_data/teacher_a.npz --seed 10000000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np

from nmc.locomotion.l9_io import load_policy, sample_command
from nmc.locomotion.mujoco_walker import FALL_HEIGHT, FALL_UPZ, Go2Batch, TeacherPolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--student", default="none")
    ap.add_argument("--beta", type=float, default=0.0, help="per-step prob. of applying the teacher action")
    ap.add_argument("--n-envs", type=int, default=256)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--push-max", type=float, default=1.2)
    args = ap.parse_args()
    if args.seed < 10_000_000:
        raise SystemExit("collection seeds must be >= 10_000_000 (walk-test seeds are below)")
    if os.path.exists(args.out):
        raise SystemExit(f"refusing to overwrite {args.out}")
    rng = np.random.default_rng(args.seed)
    E, S = args.n_envs, args.steps
    env = Go2Batch(E)
    teacher = TeacherPolicy()
    student = None if args.student == "none" else load_policy(args.student)
    for i in range(E):
        env.reset_env(i, rng)
        env.cmd[i] = sample_command(rng)
    if student is not None:
        student.reset(E)
    next_cmd = np.clip(rng.exponential(4.0, E), 1, 10) / 0.02
    next_push = rng.uniform(2, 6, E) / 0.02
    push_left = np.zeros(E, int)
    obs_b = np.zeros((S, E, 48), np.float32); lab_b = np.zeros((S, E, 12), np.float32)
    app_b = np.zeros((S, E, 12), np.float32); first = np.zeros((S, E), bool)
    phi_b = np.zeros((S, E), np.float32) if (student is not None and hasattr(student, "phi")) else None
    first[0] = True
    n_falls = 0
    t0 = time.time()
    for t in range(S):
        # commands
        due = next_cmd <= 0
        for i in np.flatnonzero(due):
            env.cmd[i] = sample_command(rng)
            next_cmd[i] = np.clip(rng.exponential(4.0), 1, 10) / 0.02
        next_cmd -= 1
        # pushes
        start = (next_push <= 0) & (push_left == 0)
        for i in np.flatnonzero(start):
            dur = rng.uniform(0.05, 0.2)
            mag = rng.uniform(0, args.push_max)
            ang = rng.uniform(0, 2 * np.pi)
            env.push_force[i] = [env.mass * mag / dur * np.cos(ang), env.mass * mag / dur * np.sin(ang), 0.0]
            push_left[i] = max(1, int(round(dur / 0.02)))
            next_push[i] = rng.uniform(2, 6) / 0.02
        next_push -= 1
        o = env.obs()
        a_t = teacher.act(o)
        if student is not None:
            if phi_b is not None:
                phi_b[t] = student.phi
            a_s = student.act(o)
            use_t = rng.random(E) < args.beta
            a = np.where(use_t[:, None], a_t, a_s)
        else:
            a = a_t
        obs_b[t], lab_b[t], app_b[t] = o, a_t, a
        env.step(a)
        push_left = np.maximum(push_left - 1, 0)
        env.push_force[push_left == 0] = 0.0
        h, upz, _, _, _ = env.base_quantities()
        fell = (upz < FALL_UPZ) | (h < FALL_HEIGHT)
        if fell.any():
            n_falls += int(fell.sum())
            for i in np.flatnonzero(fell):
                env.reset_env(i, rng)
                push_left[i] = 0
            if student is not None:
                student.reset(E, mask=fell)
            if t + 1 < S:
                first[t + 1] |= fell
        if t % 200 == 0:
            print(f"step {t}/{S}  falls so far {n_falls}  ({time.time()-t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    extra = {} if phi_b is None else {"phi": phi_b}
    meta = dict(vars(args), n_falls=n_falls, seconds=time.time() - t0)
    np.savez_compressed(args.out, obs=obs_b, label=lab_b, applied=app_b, first=first,
                        meta=json.dumps(meta), **extra)
    print(f"saved {args.out}: {S} steps x {E} envs, falls {n_falls}, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
