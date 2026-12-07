"""Collect high-impulse push-recovery residual dataset for VestibularSpikingReflex (VSR).

Strictly disjoint collection seeds (>= 14_000_000; eval uses 73_000..73_002).
For each walker seed s in {0, 1, 2}, collects:
  - Phase 1: teacher-mixed rollouts (beta=0.50) under heavy pushes dV in [0.6, 2.6] m/s
  - Phase 2: frozen-student rollouts (beta=0.00) under pushes dV in [0.6, 2.4] m/s
Across standing (35%), forward/arc/yaw/lateral walking (65%), and 25% weak-leg envs.
Keeps only impact/recovery frames (s_hold >= 0.40) so 100% of VSR capacity learns
capture-point push recovery. Target: delta_a* = a_teacher(obs) - a_frozen(obs).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from lrtma_collect import PerEnvBodyShiftBatch
from nmc.locomotion.l9_io import load_policy, sample_command
from nmc.locomotion.lrtma import vsr_features
from nmc.locomotion.mujoco_walker import FALL_HEIGHT, FALL_UPZ, TeacherPolicy


def collect_for_seed(wseed: int, out_path: Path, n_envs: int = 128, steps_p1: int = 900,
                     steps_p2: int = 700, seed_base: int = 14_000_000):
    t0 = time.time()
    rng = np.random.default_rng(seed_base + 1000 * wseed)
    env = PerEnvBodyShiftBatch(n_envs)
    mass = float(env.model.body_subtreemass[env.base_id])
    teacher = TeacherPolicy()
    student = load_policy(ROOT / f"assets/lrtma/t2c_sp_s{wseed}.pt")

    feats_list, targets_list, weights_list = [], [], []

    for phase, (n_steps, beta, dv_hi) in enumerate([(steps_p1, 0.50, 2.6), (steps_p2, 0.00, 2.3)], 1):
        for i in range(n_envs):
            env.reset_env(i, rng, randomize=True)
            if rng.random() < 0.35:
                env.cmd[i] = np.array([0.0, 0.0, 0.0])
            else:
                env.cmd[i] = sample_command(rng)
            # 25% envs have a single weak leg (0.5..0.75) so VSR also knows weak-leg push recovery
            legs = np.ones(4, dtype=np.float32)
            if rng.random() < 0.25:
                legs[int(rng.integers(4))] = float(rng.uniform(0.50, 0.75))
            env.env_leg_gains[i] = legs
            env.env_friction[i] = 0.6
            env.env_payload_kg[i] = 0.0
        student.reset(n_envs)

        prev_v = np.zeros((n_envs, 3), dtype=np.float32)
        has_prev = np.zeros(n_envs, dtype=bool)
        s_hold = np.zeros(n_envs, dtype=np.float32)

        next_push = rng.integers(35, 95, size=n_envs)
        push_left = np.zeros(n_envs, dtype=np.int32)
        push_vec = np.zeros((n_envs, 2), dtype=np.float64)
        next_cmd = rng.integers(80, 220, size=n_envs)

        for t in range(n_steps):
            # Trigger new kicks
            due = (next_push <= 0) & (push_left == 0)
            if np.any(due):
                idx = np.flatnonzero(due)
                dur = rng.integers(3, 8, size=len(idx))  # 0.06..0.14 s
                dv = rng.uniform(0.6, dv_hi, size=len(idx))
                ang = rng.uniform(0.0, 2.0 * np.pi, size=len(idx))
                fmag = mass * dv / (dur * 0.02)
                push_left[idx] = dur
                push_vec[idx, 0] = fmag * np.cos(ang)
                push_vec[idx, 1] = fmag * np.sin(ang)
                next_push[idx] = rng.integers(55, 130, size=len(idx))

            env.push_force[:] = 0.0
            active_p = push_left > 0
            if np.any(active_p):
                env.push_force[active_p, :2] = push_vec[active_p]
                push_left[active_p] -= 1
            next_push[~active_p] -= 1

            obs = env.obs()
            v = obs[:, 0:3].astype(np.float32)
            pv = np.where(has_prev[:, None], prev_v, v)
            feat, s_vest = vsr_features(obs, pv)
            prev_v[:] = v
            has_prev[:] = True
            s_hold = np.maximum(s_vest, 0.88 * s_hold)

            a_teach = teacher.act(obs)
            a_stud = student.act(obs)
            da_star = np.clip(a_teach - a_stud, -2.0, 2.0).astype(np.float32)

            # Save impact / recovery frames (s_hold >= 0.40) + 5% calm anchors (target=0)
            keep_imp = s_hold >= 0.40
            keep_calm = (~keep_imp) & (rng.random(n_envs) < 0.04)
            keep = keep_imp | keep_calm
            if np.any(keep):
                f_k = feat[keep]
                t_k = da_star[keep].copy()
                w_k = np.where(keep_imp[keep], 1.0 + 1.5 * np.clip(s_hold[keep] - 0.6, 0.0, 2.5), 0.25).astype(np.float32)
                t_k[keep_calm[keep]] = 0.0  # gentle zero anchor when calm
                feats_list.append(f_k)
                targets_list.append(t_k)
                weights_list.append(w_k)

            # Applied action
            use_t = rng.random(n_envs) < beta
            act = np.where(use_t[:, None], a_teach, a_stud)
            env.step(act)

            h, upz, _, _, _ = env.base_quantities()
            fell = (upz < FALL_UPZ) | (h < FALL_HEIGHT)
            if np.any(fell):
                for i in np.flatnonzero(fell):
                    env.reset_env(int(i), rng, randomize=True)
                    env.cmd[i] = np.zeros(3) if rng.random() < 0.35 else sample_command(rng)
                student.reset(n_envs, mask=fell)
                prev_v[fell] = 0.0
                has_prev[fell] = False
                s_hold[fell] = 0.0
                push_left[fell] = 0
                next_push[fell] = rng.integers(35, 95, size=int(fell.sum()))

            next_cmd -= 1
            chg = next_cmd <= 0
            if np.any(chg):
                for i in np.flatnonzero(chg):
                    env.cmd[i] = np.zeros(3) if rng.random() < 0.35 else sample_command(rng)
                next_cmd[chg] = rng.integers(80, 220, size=int(chg.sum()))

        print(f"  s{wseed} phase {phase} done ({sum(len(x) for x in feats_list)} frames, {time.time()-t0:.1f}s)", flush=True)

    X = np.concatenate(feats_list, axis=0)
    Y = np.concatenate(targets_list, axis=0)
    W = np.concatenate(weights_list, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, X=X, Y=Y, W=W)
    print(f"Saved {out_path}: X={X.shape}, mean|Y|={np.abs(Y).mean():.4f} ({time.time()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out-dir", default="data/lrtma/push_vsr")
    args = ap.parse_args()
    out_dir = ROOT / args.out_dir
    for s in args.seeds:
        collect_for_seed(s, out_dir / f"vsr_data_s{s}.npz")


if __name__ == "__main__":
    main()
