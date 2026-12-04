"""L-B: DAgger collection under leg-weakness domain randomisation (or the matched nominal control).

Same loop as scripts/l9_collect.py (teacher labels every state; applied action = student's with
beta = 0; commands re-drawn after exponential holding times; random trunk pushes; fallen envs are
reset and flagged `first`), with one difference: every env has its own weak-leg shift. Go2Batch
shares one MjModel per batch, so `PerEnvShiftBatch` (below) writes each env's actuator gain / bias /
force-range rows into the shared model right before stepping that env (same arithmetic as
mujoco_walker.apply_shift; one model in memory instead of one per shift: a first version with one
Go2Batch per 16-env group needed 2.8-4.5 GB RSS per process and was aborted).

DR distribution (--mode dr), drawn per env from the collection seed:
  with prob. 0.2 nominal; else leg ~ U{FR, FL, RR, RL}, gain ~ U(0.4, 1.0)
  (gain multiplies kp, kd and the torque limit of the leg's 3 actuators, = L9's weak-leg shift).
--mode nominal: every env nominal (the "more DAgger data without DR" control); the RNG stream
is consumed identically, so commands / pushes / resets are drawn the same way.
A shift persists through the env's fall-resets (one draw per env per round).

Output npz: as l9_collect.py (obs, label, applied, first, meta) + per-env `group_shift` list in meta.
Seeds must be >= 10_000_000 (walk-test seeds are below).
Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/lb_collect_dr.py --student data/l9_final/t2c_sp_s0.pt \
        --mode dr --seed 10800000 --out data/lb_data/dr_r1_s0.npz
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np

from nmc.locomotion.l9_io import load_policy, sample_command
from nmc.locomotion.mujoco_walker import ACT_LEGS, FALL_HEIGHT, FALL_UPZ, Go2Batch, Shift, TeacherPolicy, apply_shift
from nmc.platform.go2_rl_walker import ACTION_SCALE, N_SUBSTEPS
import mujoco

DR_P_NOMINAL = 0.2
DR_GAIN = (0.4, 1.0)


def draw_group_shifts(rng, n_groups, mode):
    out = []
    for _ in range(n_groups):
        u_nom, u_leg, u_gain = rng.random(), int(rng.integers(0, 4)), float(rng.uniform(*DR_GAIN))
        if mode == "nominal" or u_nom < DR_P_NOMINAL:
            out.append(None)
        else:
            out.append(dict(weak_leg=ACT_LEGS[u_leg], weak_gain=u_gain))
    return out


class PerEnvShiftBatch(Go2Batch):
    """Go2Batch with one weak-leg shift per env (None = nominal), applied by swapping the actuator
    rows of the shared MjModel before each env's physics steps."""

    def __init__(self, n_envs, shifts):
        super().__init__(n_envs, shift=None)
        nu = self.model.nu
        self.nom = (self.model.actuator_gainprm.copy(), self.model.actuator_biasprm.copy(),
                    self.model.actuator_forcerange.copy())
        self.params = []
        for s in shifts:
            if s is None:
                self.params.append(self.nom)
                continue
            m = _load_model_copy(self)
            apply_shift(m, Shift(**s))
            self.params.append((m.actuator_gainprm.copy(), m.actuator_biasprm.copy(), m.actuator_forcerange.copy()))
        assert all(p[0].shape[0] == nu for p in self.params)

    def step(self, act, active=None):
        act = np.asarray(act, np.float64)
        power = np.zeros(self.n)
        for i, d in enumerate(self.datas):
            if active is not None and not active[i]:
                continue
            g, b, fr = self.params[i]
            self.model.actuator_gainprm[:] = g
            self.model.actuator_biasprm[:] = b
            self.model.actuator_forcerange[:] = fr
            d.ctrl[:] = self.default_pose + act[i] * ACTION_SCALE
            if self.push_force[i].any():
                d.xfrc_applied[self.base_id, :3] = self.push_force[i]
            else:
                d.xfrc_applied[self.base_id, :3] = 0.0
            p = 0.0
            for _ in range(N_SUBSTEPS):
                mujoco.mj_step(self.model, d)
                p += np.maximum(d.qfrc_actuator[6:] * d.qvel[6:], 0.0).sum()
            power[i] = p / N_SUBSTEPS
            self.last_act[i] = act[i]
        return power


_TEMPLATE = {}


def _load_model_copy(batch):
    """A throw-away copy of the batch's model (only its actuator rows are read)."""
    if "m" not in _TEMPLATE:
        from nmc.platform.go2_rl_walker import _load_model
        _TEMPLATE["m"] = _load_model(None)
    m = _TEMPLATE["m"]
    m.actuator_gainprm[:] = batch.nom[0]; m.actuator_biasprm[:] = batch.nom[1]; m.actuator_forcerange[:] = batch.nom[2]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--mode", choices=["dr", "nominal"], required=True)
    ap.add_argument("--n-envs", type=int, default=512)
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
    shifts = draw_group_shifts(rng, E, args.mode)
    env = PerEnvShiftBatch(E, shifts)
    teacher = TeacherPolicy()
    student = load_policy(args.student)
    for i in range(E):
        env.reset_env(i, rng)
        env.cmd[i] = sample_command(rng)
    student.reset(E)
    mass = env.mass
    next_cmd = np.clip(rng.exponential(4.0, E), 1, 10) / 0.02
    next_push = rng.uniform(2, 6, E) / 0.02
    push_left = np.zeros(E, int)
    obs_b = np.zeros((S, E, 48), np.float32); lab_b = np.zeros((S, E, 12), np.float32)
    app_b = np.zeros((S, E, 12), np.float32); first = np.zeros((S, E), bool)
    first[0] = True
    n_falls = 0
    falls_env = np.zeros(E, int)
    t0 = time.time()
    for t in range(S):
        for i in np.flatnonzero(next_cmd <= 0):
            env.cmd[i] = sample_command(rng)
            next_cmd[i] = np.clip(rng.exponential(4.0), 1, 10) / 0.02
        next_cmd -= 1
        start = (next_push <= 0) & (push_left == 0)
        for i in np.flatnonzero(start):
            dur = rng.uniform(0.05, 0.2)
            mag = rng.uniform(0, args.push_max)
            ang = rng.uniform(0, 2 * np.pi)
            env.push_force[i] = [mass * mag / dur * np.cos(ang), mass * mag / dur * np.sin(ang), 0.0]
            push_left[i] = max(1, int(round(dur / 0.02)))
            next_push[i] = rng.uniform(2, 6) / 0.02
        next_push -= 1
        o = env.obs()
        a_t = teacher.act(o)
        a_s = student.act(o)
        use_t = rng.random(E) < 0.0          # beta = 0 (consumes the RNG like l9_collect)
        a = np.where(use_t[:, None], a_t, a_s)
        obs_b[t], lab_b[t], app_b[t] = o, a_t, a
        env.step(a)
        push_left = np.maximum(push_left - 1, 0)
        env.push_force[push_left == 0] = 0.0
        h, upz, _, _, _ = env.base_quantities()
        fell = (upz < FALL_UPZ) | (h < FALL_HEIGHT)
        if fell.any():
            n_falls += int(fell.sum())
            for i in np.flatnonzero(fell):
                falls_env[i] += 1
                env.reset_env(i, rng)
                push_left[i] = 0
            student.reset(E, mask=fell)
            if t + 1 < S:
                first[t + 1] |= fell
        if t % 200 == 0:
            print(f"step {t}/{S}  falls so far {n_falls}  ({time.time()-t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    meta = dict(vars(args), n_falls=n_falls, seconds=time.time() - t0, group_shift=shifts,
                falls_env=falls_env.tolist(), dr_p_nominal=DR_P_NOMINAL, dr_gain=DR_GAIN)
    np.savez_compressed(args.out, obs=obs_b, label=lab_b, applied=app_b, first=first, meta=json.dumps(meta))
    print(f"saved {args.out}: {S} steps x {E} envs, falls {n_falls}, {time.time()-t0:.0f}s", flush=True)
    nom = np.array([s is None for s in shifts])
    gains = np.array([s["weak_gain"] if s else 1.0 for s in shifts])
    print(f"  nominal envs {nom.sum()}: falls {falls_env[nom].sum()}; weak envs {(~nom).sum()}: falls {falls_env[~nom].sum()}; "
          f"gain<0.6 envs {(gains < 0.6).sum()}: falls {falls_env[gains < 0.6].sum()}", flush=True)
    del env
    gc.collect()


if __name__ == "__main__":
    main()
