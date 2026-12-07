"""L-RTMA multi-shift training data collector (single-leg weakness, low friction, payload, nominal).

STRICTLY ZERO OOD LEAKAGE:
  - Training contains ONLY single-leg weakness g in [0.45, 0.90], friction mu in [0.15, 0.45],
    payload in [1.5, 4.5] kg, and nominal.
  - Dual-leg faults (FL+RL actuator_asym, FR+RL diagonal), severe g=0.35, and mid-stride leg swaps
    are NEVER generated during training.
  - Uses collection seeds >= 12_000_000 (completely disjoint from eval seeds 71000+).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco
import numpy as np

from nmc.locomotion.l9_io import load_policy, sample_command
from nmc.locomotion.lrtma import (
    E_BODY_DIM,
    LocoReafferenceExtractor,
    physics_compensate_action,
    shift_to_e_body,
)
from nmc.locomotion.mujoco_walker import (
    ACT_LEGS,
    ACTION_SCALE,
    FALL_HEIGHT,
    FALL_UPZ,
    Go2Batch,
    N_SUBSTEPS,
    Shift,
    TeacherPolicy,
    apply_shift,
)
from nmc.platform.go2_rl_walker import _load_model


class PerEnvBodyShiftBatch(Go2Batch):
    """Memory-efficient single-MjModel Go2Batch supporting arbitrary per-env leg gains, friction, and payload."""

    def __init__(self, n_envs: int):
        super().__init__(n_envs, shift=None)
        self.nom_gain = self.model.actuator_gainprm.copy()
        self.nom_bias = self.model.actuator_biasprm.copy()
        self.nom_frc = self.model.actuator_forcerange.copy()
        self.nom_mass = float(self.model.body_mass[self.base_id])
        self.nom_ipos = self.model.body_ipos[self.base_id].copy()
        self.nom_floor_prio = int(self.model.geom_priority[self.floor_id])
        self.nom_fric = self.model.geom_friction[self.floor_id].copy()

        self.leg_act_ids = {
            leg: [self.model.actuator(f"{leg}_{j}").id for j in ("hip", "thigh", "calf")]
            for leg in ACT_LEGS
        }
        # Per-env active shift arrays (updated dynamically at onset/offset!)
        self.env_leg_gains = np.ones((self.n, 4), dtype=np.float32)
        self.env_friction = np.full(self.n, 0.6, dtype=np.float32)
        self.env_payload_kg = np.zeros(self.n, dtype=np.float32)
        self.env_payload_x = np.zeros(self.n, dtype=np.float32)

    def current_e_body(self) -> np.ndarray:
        out = np.zeros((self.n, E_BODY_DIM), dtype=np.float32)
        out[:, :4] = np.clip(1.0 - self.env_leg_gains, 0.0, 0.85)
        out[:, 4] = np.clip((0.6 - self.env_friction) / 0.5, 0.0, 1.0)
        out[:, 5] = np.clip(self.env_payload_kg / 5.0, 0.0, 1.5)
        return out

    def step(self, act: np.ndarray, active: np.ndarray | None = None):
        act = np.asarray(act, dtype=np.float64)
        power = np.zeros(self.n)
        for i, d in enumerate(self.datas):
            if active is not None and not active[i]:
                continue
            # Write per-env physical parameters into shared model
            self.model.actuator_gainprm[:] = self.nom_gain
            self.model.actuator_biasprm[:] = self.nom_bias
            self.model.actuator_forcerange[:] = self.nom_frc
            for li, leg in enumerate(ACT_LEGS):
                g = float(self.env_leg_gains[i, li])
                if g != 1.0:
                    for aid in self.leg_act_ids[leg]:
                        self.model.actuator_gainprm[aid, 0] *= g
                        self.model.actuator_biasprm[aid, 1] *= g
                        self.model.actuator_biasprm[aid, 2] *= g
                        self.model.actuator_forcerange[aid] *= g

            pk = float(self.env_payload_kg[i])
            if pk > 0.0:
                m0 = self.nom_mass
                self.model.body_mass[self.base_id] = m0 + pk
                self.model.body_ipos[self.base_id] = (m0 * self.nom_ipos + pk * np.array([float(self.env_payload_x[i]), 0.0, 0.0])) / (m0 + pk)
            else:
                self.model.body_mass[self.base_id] = self.nom_mass
                self.model.body_ipos[self.base_id] = self.nom_ipos

            mu_i = float(self.env_friction[i])
            if mu_i < 0.59:
                self.model.geom_priority[self.floor_id] = 2
                self.model.geom_friction[self.floor_id, 0] = mu_i
            else:
                self.model.geom_priority[self.floor_id] = self.nom_floor_prio
                self.model.geom_friction[self.floor_id, 0] = self.nom_fric[0]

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


def draw_env_shift(rng: np.random.Generator):
    """Draw ONE in-distribution single-axis shift (or nominal). Never dual-leg or g<0.45!"""
    u = rng.random()
    onset = 0 if rng.random() < 0.35 else int(rng.integers(75, 220))
    if u < 0.22:
        return {"kind": "none", "gains": np.ones(4, np.float32), "mu": 0.6, "pay": 0.0, "px": 0.0, "onset": 0}
    if u < 0.70:
        leg = int(rng.integers(0, 4))
        g = float(rng.uniform(0.45, 0.90))
        gains = np.ones(4, np.float32)
        gains[leg] = g
        return {"kind": "weak", "gains": gains, "mu": 0.6, "pay": 0.0, "px": 0.0, "onset": onset}
    if u < 0.88:
        mu = float(rng.uniform(0.15, 0.45))
        return {"kind": "ice", "gains": np.ones(4, np.float32), "mu": mu, "pay": 0.0, "px": 0.0, "onset": onset}
    pay = float(rng.uniform(1.5, 4.5))
    px = float(rng.uniform(-0.10, 0.15))
    return {"kind": "payload", "gains": np.ones(4, np.float32), "mu": 0.6, "pay": pay, "px": px, "onset": onset}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--student", default="none", help="optional frozen PopSAN student for student-driven DAgger")
    ap.add_argument("--beta", type=float, default=0.5, help="prob of applying physics-restored teacher vs student")
    ap.add_argument("--n-envs", type=int, default=384)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()

    if args.seed < 12_000_000:
        raise SystemExit("L-RTMA collection seeds must be >= 12_000_000")
    rng = np.random.default_rng(args.seed)
    E, S = args.n_envs, args.steps

    env = PerEnvBodyShiftBatch(E)
    teacher = TeacherPolicy()
    student = None if args.student == "none" else load_policy(args.student)
    if student is not None:
        student.reset(E)

    specs = [draw_env_shift(rng) for _ in range(E)]
    ep_step = np.zeros(E, dtype=np.int32)
    for i in range(E):
        env.reset_env(i, rng)
        env.cmd[i] = sample_command(rng)
    next_cmd = np.clip(rng.exponential(4.0, E), 1.5, 8.0) / 0.02

    ext = LocoReafferenceExtractor(E)
    obs_b = np.zeros((S, E, 48), dtype=np.float32)
    reaff_b = np.zeros((S, E, 32), dtype=np.float32)
    raw_b = np.zeros((S, E, 18), dtype=np.float32)
    lab_b = np.zeros((S, E, 12), dtype=np.float32)
    e_b = np.zeros((S, E, E_BODY_DIM), dtype=np.float32)
    first_b = np.zeros((S, E), dtype=bool)
    first_b[0] = True

    t0 = time.time()
    n_falls = 0
    for t in range(S):
        # Update active per-env shift based on ep_step >= onset
        for i in range(E):
            sp = specs[i]
            if ep_step[i] >= sp["onset"]:
                env.env_leg_gains[i] = sp["gains"]
                env.env_friction[i] = sp["mu"]
                env.env_payload_kg[i] = sp["pay"]
                env.env_payload_x[i] = sp["px"]
            else:
                env.env_leg_gains[i] = 1.0
                env.env_friction[i] = 0.6
                env.env_payload_kg[i] = 0.0
                env.env_payload_x[i] = 0.0

        due = next_cmd <= 0
        for i in np.flatnonzero(due):
            env.cmd[i] = sample_command(rng)
            next_cmd[i] = np.clip(rng.exponential(4.0), 1.5, 8.0) / 0.02
        next_cmd -= 1

        o = env.obs()
        e_true = env.current_e_body()
        if t > 0 and np.any(first_b[t]):
            ext.reset(E, mask=first_b[t])
        reaff, raw = ext.step(o)

        a_t_raw = teacher.act(o)
        # Privileged physics-restored teacher label (handles weak legs & ice smoothly!)
        a_t_comp = physics_compensate_action(a_t_raw, o, e_true, phys_scale=0.85)

        if student is not None:
            a_s = student.act(o)
            use_t = rng.random(E) < args.beta
            a_app = np.where(use_t[:, None], a_t_comp, a_s)
        else:
            # Mix 50% uncompensated teacher + 50% compensated teacher across envs so adapter sees both
            # sagged and recovered trajectories!
            use_c = (np.arange(E) % 2 == 0)
            a_app = np.where(use_c[:, None], a_t_comp, a_t_raw)

        obs_b[t] = o
        reaff_b[t] = reaff
        raw_b[t] = raw
        lab_b[t] = a_t_comp
        e_b[t] = e_true

        env.step(a_app)
        ep_step += 1

        h, upz, _, _, _ = env.base_quantities()
        fell = (upz < FALL_UPZ) | (h < FALL_HEIGHT)
        if np.any(fell):
            n_falls += int(fell.sum())
            for i in np.flatnonzero(fell):
                env.reset_env(i, rng)
                env.cmd[i] = sample_command(rng)
                specs[i] = draw_env_shift(rng)
                ep_step[i] = 0
            if student is not None:
                student.reset(E, mask=fell)
            if t + 1 < S:
                first_b[t + 1, fell] = True

        if (t + 1) % 200 == 0:
            print(f"  step {t+1}/{S} falls={n_falls} [{time.time()-t0:.1f}s]", flush=True)

    out_p = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p, obs=obs_b, reaff=reaff_b, raw=raw_b, label=lab_b, e_body=e_b, first=first_b,
        meta=json.dumps({"seed": args.seed, "E": E, "S": S, "falls": n_falls, "student": args.student}),
    )
    print(f"Saved {out_p} ({S}x{E}={S*E} frames, falls={n_falls}, {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
