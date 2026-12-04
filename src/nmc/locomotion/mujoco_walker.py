"""L9: batched MuJoCo Go2 walking harness (teacher, spiking students, shifts, walk-test metrics).

Physics, observation and control scheme are those of `nmc.platform.go2_rl_walker.Go2RLWalker`
(the locomotion layer under the SNN navigator): Playground Go2 scene, sim_dt 0.004, ctrl_dt
0.02 (5 substeps), motor targets = default_pose + 0.5 * action into the XML's PD position
servos (kp 50, kd 0.5, joint damping 2, |tau| <= 24 N m). The 48-d observation is built exactly
as `Go2RLWalker.obs()`; `check_parity()` verifies that a single env driven by the teacher
reproduces `Go2RLWalker` bit for bit.

Index conventions (they differ, and the teacher was trained with exactly this mismatch):
  observation joints (qpos[7:], qvel[6:]) : FL, FR, RL, RR  x (hip, thigh, calf)
  action / actuator order                  : FR, FL, RR, RL  x (hip, thigh, calf)
  obs layout: linvel 0:3 | gyro 3:6 | gravity 6:9 | q-q0 9:21 | qd 21:33 | last_act 33:45 | cmd 45:48

Nothing here changes Go2RLWalker; this module only imports its model loader and constants.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from nmc.platform.go2_rl_walker import (ACTION_SCALE, N_SUBSTEPS, _EXPORT, _load_model)

OBS_DIM, ACT_DIM = 48, 12
CMD_SL = slice(45, 48)
ACT_LEGS = ["FR", "FL", "RR", "RL"]          # actuator order, 3 actuators per leg
OBS_LEGS = ["FL", "FR", "RL", "RR"]          # joint (qpos) order
FOOT_GEOMS = ["FL", "FR", "RL", "RR"]


# ----------------------------------------------------------------------------- shifts
@dataclass
class Shift:
    """Body / environment shift applied to the (private) MjModel of a batch.
    weak_leg   : leg name (FR/FL/RR/RL) whose 3 actuators are weakened, or None
    weak_gain  : multiplier on that leg's servo stiffness kp, damping kd and torque limit
    payload_kg : extra point mass added to the trunk ('base' body)
    payload_x  : fore-aft offset of the payload's centre of mass (m, + = forward)
    friction   : floor sliding friction (nominal 0.6), or None
    """
    weak_leg: str | None = None
    weak_gain: float = 1.0
    payload_kg: float = 0.0
    payload_x: float = 0.0
    friction: float | None = None

    def name(self) -> str:
        parts = []
        if self.weak_leg is not None and self.weak_gain != 1.0:
            parts.append(f"weak{self.weak_leg}{self.weak_gain:g}")
        if self.payload_kg:
            parts.append(f"pay{self.payload_kg:g}kg@{self.payload_x:+g}")
        if self.friction is not None:
            parts.append(f"mu{self.friction:g}")
        return "_".join(parts) or "none"


def apply_shift(model: mujoco.MjModel, shift: Shift | None) -> None:
    if shift is None:
        return
    if shift.weak_leg is not None and shift.weak_gain != 1.0:
        if shift.weak_leg not in ACT_LEGS:
            raise ValueError(f"weak_leg must be one of {ACT_LEGS}, got {shift.weak_leg!r}")
        g = float(shift.weak_gain)
        for jn in ("hip", "thigh", "calf"):
            a = model.actuator(f"{shift.weak_leg}_{jn}").id
            model.actuator_gainprm[a, 0] *= g        # kp (gain on ctrl)
            model.actuator_biasprm[a, 1] *= g        # -kp * q
            model.actuator_biasprm[a, 2] *= g        # -kd * qd
            model.actuator_forcerange[a] *= g        # torque limit
    if shift.payload_kg:
        b = model.body("base").id
        m0, m1 = float(model.body_mass[b]), float(shift.payload_kg)
        c0 = model.body_ipos[b].copy()
        c1 = np.array([shift.payload_x, 0.0, 0.0])
        model.body_ipos[b] = (m0 * c0 + m1 * c1) / (m0 + m1)
        # point mass: inertia unchanged apart from parallel-axis terms (small; ignored)
        model.body_mass[b] = m0 + m1
    if shift.friction is not None:
        # Feet and floor both have priority 1, so MuJoCo would use max(floor, foot = 0.8) and a
        # floor-only change would be inert (bug found 2026-11-28, docs/debug-log). As Go2NavEnv does,
        # raise the floor's priority so its friction alone sets foot-ground contact.
        fid = model.geom("floor").id
        model.geom_priority[fid] = 2
        model.geom_friction[fid, 0] = float(shift.friction)


# ----------------------------------------------------------------------------- policies
class TeacherPolicy:
    """Batched NumPy forward pass of the exported Playground MLP teacher (48-512-256-128-24,
    swish; deterministic action = tanh of the first 12 outputs). Same maths as
    nmc.rl.numpy_policy.NumpyGo2Policy, vectorised over a batch."""

    name = "teacher"

    def __init__(self, export_path=_EXPORT, w_override=None):
        z = np.load(export_path)
        self.mean = z["obs_mean"].astype(np.float64)
        self.std = z["obs_std"].astype(np.float64)
        n = int(z["n_layers"])
        self.weights = [z[f"w{i}"].astype(np.float64) for i in range(n)]
        self.biases = [z[f"b{i}"].astype(np.float64) for i in range(n)]
        if w_override is not None:
            self.weights = [w.astype(np.float64) for w in w_override]
        self.act_dim = self.weights[-1].shape[1] // 2

    def fc_dims(self):
        dims = [(w.shape[0], w.shape[1]) for w in self.weights]
        dims[-1] = (dims[-1][0], self.act_dim)     # only the mean head is evaluated at deploy
        return dims

    def reset(self, n: int, mask=None):
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = (np.asarray(obs, np.float64) - self.mean) / self.std
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = x @ w + b
            if i != last:
                x = x / (1.0 + np.exp(-x))
        return np.tanh(x[..., : self.act_dim])


# ----------------------------------------------------------------------------- env
class Go2Batch:
    """B independent Go2 simulations sharing one (optionally shifted) MjModel."""

    def __init__(self, n_envs: int, shift: Shift | None = None, scene_xml: str | None = None):
        self.n = int(n_envs)
        self.model = _load_model(scene_xml)
        apply_shift(self.model, shift)
        self.shift = shift
        self.datas = [mujoco.MjData(self.model) for _ in range(self.n)]
        key = self.model.keyframe("home")
        self.key_id = key.id
        self.init_qpos = key.qpos.copy()
        self.default_pose = key.qpos[7:].copy()
        self.imu = self.model.site("imu").id
        s1, s2 = self.model.sensor("local_linvel"), self.model.sensor("gyro")
        self.sl_linvel = slice(s1.adr[0], s1.adr[0] + 3)
        self.sl_gyro = slice(s2.adr[0], s2.adr[0] + 3)
        self.base_id = self.model.body("base").id
        self.mass = float(self.model.body_subtreemass[self.base_id])
        self.foot_ids = np.array([self.model.geom(g).id for g in FOOT_GEOMS])
        self.floor_id = self.model.geom("floor").id
        self.last_act = np.zeros((self.n, ACT_DIM))
        self.cmd = np.zeros((self.n, 3))
        self.alive = np.ones(self.n, bool)
        self.push_force = np.zeros((self.n, 3))

    # -- reset ------------------------------------------------------------------------
    def reset_env(self, i: int, rng: np.random.Generator | None = None, randomize: bool = True):
        """Home keyframe; with randomize the Playground training reset distribution
        (xy +-0.5 m, yaw U(-pi, pi), base 6-d velocity U(-0.5, 0.5))."""
        d = self.datas[i]
        mujoco.mj_resetDataKeyframe(self.model, d, self.key_id)
        if randomize and rng is not None:
            d.qpos[0:2] += rng.uniform(-0.5, 0.5, 2)
            yaw = rng.uniform(-3.14, 3.14)
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, d.qpos[3:7].copy(), np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]))
            d.qpos[3:7] = q
            d.qvel[0:6] = rng.uniform(-0.5, 0.5, 6)
        d.ctrl[:] = d.qpos[7:]
        mujoco.mj_forward(self.model, d)
        self.last_act[i] = 0.0
        self.alive[i] = True
        self.push_force[i] = 0.0

    # -- observation (mirrors Go2RLWalker.obs) ------------------------------------------
    def obs(self) -> np.ndarray:
        o = np.empty((self.n, OBS_DIM))
        g = np.array([0.0, 0.0, -1.0])
        for i, d in enumerate(self.datas):
            rot = d.site_xmat[self.imu].reshape(3, 3)
            o[i, 0:3] = d.sensordata[self.sl_linvel]
            o[i, 3:6] = d.sensordata[self.sl_gyro]
            o[i, 6:9] = rot.T @ g
            o[i, 9:21] = d.qpos[7:] - self.default_pose
            o[i, 21:33] = d.qvel[6:]
        o[:, 33:45] = self.last_act
        o[:, 45:48] = self.cmd
        return o

    # -- control tick -------------------------------------------------------------------
    def step(self, act: np.ndarray, active: np.ndarray | None = None):
        """Apply one 50 Hz action to every active env. Returns mean positive mechanical
        joint power over the 5 substeps (W, (B,)), sum over joints of max(tau*qd, 0)."""
        act = np.asarray(act, np.float64)
        power = np.zeros(self.n)
        for i, d in enumerate(self.datas):
            if active is not None and not active[i]:
                continue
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

    def base_quantities(self):
        """(height (B,), up_z (B,), xy (B,2), body-frame planar velocity (B,2), yaw rate (B,))"""
        h = np.array([d.qpos[2] for d in self.datas])
        upz = np.array([d.xmat[self.base_id][8] for d in self.datas])
        xy = np.array([d.qpos[0:2] for d in self.datas])
        vb = np.array([d.sensordata[self.sl_linvel][:2] for d in self.datas])
        wz = np.array([d.sensordata[self.sl_gyro][2] for d in self.datas])
        return h, upz, xy, vb, wz

    def foot_contacts(self) -> np.ndarray:
        """(B, 4) bool: foot geom (FL, FR, RL, RR) touching the floor."""
        out = np.zeros((self.n, 4), bool)
        for i, d in enumerate(self.datas):
            for k in range(d.ncon):
                c = d.contact[k]
                g1, g2 = c.geom1, c.geom2
                if g1 == self.floor_id or g2 == self.floor_id:
                    other = g2 if g1 == self.floor_id else g1
                    hit = np.flatnonzero(self.foot_ids == other)
                    if hit.size:
                        out[i, hit[0]] = True
        return out


# ----------------------------------------------------------------------------- protocol
FALL_UPZ = 0.5        # trunk tilted more than 60 degrees
FALL_HEIGHT = 0.15    # trunk below 15 cm (standing ~0.27-0.33 m)
SETTLE = 100          # steps (2 s) excluded from tracking metrics


@dataclass
class Episode:
    cmd: tuple                      # held (vx, vy, wz)
    seed: int                       # reset-randomisation seed
    tag: str = ""
    schedule: list | None = None    # optional [(step, (vx, vy, wz)), ...] (overrides cmd)
    pushes: list | None = None      # optional [(step, n_steps, (fx, fy, fz) N), ...]


def run_episodes(policy, episodes: list, n_steps: int = 1000, shift: Shift | None = None,
                 record_traj: bool = False, frames_cb=None, adapt_cb=None):
    """Run all episodes in lock-step as one batch. Returns (list of per-episode metric dicts,
    optional trajectory dict). Episodes end at a fall (frozen afterwards) or after n_steps.
    adapt_cb(env, obs, act, step) is called after every policy step (online adaptation hooks)."""
    B = len(episodes)
    env = Go2Batch(B, shift=shift)
    for i, ep in enumerate(episodes):
        env.reset_env(i, np.random.default_rng(ep.seed), randomize=True)
        env.cmd[i] = ep.cmd
    policy.reset(B)
    alive = np.ones(B, bool)
    fall_step = np.full(B, -1)
    H = np.zeros((n_steps, B)); XY = np.zeros((n_steps + 1, B, 2)); VB = np.zeros((n_steps, B, 2))
    WZ = np.zeros((n_steps, B)); P = np.zeros((n_steps, B)); CMD = np.zeros((n_steps, B, 3))
    JIT = np.zeros((n_steps, B)); CONT = np.zeros((n_steps, B, 4), bool)
    ACT = np.zeros((n_steps, B, ACT_DIM), np.float32) if record_traj else None
    QPOS = np.zeros((n_steps, B, 19), np.float32) if record_traj else None
    _, _, XY[0], _, _ = env.base_quantities()
    prev_act = np.zeros((B, ACT_DIM))
    for t in range(n_steps):
        for i, ep in enumerate(episodes):
            if ep.schedule:
                for s, c in ep.schedule:
                    if s == t:
                        env.cmd[i] = c
            if ep.pushes:
                env.push_force[i] = 0.0
                for s, n, f in ep.pushes:
                    if s <= t < s + n:
                        env.push_force[i] = f
        CMD[t] = env.cmd
        o = env.obs()
        a = policy.act(o)
        a = np.where(alive[:, None], a, 0.0)
        P[t] = env.step(a, active=alive)
        if adapt_cb is not None:
            adapt_cb(env, o, a, t)
        JIT[t] = np.abs(a - prev_act).mean(1) if t > 0 else 0.0
        prev_act = a
        h, upz, XY[t + 1], VB[t], WZ[t] = env.base_quantities()
        H[t] = h
        CONT[t] = env.foot_contacts()
        if record_traj:
            ACT[t] = a
            QPOS[t] = np.array([d.qpos for d in env.datas])
        if frames_cb is not None:
            frames_cb(env, t)
        fell = alive & ((upz < FALL_UPZ) | (h < FALL_HEIGHT))
        fall_step[fell] = t
        alive &= ~fell
        if hasattr(policy, "on_dead"):
            policy.on_dead(~alive)
        if not alive.any():
            n_steps_run = t + 1
            break
    else:
        n_steps_run = n_steps
    res = []
    for i, ep in enumerate(episodes):
        L = n_steps_run if fall_step[i] < 0 else fall_step[i] + 1
        st = slice(SETTLE, L)
        c = CMD[:L, i]
        vb, wz = VB[:L, i], WZ[:L, i]
        xy_err = float(np.linalg.norm(vb[st] - c[st, :2], axis=1).mean()) if L > SETTLE else float("nan")
        wz_err = float(np.abs(wz[st] - c[st, 2]).mean()) if L > SETTLE else float("nan")
        path = float(np.linalg.norm(np.diff(XY[: L + 1, i], axis=0), axis=1).sum())
        disp = XY[L, i] - XY[0, i]
        T_s = L * 0.02
        v_avg = path / T_s
        pm = float(P[:L, i].mean())
        # touchdowns per foot (contact onsets) per second, after settling
        cont = CONT[:L, i]
        td = ((~cont[:-1]) & cont[1:])[SETTLE:].sum(0) if L > SETTLE + 1 else np.zeros(4)
        td_hz = td / max((L - SETTLE - 1) * 0.02, 1e-6)
        res.append(dict(tag=ep.tag, seed=ep.seed, cmd=list(map(float, ep.cmd)), shift=(shift.name() if shift else "none"),
                        steps=int(L), fell=bool(fall_step[i] >= 0), fall_step=int(fall_step[i]),
                        height_mean=float(H[min(50, L - 1):L, i].mean()), height_min=float(H[:L, i].min()),
                        xy_err=xy_err, wz_err=wz_err,
                        vx_body=float(vb[st, 0].mean()) if L > SETTLE else float("nan"),
                        vy_body=float(vb[st, 1].mean()) if L > SETTLE else float("nan"),
                        wz_mean=float(wz[st].mean()) if L > SETTLE else float("nan"),
                        path_m=path, disp_m=float(np.linalg.norm(disp)), mech_power_w=pm,
                        cot_mech=float(pm / (env.mass * 9.81 * max(v_avg, 1e-3))),
                        action_jitter=float(JIT[1:L, i].mean()),
                        touchdown_hz=[float(x) for x in td_hz]))
    traj = None
    if record_traj:
        traj = dict(act=ACT[:n_steps_run], qpos=QPOS[:n_steps_run], h=H[:n_steps_run], cmd=CMD[:n_steps_run],
                    contact=CONT[:n_steps_run], power=P[:n_steps_run], fall_step=fall_step)
    return res, traj


def check_parity(n_steps: int = 300) -> float:
    """Max |qpos difference| between Go2Batch(1)+TeacherPolicy and Go2RLWalker (no reset noise)."""
    from nmc.platform.go2_rl_walker import Go2RLWalker
    w = Go2RLWalker()
    w.set_command(0.5, 0.1, 0.2)
    env = Go2Batch(1)
    env.reset_env(0, None, randomize=False)
    env.cmd[0] = [0.5, 0.1, 0.2]
    pol = TeacherPolicy()
    worst = 0.0
    for _ in range(n_steps):
        w.step()
        env.step(pol.act(env.obs()))
        worst = max(worst, float(np.abs(w.data.qpos - env.datas[0].qpos).max()))
    return worst
