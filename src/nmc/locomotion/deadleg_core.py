"""I3 stage 1 (exploratory): dead / near-dead leg feasibility harness.

Additive only. Imports the D43 / X2 machinery (PerEnvBodyShiftBatch, Pathway A, the reafference extractor, the
L9 command suite) and edits nothing shared.

* `DeadLegBatch`   : PerEnvBodyShiftBatch + per-substep torque-saturation counting and trunk/floor contact flags.
* `FAULTS`         : fault grid (one leg x torque scale g, optional ice).
* controllers      : Frozen, Pathway-A (Heuristic-A / Oracle-A), privileged hand-designed cross-leg posture/command
                     shift ("cross", c1/c2), privileged residual MLP on top of any of these ("resid", c3).
* `run_cell`       : one (controller, fault, walker, seed block range) batch -> per-episode rows.

Index conventions (mujoco_walker): action / actuator order FR, FL, RR, RL x (hip, thigh, calf);
obs joints FL, FR, RL, RR. Joint axes: hip about +x (positive -> foot moves +y / left), thigh and calf about +y
(positive thigh -> foot moves backward). Default pose hip 0, thigh 0.9, calf -1.8.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from nmc.locomotion.l9_io import load_policy                                         # noqa: E402
from nmc.locomotion.l9_protocol import CANONICAL, NOVEL                              # noqa: E402
from nmc.locomotion.lrtma import (E_BODY_DIM, LocoReafferenceExtractor,              # noqa: E402
                                  physics_compensate_action)
from nmc.locomotion.mujoco_walker import (ACT_LEGS, ACTION_SCALE, FALL_HEIGHT,       # noqa: E402
                                          FALL_UPZ, N_SUBSTEPS, SETTLE, Episode)
from lrtma_collect import PerEnvBodyShiftBatch                                       # noqa: E402

WALKER = str(ROOT / "assets/lrtma/t2c_sp_s{k}.pt")
DT = 0.02
LEG_IDX = {l: i for i, l in enumerate(ACT_LEGS)}          # FR 0, FL 1, RR 2, RL 3
LEFT = np.array([0, 1, 0, 1], np.float64)                  # FL, RL are left legs
FRONT = np.array([1, 1, 0, 0], np.float64)
SIDE = np.where(LEFT > 0, 1.0, -1.0)                       # +1 left, -1 right
END = np.where(FRONT > 0, 1.0, -1.0)                       # +1 front, -1 rear
ALL_CMDS = {**CANONICAL, **NOVEL}
FWD_TAGS = ("fwd0.3", "fwd0.6", "fwd0.8", "fwd1.0")
H_MIN_UP = 0.20          # STAGE1_CRITERION: mean trunk height guard
BELLY_MAX = 0.05         # STAGE1_CRITERION: trunk/floor contact fraction guard


# ----------------------------------------------------------------------------- faults
def make_fault(leg: str | None, g: float, mu: float = 0.6) -> dict:
    gains = np.ones(4, np.float32)
    if leg is not None:
        gains[LEG_IDX[leg]] = g
    return {"gains": gains, "mu": float(mu), "leg": leg, "g": float(g)}


FAULTS: dict[str, dict] = {"none": make_fault(None, 1.0)}
for _leg in ("RL", "FL", "FR", "RR"):
    for _g in (0.6, 0.35, 0.2, 0.1, 0.0):
        FAULTS[f"{_leg}_{_g:g}"] = make_fault(_leg, _g)
    for _g in (0.35, 0.0):
        FAULTS[f"{_leg}_{_g:g}+ice0.15"] = make_fault(_leg, _g, 0.15)
for _g in (0.5, 0.25, 0.05, 0.15, 0.3):           # in-between scales (held-out candidates for stage 2)
    for _leg in ("RL", "FL", "FR", "RR"):
        FAULTS.setdefault(f"{_leg}_{_g:g}", make_fault(_leg, _g))


def e_body_of(gains: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Ground-truth e_body per env, the D43 convention (PerEnvBodyShiftBatch.current_e_body)."""
    B = gains.shape[0]
    e = np.zeros((B, E_BODY_DIM), np.float32)
    e[:, :4] = np.clip(1.0 - gains, 0.0, 0.85)
    e[:, 4] = np.clip((0.6 - mu) / 0.5, 0.0, 1.0)
    return e


# ----------------------------------------------------------------------------- env
class DeadLegBatch(PerEnvBodyShiftBatch):
    """PerEnvBodyShiftBatch with extra per-env measurements (same physics, same parameter writes).

    Per env and control step: positive mechanical power (W, as Go2Batch), saturation counts per actuator
    (|actuator_force| >= 0.99 * force limit, only where the limit > 0), trunk/floor contact flag."""

    def __init__(self, n_envs: int):
        super().__init__(n_envs)
        m = self.model
        self.base_geoms = np.array([g for g in range(m.ngeom)
                                    if m.geom_bodyid[g] == self.base_id and m.geom_contype[g] > 0])
        self.sat_cnt = np.zeros((self.n, 12))
        self.sub_cnt = np.zeros(self.n)
        self.belly = np.zeros(self.n, bool)
        self.power = np.zeros(self.n)
        self.tau_abs = np.zeros((self.n, 12))

    def step(self, act: np.ndarray, active: np.ndarray | None = None):
        act = np.asarray(act, dtype=np.float64)
        power = np.zeros(self.n)
        m = self.model
        for i, d in enumerate(self.datas):
            if active is not None and not active[i]:
                continue
            m.actuator_gainprm[:] = self.nom_gain
            m.actuator_biasprm[:] = self.nom_bias
            m.actuator_forcerange[:] = self.nom_frc
            for li, leg in enumerate(ACT_LEGS):
                g = float(self.env_leg_gains[i, li])
                if g != 1.0:
                    for aid in self.leg_act_ids[leg]:
                        m.actuator_gainprm[aid, 0] *= g
                        m.actuator_biasprm[aid, 1] *= g
                        m.actuator_biasprm[aid, 2] *= g
                        m.actuator_forcerange[aid] *= g
            m.body_mass[self.base_id] = self.nom_mass
            m.body_ipos[self.base_id] = self.nom_ipos
            mu_i = float(self.env_friction[i])
            if mu_i < 0.59:
                m.geom_priority[self.floor_id] = 2
                m.geom_friction[self.floor_id, 0] = mu_i
            else:
                m.geom_priority[self.floor_id] = self.nom_floor_prio
                m.geom_friction[self.floor_id, 0] = self.nom_fric[0]
            d.ctrl[:] = self.default_pose + act[i] * ACTION_SCALE
            d.xfrc_applied[self.base_id, :3] = self.push_force[i] if self.push_force[i].any() else 0.0
            lim = m.actuator_forcerange[:, 1]
            haslim = lim > 1e-9
            p = 0.0
            sat = np.zeros(12)
            tau = np.zeros(12)
            for _ in range(N_SUBSTEPS):
                mujoco.mj_step(m, d)
                p += np.maximum(d.qfrc_actuator[6:] * d.qvel[6:], 0.0).sum()
                af = np.abs(d.actuator_force)
                sat += haslim & (af >= 0.99 * lim)
                tau += af
            power[i] = p / N_SUBSTEPS
            self.sat_cnt[i] += sat
            self.tau_abs[i] = tau / N_SUBSTEPS
            self.sub_cnt[i] += N_SUBSTEPS
            self.last_act[i] = act[i]
            # trunk / floor contact (once per control step)
            bel = False
            for k in range(d.ncon):
                c = d.contact[k]
                if (c.geom1 == self.floor_id and c.geom2 in self.base_geoms) or \
                   (c.geom2 == self.floor_id and c.geom1 in self.base_geoms):
                    bel = True
                    break
            self.belly[i] = bel
        self.power = power
        return power


# ----------------------------------------------------------------------------- controllers
def fault_frame(gains: np.ndarray):
    """Per env: faulty leg index f (argmin gain), severity s = 1 - g_min (0 when healthy),
    side sign of the faulty leg (+1 left), end sign (+1 front)."""
    f = np.argmin(gains, axis=1)
    s = np.clip(1.0 - gains[np.arange(len(f)), f], 0.0, 1.0).astype(np.float64)
    return f, s, SIDE[f], END[f]


CROSS_KEYS = ("lat", "fa", "sh_contra", "sh_ipsi", "sh_diag", "width", "weak", "wz_bias", "vscale")


def cross_offsets(params: dict, gains: np.ndarray) -> np.ndarray:
    """Hand-designed cross-leg posture shift (radians -> action units), sized by the fault severity s.

    params (radians at s = 1, all offsets scale linearly with s):
      lat       : CoM shift away from the faulty side (all hips, positive = away)
      fa        : CoM shift away from the faulty end  (all thighs, positive = away)
      sh_contra : shorten the leg at the same end, other side   (thigh +d, calf -2d keeps the foot under the hip)
      sh_ipsi   : shorten the leg on the same side, other end
      sh_diag   : shorten the diagonal leg
      width     : widen the stance of the three healthy legs (hip outward)
      weak      : faulty leg: + extend / straighten (calf +w, thigh -w/2), - tuck / lift
    """
    B = gains.shape[0]
    f, s, side_f, end_f = fault_frame(gains)
    off = np.zeros((B, 4, 3))
    p = {k: float(params.get(k, 0.0)) for k in CROSS_KEYS}
    for b in range(B):
        if s[b] <= 0.0:
            continue
        fb = f[b]
        for leg in range(4):
            same_side = SIDE[leg] == side_f[b]
            same_end = END[leg] == end_f[b]
            # CoM shift away from the fault: feet move towards the faulty side / end relative to the body
            off[b, leg, 0] += p["lat"] * side_f[b]            # hip +: foot moves left -> body moves right
            off[b, leg, 1] += p["fa"] * (-end_f[b])           # thigh +: foot backward -> body forward
            if leg == fb:
                off[b, leg, 2] += p["weak"]
                off[b, leg, 1] -= 0.5 * p["weak"]
                continue
            if same_end and not same_side:
                d = p["sh_contra"]
            elif same_side and not same_end:
                d = p["sh_ipsi"]
            else:
                d = p["sh_diag"]
            off[b, leg, 1] += d
            off[b, leg, 2] -= 2.0 * d
            off[b, leg, 0] += p["width"] * SIDE[leg]          # outward: left legs +, right legs -
        off[b] *= s[b]
    return off.reshape(B, 12) / ACTION_SCALE


class Controller:
    """spec kinds:
      {"kind": "frozen"}
      {"kind": "pathA", "mode": "heur"|"oracle", "k_w": 1.5, "k_i": 0.6}
      {"kind": "cross", "pathA": None|"oracle", "params": {...CROSS_KEYS...}}        (privileged c1/c2)
      {"kind": "resid", "base": <cross spec or None>, "theta": [...], "hidden": 16, "max_off": 0.6}  (c3)
    `env` is passed to act() so privileged arms can read the true fault (env_leg_gains, env_friction)."""

    def __init__(self, spec: dict, walker_seed: int, walker=None):
        self.spec = spec
        self.kind = spec["kind"]
        if spec.get("path"):          # e.g. a walker fine-tuned with the fault (c4); "{k}" -> walker seed
            walker = load_policy(str(ROOT / spec["path"].format(k=walker_seed)))
        self.walker = walker if walker is not None else load_policy(WALKER.format(k=walker_seed))
        self.ext = LocoReafferenceExtractor(1)
        self.last_e = None
        self.last_off = None
        if self.kind == "resid":
            self.base_spec = spec.get("base")
            th = np.asarray(spec["theta"], np.float64)
            self.res = ResidualMLP(int(spec.get("hidden", 16)), float(spec.get("max_off", 0.6)))
            self.res.set_theta(th)
            self.om = np.asarray(self.walker.mean, np.float64)
            self.os = np.asarray(self.walker.std, np.float64) + 0.01

    def reset(self, n: int):
        self.walker.reset(n)
        self.ext.reset(n)

    def on_dead(self, d):
        if hasattr(self.walker, "on_dead"):
            self.walker.on_dead(d)

    def _cross(self, spec, obs, env):
        """returns (obs_for_walker, offset_action (B,12), pathA mode)"""
        gains = env.env_leg_gains.astype(np.float64)
        p = spec.get("params", {})
        o = obs.copy()
        f, s, side_f, _ = fault_frame(gains)
        vs = 1.0 - s * (1.0 - float(p.get("vscale", 1.0)))       # vscale at s = 1, linear in s
        o[:, 45] *= vs
        o[:, 46] *= vs
        o[:, 47] = o[:, 47] * vs - s * float(p.get("wz_bias", 0.0)) * side_f   # yaw away from the faulty side
        return o, cross_offsets(p, gains), spec.get("pathA")

    def act(self, obs: np.ndarray, env) -> np.ndarray:
        o32 = np.asarray(obs, np.float64)
        B = o32.shape[0]
        reaff, _ = self.ext.step(o32.astype(np.float32))
        e = np.zeros((B, E_BODY_DIM), np.float32)
        off = np.zeros((B, 12))
        o_w = o32
        mode = None
        if self.kind == "pathA":
            mode = self.spec["mode"]
        elif self.kind == "cross":
            o_w, off, mode = self._cross(self.spec, o32, env)
        elif self.kind == "resid" and self.base_spec is not None:
            o_w, off, mode = self._cross(self.base_spec, o32, env)
        a = self.walker.act(o_w)
        if mode == "heur":
            ur_rel = reaff[:, 24:28] / np.float32(1.5)
            e[:, :4] = np.clip(np.float32(self.spec["k_w"]) * ur_rel, 0.0, 0.72)
            e[:, 4] = np.clip(np.float32(self.spec["k_i"]) * reaff[:, 30], 0.0, 1.0)
        elif mode == "oracle":
            e = e_body_of(env.env_leg_gains, env.env_friction)
        if mode is not None:
            a = physics_compensate_action(a, o_w, e, phys_scale=0.85)
        a = a + off
        if self.kind == "resid":
            x = (o32 - self.om) / self.os
            sev = np.clip(1.0 - env.env_leg_gains.astype(np.float64), 0.0, 1.0)
            r = self.res.forward(np.concatenate([np.clip(x, -5, 5), sev], axis=1))
            a = a + r
            off = off + r
        self.last_e = e
        self.last_off = off
        return np.clip(a, -2.5, 2.5)


class ResidualMLP:
    """x (B, 52) -> max_off * tanh(W2 tanh(W1 x + b1) + b2), in action units. theta = flat [W1, b1, W2, b2]."""
    IN = 52

    def __init__(self, hidden: int = 16, max_off: float = 0.6):
        self.h = hidden
        self.max_off = max_off
        self.n_params = self.IN * hidden + hidden + hidden * 12 + 12

    def set_theta(self, th):
        th = np.asarray(th, np.float64)
        assert th.size == self.n_params, (th.size, self.n_params)
        i = 0
        self.W1 = th[i:i + self.IN * self.h].reshape(self.IN, self.h); i += self.IN * self.h
        self.b1 = th[i:i + self.h]; i += self.h
        self.W2 = th[i:i + self.h * 12].reshape(self.h, 12); i += self.h * 12
        self.b2 = th[i:i + 12]

    def forward(self, x):
        return self.max_off * np.tanh(np.tanh(x @ self.W1 + self.b1) @ self.W2 + self.b2)


# ----------------------------------------------------------------------------- episodes
def build_episodes(seed_start: int, n_blocks: int, tags=None) -> list[Episode]:
    """X2 / D43 convention: a block = the 16 commands with one reset seed (seed_start + block)."""
    cmds = ALL_CMDS if tags is None else {k: ALL_CMDS[k] for k in tags}
    return [Episode(cmd=c, seed=seed_start + s, tag=k) for k, c in cmds.items() for s in range(n_blocks)]


def run_cell(spec: dict, fault: str, ws: int, seed_start: int, n_blocks: int, n_steps: int = 1000,
             arm: str = "", tags=None, walker=None, record: dict | None = None, light: bool = False) -> list[dict]:
    """Run one batch: (controller spec, fault, walker seed, blocks). Returns per-episode rows.
    light=True skips the extra bookkeeping (used inside the optimisers)."""
    t0 = time.time()
    fs = FAULTS[fault]
    if spec.get("kind") == "resid" and isinstance(spec.get("base"), dict) and "by_fault" in spec["base"]:
        spec = {**spec, "base": spec["base"]["by_fault"].get(fault)}      # per-fault privileged c1 base
    eps = build_episodes(seed_start, n_blocks, tags)
    B = len(eps)
    env = DeadLegBatch(B)
    env.env_leg_gains[:] = fs["gains"][None, :]
    env.env_friction[:] = fs["mu"]
    ctl = Controller(spec, ws, walker=walker)
    for i, ep in enumerate(eps):
        env.reset_env(i, np.random.default_rng(ep.seed), randomize=True)
        env.cmd[i] = ep.cmd
    ctl.reset(B)
    alive = np.ones(B, bool)
    fall_step = np.full(B, -1, np.int32)
    VB = np.zeros((n_steps, B, 2)); WZ = np.zeros((n_steps, B)); CMD = np.zeros((n_steps, B, 3))
    H = np.zeros((n_steps, B)); BEL = np.zeros((n_steps, B), bool); P = np.zeros((n_steps, B))
    XY = np.zeros((n_steps + 1, B, 2))
    off_abs = np.zeros(B); cnt = np.zeros(B)
    _, _, XY[0], _, _ = env.base_quantities()
    if record is not None:
        record.update(qpos=[], alive=[], off=[], eps=eps)
    fleg = LEG_IDX.get(fs["leg"], -1) if fs["leg"] else -1
    n_run = n_steps
    for t in range(n_steps):
        obs = env.obs()
        act = ctl.act(obs, env)
        act = np.where(alive[:, None], act, 0.0)
        P[t] = env.step(act, active=alive)
        BEL[t] = env.belly
        h, upz, XY[t + 1], VB[t], WZ[t] = env.base_quantities()
        CMD[t] = env.cmd
        H[t] = h
        if not light:
            off_abs[alive] += np.abs(ctl.last_off[alive]).mean(axis=1); cnt[alive] += 1
        if record is not None:
            record["qpos"].append(np.stack([d.qpos.copy() for d in env.datas]).astype(np.float32))
            record["alive"].append(alive.copy()); record["off"].append(ctl.last_off.copy())
        fell = alive & ((upz < FALL_UPZ) | (h < FALL_HEIGHT))
        fall_step[fell] = t
        alive &= ~fell
        ctl.on_dead(~alive)
        if not alive.any():
            n_run = t + 1
            break
    rows = []
    hl = env.leg_act_ids
    for i, ep in enumerate(eps):
        L = n_run if fall_step[i] < 0 else int(fall_step[i]) + 1
        fell_b = int(fall_step[i] >= 0)
        if L > SETTLE:
            st = slice(SETTLE, L)
            xy = float(np.linalg.norm(VB[st, i] - CMD[st, i, :2], axis=1).mean())
            wze = float(np.abs(WZ[st, i] - CMD[st, i, 2]).mean())
            hm = float(H[st, i].mean())
            bel = float(BEL[st, i].mean())
            vx = float(VB[st, i, 0].mean())
        else:
            xy, wze, hm, bel, vx = 9.99, 9.99, float(H[:L, i].mean()), float(BEL[:L, i].mean()), 0.0
        path = float(np.linalg.norm(np.diff(XY[: L + 1, i], axis=0), axis=1).sum())
        disp = float(np.linalg.norm(XY[L, i] - XY[0, i]))
        fwd_dist = float(VB[:L, i, 0].sum() * DT)
        pm = float(P[:L, i].mean())
        v_avg = path / (L * DT)
        task_fail = int(fell_b or xy > 0.35)
        succ_up = int((not task_fail) and hm >= H_MIN_UP and bel <= BELLY_MAX)
        sub = max(env.sub_cnt[i], 1.0)
        sat = env.sat_cnt[i] / sub
        if fleg >= 0:
            fa = [3 * fleg + j for j in range(3)]
            sat_fault = float(sat[fa].mean()) if fs["g"] > 0 else float("nan")
            healthy = [j for j in range(12) if j not in fa]
        else:
            sat_fault = float("nan")
            healthy = list(range(12))
        row = {
            "arm": arm, "fault": fault, "walker_seed": ws, "cmd_tag": ep.tag, "ep_seed": ep.seed,
            "block": ep.seed - seed_start, "fell": fell_b, "fall_step": int(fall_step[i]), "steps": L,
            "task_fail": task_fail, "success": 1 - task_fail, "success_up": succ_up,
            "xy_err": round(xy, 5), "wz_err": round(wze, 5), "h_mean": round(hm, 4), "belly_frac": round(bel, 4),
            "vx_mean": round(vx, 4), "fwd_dist": round(fwd_dist, 3), "path_m": round(path, 3),
            "disp_m": round(disp, 3), "mech_power_w": round(pm, 2),
            "cot_mech": round(pm / (env.mass * 9.81 * max(v_avg, 1e-3)), 4),
            "sat_fault": None if np.isnan(sat_fault) else round(sat_fault, 4),
            "sat_healthy": round(float(sat[healthy].mean()), 4),
            "off_mean": round(float(off_abs[i] / max(cnt[i], 1)), 4),
        }
        rows.append(row)
    del ctl, env
    gc.collect()
    for r in rows:
        r["job_wall_s"] = round(time.time() - t0, 1)
    return rows


def progress_score(r: dict) -> tuple[float, int]:
    """(progress in [-1, 1], walk flag) for one row: how much of every commanded component is achieved.
    translational |v| >= 0.29: 1 - xy_err/|v|; yaw |wz| >= 0.4: 1 - wz_err/|wz|; stop: 1 - xy_err/0.3.
    walk flag = success_up AND every applicable component has progress > 0.5 (the analysis' walk_success)."""
    vx, vy, wz = ALL_CMDS[r["cmd_tag"]]
    v = (vx * vx + vy * vy) ** 0.5
    comps = []
    if v >= 0.29:
        comps.append(1.0 - r["xy_err"] / v)
    if abs(wz) >= 0.4:
        comps.append(1.0 - r["wz_err"] / abs(wz))
    if not comps:
        comps.append(1.0 - r["xy_err"] / 0.3)
    p = float(np.clip(np.mean(comps), -1.0, 1.0))
    walk = int(r["success_up"] and all(c > 0.5 for c in comps[: (v >= 0.29) + (abs(wz) >= 0.4)] or [True]))
    return p, walk


def episode_fitness(rows: list[dict], n_steps: int, mode: str = "succ") -> float:
    """Smooth training objective for the privileged optimisers (tuning / training seeds only).
    mode 'succ' (first c1 search): success_up + 0.5 * survived fraction - 0.5 * min(xy_err, 1) - 0.5 * belly
                                   - 2 * max(0, 0.22 - h_mean).
    mode 'walk' (added 2026-12-14 after finding that 'succ' rewards standing still, see README):
                 walk flag + 0.5 * survived fraction + 0.5 * progress - 0.5 * belly - 2 * max(0, 0.22 - h_mean)."""
    if mode == "walk":
        f = []
        for r in rows:
            p, w = progress_score(r)
            f.append(w + 0.5 * r["steps"] / n_steps + 0.5 * p - 0.5 * r["belly_frac"]
                     - 2.0 * max(0.0, 0.22 - r["h_mean"]))
        return float(np.mean(f))
    f = []
    for r in rows:
        xy = min(r["xy_err"], 1.0)
        f.append(r["success_up"] + 0.5 * r["steps"] / n_steps - 0.5 * xy - 0.5 * r["belly_frac"]
                 - 2.0 * max(0.0, 0.22 - r["h_mean"]))
    return float(np.mean(f))


# ----------------------------------------------------------------------------- resumable job runner
def append_rows(path: str, rows: list[dict], key: str):
    """One write() per job; every row carries the job key and the job size, so a torn job is detectable."""
    for r in rows:
        r["job_key"] = key
        r["n_job"] = len(rows)
    with open(path, "a") as fo:
        fo.write("".join(json.dumps(r) + "\n" for r in rows))
        fo.flush()


def load_rows(path: str) -> list[dict]:
    """All rows of complete jobs (first complete copy of each job key)."""
    by = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:      # torn last line after a hard kill
                    continue
                by.setdefault(r["job_key"], []).append(r)
    out = []
    for k, rs in by.items():
        n = rs[0].get("n_job", len(rs))
        if len(rs) >= n:
            out.extend(rs[:n])
    return out


def done_keys(path: str) -> set:
    return {r["job_key"] for r in load_rows(path)}
