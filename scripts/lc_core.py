"""L-C full stack (R4): frozen SNN v2 navigator -> velocity command -> walker -> MuJoCo Go2 body.

One episode = one Go2NavEnv episode (D3 arena, scripts/p2_shifts 'none' config, unchanged) with the
locomotion layer chosen by `arm`:

  a_kin      kinematic unicycle: the SAME MuJoCo arena / obstacles / LiDAR / collision geometry, but the
             Go2 trunk is moved kinematically by the commanded (vx, wz) (perfect tracking, legs frozen
             in the home pose, trunk at the home height, never falls). Implemented by replacing the
             env's bot.step on this instance only (the env code is untouched).
  b_teacher  the stock Playground MLP walker (Go2RLWalker's own NumpyGo2Policy) = the P2 condition.
  c_snn      L9 spiking walker t2c_sp (PopSAN T2, carried state, lambda 0.3), float weights.
  d_snn8     the same walker with int8 per-tensor weights (L9 phase-2a 'q8', F1 quantise_weights).

The navigator runs at 25 Hz (env decision), the walker at 50 Hz (2 ticks per decision, command held =
zero-order hold), physics at 250 Hz. LiDAR is ray-cast by the env from the trunk pose (mj_ray, geom
group 4) for every arm. The navigator's discrete actions map to the env's fixed ACTIONS table, which
lies inside every walker's training command range, so no clipping/scaling is applied.

Metrics per episode: reached, collision (kind), fell, timeout, t, decisions, walker ticks, path length,
command-tracking error, navigator spikes/events -> nJ/decision (energy_v2.snn_events_energy, P2
accounting), walker closed-loop spike rates -> nJ/step (scripts/l9_energy.energy_row, L9 accounting).
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

ARMS = ("a_kin", "b_teacher", "c_snn", "d_snn8")
ARM_LABEL = {"a_kin": "(a) kinematic unicycle", "b_teacher": "(b) MLP teacher walker",
             "c_snn": "(c) spiking t2c_sp float", "d_snn8": "(d) spiking t2c_sp int8"}
WALKER_CKPT = os.path.join(ROOT, "data", "l9_final", "t2c_sp_s{k}.pt")
SETTLE_TICKS = 25          # 'settled' tracking error: command unchanged for >= 0.5 s


class WalkerAdapter:
    """Go2RLWalker calls policy(obs (48,)) -> (12,); batch-of-one L9 policy with carried state."""

    def __init__(self, pol):
        self.pol = pol
        self.pol.reset(1)

    def reset(self):
        self.pol.reset(1)

    def __call__(self, obs):
        return self.pol.act(np.asarray(obs)[None])[0]


def make_walker(arm: str, net: int):
    """Spiking walker for arms c/d; walker training seed = navigator net index (pre-registered)."""
    from nmc.locomotion.l9_io import load_policy
    pol = load_policy(WALKER_CKPT.format(k=net))
    if arm == "d_snn8":
        from l9_variants import apply_variant
        pol, _ = apply_variant(pol, "q8")
    return pol


def install_kinematic(env):
    """Arm (a): replace this env instance's bot.step by a kinematic unicycle integrator."""
    import mujoco
    from nmc.platform.go2_rl_walker import CTRL_DT
    bot = env.bot
    z0 = float(bot._init_qpos[2])

    def kin_step():
        q, v = bot.data.qpos, bot.data.qvel
        w, x, y, z = q[3:7]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        vx, vy, om = bot.cmd
        ym = yaw + 0.5 * om * CTRL_DT                     # midpoint heading
        c, s = np.cos(ym), np.sin(ym)
        q[0] += (vx * c - vy * s) * CTRL_DT
        q[1] += (vx * s + vy * c) * CTRL_DT
        q[2] = z0
        yaw2 = yaw + om * CTRL_DT
        q[3:7] = [np.cos(yaw2 / 2), 0, 0, np.sin(yaw2 / 2)]
        q[7:] = bot.default_pose
        v[:] = 0.0
        c2, s2 = np.cos(yaw2), np.sin(yaw2)
        v[0], v[1], v[5] = vx * c2 - vy * s2, vx * s2 + vy * c2, om
        bot.data.time += CTRL_DT
        mujoco.mj_forward(bot.model, bot.data)            # contacts for the collision check
        return bot.base_state()

    bot.step = kin_step


def nav_energy_nj(stats: dict) -> dict:
    """Navigator nJ/decision from this episode's measured activity (P2 accounting)."""
    from nmc.eval.energy_v2 import DEFAULT_SCENARIOS, snn_events_energy
    SRAM, REGS = DEFAULT_SCENARIOS[3], DEFAULT_SCENARIOS[4]
    nj = lambda r: (r.compute_pj + r.memory_pj) / 1e3
    s1, s2 = stats["layer_spikes_per_decision"][:2]
    ev = stats["input_events_per_decision"]
    return {"nav_nj_sram": nj(snn_events_energy(41, 64, (512, 512), 4, (s1, s2), ev, 5, SRAM, hold_input=True)),
            "nav_nj_regs": nj(snn_events_energy(41, 64, (512, 512), 4, (s1, s2), ev, 5, REGS, hold_input=True)),
            "nav_l1_spikes": s1, "nav_l2_spikes": s2, "nav_events": ev}


def walker_energy_nj(arm: str, pol) -> dict:
    """Walker nJ per 50 Hz step (L9 accounting): teacher = int8 E1-v2 price of its MLP (fixed);
    spiking = E1-v2 int8 from this episode's closed-loop spike rates."""
    from l9_energy import energy_row
    if arm == "a_kin":
        return {"walk_nj_regs": 0.0, "walk_nj_sram": 0.0}
    if arm == "b_teacher":
        r = energy_row({"path": "teacher"})
    else:
        r = energy_row({"layer_rates": pol.rates(), "layer_sizes": pol.sizes, "T": pol.T})
    out = {"walk_nj_regs": r["e_int8_regs_nj"], "walk_nj_sram": r["e_int8_sram_nj"]}
    if arm != "b_teacher":
        out.update(walk_hidden_rate=r["hidden_rate"], walk_enc_rate=r["enc_rate"], walk_synops=r["synops"])
    return out


def run_episode(arm: str, net: int, seed: int, keep_traj: bool = False, frame_cb=None) -> dict:
    """frame_cb(env, decision_index) is called after every decision (rendering for GIFs)."""
    import torch
    torch.set_num_threads(1)
    from p2_shifts import make_env, make_env_cfg
    from nmc.controllers.snn_v2 import SNNv2Controller, snn_v2_path
    t_wall = time.time()
    env = make_env("none", make_env_cfg("none", 0.0))
    bot = env.bot
    pol = None
    if arm == "a_kin":
        install_kinematic(env)
    elif arm in ("c_snn", "d_snn8"):
        pol = make_walker(arm, net)
        bot.policy = WalkerAdapter(pol)
    elif arm != "b_teacher":
        raise ValueError(arm)

    # per-tick logging wrapper around whatever bot.step is (records tracking + path)
    log = {"err_xy": [], "err_wz": [], "settled": [], "xy": [], "cmd_age": 0, "last_cmd": None}
    inner = bot.step

    def logged_step():
        c = bot.cmd.copy()
        if log["last_cmd"] is not None and np.array_equal(c, log["last_cmd"]):
            log["cmd_age"] += 1
        else:
            log["cmd_age"] = 0
        log["last_cmd"] = c
        st = inner()
        q, v = bot.data.qpos, bot.data.qvel
        w, x, y, z = q[3:7]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        cy, sy = np.cos(yaw), np.sin(yaw)
        vbx, vby = v[0] * cy + v[1] * sy, -v[0] * sy + v[1] * cy
        log["err_xy"].append(float(np.hypot(vbx - c[0], vby - c[1])))
        log["err_wz"].append(float(abs(v[5] - c[2])))
        log["settled"].append(log["cmd_age"] >= SETTLE_TICKS)
        log["xy"].append((float(q[0]), float(q[1])))
        return st

    bot.step = logged_step

    obs, _ = env.reset(seed=seed)
    if pol is not None:
        pol.reset(1)
    start_xy = tuple(float(v) for v in env.start_pos)
    pos0, yaw0, goal, obst = env.privileged_state()
    ctrl = SNNv2Controller(snn_v2_path(net), seed=seed)
    ctrl.reset_episode()
    k, info, acts, dec_xy = 0, {}, [], [start_xy]
    while True:
        a = ctrl.act(obs)
        obs, r, term, trunc, info = env.step(a)
        ctrl.observe(r, obs, term or trunc)
        acts.append(int(a))
        k += 1
        if keep_traj:
            p, _ = env._robot_pose()
            dec_xy.append((round(float(p[0]), 4), round(float(p[1]), 4)))
        if frame_cb is not None:
            frame_cb(env, k)
        if term or trunc:
            break
    stats = ctrl.spike_stats()
    xy = np.array([start_xy] + log["xy"])
    path = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
    err_xy, err_wz, settled = map(np.asarray, (log["err_xy"], log["err_wz"], log["settled"]))
    reached, coll, fell = bool(info.get("reached")), bool(info.get("collision")), bool(info.get("fell"))
    row = {"arm": arm, "net": net, "seed": seed, "reached": int(reached), "collision": int(coll),
           "kind": info.get("collision_kind") or "", "fell": int(fell),
           "timeout": int(not (reached or coll or fell)), "t": round(float(info.get("t", 0.0)), 3),
           "decisions": k, "ticks": len(err_xy), "path_m": path,
           "goal_dist0": float(np.linalg.norm(goal - np.asarray(start_xy))),
           "final_goal_dist": float(env._goal_distance()),
           "track_xy": float(err_xy.mean()) if len(err_xy) else float("nan"),
           "track_wz": float(err_wz.mean()) if len(err_wz) else float("nan"),
           "track_xy_settled": float(err_xy[settled].mean()) if settled.any() else float("nan"),
           "track_wz_settled": float(err_wz[settled].mean()) if settled.any() else float("nan"),
           "frac_settled": float(settled.mean()) if len(settled) else 0.0,
           "act_hist": np.bincount(np.asarray(acts), minlength=4).tolist(),
           "wall_s": round(time.time() - t_wall, 2)}
    row.update(nav_energy_nj(stats))
    row.update(walker_energy_nj(arm, pol))
    if keep_traj:
        row["traj"] = dec_xy
        row["goal"] = [float(goal[0]), float(goal[1])]
        row["obstacles0"] = [[round(o[0], 4), round(o[1], 4), o[2], round(o[3], 4), round(o[4], 4)] for o in obst]
    env.close()
    return row
