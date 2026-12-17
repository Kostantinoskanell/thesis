"""I8 (archive/I8_observable_velocity_mpc): the T1 MPC teacher planning against mover estimates instead of the
simulator's mover state.

Additive (nmc.controllers.mpc_teacher is imported, never edited). The planner is T1's: same sysid robot model,
candidate set (256 lattice + 64 random from self.rng + warm start), cost (_costs_vec), hysteresis and choice rule.
Only the obstacle list handed to the cost differs:

  statics : the TRUE static discs (the map; every AV MPC arm plans with it) -> also the cost-to-go field
  movers  : mode "obs"    ScanTracker(scan, pose, static map)            -- everything from the 32-ray scan
            mode "pa"     IdentityTracker(scan, pose, ray identities)    -- perfect association upper bound
            mode "vis"    true state of the movers a ray hit within max_coast_s   (exploratory oracle)
            mode "oracle" true state of every mover (plumbing check: must reproduce T1 = MPCTeacher exactly on
                          maps whose movers all have non-zero velocity)
Movers are rolled out with T1's constant-velocity + wall-bounce rule (_obstacle_futures).

Diagnostics (truth is read only AFTER the estimate is formed, for logging): per decision, for every true mover
within diag_r_m of the robot: visible (>= 1 ray hit), matched estimate (Hungarian, gate 1 m; "pa" by identity),
position / velocity error, true and estimated closing speed. Kept per episode in self.diag.
"""
from __future__ import annotations

import time

import numpy as np
import mujoco

from nmc.controllers.mpc_teacher import MPCConfig, MPCTeacher
from nmc.controllers.scan_tracker import IdentityTracker, ScanTracker, R_OBST

MODES = ("obs", "pa", "vis", "oracle")


def cast_ids(env):
    """Re-cast the env's LiDAR rays (same origin, angles and geom-group filter as Go2NavEnv._raycast_lidar;
    read-only) and return (ranges_m, geom_id) per ray."""
    pos, yaw = env._robot_pose()
    n, rng_m = env.cfg.n_lidar_beams, env.cfg.lidar_max_range_m
    angles = yaw + np.linspace(-np.pi, np.pi, n, endpoint=False)
    gid = np.zeros(1, dtype=np.int32)
    pnt = np.array([pos[0], pos[1], 0.2])
    d_out = np.empty(n)
    g_out = np.full(n, -1, int)
    for i, a in enumerate(angles):
        vec = np.array([np.cos(a), np.sin(a), 0.0])
        d = mujoco.mj_ray(env.model, env.data, pnt, vec, env._raygroup, 1, -1, gid)
        d_out[i] = rng_m if d < 0 else min(d, rng_m)
        g_out[i] = int(gid[0]) if d >= 0 else -1
    return d_out, g_out


class ObservableMPC(MPCTeacher):
    def __init__(self, mode: str = "obs", cfg: MPCConfig | None = None, tracker_params: dict | None = None,
                 diag: bool = True, diag_r_m: float = 4.0, diag_every: int = 1):
        if mode not in MODES:
            raise ValueError(f"mode {mode!r} not in {MODES}")
        super().__init__(cfg)
        self.mode = mode
        self.tp = dict(tracker_params or {})
        self.trk = None
        self.diag_on, self.diag_r, self.diag_every = diag, float(diag_r_m), int(diag_every)
        self.episodes = []            # per-episode diagnostics, appended at reset()
        self.ep_seed = None

    # ------------------------------------------------------------------ episode
    def reset(self, seed: int = 0):
        super().reset(seed)
        self.trk = None               # built lazily (needs env.dt)
        self.ep_seed = int(seed)
        self.last_seen = {}           # vis: mover name -> decision index of the last ray hit
        self.k = 0
        self.diag = {"rec": [], "n_false": 0, "n_rep": 0, "t_track": 0.0, "range_mismatch": 0.0}
        self.episodes.append(self.diag)

    def _tracker(self, env):
        if self.trk is None:
            cls = IdentityTracker if self.mode == "pa" else ScanTracker
            self.trk = cls(env.dt, env.cfg.n_lidar_beams, env.cfg.arena_size_m / 2, **self.tp)
        return self.trk

    # ------------------------------------------------------------------ estimates
    @staticmethod
    def _split(env, obst):
        n_s, n_d = len(env._active_s), len(env._active_d)
        statics = [(o[0], o[1], o[2]) for o in obst[:n_s]] + [(o[0], o[1], o[2]) for o in obst[n_s + n_d:]]
        movers = list(obst[n_s:n_s + n_d])
        return statics, movers

    def estimate(self, obs, env):
        pos, yaw, goal, obst = env.privileged_state()
        statics, movers_true = self._split(env, obst)
        need_ids = self.mode in ("pa", "vis") or self.diag_on
        ids = rng_c = None
        if need_ids:
            rng_c, ids = cast_ids(env)
        ranges = np.asarray(obs[:env.cfg.n_lidar_beams], float) * env.cfg.lidar_max_range_m
        if rng_c is not None:
            self.diag["range_mismatch"] = max(self.diag["range_mismatch"], float(np.abs(rng_c - ranges).max()))
        t0 = time.perf_counter()
        gid2idx = {}
        if need_ids:
            for j, d in enumerate(env._active_d):
                gid2idx[env.model.geom(f"obst_{d['name']}_g").id] = j
        if self.mode == "obs":
            est = self._tracker(env).update(ranges, (pos, yaw), statics)
        elif self.mode == "pa":
            names = [d["name"] for d in env._active_d]
            ray_ids = np.array([hash_name(names[gid2idx[g]]) if g in gid2idx else -1 for g in ids])
            est = self._tracker(env).update_ids(ranges, (pos, yaw), ray_ids)
        elif self.mode == "vis":
            for g in ids:
                if g in gid2idx:
                    self.last_seen[env._active_d[gid2idx[g]]["name"]] = self.k
            coast = int(round(self.tp.get("max_coast_s", 0.6) / env.dt))
            est = [tuple(m) for d, m in zip(env._active_d, movers_true)
                   if d["name"] in self.last_seen and self.k - self.last_seen[d["name"]] <= coast]
        else:
            est = [tuple(m) for m in movers_true]
        self.diag["t_track"] += time.perf_counter() - t0
        if self.diag_on and self.k % self.diag_every == 0:
            self._diagnose(env, pos, movers_true, est, ids, gid2idx)
        self.k += 1
        return pos, yaw, goal, statics, est

    def _diagnose(self, env, pos, movers_true, est, ids, gid2idx):
        from scipy.optimize import linear_sum_assignment
        vis = np.zeros(len(movers_true), int)
        for g in ids:
            if g in gid2idx:
                vis[gid2idx[g]] += 1
        near = [j for j, m in enumerate(movers_true) if np.hypot(m[0] - pos[0], m[1] - pos[1]) < self.diag_r]
        E = np.array([e[:2] for e in est], float).reshape(-1, 2)
        match = {}
        if self.mode == "pa":
            names = [d["name"] for d in env._active_d]
            for k_e, tr in enumerate(self.trk.tracks):
                for j in range(len(movers_true)):
                    if hash_name(names[j]) == tr.tid:
                        match[j] = k_e
        elif len(E) and len(movers_true):
            T = np.array([m[:2] for m in movers_true], float)
            C = np.hypot(T[:, None, 0] - E[None, :, 0], T[:, None, 1] - E[None, :, 1])
            ri, ci = linear_sum_assignment(np.where(C < 1.0, C, 1e6))
            match = {int(a): int(b) for a, b in zip(ri, ci) if C[a, b] < 1.0}
        conf = None
        if self.mode in ("obs", "pa"):
            conf = [tr.confirmed for tr in self.trk.tracks]
        self.diag["n_rep"] += len(est)
        self.diag["n_false"] += len(E) - len(match)
        for j in near:
            m = movers_true[j]
            rel = np.array([m[0] - pos[0], m[1] - pos[1]])
            dist = float(np.linalg.norm(rel))
            u = rel / max(dist, 1e-9)
            vt = np.array([m[3], m[4]])
            if j in match:
                e = est[match[j]]
                pe = float(np.hypot(e[0] - m[0], e[1] - m[1]))
                ve = float(np.hypot(e[3] - m[3], e[4] - m[4]))
                ce = float(-(np.array([e[3], e[4]]) @ u))
                cf = 1 if conf is None else int(conf[match[j]])
            else:
                pe = ve = ce = np.nan
                cf = -1
            self.diag["rec"].append((self.k, dist, int(vis[j]), cf, pe, ve, float(np.linalg.norm(vt)),
                                     float(-(vt @ u)), ce))

    # ------------------------------------------------------------------ planning (T1's plan() with the estimate)
    def act(self, obs, env) -> int:
        a, _ = self.plan_obs(obs, env)
        return a

    def plan(self, env):
        raise RuntimeError("ObservableMPC needs the observation: call act(obs, env) / plan_obs(obs, env)")

    def plan_obs(self, obs, env):
        cfg = self.cfg
        pos, yaw, goal, statics, est = self.estimate(obs, env)
        s0 = env.bot.base_state()
        if self.mode == "oracle":
            # exactly T1's static rule (zero-velocity obstacles), so the plumbing check is bit-exact
            obst = [(s[0], s[1], s[2], 0.0, 0.0) for s in statics] + list(est)
            static = [(o[0], o[1], o[2]) for o in obst if o[3] * o[3] + o[4] * o[4] < 1e-9]
        else:
            obst = [(s[0], s[1], s[2], 0.0, 0.0) for s in statics] + [tuple(e) for e in est]
            static = list(statics)
        field_ = self._cost_to_go(goal, static)
        rad = np.array([o[2] for o in obst])
        fut = self._obstacle_futures(obst)
        acts = self._candidates()
        cost = self._costs_vec(acts, pos, yaw, s0, goal, field_, rad, fut, len(obst))
        first = acts[:, 0]
        q = np.array([cost[first == a].min() if np.any(first == a) else np.inf for a in range(4)])
        adj = cost.copy()
        if self.prev_action != 3:
            adj[first == self.prev_action] -= cfg.hysteresis
        best = int(np.argmin(adj))
        a = int(first[best])
        self.prev_plan = acts[best].copy()
        self.prev_action = a
        self.last_q = q
        self.last_est = est
        return a, q


def hash_name(name: str) -> int:
    """Stable integer identity of a mover body name ('d7' -> 7)."""
    return int(name[1:])


def episode_summary(diag: dict) -> dict:
    """Per-episode tracker metrics from ObservableMPC.diag."""
    rec = np.array(diag["rec"], float).reshape(-1, 9)
    out = {"trk_n": int(len(rec)), "trk_false_per_dec": 0.0, "trk_ms": 0.0}
    if not len(rec):
        return {**out, "trk_recall_2m": "", "trk_recall_vis_2m": "", "trk_pos_med": "", "trk_vel_med": "",
                "trk_vel_med_conf": "", "trk_close_err_med_2m": ""}
    d, vis, cf, pe, ve, ct, ce = rec[:, 1], rec[:, 2], rec[:, 3], rec[:, 4], rec[:, 5], rec[:, 7], rec[:, 8]
    m2 = d < 2.0
    mv = m2 & (vis > 0)
    matched = cf >= 0
    conf = cf == 1

    def med(x):
        x = x[np.isfinite(x)]
        return round(float(np.median(x)), 4) if len(x) else ""
    return {**out,
            "trk_recall_2m": round(float(matched[m2].mean()), 4) if m2.any() else "",
            "trk_recall_vis_2m": round(float(matched[mv].mean()), 4) if mv.any() else "",
            "trk_pos_med": med(pe), "trk_vel_med": med(ve), "trk_vel_med_conf": med(ve[conf]),
            "trk_close_err_med_2m": med(np.abs(ce - ct)[m2 & conf])}
