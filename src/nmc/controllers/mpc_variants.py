"""AV (archive/AV_avoidability): mover-model variants of the T1 MPC teacher, for the avoidability ceiling.

Additive module; nmc.controllers.mpc_teacher is imported, never edited. Three mover models:

  "cv"    -- T1 MPCTeacher.plan() unchanged (constant velocity + wall bounce extrapolation of every
             mover's CURRENT velocity). This is exactly the teacher SNN v2 was distilled from (and,
             on world shifts, the P4 ShiftAwareMPCTeacher, whose plan() falls through to it).
  "exact" -- clairvoyant: non-pursuer movers as in "cv" (that rule IS the env's motion law, so it is
             exact); the E4 pursuer is rolled out with the env's pure-pursuit law AGAINST EACH
             CANDIDATE robot trajectory (its future depends on what the robot does). With no pursuer
             in the arena, plan() returns exactly what "cv" returns (tested).
  "pos"   -- positions only: every mover is predicted to stay where it is now (zero velocity), and is
             re-observed at every 40 ms re-plan. Movers are still kept out of the static cost-to-go
             field (they are recognised as movers, but their motion is unknown).

Movers are identified by membership of env._active_d (privileged), not by |v| > 0, in "exact" and
"pos" (in "cv" T1's own |v| rule is kept, so "cv" is bit-identical to T1). Everything else (sysid robot
model, candidate set, cost terms, RNG, hysteresis, warm start) is T1's.
"""
from __future__ import annotations

import numpy as np

from nmc.controllers.mpc_teacher import MPCConfig, MPCTeacher

MODES = ("cv", "exact", "pos")


def _env_dt_sub():
    from nmc.platform.go2_rl_walker import CTRL_DT
    return CTRL_DT


class MoverModelMPC(MPCTeacher):
    def __init__(self, mode: str = "cv", cfg: MPCConfig | None = None):
        if mode not in MODES:
            raise ValueError(f"mode {mode!r} not in {MODES}")
        super().__init__(cfg)
        self.mode = mode
        self.n_plans = 0

    # ------------------------------------------------------------------ helpers
    def _movers(self, env):
        """(normal movers [(x, y, r, vx, vy)], pursuers [(x, y, r, speed)], statics [(x, y, r)])."""
        pos, yaw, goal, obst = env.privileged_state()
        n_s = len(env._active_s)
        statics = [(o[0], o[1], o[2]) for o in obst[:n_s]]
        statics += [(o[0], o[1], o[2]) for o in obst[n_s + len(env._active_d):]]   # trap walls
        movers, pursuers = [], []
        for d, o in zip(env._active_d, obst[n_s:n_s + len(env._active_d)]):
            if "pursue" in d:
                pursuers.append((o[0], o[1], o[2], float(d["pursue"])))
            else:
                movers.append(o)
        return pos, yaw, goal, statics, movers, pursuers

    def _choose(self, acts, cost):
        cfg = self.cfg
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
        return a, q

    def _rollout(self, acts, pos, yaw, s0):
        """Robot states (S, N) of every candidate (identical integration to MPCTeacher._costs_vec)."""
        cfg = self.cfg
        S, N = acts.shape
        Vt, Wt = self.V[acts], self.W[acts]
        X = np.empty((S, N)); Y = np.empty((S, N)); TH = np.empty((S, N))
        x = np.full(S, pos[0]); y = np.full(S, pos[1]); th = np.full(S, yaw)
        v = np.full(S, s0["vx"]); w = np.full(S, s0["yaw_rate"])
        for k in range(N):
            v += self.av * (Vt[:, k] - v)
            w += self.aw * (Wt[:, k] - w)
            x = x + v * np.cos(th) * cfg.dt
            y = y + v * np.sin(th) * cfg.dt
            th = th + w * cfg.dt
            X[:, k] = x; Y[:, k] = y; TH[:, k] = th
        return X, Y, TH

    def pursuer_futures(self, P0, speed, pos, X, Y):
        """(S, N, 2) pursuer centres under the env law: per walker tick (2 per decision) the pursuer moves
        `speed * dt_tick` straight at the robot's current position. Tick 1 of decision k sees the robot at
        its state after decision k-1, tick 2 halfway between k-1 and k (linear interpolation)."""
        S, N = X.shape
        h = self.cfg.dt / 2
        P = np.tile(np.asarray(P0, float)[None, :], (S, 1))
        out = np.empty((S, N, 2))
        px, py = np.full(S, pos[0]), np.full(S, pos[1])
        for k in range(N):
            for rx, ry in ((px, py), (0.5 * (px + X[:, k]), 0.5 * (py + Y[:, k]))):
                dx, dy = rx - P[:, 0], ry - P[:, 1]
                n = np.hypot(dx, dy)
                f = np.where(n > 1e-9, speed * h / np.maximum(n, 1e-12), 0.0)
                P = P + np.stack([dx * f, dy * f], axis=1)
            out[:, k] = P
            px, py = X[:, k], Y[:, k]
        return out

    def _costs_x(self, acts, X, Y, TH, goal, field_, rad, fut, extra=None, extra_rad=None):
        """MPCTeacher._costs_vec cost with robot states precomputed and optional per-candidate obstacles
        `extra` (S, N, M2, 2). Same terms, same masking; without `extra` it equals _costs_vec (tested)."""
        cfg = self.cfg
        S, N = acts.shape
        offs = np.array(cfg.circle_offsets_m)
        c, s_ = np.cos(TH)[..., None], np.sin(TH)[..., None]
        CX = X[..., None] + offs * c
        CY = Y[..., None] + offs * s_
        lim = cfg.arena_size_m / 2
        clear = lim - np.maximum(np.abs(CX), np.abs(CY)) - cfg.circle_radius_m
        if fut is not None and fut.shape[1]:
            dx = CX[..., None] - fut[None, :, None, :, 0]
            dy = CY[..., None] - fut[None, :, None, :, 1]
            d = (np.sqrt(dx * dx + dy * dy) - rad - cfg.circle_radius_m).min(axis=3)
            clear = np.minimum(clear, d)
        if extra is not None and extra.shape[2]:
            dx = CX[..., None] - extra[:, :, None, :, 0]
            dy = CY[..., None] - extra[:, :, None, :, 1]
            d = (np.sqrt(dx * dx + dy * dy) - extra_rad - cfg.circle_radius_m).min(axis=3)
            clear = np.minimum(clear, d)
        clear = clear.min(axis=2)
        hit = clear < cfg.hard_margin_m
        got = np.hypot(X - goal[0], Y - goal[1]) < cfg.goal_radius_m
        ev = hit | got
        any_ev = ev.any(axis=1)
        k_ev = np.where(any_ev, ev.argmax(axis=1), N)
        alive = np.arange(N)[None, :] <= k_ev[:, None]
        ctg = self._lookup(field_, X, Y)
        soft = np.clip(cfg.soft_margin_m - clear, 0, None)
        run = cfg.w_clear * soft ** 2 * cfg.dt + cfg.w_run_ctg * ctg * cfg.dt + cfg.w_brake * (acts == 3)
        cost = (run * alive).sum(axis=1)
        idx = np.minimum(k_ev, N - 1)
        rows = np.arange(S)
        cost += (any_ev & hit[rows, idx]) * cfg.w_collision * (1.0 + (N - k_ev) / N)
        cost += (any_ev & got[rows, idx]) * (-1.0 + 0.1 * k_ev * cfg.dt)
        cost += (~any_ev) * cfg.w_ctg * ctg[:, -1]
        return cost, clear

    # ------------------------------------------------------------------ planning
    def plan(self, env):
        self.n_plans += 1
        if self.mode == "cv":
            return super().plan(env)
        pos, yaw, goal, statics, movers, pursuers = self._movers(env)
        if self.mode == "exact" and not pursuers:
            return super().plan(env)          # cv rule is the env's law: identical to T1
        s0 = env.bot.base_state()
        field_ = self._cost_to_go(goal, statics)
        acts = self._candidates()
        X, Y, TH = self._rollout(acts, pos, yaw, s0)
        if self.mode == "pos":
            disc = [(m[0], m[1], m[2]) for m in movers] + [(p[0], p[1], p[2]) for p in pursuers]
            fut = np.repeat(np.array([[d[0], d[1]] for d in disc], float).reshape(1, -1, 2), self.N, axis=0) \
                if disc else np.zeros((self.N, 0, 2))
            rad = np.array([d[2] for d in disc])
            cost, _ = self._costs_x(acts, X, Y, TH, goal, field_, rad, fut)
            return self._choose(acts, cost)
        # exact, with pursuer(s)
        fut = self._obstacle_futures(movers) if movers else np.zeros((self.N, 0, 2))
        rad = np.array([m[2] for m in movers])
        ex = np.stack([self.pursuer_futures((p[0], p[1]), p[3], pos, X, Y) for p in pursuers], axis=2)
        erad = np.array([p[2] for p in pursuers])
        cost, _ = self._costs_x(acts, X, Y, TH, goal, field_, rad, fut, ex, erad)
        return self._choose(acts, cost)
