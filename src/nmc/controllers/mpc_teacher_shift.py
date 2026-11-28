"""P4 (archive/P4_dr_ceiling): shift-aware privileged MPC teacher for DR / ceiling data.

The T1 MPC teacher (nmc.controllers.mpc_teacher.MPCTeacher) labels from the clean privileged
state with a NOMINAL robot model. That is right for sensor shifts (lidar_yaw, the four fault
families; the teacher never looks at the LiDAR) and for trap layouts (walls are static discs),
but wrong for the two walker-level shifts, where the same action has a different effect:

  * steer_bias b: the walker receives yaw-rate command omega + b. The model's steady yaw rate
    per action is replaced by the identified table W(a, b) (scripts/p4_sysid_steer.py ->
    archive/P4_dr_ceiling/sysid_steer.json; linear interpolation in b); speeds V(a) unchanged
    (measured: within +-0.03 m/s).
  * cmd_latency k: the walker executes the action issued k decisions ago. The actions that will
    run in the next m <= k steps are already in the env's queue (privileged: env._act_hist), so
    every candidate sequence is prefixed with that known queue, the horizon is extended by m,
    and Q(a) / the chosen action refer to the action issued NOW (it executes at step m).

Only active once the shift is on (env._shifted), exactly when the env applies it. Before the
onset (and for every other shift) plan() is MPCTeacher.plan() unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from nmc.controllers.mpc_teacher import MPCTeacher, MPCConfig

_ROOT = Path(__file__).resolve().parents[3]
_SYSID_STEER = _ROOT / "archive" / "P4_dr_ceiling" / "sysid_steer.json"


class ShiftAwareMPCTeacher(MPCTeacher):
    def __init__(self, cfg: MPCConfig | None = None):
        super().__init__(cfg)
        d = json.loads(_SYSID_STEER.read_text())
        bs = sorted(d, key=float)
        self._sb = np.array([float(b) for b in bs])
        self._sW = np.array([d[b]["W"] for b in bs])          # (nb, 4)
        self._W0 = self.W.copy()

    def _W_for_bias(self, b: float) -> np.ndarray:
        # identified table relative to its own b = 0 row, added to the T1 sysid W
        # (outside the table: linear extrapolation with the end slope)
        W = np.empty(4)
        i0 = int(np.argmin(np.abs(self._sb)))
        for a in range(4):
            y = self._sW[:, a] - self._sW[i0, a]
            if b < self._sb[0] or b > self._sb[-1]:
                j = (0, 1) if b < self._sb[0] else (-2, -1)
                s = (y[j[1]] - y[j[0]]) / (self._sb[j[1]] - self._sb[j[0]])
                W[a] = y[j[1]] + s * (b - self._sb[j[1]])
            else:
                W[a] = np.interp(b, self._sb, y)
        return self._W0 + W

    @staticmethod
    def _latency_prefix(env) -> list[int]:
        """Actions the walker will execute in the coming steps, from the env's queue rule
        (Go2NavEnv.step: append, keep the last k+1, execute [0]); stops at the first step
        whose executed action is one issued from now on."""
        k = int(env.cfg.cmd_latency_steps)
        sim = list(env._act_hist)
        pre = []
        for j in range(k + 1):
            sim.append(("new", j))
            sim = sim[-(k + 1):]
            e = sim[0]
            if isinstance(e, tuple):
                break
            pre.append(int(e))
        return pre

    def plan(self, env):
        st = env.cfg.shift_type
        shifted = bool(getattr(env, "_shifted", False))
        if not shifted or st not in ("steer_bias", "cmd_latency"):
            self.W = self._W0
            return super().plan(env)
        if st == "steer_bias":
            self.W = self._W_for_bias(float(env.cfg.steer_bias_rad_s))
            try:
                return super().plan(env)
            finally:
                self.W = self._W0
        return self._plan_latency(env, self._latency_prefix(env))

    def _plan_latency(self, env, pre):
        cfg = self.cfg
        m = len(pre)
        pos, yaw, goal, obst = env.privileged_state()
        s0 = env.bot.base_state()
        static = [(o[0], o[1], o[2]) for o in obst if o[3] * o[3] + o[4] * o[4] < 1e-9]
        field_ = self._cost_to_go(goal, static)
        rad = np.array([o[2] for o in obst])
        N0 = self.N
        self.N = N0 + m                       # obstacle futures over the extended horizon
        try:
            fut = self._obstacle_futures(obst)
        finally:
            self.N = N0
        acts = self._candidates()                                        # (S, N0), issued from now
        full = np.concatenate([np.tile(np.array(pre, dtype=acts.dtype), (len(acts), 1)), acts], axis=1) \
            if m else acts
        cost = self._costs_vec(full, pos, yaw, s0, goal, field_, rad, fut, len(obst))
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
