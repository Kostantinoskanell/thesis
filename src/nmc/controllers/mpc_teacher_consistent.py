"""M12g (archive/M12g_label_consistency): T1 MPC teacher whose internal state follows the EXECUTED trajectory.

Additive (nmc.controllers.mpc_teacher is not edited). MPCTeacher carries two pieces of state between plan() calls:
  prev_action  the hysteresis bonus (cost - 0.01) goes to sequences starting with it (unless it is brake)
  prev_plan    the best sequence of the last call, shifted by one step, is added as a warm-start candidate
Both are set from T1's OWN choice. When T1 only labels and a student drives (DAgger, beta = 0), the robot did not
execute that choice: the hysteresis favours an action the robot is not doing, and the warm start continues a plan
that was never started. ConsistentMPCTeacher instead records, at each plan(), the best sequence for every first
action, and commit(a_exec) sets
  prev_action = a_exec,   prev_plan = the best sequence that starts with a_exec,
i.e. exactly the state T1 would have if it had chosen a_exec itself. When T1 drives (a_exec = its own label) this is
identical to MPCTeacher (checked in tests). Random candidates are drawn from self.rng as before, so an instance with
the same seed sees the same random candidates as the original labeller.
"""
from __future__ import annotations

import numpy as np

from nmc.controllers.mpc_teacher import MPCTeacher


class ConsistentMPCTeacher(MPCTeacher):
    def plan(self, env):
        cfg = self.cfg
        pos, yaw, goal, obst = env.privileged_state()
        s0 = env.bot.base_state()
        static = [(o[0], o[1], o[2]) for o in obst if o[3] * o[3] + o[4] * o[4] < 1e-9]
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
        self._best_by_first = {}
        for b in range(4):
            m = np.flatnonzero(first == b)
            if len(m):
                self._best_by_first[b] = acts[m[np.argmin(adj[m])]].copy()
        self.prev_plan = acts[best].copy()       # = MPCTeacher's state until commit() is called
        self.prev_action = a
        self.last_q = q
        return a, q

    def commit(self, a_exec: int):
        a_exec = int(a_exec)
        self.prev_action = a_exec
        if a_exec in self._best_by_first:
            self.prev_plan = self._best_by_first[a_exec]
