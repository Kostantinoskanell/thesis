"""Mechanism controls for the P1 e-prop result (2026-11-25).

P1 (archive/P1_powered_retest/analysis_sensor_0.2_P1core.md) found e-prop +10.1 pts over the
frozen SNN under sensor dropout 0.20 (120 paired units, p < 1e-10), but the advantage is
already present in the FIRST adaptation episode and does not grow across the 30-episode
block (DiD +3.5 pts, p = 0.11). The forward pass was verified identical to the frozen SNN
(100% action agreement on 400 dataset observations, identical layer rates), so the gain
comes from the online weight updates. These controllers separate the candidate mechanisms:

  EPropShufTD   -- the TD third factor is replaced by a value drawn uniformly from the last
                   512 TD errors (same distribution and magnitude, timing/state association
                   destroyed). If the gain survives, the updates act as structured noise
                   (e.g. breaking stall/deadlock states), not as credit assignment.
  EPropEpReset  -- plastic weights, eligibility traces and the critic are reset to their
                   initial values at every episode end. If the gain survives, the useful
                   adaptation happens WITHIN an episode (fast adaptation after the fault).

Combined with running e-prop under --shift none (no fault), this distinguishes
"fault-specific recovery", "generic online fine-tuning", "within-episode adaptation" and
"perturbation/noise".
"""
from __future__ import annotations

import numpy as np

from nmc.controllers.eprop_snn import EPropNavController
from nmc.plasticity.eprop import readout_credit, symmetric_feedback


class EPropShufTD(EPropNavController):
    def __init__(self, *a, shuffle_buf: int = 512, shuffle_seed: int = 12345, **kw):
        super().__init__(*a, **kw)
        self._buf: list[float] = []
        self._buf_n = shuffle_buf
        self._srng = np.random.default_rng(shuffle_seed)

    def observe(self, reward: float, next_obs, done: bool) -> None:
        s = self._cur_obs
        if s is None:
            return
        if self._wv is None:
            self._wv = np.zeros(s.shape[0], dtype=np.float64)
        v_s = self._value(s)
        v_ns = 0.0 if (done or next_obs is None) else self._value(np.asarray(next_obs, dtype=np.float64))
        td = reward + self.gamma * v_ns - v_s
        self._wv += self.critic_lr * td * s          # critic learns normally
        self._bv += self.critic_lr * td
        self.n_learn += 1
        self._buf.append(td)
        self._buf = self._buf[-self._buf_n:]
        td_used = float(self._buf[self._srng.integers(len(self._buf))])
        credit = readout_credit(self._chosen_pop, self.n_pops, self.pop_size, td_used)
        credits = [None] * self.n_layers
        credits[-1] = credit
        for i in range(self.n_layers - 2, -1, -1):
            credits[i] = symmetric_feedback(credits[i + 1], self.layers[i + 1].W)
        for i in self.plastic_layers:
            self.layers[i].consolidate(credits[i], anchor=self.anchor, W0=self.W0.get(i))


class EPropEpReset(EPropNavController):
    def observe(self, reward: float, next_obs, done: bool) -> None:
        super().observe(reward, next_obs, done)
        if done:
            for i in self.plastic_layers:
                self.layers[i].W[...] = self.W0[i]
                if hasattr(self.layers[i], "reset_eligibility"):
                    self.layers[i].reset_eligibility()
                else:
                    for attr in ("zbar", "eps_a", "e_acc", "_zbar_prev"):
                        if hasattr(self.layers[i], attr):
                            v = getattr(self.layers[i], attr)
                            if isinstance(v, np.ndarray):
                                v[...] = 0.0
            self._wv = None
            self._bv = 0.0
