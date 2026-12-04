"""S4' (archive/S4_homeostatic_gate): adaptive-threshold sigma-delta LiDAR event encoder.

Additive: a subclass of nmc.encoding.lidar_events.LidarEventEncoder for mode "sd" only (the
mode SNN v2 was trained with: per-ray send-on-delta of the raw nearness change, theta0 = 0.01,
nmax = 3). The fixed scalar threshold becomes a per-ray state theta_k:

    acc_k  <- leak * acc_k + (near_k(n) - near_k(n-1))              (unchanged)
    n_k     = min(floor(|acc_k| / theta_k), nmax);  fire -> acc_k := 0 (re-anchor, unchanged)
    theta_k <- theta0 + (theta_k - theta0) * (1 - lam_theta)          passive "volatile" decay
    theta_k <- min(theta_k * a ** n_k, theta_max)                     rise on each emitted event

Output channels are the unchanged event COUNTS n_k / nmax (a spike-only interface: the network
never sees theta_k, as with an in-sensor encoder whose output is spikes only). So a raised
threshold is a per-ray gain reduction / desensitisation during sustained activity, and the
threshold relaxes back to theta0 when the ray is quiet ("resensitisation").

Literature (archive/S4_homeostatic_gate/README.md, R6 Topic 7, D27):
  * TAE threshold-adaptive encoding (Wang et al., arXiv 2407.05310, 2024): theta *= a after an
    event, theta /= a otherwise (multiplicative, shift-friendly);
  * volatile-memristor adaptive delta modulation (Guo, ..., Prodromakis, Wang, arXiv 2512.05701,
    2025): an activity-triggered programming pulse raises the threshold ("desensitisation"), the
    device's volatility relaxes it back ("resensitisation").
Our rule = TAE's multiplicative rise (a = 2^(1/8) default: shift-and-add) + the device's passive
decay toward theta0 instead of TAE's division (so theta never drops BELOW the trained theta0:
the network never receives more events per unit change than in training), bounded by
theta_max = 4 theta0 (D27 bounds [theta0/4, 4 theta0]; the lower bound is never reached here).

With a = 1 the thresholds stay exactly theta0 and the encoder is bit-identical to the fixed one
(the same float64 division, elementwise) -- checked in archive/S4_homeostatic_gate.
"""
from __future__ import annotations

import numpy as np

from nmc.encoding.lidar_events import N_LIDAR, N_SECT, LidarEventEncoder


class AdaptiveSDEncoder(LidarEventEncoder):
    def __init__(self, spec: str, a: float = 2.0 ** 0.125, lam_theta: float = 2.0 ** -4,
                 theta_max_mult: float = 4.0):
        if not isinstance(a, (int, float)) or a < 1.0:
            raise ValueError(f"a must be a float >= 1, got {a!r}")
        if not (0.0 <= float(lam_theta) <= 1.0):
            raise ValueError(f"lam_theta must be in [0, 1], got {lam_theta!r}")
        self.a = float(a)
        self.lam_theta = float(lam_theta)
        self.theta_max_mult = float(theta_max_mult)
        super().__init__(spec)
        if self.mode != "sd":
            raise ValueError("AdaptiveSDEncoder implements mode 'sd' only")
        self.theta0 = float(self.cfg["theta"])
        self.theta_max = self.theta_max_mult * self.theta0

    def reset(self):
        super().reset()
        self.theta = np.full(N_LIDAR, float(self.cfg["theta"]))
        self.theta_sum = 0.0          # sum over decisions of mean(theta)/theta0 (diagnostics)
        self.n_steps = 0

    def step(self, obs) -> np.ndarray:
        cfg = self.cfg
        o = np.asarray(obs, dtype=np.float64)
        near = np.clip(1.0 - o[:N_LIDAR], 0.0, 1.0)
        out = np.zeros(self.n_out, np.float32)
        self.last_events = np.zeros(2 * N_LIDAR, np.int64)
        self.last_lgmd = np.zeros(N_SECT, np.int64)
        self.last_masked = np.zeros(N_LIDAR, bool)
        self.n_steps += 1
        self.theta_sum += float(self.theta.mean()) / self.theta0
        if self.prev is None:
            self.prev = o
            return out
        near_prev = np.clip(1.0 - self.prev[:N_LIDAR], 0.0, 1.0)
        res = near - near_prev
        self.acc = cfg["leak"] * self.acc + res
        n = np.minimum(np.floor(np.abs(self.acc) / self.theta), cfg["nmax"]).astype(np.int64)
        fire = n > 0
        on = np.where(fire & (self.acc > 0), n, 0)
        off = np.where(fire & (self.acc < 0), n, 0)
        self.acc = np.where(fire, 0.0, self.acc)
        if self.a != 1.0:
            self.theta = self.theta0 + (self.theta - self.theta0) * (1.0 - self.lam_theta)
            self.theta = np.minimum(self.theta * self.a ** n, self.theta_max)
        self.last_events = np.concatenate([on, off])
        out[:2 * N_LIDAR] = self.last_events / cfg["nmax"]
        self.prev = o
        return out
