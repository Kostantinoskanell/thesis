"""AV (archive/AV_avoidability): a hand-written LiDAR-only "looming reflex" on top of a navigator.

Diagnostic arm (exploratory). It asks whether the information needed to dodge a mover is already in the
navigator's own sensor stream. It uses ONLY the observation (32 LiDAR beams, forward speed v, yaw rate w);
no privileged state.

Per decision t, with a lag of k decisions:
  * r_t(theta) = LiDAR range (m) per beam; theta_i = -pi + i * 2pi/N (robot frame, + = left).
  * ego-motion compensation: over the last k decisions the robot turned by dpsi = sum(w) * dt and moved
    forward by d = sum(v) * dt. A STATIC surface seen now at bearing theta was seen k steps ago at bearing
    theta + dpsi (lower envelope of the two
    bracketing old beams, so turning past a disc edge does not look like closing), and its range shrank by about d cos(theta).
  * closing speed      c(theta) = (r_{t-k}(theta + dpsi) - r_t(theta)) / (k dt)        (> 0: getting closer)
  * excess closing     e(theta) = c(theta) - v_mean cos(theta)                          (> 0: the OBJECT moves at us)
  * time to contact    ttc(theta) = (r_t(theta) - robot_r) / c(theta)
  A beam is a threat if r_t < r_max, |r_{t-k} - r_t| < jump_m (not a beam sliding off an edge), its two
  neighbours agree (e > e_thr / 2: a moving disc spans >= 2 beams at the ranges that matter), e > e_thr
  and 0 < ttc < ttc_s. The threat bearing is the threat beam with the smallest ttc.

Response (held for hold_s, re-armed while the threat persists):
  "brake" -> brake (action 3)
  "away"  -> turn away from the threat (threat on the left -> right turn, and vice versa); a threat behind
             (|theta| > 120 deg) -> forward
  "auto"  -> front threat (|theta| < 60 deg): turn away; side or rear threat: forward (get out of its path)
The wrapped navigator's act()/observe() run on EVERY decision (its state keeps tracking the real
observations); only the executed action is replaced. Deterministic (no RNG).
"""
from __future__ import annotations

import numpy as np

RESPONSES = ("brake", "away", "auto")


class LoomingReflex:
    def __init__(self, inner, cfg: dict, dt: float, n_beams: int = 32, max_range_m: float = 8.0):
        self.inner, self.cfg, self.dt = inner, dict(cfg), float(dt)
        self.k = int(self.cfg.get("k", 3))
        self.r_max = float(self.cfg.get("r_max_m", 4.0))
        self.ttc_s = float(self.cfg["ttc_s"])
        self.e_thr = float(self.cfg["e_thr"])
        self.jump = float(self.cfg.get("jump_m", 0.5))
        self.robot_r = float(self.cfg.get("robot_r_m", 0.35))
        self.hold = int(round(float(self.cfg.get("hold_s", 0.2)) / self.dt))
        self.resp = self.cfg["response"]
        if self.resp not in RESPONSES:
            raise ValueError(self.resp)
        self.n, self.R = int(n_beams), float(max_range_m)
        self.theta = -np.pi + np.arange(self.n) * (2 * np.pi / self.n)
        self.new_episode()

    def new_episode(self):
        self.hist = []                     # (ranges_m, v, w)
        self.queue = []
        self.n_override = self.n_trigger = 0
        self.last_threat = None

    # ------------------------------------------------------------------ sensing
    def _shifted_scan(self, r_old, dpsi):
        """r_old at bearings theta + dpsi: the LOWER envelope of the two bracketing old beams (conservative:
        linear interpolation across a disc edge invents closing speed while the robot turns)."""
        step = 2 * np.pi / self.n
        f = (self.theta + dpsi + np.pi) / step
        i0 = np.floor(f).astype(int)
        return np.minimum(r_old[i0 % self.n], r_old[(i0 + 1) % self.n])

    def threat(self, obs):
        """Return (bearing_rad, ttc_s, excess_m_s) of the most urgent threat beam, or None."""
        r = np.asarray(obs[:self.n], float) * self.R
        self.hist.append((r, float(obs[-2]), float(obs[-1])))
        if len(self.hist) > self.k + 1:
            self.hist.pop(0)
        if len(self.hist) < self.k + 1:
            return None
        r_old = self.hist[0][0]
        vs = np.array([h[1] for h in self.hist[1:]])
        ws = np.array([h[2] for h in self.hist[1:]])
        dpsi = float(ws.sum() * self.dt)
        T = self.k * self.dt
        ro = self._shifted_scan(r_old, dpsi)
        c = (ro - r) / T
        e = c - float(vs.mean()) * np.cos(self.theta)
        ok = (r < self.r_max) & (np.abs(ro - r) < self.jump) & (c > 1e-6)
        nb = (np.roll(e, 1) > self.e_thr / 2) | (np.roll(e, -1) > self.e_thr / 2)
        ttc = np.where(c > 1e-6, (r - self.robot_r) / np.maximum(c, 1e-6), np.inf)
        thr = ok & nb & (e > self.e_thr) & (ttc > 0) & (ttc < self.ttc_s)
        if not thr.any():
            return None
        i = int(np.argmin(np.where(thr, ttc, np.inf)))
        return float(self.theta[i]), float(ttc[i]), float(e[i])

    def _response(self, bearing):
        ab = abs(bearing)
        away = 2 if bearing > 0 else 1
        if self.resp == "brake":
            return 3
        if self.resp == "away":
            return 0 if ab > np.deg2rad(120) else away
        return away if ab < np.deg2rad(60) else 0      # auto

    # ------------------------------------------------------------------ controller API
    def act(self, obs):
        a = int(self.inner.act(obs))
        th = self.threat(obs)
        self.last_threat = th
        if th is not None:
            if not self.queue:
                self.n_trigger += 1
            self.queue = [self._response(th[0])] * max(1, self.hold)
        if self.queue:
            b = self.queue.pop(0)
            self.n_override += int(b != a)
            return b
        return a

    def observe(self, r, nobs, done):
        self.inner.observe(r, nobs, done)
