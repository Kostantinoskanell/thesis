"""V3.1 stage 2 (archive/V3_1_gated_closed_loop) -- residual safety trigger v2 + two safe modes.

ADDITIVE module: subclasses the V3.1 gated closed-loop controllers; V3's rtma_safety.py is not touched. The monitor only
READS controller state after `_infer_latent`, so a monitored controller with safe=None drives exactly like its parent
(bit-checked). Changes vs V3 (rtma_safety.py), each answering a V3 stage-4 failure:

  * saturation flag v2: sat_t counts ONLY if the post-correction residual is still high, satres_t = 1[|psi_hat| >=
    psi_max] * 1[y_t >= SAT_Y_FRAC * th_y]. A saturated estimate with a low residual means the fault is compensated
    (V3: CL-Heur fixed yaw_180 at psi_max = 180 deg and the V3 flag then stopped it, success 59 -> 10 %).
  * stale-LiDAR detector (scan-motion lag bank): the scan must change as the CURRENT measured motion says it should.
    Per decision (both raw scans un-rotated by the applied yaw correction, robot moving: |v_mid| > 0.14 m/s or
    |w_mid| > 0.2 rad/s) the ego-motion warp error of the scan pair (psi = 0 hypothesis, corrected chord, D42 validity
    rules) is computed for the current measured motion (trapezoid of the last two v / w samples) and for the
    alternatives 'motion L decisions ago' (L in LAGS = 0.5 s grid up to 3 s) and 'no motion'. m_t = clip(500 * (e_now -
    min_alt e_alt), -5, 5) (D42 contrast scale) and st_t = EMA0.96 of m_t over decisions with a valid bank (unchanged
    otherwise). A delayed or frozen scan stream is explained better by old or zero motion than by the current one.
  * Z_t = max(y/th_y, f/th_f, s/th_s, st/th_st, 2 satres_t); trigger when Z_t > 1 for `hold` (25 = 1 s) decisions.
    y, f, s as V3: EMA0.96 |post-correction residual| (deg; not accumulated during the integrator's episode-start
    hold-off, whose residuals are the start transient), EMA0.96 1[warp failed while moving], EMA0.96 |b_hat_w|.
  * safe modes after the trigger (both start with V3's 2 s half-speed phase: every 'forward' replaced by 'brake' on
    alternate decisions):
      "stop"  : then 'brake' until the episode ends (= V3).
      "evade" : then hold ('brake') with a dodge reflex: the nearest LiDAR return (scan un-rotated by the applied yaw
                correction) closer than 1.2 m whose range fell by > 0.03 m over the last 5 decisions (rotation
                invariant: the minimum over all rays) re-arms a 10-decision dodge: turn away from its bearing
                ('right' if it is on the left front, 'left' if on the right front) or go 'forward' if it is behind
                (|bearing| > 90 deg); otherwise 'brake'.
"""
from __future__ import annotations

import math

import numpy as np

from nmc.controllers.rtma_closed_loop import applied_phi  # noqa: F401  (re-export for callers)
from nmc.controllers.rtma_closed_loop_gated import GatedClosedLoopHeuristicController, GatedClosedLoopSNNController
from nmc.controllers.rtma import unrotate_lidar
from nmc.encoding.lidar_events import DT, N_LIDAR, warp_predict

EMA = 0.96
FORWARD, LEFT, RIGHT, BRAKE = 0, 1, 2, 3
SAT_Y_FRAC = 0.5
LAGS = (12, 25, 37, 50, 62, 75)          # decisions (0.5 s grid up to 3 s)
M_CLIP = 5.0                             # |m_t| clip; an exactly repeated scan while moving counts M_CLIP
LIDAR_RANGE_M = 8.0
RAY_DEG = 360.0 / N_LIDAR
EVADE = {"r_near_m": 1.2, "drop_m": 0.03, "lookback": 5, "dodge_steps": 10}


def warp_err(near_prev: np.ndarray, near: np.ndarray, v_mid: float, w_mid: float):
    """Ego-motion warp error of a scan pair (psi = 0, corrected chord) for body motion (v_mid, w_mid); D42 validity."""
    d, dth = v_mid * DT, w_mid * DT
    pred, _ = warp_predict(near_prev, d * math.cos(0.5 * dth), d * math.sin(0.5 * dth), dth, 0.15, "nearest")
    res = np.abs(near - pred)
    valid = (near > 0.05) & (pred > 0.05) & (res < 0.15)
    if int(valid.sum()) < 6:
        return None
    return float(np.mean(res[valid]))


class SafetyMonitorV2:
    def __init__(self, th: dict | None = None, hold: int = 25):
        self.th = th
        self.hold = int(hold)
        self.reset()

    def reset(self):
        self.y = self.f = self.s = self.st = 0.0
        self.mx = {"y": 0.0, "f": 0.0, "s": 0.0, "st": 0.0, "z": 0.0}
        self.sat_any = False
        self.satres_any = False
        self.run = 0
        self.t_trig = -1.0
        self.trig_comp = ""
        self.prev_raw = None
        self.hv: list[float] = []
        self.hw: list[float] = []
        self.n_rot = 0
        self.k = 0

    def _stale_update(self, obs, phi_deg: float):
        o_raw = np.asarray(obs, np.float32)
        self.hv.append(float(o_raw[35]))
        self.hw.append(float(o_raw[36]))
        if len(self.hv) > max(LAGS) + 2:
            self.hv.pop(0)
            self.hw.pop(0)
        if self.prev_raw is not None:
            v0 = 0.5 * (self.hv[-2] + self.hv[-1])
            w0 = 0.5 * (self.hw[-2] + self.hw[-1])
            if abs(v0) > 0.14 or abs(w0) > 0.2:
                m = None
                if np.array_equal(o_raw[:N_LIDAR], self.prev_raw[:N_LIDAR]):
                    m = M_CLIP
                else:
                    o = np.asarray(unrotate_lidar(o_raw, phi_deg), np.float32)
                    pv = np.asarray(unrotate_lidar(self.prev_raw, phi_deg), np.float32)
                    near = np.clip(1.0 - o[:N_LIDAR], 0.0, 1.0).astype(np.float64)
                    near_p = np.clip(1.0 - pv[:N_LIDAR], 0.0, 1.0).astype(np.float64)
                    e0 = warp_err(near_p, near, v0, w0)
                    if e0 is not None:
                        alts = [warp_err(near_p, near, 0.0, 0.0)]
                        n = len(self.hv)
                        for L in LAGS:
                            if n >= L + 2:
                                alts.append(warp_err(near_p, near, 0.5 * (self.hv[-2 - L] + self.hv[-1 - L]),
                                                     0.5 * (self.hw[-2 - L] + self.hw[-1 - L])))
                        alts = [e for e in alts if e is not None]
                        if alts:
                            m = float(np.clip(500.0 * (e0 - min(alts)), -M_CLIP, M_CLIP))
                if m is not None:
                    self.st = EMA * self.st + (1 - EMA) * m
                    self.n_rot += 1
        self.prev_raw = o_raw.copy()

    def update(self, obs, r_post: float, fail: bool, b_hat_w: float, sat: bool, t: float,
               phi_deg: float = 0.0, y_on: bool = True) -> bool:
        if y_on:            # the residual is not evidence during the integrator's episode-start hold-off
            self.y = EMA * self.y + (1 - EMA) * abs(float(r_post))
        self.f = EMA * self.f + (1 - EMA) * (1.0 if fail else 0.0)
        self.s = EMA * self.s + (1 - EMA) * abs(float(b_hat_w))
        self._stale_update(obs, phi_deg)
        self.sat_any |= bool(sat)
        for k, v in (("y", self.y), ("f", self.f), ("s", self.s), ("st", self.st)):
            self.mx[k] = max(self.mx[k], v)
        self.k += 1
        if self.th is None:
            return False
        th = self.th
        satres = bool(sat) and self.y >= SAT_Y_FRAC * th["y"]
        self.satres_any |= satres
        comps = {"y": self.y / th["y"], "f": self.f / th["f"], "s": self.s / th["s"], "st": self.st / th["st"],
                 "sat": 2.0 if satres else 0.0}
        z = max(comps.values())
        self.mx["z"] = max(self.mx["z"], z)
        self.run = self.run + 1 if z > 1.0 else 0
        if self.t_trig < 0 and self.run >= self.hold:
            self.t_trig = float(t)
            self.trig_comp = max(comps, key=comps.get)
        return self.t_trig >= 0

    def z_from_max(self, th: dict) -> float:
        """Episode score max_t Z_t recomputed from the component maxima (exact: Z is a max of monotone terms)."""
        return max(self.mx["y"] / th["y"], self.mx["f"] / th["f"], self.mx["s"] / th["s"], self.mx["st"] / th["st"],
                   2.0 if self.satres_any else 0.0)


class _MonitorV2Mixin:
    """Read-only monitor after `_infer_latent`; optional safe mode ("stop" | "evade") overrides the executed action."""

    def _mon_setup(self, th, safe: str | None, hold: int = 25, slow_steps: int = 50):
        if safe not in (None, "stop", "evade"):
            raise ValueError(safe)
        self.monitor = SafetyMonitorV2(th, hold)
        self.safe = safe
        self.slow_steps = int(slow_steps)
        self._mreset()
        self.safe_overrides = 0
        self.dodge_steps = 0

    def _mreset(self):
        self._dec = 0
        self._trig_dec = -1
        self._rmin_hist: list[float] = []
        self._dodge_left = 0

    def _on_episode_start(self) -> None:
        super()._on_episode_start()
        self.monitor.reset()
        self._mreset()

    def _infer_latent(self, obs):
        z = super()._infer_latent(obs)
        sat = abs(self.psi_hat) >= self.psi_max - 1e-9
        fail = self.post.last_state == "fail"
        fired = self.monitor.update(obs, self.psi_res, fail, self.reaff_ext.b_hat_w, sat, self._dec * 0.04,
                                    self._phi_t, y_on=self._dec >= self.holdoff_dec)
        if fired and self._trig_dec < 0:
            self._trig_dec = self._dec
        self._dec += 1
        return z

    def _nearest_return(self, obs):
        o = unrotate_lidar(np.asarray(obs, np.float32), self._phi_t)
        rng = np.asarray(o[:N_LIDAR], np.float64) * LIDAR_RANGE_M
        has = rng < 0.95 * LIDAR_RANGE_M
        if not has.any():
            return None, None
        i = int(np.argmin(np.where(has, rng, np.inf)))
        return float(rng[i]), -180.0 + RAY_DEG * i

    def _evade_action(self, obs) -> int:
        rmin, bear = self._nearest_return(obs)
        self._rmin_hist.append(np.inf if rmin is None else rmin)
        lb = EVADE["lookback"]
        if rmin is not None and len(self._rmin_hist) > lb and rmin < EVADE["r_near_m"] and \
                rmin < self._rmin_hist[-1 - lb] - EVADE["drop_m"]:
            self._dodge_left = EVADE["dodge_steps"]
            self._dodge_bear = bear
        if self._dodge_left > 0:
            self._dodge_left -= 1
            self.dodge_steps += 1
            b = self._dodge_bear
            if abs(b) > 90.0:
                return FORWARD
            return RIGHT if b > 0 else LEFT
        return BRAKE

    def act(self, obs) -> int:
        a = super().act(obs)
        if self.safe is not None and self._trig_dec >= 0:
            since = self._dec - 1 - self._trig_dec
            a_new = a
            if since < self.slow_steps:
                if a == FORWARD and since % 2 == 0:
                    a_new = BRAKE
            elif self.safe == "stop":
                a_new = BRAKE
            else:
                a_new = self._evade_action(obs)
            if a_new != a:
                self.safe_overrides += 1
                a = a_new
                self._prev_act = a          # efference copy = executed action
                self._last["action"] = a
        return a


class MonitoredGatedCLHeur(_MonitorV2Mixin, GatedClosedLoopHeuristicController):
    def __init__(self, *a, th=None, safe=None, **kw):
        super().__init__(*a, **kw)
        self._mon_setup(th, safe)


class MonitoredGatedCLSNN(_MonitorV2Mixin, GatedClosedLoopSNNController):
    def __init__(self, *a, th=None, safe=None, **kw):
        super().__init__(*a, **kw)
        self._mon_setup(th, safe)
