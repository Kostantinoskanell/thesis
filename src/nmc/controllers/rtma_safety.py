"""V3 stage 4 (archive/V3_closed_loop_rma, idea I4) -- residual safety trigger + safe mode.

ADDITIVE module: subclasses the V3 closed-loop controllers / X3 Heuristic-Paths without editing them. The monitor only
READS controller state after `_infer_latent` (so a monitored controller drives exactly like its parent); the safe-mode
variant additionally overrides the executed action once the trigger has fired.

Per decision t (all EMAs use the D42 contrast-EMA constant 0.96, i.e. ~1 s):
  y_t  = EMA |psi_res_t|      post-correction yaw residual (deg). Variants (controls):
           "post"  : the closed-loop residual the integrator uses (CL arms)
           "raw"   : the arm's own RAW (pre-correction) yaw read-out (CL-Heur: X3 vertex of the raw-scan contrasts;
                     CL-SNN: 30 * e_hat_OL[2] of the open-loop adapter)
           "olres" : (OL-Heur) X3 vertex of the contrasts on the scan pair un-rotated by the OL-applied yaw
  f_t  = EMA 1[ego-motion warp prediction failed (< 6 valid rays) while moving]   (scan inconsistent with motion)
  s_t  = EMA |b_hat_w_t|      residual yaw-rate bias the walker shows vs the commanded action (rad/s)
  sat_t = |psi_hat_t| >= psi_max (integrator saturated; CL arms only)
  Z_t  = max(y_t / th_y, f_t / th_f, s_t / th_s, 2 * sat_t)
Trigger: Z_t > 1 for `hold` (25 = 1 s) consecutive decisions. Thresholds th_* are fixed on the screening seeds
(stage-4 addendum). Safe mode after the trigger: `slow_steps` (50 = 2 s) decisions in which every "forward" (0.6 m/s)
is replaced by "brake" on alternate decisions (half speed), then "brake" (stop) for the rest of the episode.
"""
from __future__ import annotations

import numpy as np

from nmc.controllers.rtma import PRIV_SCALES
from nmc.controllers.rtma_closed_loop import (ClosedLoopHeuristicController, ClosedLoopSNNController,
                                              PostCorrectionYaw, applied_phi, heuristic_residual_deg)
from nmc.controllers.rtma_heuristic import HeuristicRTMAController

EMA = 0.96
BRAKE, FORWARD = 3, 0


class SafetyMonitor:
    def __init__(self, th: dict | None = None, hold: int = 25):
        self.th = th
        self.hold = int(hold)
        self.reset()

    def reset(self):
        self.y = self.y_raw = self.f = self.s = 0.0
        self.mx = {"y": 0.0, "y_raw": 0.0, "f": 0.0, "s": 0.0, "z": 0.0, "z_raw": 0.0}
        self.sat_any = False
        self.run = self.run_raw = 0
        self.t_trig = -1.0
        self.t_trig_raw = -1.0
        self.k = 0

    def _z(self, y, sat):
        th = self.th
        return max(y / th["y"], self.f / th["f"], self.s / th["s"], 2.0 if sat else 0.0)

    def update(self, y_inst: float, y_raw_inst: float, fail: bool, b_hat_w: float, sat: bool, t: float):
        self.y = EMA * self.y + (1 - EMA) * abs(float(y_inst))
        self.y_raw = EMA * self.y_raw + (1 - EMA) * abs(float(y_raw_inst))
        self.f = EMA * self.f + (1 - EMA) * (1.0 if fail else 0.0)
        self.s = EMA * self.s + (1 - EMA) * abs(float(b_hat_w))
        self.sat_any |= bool(sat)
        for k, v in (("y", self.y), ("y_raw", self.y_raw), ("f", self.f), ("s", self.s)):
            self.mx[k] = max(self.mx[k], v)
        self.k += 1
        if self.th is None:
            return False
        z, zr = self._z(self.y, sat), self._z(self.y_raw, sat)
        self.mx["z"] = max(self.mx["z"], z)
        self.mx["z_raw"] = max(self.mx["z_raw"], zr)
        self.run = self.run + 1 if z > 1.0 else 0
        self.run_raw = self.run_raw + 1 if zr > 1.0 else 0
        if self.t_trig < 0 and self.run >= self.hold:
            self.t_trig = float(t)
        if self.t_trig_raw < 0 and self.run_raw >= self.hold:
            self.t_trig_raw = float(t)
        return self.t_trig >= 0


class _MonitorMixin:
    """Reads controller state after `_infer_latent`; optional safe mode overrides the executed action."""

    def _mon_setup(self, th, safe: bool, hold: int = 25, slow_steps: int = 50):
        self.monitor = SafetyMonitor(th, hold)
        self.safe = bool(safe)
        self.slow_steps = int(slow_steps)
        self._dec = 0
        self._trig_dec = -1
        self.safe_overrides = 0

    def _on_episode_start(self) -> None:
        super()._on_episode_start()
        self.monitor.reset()
        self._dec = 0
        self._trig_dec = -1

    def _mon_inputs(self):
        raise NotImplementedError

    def _infer_latent(self, obs):
        z = super()._infer_latent(obs)
        y, y_raw, fail, sat = self._mon_inputs(obs)
        fired = self.monitor.update(y, y_raw, fail, self.reaff_ext.b_hat_w, sat, self._dec * 0.04)
        if fired and self._trig_dec < 0:
            self._trig_dec = self._dec
        self._dec += 1
        return z

    def act(self, obs) -> int:
        a = super().act(obs)
        if self.safe and self._trig_dec >= 0:
            since = self._dec - 1 - self._trig_dec
            a_new = a
            if since < self.slow_steps:
                if a == FORWARD and since % 2 == 0:
                    a_new = BRAKE
            else:
                a_new = BRAKE
            if a_new != a:
                self.safe_overrides += 1
                a = a_new
                self._prev_act = a          # efference copy = executed action
                self._last["action"] = a
        return a


class _CLMon(_MonitorMixin):
    def _mon_inputs(self, obs):
        sat = abs(self.psi_hat) >= self.psi_max - 1e-9
        fail = self.post.last_state == "fail"
        return self.psi_res, self._raw_yaw(), fail, sat


class MonitoredCLHeur(_CLMon, ClosedLoopHeuristicController):
    def __init__(self, *a, th=None, safe=False, **kw):
        super().__init__(*a, **kw)
        self._mon_setup(th, safe)

    def _raw_yaw(self):
        return heuristic_residual_deg(self.reaff_ext.yaw_ema, float(self.h_params["tau_y"]))


class MonitoredCLSNN(_CLMon, ClosedLoopSNNController):
    def __init__(self, *a, th=None, safe=False, **kw):
        super().__init__(*a, **kw)
        self._mon_setup(th, safe)

    def _raw_yaw(self):
        return float(self.e_hat_ol[2]) * float(PRIV_SCALES[2])


class MonitoredOLHeur(_MonitorMixin, HeuristicRTMAController):
    """X3 Heuristic-Paths + a monitor whose yaw residual is measured on the scan corrected by the OPEN-LOOP yaw
    (the control 'trigger on the OL-Heur residual'). Drives exactly like Heuristic-Paths (safe=False)."""

    def __init__(self, *a, th=None, safe=False, **kw):
        super().__init__(*a, **kw)
        self.post = PostCorrectionYaw()
        self._mon_setup(th, safe)

    def _on_episode_start(self) -> None:
        super()._on_episode_start()
        self.post.reset()

    def _mon_inputs(self, obs):
        p = float(np.clip(self.last_e_hat[2], -self.e_clip, self.e_clip)) * float(PRIV_SCALES[2])
        phi = applied_phi(p)
        self.post.step(obs, phi)
        tau = float(self.h_params["tau_y"])
        return (heuristic_residual_deg(self.post.yaw_ema, tau), heuristic_residual_deg(self.reaff_ext.yaw_ema, tau),
                self.post.last_state == "fail", False)
