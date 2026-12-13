"""V3.1 (archive/V3_1_gated_closed_loop) -- GATED closed-loop LiDAR-yaw adaptation.

ADDITIVE module: imports V3's `rtma_closed_loop` (and through it rtma / rtma_heuristic) unchanged and only subclasses.

V3's closed loop (CL-Heur / CL-SNN) integrates the post-correction yaw residual r:
    psi_hat <- clip((1 - leak) psi_hat + k_i r * 1[|r| >= deadband], +-psi_max)
It failed its no-harm test (V3 H4). The V3.1 design probe (archive/V3_1_gated_closed_loop/design/probe_summary.txt,
exploratory) located the harm in two mechanisms: (i) a start-of-episode contrast-EMA transient that the integrator
locks onto before any shift (CL-Heur: |phi| ~ 14 deg already at t < 3 s), and (ii) a random walk of psi_hat driven by
small, zero-mean but long-correlated residuals (CL-SNN: sd 0.6-2.9 deg, sign runs of 5-45 decisions; residual vs
yaw-rate regression R^2 <= 0.02, i.e. NOT a steer-induced bias). The gates below act on exactly those mechanisms:

  1. leak        psi_hat <- (1 - leak) psi_hat + ...       (spurious integrated residual decays, tau = 1/leak decisions)
  2. deconf      post-correction warp with the PHYSICALLY CORRECT chord direction (see `DeconfoundedPostCorrectionYaw`)
  3. evidence    integrate only after `ev_n` consecutive decisions whose residual exceeds the deadband with the SAME
                 sign; plus an episode-start hold-off: no integration while t < holdoff_s
  4. anti-windup clip +-psi_max (as V3)

With deconf=False, ev_n=1, holdoff_s=0 (and V3's k_i / deadband / psi_max / leak) the arithmetic is V3's, operation for
operation (tests/test_rtma_closed_loop_gated.py; bit-check in scripts/v31_runner.py).

De-confounding derivation (documented in the V3.1 README):
  The D42 extractor (rtma.py `ReafferenceExtractor.step`) already rotates the previous scan by the MEASURED yaw-rate
  over the inter-scan interval, dth = 0.5 (w_{t-1} + w_t) DT, where w = obs[36] is the body gyro yaw rate -- not by
  the nominal omega of the chosen action (the nominal omega only enters b_hat_w / the latency bank). The probe shows
  this trapezoid differs from the true heading increment by sd 0.2 deg per scan, uncorrelated with omega (|corr| <=
  0.04), so replacing it by an integrated-gyro increment changes nothing material. What IS wrong is the direction of the
  translation chord: for a body moving a distance d along an arc that turns by dth, the chord in the previous body
  frame points at +dth/2 (to the left for a left turn); a mount yaw psi rotates it to (dth/2 - psi) in the sensor frame:
        tx = d cos(dth/2 - psi),   ty = d sin(dth/2 - psi).
  rtma.py uses tx = d cos(psi + dth/2), ty = -d sin(psi + dth/2), i.e. the chord angle (-psi - dth/2): every yaw
  hypothesis is offset by -dth = -omega DT (about -2.1 deg at 0.9 rad/s), a deterministic, yaw-rate-proportional
  steer -> yaw leak. The de-confounded post-correction warp uses the corrected chord with the measured trapezoid
  rotation. Everything else (EMA, clip, gates, constants) is identical. Its expected effect is small (probe: post-onset
  |psi| on steer changes by < 0.1 deg in open loop); the ablation arm measures it.
"""
from __future__ import annotations

import math

import numpy as np

from nmc.controllers.rtma import PRIV_SCALES, YAW_PSIS, unrotate_lidar
from nmc.controllers.rtma_closed_loop import (ClosedLoopHeuristicController, ClosedLoopSNNController,
                                              PostCorrectionYaw, _ClosedLoopYaw, applied_phi)
from nmc.encoding.lidar_events import DT, N_LIDAR, warp_predict

DEC_DT = 0.04   # decision period (25 Hz)
GATE_DEFAULT = {"deconf": False, "ev_n": 1, "holdoff_s": 0.0}


class DeconfoundedPostCorrectionYaw(PostCorrectionYaw):
    """PostCorrectionYaw with the corrected arc-chord direction (dth/2 - psi). Same constants, EMA and validity rules."""

    def step(self, obs_raw, phi_deg: float) -> np.ndarray:
        o_raw = np.asarray(obs_raw, dtype=np.float32)
        o = unrotate_lidar(o_raw, phi_deg)
        o = np.asarray(o, dtype=np.float32)
        v = float(o[35])
        near = np.clip(1.0 - o[:N_LIDAR], 0.0, 1.0)
        self.last_state = "init"
        if self.prev_raw is not None:
            prev = np.asarray(unrotate_lidar(self.prev_raw, phi_deg), dtype=np.float32)
            near_prev = np.clip(1.0 - prev[:N_LIDAR], 0.0, 1.0).astype(np.float64)
            w = float(o[36])
            v_mid = 0.5 * (float(prev[35]) + v)
            w_mid = 0.5 * (float(prev[36]) + w)
            if abs(v_mid) > 0.14:
                d = v_mid * DT
                dth = w_mid * DT
                near64 = near.astype(np.float64)
                errs = np.zeros(5, dtype=np.float64)
                ok = True
                for j, psi in enumerate(YAW_PSIS):
                    tx = d * math.cos(0.5 * dth - float(psi))
                    ty = d * math.sin(0.5 * dth - float(psi))
                    pred, _ = warp_predict(near_prev, tx, ty, dth, 0.15, "nearest")
                    res = np.abs(near64 - pred)
                    valid = (near64 > 0.05) & (pred > 0.05) & (res < 0.15)
                    if int(valid.sum()) >= 6:
                        errs[j] = float(np.mean(res[valid]))
                    else:
                        ok = False
                        break
                if ok:
                    contrasts = np.array([errs[0] - errs[2], errs[1] - errs[2],
                                          errs[3] - errs[2], errs[4] - errs[2]], dtype=np.float32)
                    self.yaw_ema = 0.96 * self.yaw_ema + 0.04 * np.clip(contrasts * 500.0, -5.0, 5.0)
                    self.last_state = "move"
                    self.last_errs = errs
                else:
                    self.last_state = "fail"
            else:
                self.yaw_ema *= 0.995
                self.last_state = "still"
        self.prev_raw = o_raw.copy()
        return self.yaw_ema


class _GatedClosedLoopYaw(_ClosedLoopYaw):
    """Gated replacement of V3's integrator. Must precede the V3 closed-loop controller class in the MRO."""

    def _cl_setup(self, cl: dict | None, closed_loop: bool):
        super()._cl_setup(cl, closed_loop)
        g = dict(GATE_DEFAULT)
        g.update({k: v for k, v in (cl or {}).items() if k in GATE_DEFAULT})
        self.gates = g
        self.deconf = bool(g["deconf"])
        self.ev_n = int(g["ev_n"])
        self.holdoff_dec = int(round(float(g["holdoff_s"]) / DEC_DT))
        if self.ev_n < 1:
            raise ValueError("ev_n must be >= 1")
        if self.deconf:
            self.post = DeconfoundedPostCorrectionYaw()
        self._cl_reset()

    def _cl_reset(self):
        super()._cl_reset()
        self._dec_k = 0             # decisions since episode start (before this one)
        self._run_sign = 0          # sign of the current run of supra-deadband residuals
        self._run_len = 0           # its length (decisions)
        self.ev_blocked = 0         # decisions where |r| >= deadband but the evidence gate / hold-off blocked it
        self.n_active = 0

    def _infer_latent(self, obs):
        # skip V3's integrator (_ClosedLoopYaw._infer_latent) and call the open-loop parent's estimator directly
        z = super(_ClosedLoopYaw, self)._infer_latent(obs)
        self.e_hat_ol = np.asarray(self.last_e_hat, dtype=np.float32).copy()
        phi = applied_phi(self.psi_hat)
        self._phi_t = phi
        self.post.step(obs, phi)
        r = float(self._cl_residual(obs))
        if self.lag_comp:
            raise ValueError("lag_comp is not supported by the gated loop")
        self.psi_res = r
        base = abs(r) >= self.deadband and self.k_i != 0.0
        # evidence gate: consecutive supra-deadband residuals of one sign
        if abs(r) >= self.deadband:
            s = 1 if r > 0 else -1
            self._run_len = self._run_len + 1 if s == self._run_sign else 1
            self._run_sign = s
        else:
            self._run_len = 0
            self._run_sign = 0
        ev_ok = self._run_len >= self.ev_n
        hold_ok = self._dec_k >= self.holdoff_dec
        active = base and ev_ok and hold_ok
        if base and not active:
            self.ev_blocked += 1
        self.cl_active = bool(active)
        self.n_active += int(active)
        nxt = (1.0 - self.leak) * self.psi_hat + (self.k_i * r if active else 0.0)
        self.psi_hat = float(np.clip(nxt, -self.psi_max, self.psi_max))
        self.cl_trace.append((phi, r, self.psi_hat, bool(active)))
        self._dec_k += 1
        if self.closed_loop:
            e = self.e_hat_ol.copy()
            e[2] = phi / float(PRIV_SCALES[2])
            self.last_e_hat = e
        return z


class GatedClosedLoopHeuristicController(_GatedClosedLoopYaw, ClosedLoopHeuristicController):
    """CL-Heur-G: X3 Heuristic-Paths + gated closed-loop yaw (residual = X3 vertex of post-correction contrasts)."""


class GatedClosedLoopSNNController(_GatedClosedLoopYaw, ClosedLoopSNNController):
    """CL-SNN-G: D42 ReS-RMA-v2 + gated closed-loop yaw (residual = 2nd frozen adapter copy on post-correction
    reafference; with deconf the 4 yaw contrasts it sees are the de-confounded ones)."""
