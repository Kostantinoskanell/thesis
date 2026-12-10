"""X3 (archive/X3_nav_heuristic_control) -- hand-crafted estimator controls for D42's navigation spiking RMA.

ADDITIVE module: imports nmc.controllers.rtma unchanged and only subclasses RTMAController.

`RTMAController.act` (D42) changes behaviour through three channels, all driven by the estimate
e_hat = [steer/0.7, latency/25, yaw/30]:
  * z  -> threshold manifold (`tm.forward_logits(x, z)`); with the D42 Stage-1 checkpoints
          (`latency_manifold=True`) the Oracle path feeds only e[1] (latency) through `priv_enc`;
  * Pathway A: `unrotate_lidar(obs, e_hat[2]*30 deg)` with a 2 deg deadzone;
  * Pathway B: first-order Jacobian threshold trim from e_hat[0] (0.08 deadzone).
`act()` is NOT overridden here, so Pathways A/B and the manifold forward are exactly D42's code.
Only `_infer_latent` is replaced:
  * estimator="heuristic": e_hat from the D42 ReafferenceExtractor's hand-crafted internal state
    (no training, no privileged information):
      steer  e0 = k_s * b_s / 0.7, b_s = b_hat_w (lam_s = 0) or an extra causal EMA of b_hat_w
             b_s <- lam_s*b_s + (1-lam_s)*b_hat_w (running yaw-rate residual, rad/s)
      yaw    psi* = parabolic vertex of [c(-30), c(-15), 0, c(+15), c(+30)] (warp-residual contrasts
             yaw_ema), used only if the best contrast is below -tau_y; e2 = s_y * k_y * psi* / 30
      lat    d* = parabolic vertex of [0, c(5), ..., c(25)] (delay-hypothesis contrasts lat_ema),
             used only if the best contrast is below -tau_l; e1 = k_l * d* / 25
  * estimator="oracle": e_hat = oracle_fn() (identical to D42's Oracle-TM estimate).
  * use_manifold=True : z = priv_enc(e_tm) with D42's latency/motor manifold masking (Oracle-TM path).
    use_manifold=False: z = 0 (an all-zero (1, d) tensor through the same forward_logits path) ->
    only Pathways A and B act.
"""
from __future__ import annotations

import numpy as np
import torch

from nmc.controllers.rtma import PRIV_SCALES, RTMAController

YAW_GRID = np.array([-30.0, -15.0, 0.0, 15.0, 30.0])
LAT_GRID = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 25.0])

DEFAULT_PARAMS = {"k_s": 1.0, "lam_s": 0.0, "s_y": 1.0, "k_y": 1.0, "tau_y": 0.1, "k_l": 1.0, "tau_l": 0.02}


def vertex_estimate(xs: np.ndarray, cs: np.ndarray, tau: float, lo: float, hi: float) -> float:
    """Argmin of the contrast curve cs over the equally spaced grid xs, refined by a 3-point
    parabola (the 3 points nearest the argmin; at an edge the edge triple, so the vertex may
    extrapolate up to [lo, hi]). Returns 0.0 when the deepest contrast is not below -tau
    (no hypothesis beats the nominal one by the evidence margin) or the argmin is the nominal point."""
    cs = np.asarray(cs, dtype=np.float64)
    j = int(np.argmin(cs))
    i0 = int(np.argmin(np.abs(xs)))  # nominal hypothesis index (contrast 0 by construction)
    if j == i0 or cs[j] > -float(tau):
        return 0.0
    h = float(xs[1] - xs[0])
    c = min(max(j, 1), len(xs) - 2)  # centre of the 3-point stencil
    cm, c0, cp = cs[c - 1], cs[c], cs[c + 1]
    curv = cm - 2.0 * c0 + cp
    if curv <= 1e-12:
        x = float(xs[j])
    else:
        x = float(xs[c]) + h * (cm - cp) / (2.0 * curv)
    return float(np.clip(x, lo, hi))


def heuristic_e_hat(b_hat_w: float, yaw_ema: np.ndarray, lat_ema: np.ndarray, p: dict) -> np.ndarray:
    """Hand-crafted e_hat (3,) = [steer/0.7, latency/25, yaw/30] from extractor state."""
    e0 = float(p["k_s"]) * float(b_hat_w) / float(PRIV_SCALES[0])
    ycs = np.array([yaw_ema[0], yaw_ema[1], 0.0, yaw_ema[2], yaw_ema[3]], dtype=np.float64)
    psi = vertex_estimate(YAW_GRID, ycs, float(p["tau_y"]), -45.0, 45.0)
    e2 = float(p["s_y"]) * float(p["k_y"]) * psi / float(PRIV_SCALES[2])
    lcs = np.concatenate([[0.0], np.asarray(lat_ema, dtype=np.float64)])
    d = vertex_estimate(LAT_GRID, lcs, float(p["tau_l"]), 0.0, 30.0)
    e1 = float(p["k_l"]) * d / float(PRIV_SCALES[1])
    return np.array([e0, e1, e2], dtype=np.float32)


class HeuristicRTMAController(RTMAController):
    """D42 RTMAController downstream (z manifold + Pathways A/B) with a replaced estimator."""

    def __init__(self, ckpt_path, stage1_ckpt, estimator: str = "heuristic", use_manifold: bool = True,
                 params: dict | None = None, seed: int = 0, e_clip: float = 1.8, oracle_fn=None, **kw):
        if estimator not in ("heuristic", "oracle"):
            raise ValueError(f"unknown estimator {estimator!r}")
        super().__init__(ckpt_path, stage1_ckpt, None, adapter_kind="oracle", seed=seed,
                         e_clip=e_clip, oracle_fn=oracle_fn, **kw)
        self.estimator = estimator
        self.use_manifold = bool(use_manifold)
        self.h_params = dict(DEFAULT_PARAMS if params is None else params)
        self._z0 = torch.zeros(1, int(self.last_z.shape[0]))
        self._b_s = 0.0

    def _on_episode_start(self) -> None:
        super()._on_episode_start()
        self._b_s = 0.0

    def _infer_latent(self, obs) -> torch.Tensor:
        if self.estimator == "oracle":
            e = np.zeros(3, dtype=np.float32) if self.oracle_fn is None else np.asarray(self.oracle_fn(), dtype=np.float32)
        else:
            self.reaff_ext.step(obs, self._prev_act)
            ext = self.reaff_ext
            lam = float(self.h_params.get("lam_s", 0.0))
            self._b_s = lam * self._b_s + (1.0 - lam) * float(ext.b_hat_w)
            e = heuristic_e_hat(self._b_s, ext.yaw_ema, ext.lat_ema, self.h_params)
        self.last_e_hat = e.copy()
        if self.use_manifold:
            e_tm = e.copy()
            if self.latency_manifold:
                e_tm[0] = 0.0
                e_tm[2] = 0.0
            elif self.motor_manifold:
                e_tm[2] = 0.0
            with torch.no_grad():
                z = self.priv_enc(torch.from_numpy(e_tm).unsqueeze(0))
        else:
            z = self._z0
        self.last_z = z[0].numpy().copy()
        self.z_trace.append(self.last_z)
        self.e_trace.append(self.last_e_hat)
        return z
