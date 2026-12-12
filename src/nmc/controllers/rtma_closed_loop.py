"""V3 (archive/V3_closed_loop_rma) -- closed-loop predictive-coding LiDAR-yaw adaptation ("ReS-RMA v3").

ADDITIVE module: imports nmc.controllers.rtma / rtma_heuristic unchanged and only subclasses them.

Open-loop arms (D42 ReS-RMA-v2, X3 Heuristic-Paths) estimate the LiDAR mount yaw from the RAW scan pair
(5-hypothesis ego-motion warp, YAW_PSIS = -30..+30 deg) and apply the estimate in Pathway A
(`unrotate_lidar`, 2 deg deadzone, clip e_clip * 30 deg). Nothing checks whether the correction worked.

The closed-loop arms here keep EVERYTHING of their open-loop parent (estimator for steer / latency / z,
Pathway B Jacobian trim, threshold manifold, accounting) and change only the LiDAR-yaw channel:

  phi_t   = psi_hat_t if |psi_hat_t| >= 2 deg else 0                  (the correction actually applied)
  scans   : prev RAW scan and current RAW scan are BOTH un-rotated by phi_t (so when psi_hat changes between
            t-1 and t, the warp sees only the residual yaw, never the step in the correction)
  post_ema: the D42 extractor's yaw-contrast EMA (identical arithmetic) on the un-rotated pair
  psi_res : residual yaw (deg) after correction
            CL-Heur: parabolic vertex of the post-correction contrasts (X3 `vertex_estimate`, tau_y gate, +-45)
            CL-SNN : frozen D42 ReS-RMA-v2 adapter (a second instance, same weights, own state) fed the D42
                     24-d reafference vector with its 4 yaw contrasts replaced by the post-correction ones;
                     psi_res = 30 * e_post[2]  (no retraining)
  update  : r = psi_res if |psi_res| >= deadband else 0
            psi_hat <- clip((1 - leak) * psi_hat + k_i * r, -psi_max, +psi_max)
  Pathway A uses phi directly (NO e_clip: the integrated estimate can exceed the old 39 / 54 deg limit).

Zero-preservation: with psi_hat == 0 the post-correction contrasts are bit-identical to the raw-scan
contrasts (unrotate_lidar returns its input unchanged below 1e-6 deg) and the CL-SNN post-adapter output is
bit-identical to the open-loop adapter output. With closed_loop=False the controller applies the OPEN-LOOP
yaw estimate exactly as RTMAController.act does (the closed-loop machinery still runs, read-only): rows must
then equal the open-loop arm's rows (bit-check in scripts/v3_runner.py).
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch

from nmc.controllers.rtma import PRIV_SCALES, YAW_PSIS, RTMAController, ReafferenceExtractor, unrotate_lidar
from nmc.controllers.rtma_heuristic import YAW_GRID, HeuristicRTMAController, vertex_estimate
from nmc.encoding.lidar_events import DT, N_LIDAR, warp_predict

PATHWAY_A_DEADZONE_DEG = 2.0
YAW_SLICE = slice(12, 16)   # position of the 4 yaw contrasts in the D42 24-d reafference vector

DEFAULT_CL = {"k_i": 0.1, "deadband_deg": 0.5, "psi_max_deg": 180.0, "leak": 0.0, "lag_comp": False}


def applied_phi(psi_deg: float) -> float:
    """Pathway A deadzone (D42: 2 deg) without the e_clip clip."""
    return float(psi_deg) if abs(float(psi_deg)) >= PATHWAY_A_DEADZONE_DEG else 0.0


class CapturingExtractor(ReafferenceExtractor):
    """D42 ReafferenceExtractor, unchanged arithmetic; only remembers its last output vectors."""

    def reset(self):
        super().reset()
        self.last_reaff = None
        self.last_raw = None

    def step(self, obs, prev_act):
        reaff, raw = super().step(obs, prev_act)
        self.last_reaff, self.last_raw = reaff, raw
        return reaff, raw


class PostCorrectionYaw:
    """Post-correction LiDAR-warp yaw contrasts.

    Same arithmetic, constants and EMA as the yaw block of `ReafferenceExtractor.step` (rtma.py), but both
    scans of the pair are first un-rotated by the correction phi applied at this step. With phi == 0 the result
    is bit-identical to the raw-scan extractor's `yaw_ema`."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev_raw: np.ndarray | None = None
        self.yaw_ema = np.zeros(4, dtype=np.float32)
        self.last_state = "init"      # "init" | "move" (EMA updated) | "fail" (too few valid rays) | "still"
        self.last_errs = None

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
                    tx = d * math.cos(float(psi) + 0.5 * dth)
                    ty = -d * math.sin(float(psi) + 0.5 * dth)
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


def heuristic_residual_deg(yaw_ema: np.ndarray, tau_y: float) -> float:
    """X3 heuristic yaw read-out (parabolic vertex, tau_y depth gate, clip +-45 deg) on a contrast EMA."""
    ycs = np.array([yaw_ema[0], yaw_ema[1], 0.0, yaw_ema[2], yaw_ema[3]], dtype=np.float64)
    return vertex_estimate(YAW_GRID, ycs, float(tau_y), -45.0, 45.0)


class _ClosedLoopYaw:
    """Mixin (must precede the RTMAController subclass in the MRO). Subclasses implement `_cl_residual`."""

    def _cl_setup(self, cl: dict | None, closed_loop: bool):
        p = dict(DEFAULT_CL)
        p.update(cl or {})
        self.cl = p
        self.k_i = float(p["k_i"])
        self.deadband = float(p["deadband_deg"])
        self.psi_max = float(p["psi_max_deg"])
        self.leak = float(p["leak"])
        self.lag_comp = bool(p.get("lag_comp", False))
        self.closed_loop = bool(closed_loop)
        self.post = PostCorrectionYaw()
        self._cl_reset()

    def _cl_reset(self):
        self.post.reset()
        self.psi_hat = 0.0          # held estimate (deg) entering the current decision
        self._psi_lag = 0.0         # lag-model copy of psi_hat (only used when lag_comp)
        self._phi_t = 0.0           # correction applied at the current decision (deg)
        self.psi_res = 0.0          # residual read-out at the current decision (deg)
        self.cl_active = False      # integrator moved at the current decision
        self.cl_trace: list[tuple] = []   # (phi_t, psi_res, psi_hat_next, active)

    def _on_episode_start(self) -> None:
        super()._on_episode_start()
        self._cl_reset()

    def _cl_residual(self, obs) -> float:
        raise NotImplementedError

    def _infer_latent(self, obs) -> torch.Tensor:
        z = super()._infer_latent(obs)              # open-loop estimate: e_hat (steer, latency, OL yaw), z
        self.e_hat_ol = np.asarray(self.last_e_hat, dtype=np.float32).copy()
        phi = applied_phi(self.psi_hat)
        self._phi_t = phi
        self.post.step(obs, phi)                    # post-correction contrasts on the pair un-rotated by phi
        r = float(self._cl_residual(obs))
        if self.lag_comp:
            if self._lag_tick():
                self._psi_lag = 0.96 * self._psi_lag + 0.04 * self.psi_hat
            r = r - (self.psi_hat - self._psi_lag)
        self.psi_res = r
        active = abs(r) >= self.deadband and self.k_i != 0.0
        self.cl_active = bool(active)
        nxt = (1.0 - self.leak) * self.psi_hat + (self.k_i * r if active else 0.0)
        self.psi_hat = float(np.clip(nxt, -self.psi_max, self.psi_max))
        self.cl_trace.append((phi, r, self.psi_hat, bool(active)))
        if self.closed_loop:
            e = self.e_hat_ol.copy()
            e[2] = phi / float(PRIV_SCALES[2])
            self.last_e_hat = e
        return z

    def _lag_tick(self) -> bool:
        return True

    def act(self, obs) -> int:
        """RTMAController.act (rtma.py) verbatim except the Pathway A angle in closed-loop mode."""
        z = self._infer_latent(obs)
        obs_in = obs
        if self.sensory_realign:
            if self.closed_loop:
                phi_deg = self._phi_t                                   # unclipped integrated estimate
            else:
                phi_deg = float(np.clip(self.last_e_hat[2], -self.e_clip, self.e_clip)) * float(PRIV_SCALES[2])
            if abs(phi_deg) >= 2.0:
                obs_in = unrotate_lidar(obs, phi_deg)
        if self._jac_k is not None:
            e_st = float(np.clip(self.last_e_hat[0], -self.e_clip, self.e_clip))
            if abs(e_st) < 0.08:
                e_st = 0.0
            for l in range(self.tm.nh):
                if e_st == 0.0:
                    self.tm.net.lif[l].v_th = self._jac_v0[l]
                else:
                    self.tm.net.lif[l].v_th = self._jac_v0[l] - self.jacobian_alpha * e_st * self._jac_k[l]
        r = self._encode(obs_in)
        x = torch.as_tensor(r).unsqueeze(1)
        with torch.no_grad():
            logits, spikes = self.tm.forward_logits(x, z, return_spikes=True)
        self._account(r, spikes)
        a = int(logits.argmax(-1).item())
        self._prev_act = a
        self._last = {"obs": np.asarray(obs, dtype=np.float64), "out_sum": logits * self.T,
                      "spikes": spikes, "rec": None, "action": a}
        self._after_act()
        return a

    def applied_yaw_deg(self) -> float:
        """Correction applied by Pathway A at the last decision (deg)."""
        if self.closed_loop:
            return self._phi_t
        p = float(np.clip(self.last_e_hat[2], -self.e_clip, self.e_clip)) * float(PRIV_SCALES[2])
        return p if abs(p) >= 2.0 else 0.0


class ClosedLoopHeuristicController(_ClosedLoopYaw, HeuristicRTMAController):
    """CL-Heur: X3 Heuristic-Paths (heuristic steer / latency, z = 0, Pathway B) + closed-loop yaw."""

    def __init__(self, ckpt_path, stage1_ckpt, params: dict, cl: dict | None = None, closed_loop: bool = True,
                 use_manifold: bool = False, seed: int = 0, e_clip: float = 1.8, **kw):
        super().__init__(ckpt_path, stage1_ckpt, estimator="heuristic", use_manifold=use_manifold,
                         params=params, seed=seed, e_clip=e_clip, **kw)
        self._cl_setup(cl, closed_loop)

    def _cl_residual(self, obs) -> float:
        return heuristic_residual_deg(self.post.yaw_ema, float(self.h_params["tau_y"]))

    def _lag_tick(self) -> bool:
        return self.post.last_state == "move"


class ClosedLoopSNNController(_ClosedLoopYaw, RTMAController):
    """CL-SNN: D42 ReS-RMA-v2 (spiking estimator for steer / latency / z, Pathway B) + closed-loop yaw whose
    residual comes from a second, frozen copy of the same spiking adapter fed post-correction reafference."""

    def __init__(self, ckpt_path, stage1_ckpt, adapter_ckpt, cl: dict | None = None, closed_loop: bool = True,
                 seed: int = 0, e_clip: float = 1.8, record_spikes: bool = False, **kw):
        super().__init__(ckpt_path, stage1_ckpt, adapter_ckpt, adapter_kind="res_rma_v2", seed=seed,
                         e_clip=e_clip, record_spikes=record_spikes, **kw)
        self.reaff_ext = CapturingExtractor()
        self.post_adapter = copy.deepcopy(self.adapter)
        self.post_adapter.eval()
        self._post_state = None
        self.post_spikes_total = 0.0
        self.post_slots_total = 0
        self.e_post = np.zeros(3, dtype=np.float32)
        self.post_reaff = None
        self._cl_setup(cl, closed_loop)

    def _on_episode_start(self) -> None:
        super()._on_episode_start()
        self._post_state = self.post_adapter.init_state(1)

    def _cl_residual(self, obs) -> float:
        feat = self.reaff_ext.last_reaff.copy()
        feat[YAW_SLICE] = np.clip(self.post.yaw_ema, -3.0, 3.0).astype(np.float32)
        self.post_reaff = feat
        if self._post_state is None:
            self._post_state = self.post_adapter.init_state(1)
        with torch.no_grad():
            _, e_post, spk, self._post_state = self.post_adapter.step(torch.from_numpy(feat).unsqueeze(0),
                                                                      self._post_state)
        self.post_spikes_total += float(spk.abs().sum())
        self.post_slots_total += int(spk.numel())
        self.e_post = e_post[0].numpy().copy()
        return float(self.e_post[2]) * float(PRIV_SCALES[2])

    def post_rate(self) -> float:
        return self.post_spikes_total / max(self.post_slots_total, 1)
