"""L-RTMA — Locomotion Reafferent Threshold-Manifold Adaptation (50 Hz Spiking Quadruped Walker).

100% ADDITIVE module: touches zero existing locomotion or navigation files.

Extends J-RTMA (Chapters/Track 3) from the 25 Hz high-level navigator to the 50 Hz 12-joint
spiking quadruped walker (PopSAN t2c_sp), solving physical body & terrain shifts
(weak-leg actuator_asym, severe single/dual-leg failure, mid-stride injury, ice slip, payload)
where online synaptic plasticity rules (E2b, L-B R-STDP, CPG-RM) failed.

Architecture:
  1. LocoReafferenceExtractor (32 dims, 50 Hz, 0 privileged info, O(1) registers):
       - Per-joint PD tracking residuals r_q = a_{t-1} - (q_act - q0)/0.5 (ACT_LEGS: FR, FL, RR, RL)
       - Per-leg EMA stiffness-deficit ratios (directly tracks 1 - g_l)
       - Per-leg signed sag residuals + body velocity/yaw drift + gravity tilt + ice-slip index
  2. Dual-Pathway Frozen-Synapse Conditioning (ZERO weight writes to all ~110k PopSAN synapses):
       - Pathway A1: 1st-order physics-anchored actuator-deficit torque restoration on weak legs
       - Pathway A2: Slip-cone gait damping when low-friction ice is identified
       - Pathway B : Learned rank-8 threshold-gain manifold (PopSAN-TM) on frozen PopSAN neurons
     Exact zero-preservation: when e_hat == 0 and z_hat == 0 => BIT-IDENTICAL to Frozen PopSAN.
  3. Competing Online Neuromorphic Latent Engines (Stage 2, zero privileged info):
       - LocoReSRMA : 96-neuron Dual-Bank Heterogeneous Bipolar ON/OFF ALIF (0 online weight writes)
                      + FPGA-exact INT8 weights + Q8.16 (24-bit) state quantization mode
       - LocoReSMA  : 64-neuron Bipolar ALIF + 896 decoupled 3-factor plastic synapses (384 W_e + 512 W_z)
       - LocoCNNRMA : Classic non-spiking 3-layer causal 1D-CNN RMA over a 25-step (0.5 s) window
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nmc.locomotion.popsan_actor import PopSpikingActorNet, encoder_spike, rect_spike

# Verified exact mapping from ACT_LEGS [FR, FL, RR, RL] -> OBS_LEGS [FL, FR, RL, RR]
ACT_LEGS = ["FR", "FL", "RR", "RL"]
ACTION_SCALE = 0.5
ACT2OBS = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8], dtype=np.int64)
DT_LOCO = 0.02  # 50 Hz walker control rate
KP_NOM = 50.0
KD_NOM = 0.5

# Normalized physical body-shift extrinsics e_body (6,):
#   [weak_FR, weak_FL, weak_RR, weak_RL, ice_slip, payload_norm]
#   weak_l       = 1 - g_l in [0, 0.75] (0=healthy, 0.4=g0.6, 0.5=g0.5, 0.65=g0.35)
#   ice_slip     = clip((0.6 - mu) / 0.5, 0, 1) (0=nominal mu0.6, 0.9=ice mu0.15)
#   payload_norm = clip(payload_kg / 5.0, 0, 1.5)
E_BODY_DIM = 6
L_REAFF_DIM = 32
L_RAW_DIM = 18


def _fast_sigmoid_spike(x: torch.Tensor, slope: float = 25.0) -> torch.Tensor:
    hard = (x > 0.0).to(x.dtype)
    surr = x / (slope * torch.abs(x) + 1.0)
    return hard + (surr - surr.detach())


def _bipolar_spike(mem: torch.Tensor, thr: torch.Tensor, slope: float = 25.0) -> torch.Tensor:
    """Neuromorphic ON/OFF ternary spike s in {-1, 0, +1}: exact odd symmetry & 0 at nominal."""
    return _fast_sigmoid_spike(mem - thr, slope) - _fast_sigmoid_spike(-mem - thr, slope)


def _quant_sym_int8(w: torch.Tensor) -> torch.Tensor:
    mx = float(w.abs().max().item())
    if mx <= 1e-12:
        return torch.zeros_like(w)
    scale = mx / 127.0
    return torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale


def _q24(x: torch.Tensor, frac_bits: int = 16) -> torch.Tensor:
    s = float(1 << frac_bits)
    return torch.clamp(torch.round(x * s), -(1 << 23), (1 << 23) - 1) / s


def shift_to_e_body(weak_gains: np.ndarray | None = None,
                    friction: float = 0.6, payload_kg: float = 0.0) -> np.ndarray:
    """Build normalized 6-dim ground-truth body-shift vector e_body."""
    e = np.zeros(E_BODY_DIM, dtype=np.float32)
    if weak_gains is not None:
        g = np.asarray(weak_gains, dtype=np.float32)
        e[:4] = np.clip(1.0 - g, 0.0, 0.85)
    e[4] = float(np.clip((0.6 - float(friction)) / 0.5, 0.0, 1.0))
    e[5] = float(np.clip(float(payload_kg) / 5.0, 0.0, 1.5))
    return e


# ====================================================================== 1. Batched Proprioceptive Reafference
class LocoReafferenceExtractor:
    """Batched, strictly causal, onboard-only proprioceptive reafference frontend (32 dims, 50 Hz).

    Uses ONLY the walker's standard 48-d observation (which already contains last_act at [33:45]
    and cmd at [45:48]!). Zero privileged info, O(1) registers per env.
    Also emits `raw` (18,) for the no-reafference ablation (L-Raw-S-RMA).
    """

    def __init__(self, n_envs: int = 1):
        self.reset(n_envs)

    def reset(self, n_envs: int, mask: np.ndarray | None = None):
        if mask is None or getattr(self, "_n", None) != n_envs:
            self._n = int(n_envs)
            self.ema_rq_abs = np.zeros((self._n, 4), dtype=np.float32)
            self.ema_act_abs = np.zeros((self._n, 4), dtype=np.float32)
            self.ema_ur_num = np.zeros((self._n, 4), dtype=np.float32)
            self.ema_ur_den = np.zeros((self._n, 4), dtype=np.float32)
            self.ema_sag = np.zeros((self._n, 4), dtype=np.float32)
            self.ema_vel_err = np.zeros((self._n, 3), dtype=np.float32)
            self.ema_v_abs = np.zeros((self._n, 1), dtype=np.float32)
            self.ema_c_abs = np.zeros((self._n, 1), dtype=np.float32)
            self.ema_w_abs = np.zeros((self._n, 1), dtype=np.float32)
            self.ema_cw_abs = np.zeros((self._n, 1), dtype=np.float32)
            self.ema_slip = np.zeros((self._n, 1), dtype=np.float32)
            self.ema_qd_rms = np.zeros((self._n, 4), dtype=np.float32)
            self.step_cnt = np.zeros(self._n, dtype=np.int32)
        else:
            keep = (~mask).astype(np.float32)[:, None]
            for arr in (self.ema_rq_abs, self.ema_act_abs, self.ema_ur_num, self.ema_ur_den,
                        self.ema_sag, self.ema_vel_err, self.ema_v_abs, self.ema_c_abs,
                        self.ema_w_abs, self.ema_cw_abs, self.ema_slip, self.ema_qd_rms):
                arr *= keep
            self.step_cnt[mask] = 0

    def step(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """obs: (B, 48) -> (reaff (B, 32), raw (B, 18)) float32."""
        o = np.asarray(obs, dtype=np.float32)
        if o.ndim == 1:
            o = o[None, :]
        B = o.shape[0]
        if getattr(self, "_n", None) != B:
            self.reset(B)

        linvel = o[:, 0:3]
        gyro = o[:, 3:6]
        grav = o[:, 6:9]
        q_obs = o[:, 9:21]
        qd_obs = o[:, 21:33]
        last_act = o[:, 33:45]   # already in ACT_LEGS [FR, FL, RR, RL]
        cmd = o[:, 45:48]

        # Align joint positions & velocities into ACT_LEGS [FR, FL, RR, RL] order
        q_act = q_obs[:, ACT2OBS]
        qd_act = qd_obs[:, ACT2OBS]

        # 1. Per-joint PD tracking residual: r_q = a_{t-1} - (q_act - q0)/0.5 - 0.02*qd_act
        r_q = np.clip(last_act - (q_act / ACTION_SCALE) - (KD_NOM / (KP_NOM * ACTION_SCALE)) * qd_act,
                      -3.0, 3.0)
        first_m = (self.step_cnt == 0).astype(np.float32)[:, None]
        r_q = r_q * (1.0 - first_m)

        # 2. Gait-cycle-filtered per-leg underreach & stiffness-deficit estimators
        rq_leg = r_q.reshape(B, 4, 3)
        act_leg = last_act.reshape(B, 4, 3)
        qd_leg = qd_act.reshape(B, 4, 3)

        rq_abs_l = np.mean(np.abs(rq_leg), axis=2)                      # (B, 4)
        act_abs_l = np.mean(np.abs(act_leg), axis=2)                    # (B, 4)
        # Signed underreach: r_q * a > 0 whenever a weak actuator falls short of its commanded target!
        ur_num_l = np.mean(rq_leg * act_leg, axis=2)                    # (B, 4)
        ur_den_l = np.mean(act_leg * act_leg, axis=2)                   # (B, 4)
        sag_l = 0.5 * (rq_leg[:, :, 1] - rq_leg[:, :, 2])               # (B, 4)
        qd_rms_l = np.sqrt(np.mean(qd_leg ** 2, axis=2) + 1e-6)         # (B, 4)

        a_gait = np.float32(0.04)  # tau ~ 0.50 s (~1 full gait cycle, cancels stride oscillation!)
        a_slow = np.float32(0.03)  # tau ~ 0.67 s
        self.ema_rq_abs = (1.0 - a_gait) * self.ema_rq_abs + a_gait * rq_abs_l
        self.ema_act_abs = (1.0 - a_gait) * self.ema_act_abs + a_gait * act_abs_l
        self.ema_ur_num = (1.0 - a_gait) * self.ema_ur_num + a_gait * ur_num_l
        self.ema_ur_den = (1.0 - a_gait) * self.ema_ur_den + a_gait * ur_den_l
        self.ema_sag = (1.0 - a_gait) * self.ema_sag + a_gait * sag_l
        self.ema_qd_rms = (1.0 - a_gait) * self.ema_qd_rms + a_gait * qd_rms_l

        # Direct physical stiffness-deficit & signed-underreach ratios
        stiff_ratio = np.clip(self.ema_rq_abs / (self.ema_act_abs + 0.25) - 0.35, -1.0, 2.5)
        stiff_rel = stiff_ratio - np.median(stiff_ratio, axis=1, keepdims=True)
        underreach = np.clip(self.ema_ur_num / (self.ema_ur_den + 0.08) - 0.20, -1.0, 2.5)
        underreach_rel = underreach - np.median(underreach, axis=1, keepdims=True)

        # 3. Body velocity, heading drift, and ice slip-cone ratios
        vel_err = np.stack([
            linvel[:, 0] - cmd[:, 0],
            linvel[:, 1] - cmd[:, 1],
            gyro[:, 2] - cmd[:, 2],
        ], axis=1)
        vel_err = np.clip(vel_err, -2.5, 2.5)
        self.ema_vel_err = (1.0 - a_slow) * self.ema_vel_err + a_slow * vel_err

        planar_err = np.sqrt((linvel[:, 0] - cmd[:, 0]) ** 2 + (linvel[:, 1] - cmd[:, 1]) ** 2 + 1e-6)[:, None]
        cmd_xy = np.sqrt(cmd[:, 0] ** 2 + cmd[:, 1] ** 2 + 1e-6)[:, None]
        w_err = np.abs(gyro[:, 2] - cmd[:, 2])[:, None]
        cw_abs = np.abs(cmd[:, 2])[:, None]
        self.ema_v_abs = (1.0 - a_slow) * self.ema_v_abs + a_slow * planar_err
        self.ema_c_abs = (1.0 - a_slow) * self.ema_c_abs + a_slow * cmd_xy
        self.ema_w_abs = (1.0 - a_slow) * self.ema_w_abs + a_slow * w_err
        self.ema_cw_abs = (1.0 - a_slow) * self.ema_cw_abs + a_slow * cw_abs

        slip_v_ratio = np.clip(self.ema_v_abs / (self.ema_c_abs + 0.25) - 0.20, -0.5, 2.5)
        slip_w_ratio = np.clip(self.ema_w_abs / (self.ema_cw_abs + 0.30) - 0.15, -0.5, 2.5)
        qd_mean = np.mean(qd_rms_l, axis=1, keepdims=True)
        slip_inst = np.clip(planar_err * qd_mean * 0.25, 0.0, 3.0)
        self.ema_slip = (1.0 - a_slow) * self.ema_slip + a_slow * slip_inst

        grav_err = np.stack([grav[:, 0], grav[:, 1], grav[:, 2] + 1.0], axis=1)
        self.step_cnt += 1

        # 32-dim orthogonal predictive-coding reafference vector:
        reaff = np.concatenate([
            r_q * 0.4,                        # [0:12]  instantaneous per-joint PD residual
            stiff_ratio,                      # [12:16] gait-smoothed per-leg stiffness deficit
            stiff_rel * 1.5,                  # [16:20] cross-leg stiffness contrast
            underreach,                       # [20:24] gait-smoothed signed underreach (1 - g_l)!
            underreach_rel * 1.5,             # [24:28] cross-leg signed underreach contrast!
            self.ema_vel_err[:, 2:3],         # [28:29] sustained yaw-rate heading drift
            slip_v_ratio,                     # [29:30] ice planar slip ratio!
            slip_w_ratio,                     # [30:31] ice yaw slip ratio!
            np.clip(self.ema_slip + 0.3 * np.mean(self.ema_sag, axis=1, keepdims=True)
                    + 0.5 * np.abs(grav_err[:, 0:1]), -2.0, 3.0),  # [31:32] slip + sag/pitch load cue
        ], axis=1).astype(np.float32)

        q_rms_l = np.sqrt(np.mean(q_act.reshape(B, 4, 3) ** 2, axis=2) + 1e-6)
        raw = np.concatenate([
            linvel, gyro * 0.5, grav, cmd, q_rms_l,
            np.mean(qd_rms_l, axis=1, keepdims=True) * 0.2,
            np.mean(act_abs_l, axis=1, keepdims=True),
        ], axis=1).astype(np.float32)
        return reaff, raw


def extract_batch_reafference(obs_seq: np.ndarray, first_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Offline extraction on step-major (S, E, 48) rollouts matching online step() bit-for-bit."""
    S, E, _ = obs_seq.shape
    ext = LocoReafferenceExtractor(E)
    reaff = np.empty((S, E, L_REAFF_DIM), dtype=np.float32)
    raw = np.empty((S, E, L_RAW_DIM), dtype=np.float32)
    for t in range(S):
        if t > 0 and np.any(first_seq[t]):
            ext.reset(E, mask=first_seq[t].astype(bool))
        reaff[t], raw[t] = ext.step(obs_seq[t])
    return reaff, raw


# ====================================================================== 2. Physics-Anchored Pathway A
def physics_compensate_action(a_nom: np.ndarray, obs: np.ndarray, e_hat: np.ndarray,
                              phys_scale: float = 0.85, clip_d: float = 1.2,
                              weak_deadzone: float = 0.14, ice_deadzone: float = 0.30,
                              ice_damp: float = 0.35) -> np.ndarray:
    """Pathway A: Physics-anchored 1st-order torque restoration + slip-cone damping.

    Exact zero-preservation: when e_hat[:4] < weak_deadzone and e_hat[4] < ice_deadzone,
    returns a_nom UNCHANGED (bit-identical to Frozen walker!).
    a_nom: (B, 12), obs: (B, 48), e_hat: (B, 6).
    """
    a_out = np.asarray(a_nom, dtype=np.float64).copy()
    o = np.asarray(obs, dtype=np.float64)
    eh = np.asarray(e_hat, dtype=np.float64)
    if a_out.ndim == 1:
        a_out = a_out[None, :]
        o = o[None, :]
        eh = eh[None, :]

    # A1. Per-leg actuator-deficit torque restoration
    w_leg = np.where(eh[:, :4] >= weak_deadzone, np.clip(eh[:, :4], 0.0, 0.72), 0.0)  # (B, 4)
    if np.any(w_leg > 0.0):
        g_leg = np.clip(1.0 - w_leg, 0.28, 1.0)                 # (B, 4)
        mult = phys_scale * (1.0 / g_leg - 1.0)                 # (B, 4)
        mult_j = np.repeat(mult, 3, axis=1)                     # (B, 12)
        q_act = o[:, 9:21][:, ACT2OBS]
        qd_act = o[:, 21:33][:, ACT2OBS]
        err_act = a_out - (q_act / ACTION_SCALE) - (KD_NOM / (KP_NOM * ACTION_SCALE)) * qd_act
        da = np.clip(mult_j * err_act, -clip_d, clip_d)
        a_out = a_out + da

    # A2. Ice / low-friction slip-cone damping: damp high-frequency swing/hip overshoot on ice
    ice_lvl = np.where(eh[:, 4] >= ice_deadzone,
                       np.clip((eh[:, 4] - ice_deadzone) / (1.0 - ice_deadzone), 0.0, 1.0), 0.0)
    if np.any(ice_lvl > 0.0):
        # Smoothly attenuate action magnitude toward neutral stance & stabilize hip abduction
        damp = 1.0 - ice_damp * ice_lvl[:, None]
        a_out = a_out * damp

    return np.clip(a_out, -2.5, 2.5)


# ====================================================================== 3. Stage 1: Frozen-Synapse PopSAN Manifold
class LocoPrivEncoder(nn.Module):
    """Bias-free privileged encoder e_body (6,) -> z* (d,). Exact E(0) == 0."""

    def __init__(self, in_dim: int = E_BODY_DIM, hidden: int = 32, latent_dim: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, latent_dim, bias=False)

    def forward(self, e_body: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc2(torch.tanh(self.fc1(e_body))))


class ThresholdManifoldPopSAN(nn.Module):
    """Wraps a 100% FROZEN PopSpikingActorNet and modulates ONLY neuron thresholds/gains + readout via z.

    All ~110,000 synaptic weights of PopSAN remain 100% frozen (0 online weight writes).
    Exact zero-preservation: when z == 0, every modulation term is strictly 0 => BIT-IDENTICAL to Frozen.
    """

    def __init__(self, ckpt_path: str | Path, latent_dim: int = 8,
                 th_max: float = 0.35, g_max: float = 0.35, dec_max: float = 0.6):
        super().__init__()
        ck = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
        sd = ck["state_dict"]
        n_in = int(sd["mu"].shape[0])
        in_pop = int(sd["mu"].shape[1])
        n_act, out_pop = int(sd["dec_w"].shape[0]), int(sd["dec_w"].shape[1])
        # Infer hidden layer sizes from fc.*.weight
        h_sizes = []
        k = 0
        while f"fc.{k}.weight" in sd:
            h_sizes.append(int(sd[f"fc.{k}.weight"].shape[0]))
            k += 1
        # Last fc maps to n_act * out_pop
        hidden = tuple(h_sizes[:-1])
        self.T = int(ck["T"])
        self.carry = bool(ck["carry"])
        self.obs_mean = np.asarray(ck["obs_mean"], dtype=np.float32)
        self.obs_std = np.asarray(ck["obs_std"], dtype=np.float32)

        self.net = PopSpikingActorNet(
            n_in, n_act, hidden=hidden, in_pop=in_pop, out_pop=out_pop,
            T=self.T, decoder_tanh=False,
        )
        self.net.load_state_dict(sd)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.eval()

        self.latent_dim = int(latent_dim)
        self.th_max = float(th_max)
        self.g_max = float(g_max)
        self.dec_max = float(dec_max)
        self.n_layers = len(self.net.fc)
        self.layer_dims = h_sizes

        # Bias-free low-rank manifold projections (strictly 0 when z == 0!)
        self.u_th = nn.ModuleList([nn.Linear(latent_dim, h, bias=False) for h in h_sizes])
        self.u_g = nn.ModuleList([nn.Linear(latent_dim, h, bias=False) for h in h_sizes])
        self.u_dec = nn.Linear(latent_dim, n_act, bias=False)
        for m in [*self.u_th, *self.u_g, self.u_dec]:
            nn.init.normal_(m.weight, std=0.03)

    def quantize_manifold_int8_(self) -> None:
        with torch.no_grad():
            for m in [*self.u_th, *self.u_g, self.u_dec]:
                m.weight.copy_(_quant_sym_int8(m.weight))

    def step_norm(self, x_norm: torch.Tensor, state: dict | None,
                  z: torch.Tensor | None = None):
        """One 50 Hz control step on normalized obs x_norm (B, 48). Exact parity with PopSpikingActorNet.step."""
        net = self.net
        B = x_norm.shape[0]
        if state is None or not self.carry:
            z0 = lambda m: x_norm.new_zeros((B, m))
            state = {
                "v_enc": z0(net.obs_dim * net.in_pop),
                "cur": [z0(fc.out_features) for fc in net.fc],
                "volt": [z0(fc.out_features) for fc in net.fc],
                "spk": [z0(fc.out_features) for fc in net.fc],
            }
        if z is None:
            dths = None
            gains = None
            da_dec = None
        else:
            dths = [self.th_max * torch.tanh(u(z)) for u in self.u_th]
            gains = [1.0 + self.g_max * torch.tanh(u(z)) for u in self.u_g]
            da_dec = self.dec_max * torch.tanh(self.u_dec(z))

        sigma = F.softplus(net._raw_sigma) + 1e-3
        ae = torch.exp(-0.5 * ((x_norm.unsqueeze(-1) - net.mu.unsqueeze(0)) / sigma.unsqueeze(0)) ** 2).reshape(B, -1)

        v_enc = state["v_enc"]
        cur = list(state["cur"])
        volt = list(state["volt"])
        spk = list(state["spk"])
        out_sum = x_norm.new_zeros((B, net.fc[-1].out_features))
        thr_enc = 1.0 - 0.01

        for _ in range(self.T):
            v_enc = v_enc + ae
            e_spk = encoder_spike(v_enc - thr_enc)
            v_enc = v_enc - e_spk * thr_enc
            xk = e_spk
            for k, fc in enumerate(net.fc):
                inp = fc(xk) + net.bias[k]
                if gains is not None:
                    inp = inp * gains[k]
                cur[k] = net.d_c * cur[k] + inp
                volt[k] = net.d_v * volt[k] * (1.0 - spk[k]) + cur[k]
                thr = net.v_th if dths is None else (net.v_th + dths[k])
                s = rect_spike(volt[k] - thr, net.surrogate_window)
                spk[k] = s
                xk = s
            out_sum = out_sum + xk

        fr = (out_sum / float(self.T)).reshape(B, net.act_dim, net.out_pop)
        act = (fr * net.dec_w.unsqueeze(0)).sum(-1) + net.dec_b
        if da_dec is not None:
            act = act + da_dec
        new_state = {"v_enc": v_enc, "cur": cur, "volt": volt, "spk": spk}
        return act, new_state

    def manifold_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ====================================================================== 4. Stage 2: Online Neuromorphic Adapters
class LocoReSRMA(nn.Module):
    """Dual-Bank Heterogeneous Bipolar ON/OFF Spiking RMA for 50 Hz Locomotion (0 online weight writes).

    96 spiking neurons:
      - Fast Reflex LIF bank (32 neurons, tau in [0.04, 0.20] s): snaps onto mid-stride leg injury in <0.3 s!
      - Slow Integration ALIF bank (64 neurons, tau in [0.25, 2.5] s): smooths gait-cycle oscillations & ice slip.
    Bias-free bipolar ON/OFF spikes s in {-1, 0, +1} -> exact 0 at nominal & multiplier-free on FPGA!
    Optional FPGA-exact INT8 weights + Q8.16 (24-bit) state quantization (`quantize_int8_()`).
    """

    def __init__(self, in_dim: int = L_REAFF_DIM, hidden: int = 96, latent_dim: int = 8,
                 e_dim: int = E_BODY_DIM):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.latent_dim = int(latent_dim)
        self.e_dim = int(e_dim)
        self.n_fast = self.hidden // 3
        self.n_slow = self.hidden - self.n_fast
        self.q24_state = False

        self.fc_in = nn.Linear(in_dim, hidden, bias=False)
        self.fc_rec = nn.Linear(hidden, hidden, bias=False)
        self.fc_z = nn.Linear(hidden, latent_dim, bias=False)
        self.fc_e = nn.Linear(hidden, e_dim, bias=False)

        taus = np.concatenate([
            np.geomspace(0.04, 0.20, self.n_fast),
            np.geomspace(0.25, 2.50, self.n_slow),
        ]).astype(np.float32)
        self.register_buffer("beta", torch.from_numpy(np.exp(-DT_LOCO / taus).astype(np.float32)))
        self.register_buffer("rho", torch.from_numpy(np.concatenate([
            np.full(self.n_fast, 0.85, np.float32), np.full(self.n_slow, 0.96, np.float32)
        ])))
        self.register_buffer("beta_adapt", torch.from_numpy(np.concatenate([
            np.full(self.n_fast, 0.05, np.float32), np.full(self.n_slow, 0.15, np.float32)
        ])))
        self.register_buffer("v_th", torch.from_numpy(np.concatenate([
            np.full(self.n_fast, 0.35, np.float32), np.full(self.n_slow, 0.45, np.float32)
        ])))

        # Per-channel learnable receptor decays in [0.40, 0.98] (50 Hz: 0.90 -> 0.2s, 0.96 -> 0.5s)
        self.raw_beta_e = nn.Parameter(torch.full((e_dim,), 1.5, dtype=torch.float32))
        self.raw_beta_z = nn.Parameter(torch.full((latent_dim,), 1.5, dtype=torch.float32))

        nn.init.orthogonal_(self.fc_rec.weight, gain=0.45)
        nn.init.xavier_uniform_(self.fc_in.weight, gain=0.9)
        nn.init.normal_(self.fc_z.weight, std=0.05)
        nn.init.normal_(self.fc_e.weight, std=0.05)

    def quantize_int8_(self) -> None:
        with torch.no_grad():
            for m in (self.fc_in, self.fc_rec, self.fc_z, self.fc_e):
                m.weight.copy_(_quant_sym_int8(m.weight))
        self.q24_state = True

    def _out_betas(self):
        be = 0.40 + 0.58 * torch.sigmoid(self.raw_beta_e)
        bz = 0.40 + 0.58 * torch.sigmoid(self.raw_beta_z)
        return be, bz

    def init_state(self, batch: int, device=None, dtype=torch.float32):
        z = lambda d: torch.zeros(batch, d, device=device, dtype=dtype)
        return (z(self.hidden), z(self.hidden), z(self.hidden), z(self.latent_dim), z(self.e_dim))

    def step(self, x: torch.Tensor, state):
        mem, a, prev_spk, out_z, out_e = state
        inp = self.fc_in(x) + self.fc_rec(prev_spk)
        mem = self.beta * mem + inp
        thr = self.v_th + self.beta_adapt * a
        spk = _bipolar_spike(mem, thr)
        mem = mem - spk * thr
        a = self.rho * a + torch.abs(spk)
        be, bz = self._out_betas()
        out_z = bz * out_z + (1.0 - bz) * self.fc_z(spk)
        out_e = be * out_e + (1.0 - be) * self.fc_e(spk)
        if self.q24_state:
            mem, a, out_z, out_e = _q24(mem), _q24(a), _q24(out_z), _q24(out_e)
        z = torch.tanh(out_z)
        e = F.relu(out_e)  # physical weakness / ice / payload are strictly >= 0
        return z, e, spk, (mem, a, spk, out_z, out_e)

    def forward_seq(self, x_seq: torch.Tensor, first_seq: torch.Tensor | None = None):
        """x_seq: (B, L, F), optional first_seq: (B, L) bool/float reset mask."""
        B, L, _ = x_seq.shape
        st = self.init_state(B, x_seq.device, x_seq.dtype)
        zs, es, spks = [], [], []
        for t in range(L):
            if first_seq is not None and t > 0:
                keep = (1.0 - first_seq[:, t]).unsqueeze(-1)
                st = tuple(s * keep for s in st)
            z, e, spk, st = self.step(x_seq[:, t], st)
            zs.append(z); es.append(e); spks.append(spk)
        return torch.stack(zs, 1), torch.stack(es, 1), torch.stack(spks, 1)


class LocoReSMA(nn.Module):
    """Decoupled Dual-Bank 3-Factor Spiking SMA for 50 Hz Locomotion (896 plastic synapses).

    Upgraded Schmidgall & Hays (2023) differentiable local three-factor plasticity:
      - Bias-free bipolar ON/OFF presynaptic ALIF layer (H=64)
      - Two orthogonal plastic synapse banks updated online every 20 ms:
          * W_z (64 x 8 = 512 plastic synapses) -> PopSAN threshold manifold z_t
          * W_e (64 x 6 = 384 plastic synapses) -> physical leg/ice/payload extrinsics e_t
      - Total = 896 plastic synapses (exact zero at t=0, zero entanglement between z and e!).
    """

    def __init__(self, in_dim: int = L_REAFF_DIM, hidden: int = 64, latent_dim: int = 8,
                 e_dim: int = E_BODY_DIM, w_max: float = 2.0):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.latent_dim = int(latent_dim)
        self.e_dim = int(e_dim)
        self.w_max = float(w_max)
        self.n_plastic = hidden * (latent_dim + e_dim)  # 896

        self.fc_in = nn.Linear(in_dim, hidden, bias=False)
        self.mod_z1 = nn.Linear(in_dim, 32, bias=False)
        self.mod_z2 = nn.Linear(32, latent_dim, bias=False)
        self.mod_e1 = nn.Linear(in_dim, 32, bias=False)
        self.mod_e2 = nn.Linear(32, e_dim, bias=False)

        C_tot = latent_dim + e_dim
        self.raw_eta = nn.Parameter(torch.full((C_tot,), -2.2))
        self.raw_lam = nn.Parameter(torch.full((C_tot,), -3.2))
        self.raw_gamma = nn.Parameter(torch.full((hidden,), 1.4))
        self.coef_A = nn.Parameter(torch.ones(C_tot))
        self.coef_B = nn.Parameter(torch.full((C_tot,), 0.15))
        self.coef_C = nn.Parameter(torch.zeros(C_tot))
        self.scale_z = nn.Parameter(torch.tensor(1.0))
        self.scale_e = nn.Parameter(torch.tensor(1.5))

        taus = np.geomspace(0.06, 1.2, hidden).astype(np.float32)
        self.register_buffer("beta_mem", torch.from_numpy(np.exp(-DT_LOCO / taus).astype(np.float32)))
        self.rho = 0.94
        self.beta_adapt = 0.15
        self.v_th = 0.35

    def init_state(self, batch: int, device=None, dtype=torch.float32):
        z = lambda *s: torch.zeros(batch, *s, device=device, dtype=dtype)
        return (z(self.hidden), z(self.hidden), z(self.hidden),
                z(self.hidden, self.latent_dim), z(self.hidden, self.e_dim),
                z(self.latent_dim), z(self.e_dim))

    def step(self, x: torch.Tensor, state):
        mem, a, e_pre, Wz, We, z_prev, e_prev = state
        mem = self.beta_mem * mem + self.fc_in(x)
        thr = self.v_th + self.beta_adapt * a
        spk = _bipolar_spike(mem, thr)
        mem = mem - spk * thr
        a = self.rho * a + torch.abs(spk)

        gamma = torch.sigmoid(self.raw_gamma).unsqueeze(0)
        e_pre = gamma * e_pre + spk

        mz = torch.tanh(self.mod_z2(torch.tanh(self.mod_z1(x))))
        me = torch.tanh(self.mod_e2(torch.tanh(self.mod_e1(x))))

        eta = 0.25 * torch.sigmoid(self.raw_eta)
        lam = 0.20 * torch.sigmoid(self.raw_lam)
        d = self.latent_dim

        dWz = (self.coef_A[:d].view(1, 1, -1) * e_pre.unsqueeze(2) * mz.unsqueeze(1)
               + self.coef_B[:d].view(1, 1, -1) * spk.unsqueeze(2) * mz.unsqueeze(1)
               + self.coef_C[:d].view(1, 1, -1) * spk.unsqueeze(2) * z_prev.unsqueeze(1))
        Wz = torch.clamp((1.0 - lam[:d].view(1, 1, -1)) * Wz + eta[:d].view(1, 1, -1) * dWz,
                         -self.w_max, self.w_max)

        dWe = (self.coef_A[d:].view(1, 1, -1) * e_pre.unsqueeze(2) * me.unsqueeze(1)
               + self.coef_B[d:].view(1, 1, -1) * spk.unsqueeze(2) * me.unsqueeze(1)
               + self.coef_C[d:].view(1, 1, -1) * spk.unsqueeze(2) * e_prev.unsqueeze(1))
        We = torch.clamp((1.0 - lam[d:].view(1, 1, -1)) * We + eta[d:].view(1, 1, -1) * dWe,
                         -self.w_max, self.w_max)

        hz = torch.bmm(e_pre.unsqueeze(1), Wz).squeeze(1) / math.sqrt(self.hidden)
        he = torch.bmm(e_pre.unsqueeze(1), We).squeeze(1) / math.sqrt(self.hidden)
        z = torch.tanh(self.scale_z * hz)
        e = self.scale_e * he  # linear readout prevents dying-ReLU while keeping exact e(0)==0
        return z, e, spk, (mem, a, e_pre, Wz, We, z, e)

    def forward_seq(self, x_seq: torch.Tensor, first_seq: torch.Tensor | None = None):
        B, L, _ = x_seq.shape
        st = self.init_state(B, x_seq.device, x_seq.dtype)
        zs, es, spks = [], [], []
        for t in range(L):
            if first_seq is not None and t > 0:
                keep2 = (1.0 - first_seq[:, t]).unsqueeze(-1)
                keep3 = keep2.unsqueeze(-1)
                st = (st[0] * keep2, st[1] * keep2, st[2] * keep2,
                      st[3] * keep3, st[4] * keep3, st[5] * keep2, st[6] * keep2)
            z, e, spk, st = self.step(x_seq[:, t], st)
            zs.append(z); es.append(e); spks.append(spk)
        return torch.stack(zs, 1), torch.stack(es, 1), torch.stack(spks, 1)


class LocoCNNRMA(nn.Module):
    """Classic non-spiking 1D-CNN RMA baseline (Kumar et al. 2021) over a 25-step (0.5 s) window."""

    def __init__(self, in_dim: int = L_REAFF_DIM, latent_dim: int = 8,
                 e_dim: int = E_BODY_DIM, win: int = 25):
        super().__init__()
        self.in_dim = int(in_dim)
        self.latent_dim = int(latent_dim)
        self.e_dim = int(e_dim)
        self.win = int(win)
        self.c1 = nn.Conv1d(in_dim, 32, kernel_size=5, stride=1, padding=0)
        self.c2 = nn.Conv1d(32, 32, kernel_size=5, stride=1, padding=0)
        self.c3 = nn.Conv1d(32, 32, kernel_size=5, stride=1, padding=0)
        self.fc_z = nn.Linear(32, latent_dim)
        self.fc_e = nn.Linear(32, e_dim)

    def forward_seq(self, x_seq: torch.Tensor, first_seq: torch.Tensor | None = None):
        h = x_seq.transpose(1, 2)
        h = F.elu(self.c1(F.pad(h, (4, 0))))
        h = F.elu(self.c2(F.pad(h, (4, 0))))
        h = F.elu(self.c3(F.pad(h, (4, 0))))
        h = h.transpose(1, 2)
        z = torch.tanh(self.fc_z(h))
        e = self.fc_e(h)  # linear readout prevents dying-ReLU across all 6 channels
        return z, e, torch.zeros(x_seq.shape[0], x_seq.shape[1], 1, device=x_seq.device)


# ====================================================================== 5. Closed-Loop Batched Deployment Wrapper
class LRTMAWalker:
    """Batched 50 Hz closed-loop deployment wrapper for Go2Batch and Go2NavEnv.

    Conforms to the exact NpPopSAN / TeacherPolicy interface:
      .reset(n, mask=None), .act(obs) -> (B, 12) float64, .on_dead(dead)
    Supports: oracle, res_rma, res_rma_int8, re_sma, cnn_rma, raw_s_rma, and shuffled controls.
    """

    def __init__(self, base_ckpt: str | Path, stage1_ckpt: str | Path,
                 adapter_ckpt: str | Path | None = None, adapter_kind: str = "res_rma",
                 shuffle_reaff: bool = False, quantize_int8: bool = False,
                 phys_scale: float = 0.85, use_manifold: bool = True,
                 z_deadzone: float = 0.25, seed: int = 0,
                 oracle_fn=None, record_traces: bool = False, name: str = "lrtma"):
        self.name = name
        self.adapter_kind = str(adapter_kind)
        self.shuffle_reaff = bool(shuffle_reaff)
        self.quantize_int8 = bool(quantize_int8)
        self.phys_scale = float(phys_scale)
        self.use_manifold = bool(use_manifold)
        self.z_deadzone = float(z_deadzone)
        self.oracle_fn = oracle_fn
        self.record_traces = bool(record_traces)
        self._rng = np.random.default_rng(seed + 4242)

        s1 = torch.load(Path(stage1_ckpt), map_location="cpu", weights_only=False)
        self.tm = ThresholdManifoldPopSAN(
            base_ckpt, latent_dim=int(s1["latent_dim"]),
            th_max=float(s1.get("th_max", 0.35)),
            g_max=float(s1.get("g_max", 0.35)),
            dec_max=float(s1.get("dec_max", 0.60)),
        )
        self.tm.load_state_dict(s1["tm_state_dict"], strict=False)
        self.tm.eval()
        self.priv_enc = LocoPrivEncoder(E_BODY_DIM, int(s1.get("priv_hidden", 32)), int(s1["latent_dim"]))
        self.priv_enc.load_state_dict(s1["priv_state_dict"])
        self.priv_enc.eval()

        self.adapter = None
        self.use_raw = False
        if adapter_kind != "oracle" and adapter_ckpt is not None:
            ad = torch.load(Path(adapter_ckpt), map_location="cpu", weights_only=False)
            self.use_raw = bool(ad.get("use_raw", False))
            in_dim = int(ad["in_dim"])
            ldim = int(ad["latent_dim"])
            if adapter_kind in ("res_rma", "res_rma_int8", "raw_s_rma"):
                self.adapter = LocoReSRMA(in_dim=in_dim, hidden=int(ad["hidden"]), latent_dim=ldim)
            elif adapter_kind == "re_sma":
                self.adapter = LocoReSMA(in_dim=in_dim, hidden=int(ad["hidden"]),
                                         latent_dim=ldim, w_max=float(ad.get("w_max", 2.0)))
            elif adapter_kind == "cnn_rma":
                self.adapter = LocoCNNRMA(in_dim=in_dim, latent_dim=ldim, win=int(ad.get("win", 25)))
            else:
                raise ValueError(f"unknown adapter_kind {adapter_kind!r}")
            self.adapter.load_state_dict(ad["state_dict"])
            self.adapter.eval()

        if self.quantize_int8 or adapter_kind == "res_rma_int8":
            if self.adapter is not None and hasattr(self.adapter, "quantize_int8_"):
                self.adapter.quantize_int8_()
            self.tm.quantize_manifold_int8_()

        self.reaff_ext = LocoReafferenceExtractor(1)
        self.reset(1)

    def reset(self, n: int, mask: np.ndarray | None = None):
        if mask is None or getattr(self, "_n", None) != n:
            self._n = int(n)
            self._alive = np.ones(self._n, dtype=bool)
            self.reaff_ext.reset(self._n)
            self._pop_state = None
            self._ad_state = (self.adapter.init_state(self._n)
                              if (self.adapter is not None and hasattr(self.adapter, "init_state")) else None)
            self._cnn_buf = np.zeros((self._n, 25, L_RAW_DIM if self.use_raw else L_REAFF_DIM), dtype=np.float32)
            self._cnn_len = np.zeros(self._n, dtype=np.int32)
            self._shuf_hist: list[np.ndarray] = []
            self.last_e_hat = np.zeros((self._n, E_BODY_DIM), dtype=np.float32)
            self.last_z = np.zeros((self._n, self.tm.latent_dim), dtype=np.float32)
            self.adapter_spikes_total = 0.0
            self.adapter_slots_total = 0
            self.e_trace: list[np.ndarray] = []
            self.z_trace: list[np.ndarray] = []
            self.spk_trace: list[np.ndarray] = []
        else:
            m = np.asarray(mask, dtype=bool)
            self.reaff_ext.reset(self._n, mask=m)
            keep = torch.from_numpy((~m).astype(np.float32)).unsqueeze(-1)
            if self._pop_state is not None:
                self._pop_state["v_enc"] = self._pop_state["v_enc"] * keep
                for k in ("cur", "volt", "spk"):
                    self._pop_state[k] = [x * keep for x in self._pop_state[k]]
            if self._ad_state is not None:
                new_st = []
                for s in self._ad_state:
                    k_t = keep.unsqueeze(-1) if s.ndim == 3 else keep
                    new_st.append(s * k_t)
                self._ad_state = tuple(new_st)
            self._cnn_buf[m] = 0.0
            self._cnn_len[m] = 0

    def on_dead(self, dead: np.ndarray):
        self._alive = ~np.asarray(dead, dtype=bool)

    def adapter_rate(self) -> float:
        return self.adapter_spikes_total / max(self.adapter_slots_total, 1)

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = np.asarray(obs, dtype=np.float32)
        single = (o.ndim == 1)
        if single:
            o = o[None, :]
        B = o.shape[0]
        if getattr(self, "_n", None) != B:
            self.reset(B)

        with torch.no_grad():
            if self.adapter_kind == "oracle":
                e_np = (np.zeros((B, E_BODY_DIM), dtype=np.float32)
                        if self.oracle_fn is None else np.asarray(self.oracle_fn(B), dtype=np.float32))
                if e_np.ndim == 1:
                    e_np = np.repeat(e_np[None, :], B, axis=0)
                z_t = self.priv_enc(torch.from_numpy(e_np))
                e_t = torch.from_numpy(e_np)
                spk_np = None
            else:
                reaff, raw = self.reaff_ext.step(o)
                feat = raw if self.use_raw else reaff
                if self.shuffle_reaff:
                    self._shuf_hist.append(feat.copy())
                    if len(self._shuf_hist) > 256:
                        self._shuf_hist.pop(0)
                    pick = self._shuf_hist[int(self._rng.integers(len(self._shuf_hist)))]
                    perm = self._rng.permutation(B) if B > 1 else np.array([0])
                    signs = self._rng.choice([-1.0, 1.0], size=pick.shape).astype(np.float32)
                    feat = pick[perm] * signs

                if self.adapter_kind == "cnn_rma":
                    self._cnn_buf[:, :-1, :] = self._cnn_buf[:, 1:, :]
                    self._cnn_buf[:, -1, :] = feat
                    self._cnn_len = np.minimum(self._cnn_len + 1, self.adapter.win)
                    z_s, e_s, _ = self.adapter.forward_seq(torch.from_numpy(self._cnn_buf))
                    z_t, e_t = z_s[:, -1, :], e_s[:, -1, :]
                    spk_np = None
                else:
                    z_t, e_t, spk, self._ad_state = self.adapter.step(
                        torch.from_numpy(feat), self._ad_state
                    )
                    spk_np = spk.numpy()
                    am = self._alive
                    if np.any(am):
                        self.adapter_spikes_total += float(np.abs(spk_np[am]).sum())
                        self.adapter_slots_total += int(spk_np[am].size)

            self.last_e_hat = e_t.numpy().copy()
            self.last_z = z_t.numpy().copy()
            if self.record_traces:
                self.e_trace.append(self.last_e_hat.copy())
                self.z_trace.append(self.last_z.copy())
                if spk_np is not None:
                    self.spk_trace.append(spk_np.copy())

            # Pathway B: Frozen-synapse PopSAN threshold manifold (zero-gated on nominal!)
            z_use = None
            if self.use_manifold:
                zn = torch.norm(z_t, dim=-1, keepdim=True)
                z_gated = torch.where(zn >= self.z_deadzone, z_t, torch.zeros_like(z_t))
                if bool((z_gated != 0.0).any()):
                    z_use = z_gated

            x_norm = torch.from_numpy((o - self.tm.obs_mean) / (self.tm.obs_std + np.float32(0.01)))
            a_nom_t, self._pop_state = self.tm.step_norm(x_norm, self._pop_state, z=z_use)
            a_nom = a_nom_t.numpy().astype(np.float64)

        # Pathway A: Physics-anchored 1st-order torque restoration + slip-cone damping
        a_out = physics_compensate_action(a_nom, o, self.last_e_hat, phys_scale=self.phys_scale)
        return a_out[0] if single else a_out


# ====================================================================== 6. Brainstem Vestibulospinal Wake-on-Impact Spiking Reflex (VSR)
VSR_IN_DIM = 54


def vsr_features(obs: np.ndarray, prev_linvel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute 54-dim vestibular reflex features and instantaneous shock energy s_vest.

    Zero privileged info: uses only standard 48-dim Go2 obs + 1-step linvel register.
    """
    o = np.asarray(obs, dtype=np.float32)
    v = o[:, 0:3]
    w = o[:, 3:6]
    g = o[:, 6:9]
    cmd = o[:, 45:48]
    v_err = np.stack([v[:, 0] - cmd[:, 0], v[:, 1] - cmd[:, 1], w[:, 2] - cmd[:, 2]], axis=-1)
    dv = v - prev_linvel
    feat = np.concatenate([o, v_err, dv], axis=-1).astype(np.float32)

    v_xy_err = np.linalg.norm(v[:, :2] - cmd[:, :2], axis=-1)
    g_xy = np.linalg.norm(g[:, :2], axis=-1)
    w_xy = np.linalg.norm(w[:, :2], axis=-1)
    dv_xy = np.linalg.norm(dv[:, :2], axis=-1)
    s_vest = (1.15 * v_xy_err + 2.80 * g_xy + 0.30 * w_xy + 0.80 * dv_xy).astype(np.float32)
    return feat, s_vest


class VestibularSpikingReflex(nn.Module):
    """Wake-on-Impact Brainstem Vestibulospinal Spiking Reflex (0 online weight writes).

    2-layer bias-free Bipolar ON/OFF Ternary LIF (54 -> 128 -> 128 -> 12, T=2 micro-steps).
    Gated OFF (0 spikes, 0 nJ, exact 0 residual) during calm walking/standing; wakes in
    1 control tick (20 ms) when vestibular shock exceeds threshold, outputting the
    capture-point stepping residual delta_a_vsr on top of the frozen PopSAN walker.
    """

    def __init__(self, in_dim: int = VSR_IN_DIM, hidden: int = 128, out_dim: int = 12, T: int = 2):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.out_dim = int(out_dim)
        self.T = int(T)
        self.fc1 = nn.Linear(in_dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, hidden, bias=False)
        self.fc_out = nn.Linear(hidden, out_dim, bias=False)
        self.beta = 0.5
        self.v_th = 0.35
        self.q24_state = False
        self.register_buffer("x_mean", torch.zeros(in_dim))
        self.register_buffer("x_std", torch.ones(in_dim))

    def quantize_int8_(self):
        with torch.no_grad():
            for m in (self.fc1, self.fc2, self.fc_out):
                m.weight.copy_(_quant_sym_int8(m.weight))
        self.q24_state = True

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xn = (x - self.x_mean) / (self.x_std + 0.05)
        h1_in = self.fc1(xn)
        B = x.shape[0]
        m1 = torch.zeros(B, self.hidden, device=x.device, dtype=x.dtype)
        m2 = torch.zeros(B, self.hidden, device=x.device, dtype=x.dtype)
        out_acc = torch.zeros(B, self.out_dim, device=x.device, dtype=x.dtype)
        spk_acc = torch.zeros(B, 1, device=x.device, dtype=x.dtype)

        for _ in range(self.T):
            m1 = self.beta * m1 + h1_in
            s1 = _bipolar_spike(m1, self.v_th)
            m1 = m1 - s1 * self.v_th
            m2 = self.beta * m2 + self.fc2(s1)
            s2 = _bipolar_spike(m2, self.v_th)
            m2 = m2 - s2 * self.v_th
            if self.q24_state:
                m1, m2 = _q24(m1), _q24(m2)
            out_acc = out_acc + self.fc_out(s2)
            spk_acc = spk_acc + 0.5 * (torch.abs(s1).mean(dim=-1, keepdim=True)
                                       + torch.abs(s2).mean(dim=-1, keepdim=True))
        delta_a = torch.clamp(out_acc / float(self.T), -2.0, 2.0)
        rate = spk_acc / float(self.T)
        return delta_a, rate


class LRTMAWithVSR:
    """Composes any base walker (Frozen PopSAN or LRTMAWalker) with VestibularSpikingReflex.

    Features:
      - Zero overhead & bit-exact parity during calm walking (g_imp == 0.0).
      - Impulse-ice disambiguation: suppresses spurious ice_damp during sudden external kicks.
      - Supports Float and FPGA-exact INT8 + Q8.16 modes.
    """

    def __init__(self, base_walker, vsr_ckpt: str | Path, quantize_int8: bool = False,
                 th_lo: float = 0.65, th_hi: float = 1.05, hold_decay: float = 0.88,
                 vsr_scale: float = 1.0):
        self.base = base_walker
        self.th_lo = float(th_lo)
        self.th_hi = float(th_hi)
        self.hold_decay = float(hold_decay)
        self.vsr_scale = float(vsr_scale)

        ck = torch.load(Path(vsr_ckpt), map_location="cpu", weights_only=False)
        self.vsr = VestibularSpikingReflex(
            in_dim=int(ck.get("in_dim", VSR_IN_DIM)),
            hidden=int(ck.get("hidden", 128)),
            out_dim=12, T=int(ck.get("T", 2)),
        )
        self.vsr.load_state_dict(ck["state_dict"])
        self.vsr.eval()
        if quantize_int8:
            self.vsr.quantize_int8_()
        self.reset(1)

    @property
    def last_e_hat(self):
        return getattr(self.base, "last_e_hat", np.zeros((self._n, E_BODY_DIM), dtype=np.float32))

    def reset(self, n: int, mask: np.ndarray | None = None):
        self.base.reset(n, mask=mask)
        if mask is None or getattr(self, "_n", None) != n:
            self._n = int(n)
            self._alive = np.ones(self._n, dtype=bool)
            self._prev_v = np.zeros((self._n, 3), dtype=np.float32)
            self._has_prev = np.zeros(self._n, dtype=bool)
            self._s_hold = np.zeros(self._n, dtype=np.float32)
            self.last_g_imp = np.zeros(self._n, dtype=np.float32)
            self.vsr_active_steps = 0
            self.vsr_total_steps = 0
            self.vsr_spike_sum = 0.0
        else:
            m = np.asarray(mask, dtype=bool)
            self._prev_v[m] = 0.0
            self._has_prev[m] = False
            self._s_hold[m] = 0.0
            self.last_g_imp[m] = 0.0

    def on_dead(self, dead: np.ndarray):
        self._alive = ~np.asarray(dead, dtype=bool)
        if hasattr(self.base, "on_dead"):
            self.base.on_dead(dead)

    def vsr_duty_cycle(self) -> float:
        return self.vsr_active_steps / max(self.vsr_total_steps, 1)

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = np.asarray(obs, dtype=np.float32)
        single = (o.ndim == 1)
        if single:
            o = o[None, :]
        B = o.shape[0]
        if getattr(self, "_n", None) != B:
            self.reset(B)

        v = o[:, 0:3]
        prev_v = np.where(self._has_prev[:, None], self._prev_v, v)
        feat, s_vest = vsr_features(o, prev_v)
        self._prev_v[:] = v
        self._has_prev[:] = True

        self._s_hold = np.maximum(s_vest, self.hold_decay * self._s_hold)
        g_imp = np.clip((self._s_hold - self.th_lo) / max(self.th_hi - self.th_lo, 1e-4), 0.0, 1.0)
        self.last_g_imp = g_imp.copy()

        # Run base walker (with impulse-ice disambiguation if LRTMAWalker)
        if isinstance(self.base, LRTMAWalker):
            a_base = self.base.act(o)
            # Undo spurious ice_damp if sudden external impulse is active on a healthy/non-ice surface
            if np.any(g_imp > 0.15):
                e_clean = self.base.last_e_hat.copy()
                e_clean[:, 4] *= (1.0 - g_imp)
                # Re-apply physics_compensate cleanly using base's exact a_nom is unnecessary when e_ice < 0.30,
                # only recompute if e_ice exceeded ice_deadzone=0.30 during impact
                ice_hit = (self.base.last_e_hat[:, 4] > 0.30) & (g_imp > 0.15)
                if np.any(ice_hit):
                    e_old_ice = np.clip(self.base.last_e_hat[ice_hit, 4] - 0.30, 0.0, 0.8)
                    e_new_ice = np.clip(e_clean[ice_hit, 4] - 0.30, 0.0, 0.8)
                    old_scale = np.clip(1.0 - 0.35 * e_old_ice, 0.65, 1.0)[:, None]
                    new_scale = np.clip(1.0 - 0.35 * e_new_ice, 0.65, 1.0)[:, None]
                    a_base[ice_hit] = a_base[ice_hit] * (new_scale / old_scale)
        else:
            a_base = self.base.act(o)

        # Event-triggered VSR evaluation: compute ONLY on envs where g_imp > 0!
        active = g_imp > 0.0
        am = self._alive
        if np.any(am):
            self.vsr_total_steps += int(am.sum())
            self.vsr_active_steps += int((active & am).sum())
        if np.any(active):
            with torch.no_grad():
                da, rate = self.vsr(torch.from_numpy(feat[active]))
                da_np = da.numpy().astype(np.float64)
                if np.any(active & am):
                    self.vsr_spike_sum += float(rate.numpy().sum())
            a_base = a_base.copy()
            a_base[active] += (self.vsr_scale * g_imp[active, None]) * da_np

        return a_base[0] if single else a_base

