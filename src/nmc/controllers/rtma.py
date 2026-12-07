"""RTMA — Reafferent Threshold-Manifold Adaptation (Track 3: Spiking RMA & SMA).

ADDITIVE module: touches zero existing source files.

Core idea & unified theory:
  1. Frozen-Synapse Threshold-Manifold Conditioning (ThresholdManifoldSNNv2):
     All 317,952 synaptic weights of SNN v2 stay 100% FROZEN (zero write wear on memristors,
     zero synaptic plasticity BRAM on FPGA). A low-dimensional extrinsic latent z_t in R^d
     (d = 8) modulates ONLY the neuron operating point:
       - additive threshold offsets  dth_l = th_max * tanh(U_th_l @ z_t)
       - optional dendritic/shunting gain  g_l = 1 + g_max * tanh(U_g_l @ z_t)
       - readout membrane bias  db_o = U_bo @ z_t
     Exact zero-preservation: z_t == 0 => bit-identical to Frozen SNN v2.
  2. Predictive-Coding Reafference Frontend (ReafferenceExtractor):
     Computes onboard-only prediction residuals (efference copy minus sensory consequence):
       - proprioceptive (v - v_hat, w - w_hat) -> detects steer_bias, torque/leg asymmetry
       - multi-timescale leaky command traces & residuals -> O(1)-memory cmd_latency detector
       - ego-motion-compensated LiDAR warp residual Fourier projections -> detects lidar_yaw
     On a healthy nominal robot the residual norm is ~0 ("wake-on-shift" sparsity).
  3. Three competing online neuromorphic latent estimators (Stage 2, zero privileged info):
       - ReSRMA : Multi-timescale recurrent ALIF spiking encoder (ZERO online weight writes)
       - ReSMA  : Differentiable-plasticity three-factor Synaptic Motor Adaptation
                  (512 plastic synapses updated online via meta-learned 3-factor rule,
                  Schmidgall & Hays 2023 upgraded with reafference + surrogate BPTT)
       - CNNRMA : Classic non-spiking 1D-CNN RMA baseline over a 25-step sliding window
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nmc.controllers.snn_v2 import SNNv2Controller, load_snn_v2
from nmc.encoding.lidar_events import ANG, DT, N_LIDAR, warp_predict

# Nominal steady-state (v, omega) per discrete action: 0=fwd, 1=left, 2=right, 3=brake
V_NOM = np.array([0.48, 0.25, 0.25, 0.0], dtype=np.float32)
W_NOM = np.array([0.0, 0.90, -0.90, 0.0], dtype=np.float32)
TRACE_LAMS = np.array([0.75, 0.90, 0.96, 0.98], dtype=np.float32)  # tau ~ 0.16, 0.40, 1.0, 2.0 s
LAT_TAPS = (5, 10, 15, 20, 25)                                      # temporal delay hypotheses (0.2..1.0 s)
YAW_PSIS = np.deg2rad([-30.0, -15.0, 0.0, 15.0, 30.0]).astype(np.float64)  # spatial rotation hypotheses

# Normalization constants for privileged physical extrinsics e_phys = [steer_bias, cmd_latency, lidar_yaw]
PRIV_SCALES = np.array([0.7, 25.0, 30.0], dtype=np.float32)
REAFF_DIM = 24
RAW_DIM = 14  # ablation without predictive-coding reafference: [v, w, a_onehot(4), lidar_8sect(8)]


def unrotate_lidar(obs: np.ndarray, phi_deg: float) -> np.ndarray:
    """Circularly shift the 32-ray LiDAR ring by -phi_deg to undo a mount yaw rotation.

    Exact zero-preservation: when |phi_deg| < 1e-6, returns obs unchanged (bit-identical).
    In Go2NavEnv, ray i looks at yaw + ANG[i] + phi, so true bearing ANG[i] sits at
    shifted index (i - phi_deg / 11.25) mod 32.
    """
    if abs(phi_deg) < 1e-6:
        return obs
    out = np.asarray(obs, dtype=np.float32).copy()
    lidar = out[:N_LIDAR]
    shift = float(phi_deg) / (360.0 / N_LIDAR)
    idx = (np.arange(N_LIDAR, dtype=np.float64) - shift) % N_LIDAR
    i0 = np.floor(idx).astype(np.int64) % N_LIDAR
    i1 = (i0 + 1) % N_LIDAR
    frac = (idx - np.floor(idx)).astype(np.float32)
    out[:N_LIDAR] = (1.0 - frac) * lidar[i0] + frac * lidar[i1]
    return out


def _fast_sigmoid_spike(x: torch.Tensor, slope: float = 25.0) -> torch.Tensor:
    """Heaviside forward, fast-sigmoid surrogate backward (matches ALIFCell)."""
    hard = (x > 0.0).to(x.dtype)
    surr = x / (slope * torch.abs(x) + 1.0)
    return hard + (surr - surr.detach())


def _bipolar_spike(mem: torch.Tensor, thr: torch.Tensor, slope: float = 25.0) -> torch.Tensor:
    """Neuromorphic ON/OFF ternary spike s in {-1, 0, +1}: exact odd symmetry & 0 at nominal."""
    return _fast_sigmoid_spike(mem - thr, slope) - _fast_sigmoid_spike(-mem - thr, slope)


def _quant_sym_int8(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor int8 dequantized weight (exact hardware int8 values)."""
    mx = float(w.abs().max().item())
    if mx <= 1e-12:
        return torch.zeros_like(w)
    scale = mx / 127.0
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
    return q * scale


def _q24(x: torch.Tensor, frac_bits: int = 16) -> torch.Tensor:
    """Quantize state tensor to Q8.16 (24-bit signed fixed-point, matching D29/F2 FPGA numerics)."""
    s = float(1 << frac_bits)
    return torch.clamp(torch.round(x * s), -(1 << 23), (1 << 23) - 1) / s


# ====================================================================== 1. Reafference
class ReafferenceExtractor:
    """Online, strictly causal, onboard-only multi-hypothesis predictive-coding reafference sensor.

    Uses ONLY (obs_t, a_{t-1}) — zero privileged info.
    Unified predictive-coding bank across three orthogonal physical shift axes:
      1. Gain/bias residuals      : e_v, e_w, running bias b_hat_v, b_hat_w (steer_bias, body faults)
      2. Temporal delay bank      : de-biased |w_debias - w_hat[t-delta]| - |w_debias - w_hat[t]|
                                    for delta in {5, 10, 15, 20, 25} steps (cmd_latency, 0 crosstalk!)
      3. Spatial rotation bank    : 5-angle ego-motion LiDAR warp residuals err(psi) - err(0)
                                    for psi in {-30, -15, +15, +30} deg (lidar_yaw, 0 crosstalk!)
    Produces `reaff` (24,) float32 and `raw_feat` (14,) float32 (no-reafference ablation).
    """

    def __init__(self, alpha_nom: float = 0.25):
        self.alpha_nom = float(alpha_nom)
        self.reset()

    def reset(self):
        self.prev_obs: np.ndarray | None = None
        self.prev_act: int | None = None
        self.v_hat: float = 0.0
        self.w_hat: float = 0.0
        self.v_bar = np.zeros(len(TRACE_LAMS), dtype=np.float32)
        self.w_bar = np.zeros(len(TRACE_LAMS), dtype=np.float32)
        self.b_hat_v: float = 0.0
        self.b_hat_w: float = 0.0
        self.w_hat_hist = np.zeros(max(LAT_TAPS) + 1, dtype=np.float32)  # 26-scalar shift register
        self.lat_ema = np.zeros(len(LAT_TAPS), dtype=np.float32)
        self.yaw_ema = np.zeros(4, dtype=np.float32)  # contrasts for [-30, -15, +15, +30] vs 0

    def step(self, obs: np.ndarray, prev_act: int | None) -> tuple[np.ndarray, np.ndarray]:
        """Call at decision t BEFORE choosing action a_t. prev_act is a_{t-1} (None at t=0)."""
        o = np.asarray(obs, dtype=np.float32)
        v = float(o[35])
        w = float(o[36])
        near = np.clip(1.0 - o[:N_LIDAR], 0.0, 1.0)

        a_oh = np.zeros(4, dtype=np.float32)
        if prev_act is not None and 0 <= int(prev_act) < 4:
            pa = int(prev_act)
            a_oh[pa] = 1.0
            v_cmd = float(V_NOM[pa])
            w_cmd = float(W_NOM[pa])
            self.v_hat = (1.0 - self.alpha_nom) * self.v_hat + self.alpha_nom * v_cmd
            self.w_hat = (1.0 - self.alpha_nom) * self.w_hat + self.alpha_nom * w_cmd
            self.v_bar = TRACE_LAMS * self.v_bar + (1.0 - TRACE_LAMS) * v_cmd
            self.w_bar = TRACE_LAMS * self.w_bar + (1.0 - TRACE_LAMS) * w_cmd
            e_v = float(np.clip(v - self.v_hat, -2.0, 2.0))
            e_w = float(np.clip(w - self.w_hat, -3.0, 3.0))
            # Running bias estimate (filters out zero-mean latency transients)
            self.b_hat_v = 0.95 * self.b_hat_v + 0.05 * e_v
            self.b_hat_w = 0.95 * self.b_hat_w + 0.05 * e_w
            # Shift 26-scalar efference register (index 0 = newest w_hat)
            self.w_hat_hist[1:] = self.w_hat_hist[:-1]
            self.w_hat_hist[0] = self.w_hat
            # De-biased temporal delay hypothesis contrasts
            w_deb = w - self.b_hat_w
            err0 = abs(w_deb - float(self.w_hat_hist[0]))
            for k, tap in enumerate(LAT_TAPS):
                err_k = abs(w_deb - float(self.w_hat_hist[tap]))
                self.lat_ema[k] = 0.95 * self.lat_ema[k] + 0.05 * (err_k - err0)
        else:
            e_v, e_w, w_deb = 0.0, 0.0, w

        # 5-angle multi-hypothesis ego-motion LiDAR warp predictive coding (zero crosstalk)
        if self.prev_obs is not None:
            near_prev = np.clip(1.0 - self.prev_obs[:N_LIDAR], 0.0, 1.0).astype(np.float64)
            v_mid = 0.5 * (float(self.prev_obs[35]) + v)
            w_mid = 0.5 * (float(self.prev_obs[36]) + w)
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
            else:
                self.yaw_ema *= 0.995

        self.prev_obs = o.copy()
        self.prev_act = prev_act

        reaff = np.concatenate([
            np.array([e_v, e_w, v, w, self.b_hat_v, self.b_hat_w, float(np.clip(w_deb, -3.0, 3.0))], dtype=np.float32),
            np.clip(self.lat_ema * 2.0, -3.0, 3.0).astype(np.float32),       # 5 temporal delay hypotheses
            np.clip(self.yaw_ema, -3.0, 3.0).astype(np.float32),             # 4 spatial yaw hypotheses
            np.array([self.w_bar[0], self.w_bar[2], self.v_bar[0], self.v_bar[2]], dtype=np.float32),
            a_oh,
        ])
        sect = near.reshape(8, 4).mean(axis=1).astype(np.float32)
        raw = np.concatenate([np.array([v, w], dtype=np.float32), a_oh, sect])
        return reaff, raw


def extract_episode_reafference(obs_seq: np.ndarray, act_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Offline twin of ReafferenceExtractor over one episode: obs_seq (L, 37), act_seq (L,) executed."""
    ext = ReafferenceExtractor()
    L = len(obs_seq)
    reaff = np.empty((L, REAFF_DIM), dtype=np.float32)
    raw = np.empty((L, RAW_DIM), dtype=np.float32)
    for t in range(L):
        pa = None if t == 0 else int(act_seq[t - 1])
        reaff[t], raw[t] = ext.step(obs_seq[t], pa)
    return reaff, raw


# ====================================================================== 2. Stage 1: Frozen-Synapse Threshold Manifold
class PrivEncoder(nn.Module):
    """Maps normalized privileged shift vector e_phys (3,) -> latent z* (d,).
    Bias-free so E_priv(0) == 0 EXACTLY (zero-preservation on nominal robot)."""

    def __init__(self, in_dim: int = 3, hidden: int = 32, latent_dim: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, latent_dim, bias=False)

    def forward(self, e_phys: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc2(torch.tanh(self.fc1(e_phys))))


class ThresholdManifoldSNNv2(nn.Module):
    """Wraps a 100% FROZEN SNN v2 LIFNet and modulates ONLY neuron operating points via z in R^d.

    Modes:
      - 'threshold': additive threshold offsets dth_l = th_max * tanh(U_th_l @ z) + readout bias db_o = U_bo @ z
      - 'film'     : 'threshold' + multiplicative dendritic gain g_l = 1 + g_max * tanh(U_g_l @ z)
      - 'film_in'  : 'film' + low-rank input-layer current modulation (for spatial LiDAR shifts)
    Exact zero-preservation: when z == 0, every modulation term is strictly 0 => bit-identical to Frozen SNN v2.
    """

    def __init__(self, ckpt_path: str | Path, latent_dim: int = 8, mode: str = "film",
                 th_max: float = 0.6, g_max: float = 0.5):
        super().__init__()
        if mode not in ("threshold", "film", "film_in"):
            raise ValueError(f"unknown mode {mode!r}")
        self.net, ck = load_snn_v2(ckpt_path)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.T = int(ck["tsteps"])
        self.events_spec = ck.get("events")
        self.latent_dim = int(latent_dim)
        self.mode = mode
        self.th_max = float(th_max)
        self.g_max = float(g_max)
        self.nh = len(self.net.lif)
        h_dims = [self.net.fc[i].out_features for i in range(self.nh)]
        in_dim = self.net.fc[0].in_features
        out_dim = self.net.fc[self.nh].out_features

        # Low-rank threshold basis (bias=False => exact 0 when z == 0)
        self.u_th = nn.ModuleList([nn.Linear(latent_dim, h, bias=False) for h in h_dims])
        self.u_bo = nn.Linear(latent_dim, out_dim, bias=False)
        if mode in ("film", "film_in"):
            self.u_g = nn.ModuleList([nn.Linear(latent_dim, h, bias=False) for h in h_dims])
        else:
            self.u_g = None
        if mode == "film_in":
            # Low-rank bilinear input perturbation: dx = (V_r @ x) * (W_z @ z) projected back -> 0 when z==0
            self.in_rank = 16
            self.in_down = nn.Linear(in_dim, self.in_rank, bias=False)
            self.in_gate = nn.Linear(latent_dim, self.in_rank, bias=False)
            self.in_up = nn.Linear(self.in_rank, h_dims[0], bias=False)
        else:
            self.in_down = self.in_gate = self.in_up = None

        # Small init on manifold modules ONLY (never touch self.net!)
        init_mods = [*self.u_th, self.u_bo]
        if self.u_g is not None:
            init_mods.extend(self.u_g)
        if self.mode == "film_in":
            init_mods.extend([self.in_down, self.in_gate, self.in_up])
        for m in init_mods:
            nn.init.normal_(m.weight, std=0.05)

    def forward_logits(self, x_seq: torch.Tensor, z: torch.Tensor | None = None,
                       return_spikes: bool = False):
        """x_seq: (T, B, F), z: (B, d) or None. Returns logits (B, 4) [, all_spikes]."""
        net = self.net
        T, B, _ = x_seq.shape
        if z is None:
            out_sum, all_spikes = net(x_seq)
            logits = out_sum / float(T)
            return (logits, all_spikes) if return_spikes else logits

        dths = [self.th_max * torch.tanh(u(z)) for u in self.u_th]
        gains = ([1.0 + self.g_max * torch.tanh(u(z)) for u in self.u_g]
                 if self.u_g is not None else None)
        db_o = self.u_bo(z)

        # Optional low-rank input-conditioned layer-1 current (constant across T since x_seq[t] is constant)
        if self.mode == "film_in":
            # Compute once from x_seq[0]
            h_in = self.in_down(x_seq[0]) * torch.tanh(self.in_gate(z))  # (B, in_rank)
            di0 = self.in_up(h_in)                                        # (B, H0)
        else:
            di0 = None

        # Precompute layer-0 frozen current once (matches SNN v2 held layer-1 current optimization!)
        inp0_base = net.fc[0](x_seq[0])
        if di0 is not None:
            inp0_base = inp0_base + di0
        if gains is not None:
            inp0_base = inp0_base * gains[0]

        states = [cell.init_state() for cell in net.lif]
        mem_o = torch.zeros(B, net.out_dim, device=x_seq.device, dtype=x_seq.dtype)
        out_sum = torch.zeros_like(mem_o)
        all_spikes = [] if return_spikes else None

        for t in range(T):
            step_spikes = [] if return_spikes else None
            # Layer 0 (held current)
            cell0 = net.lif[0]
            mem0, a0 = states[0]
            mem0 = cell0.beta * mem0 + inp0_base
            thr0 = (cell0.v_th + dths[0]) + cell0.beta_adapt * a0
            spk0 = cell0.spike_grad(mem0 - thr0)
            mem0 = mem0 - spk0 * thr0
            a0 = cell0.rho * a0 + spk0
            states[0] = (mem0, a0)
            cur = spk0
            if return_spikes:
                step_spikes.append(cur)

            # Layer 1..nh-1
            for i in range(1, self.nh):
                cell = net.lif[i]
                inp = net.fc[i](cur)
                if gains is not None:
                    inp = inp * gains[i]
                mem, a = states[i]
                mem = cell.beta * mem + inp
                thr = (cell.v_th + dths[i]) + cell.beta_adapt * a
                spk = cell.spike_grad(mem - thr)
                mem = mem - spk * thr
                a = cell.rho * a + spk
                states[i] = (mem, a)
                cur = spk
                if return_spikes:
                    step_spikes.append(cur)

            mem_o = net.out_beta * mem_o + net.fc[self.nh](cur) + db_o
            out_sum = out_sum + mem_o
            if return_spikes:
                step_spikes.append(torch.zeros_like(mem_o))
                all_spikes.append(step_spikes)

        logits = out_sum / float(T)
        return (logits, all_spikes) if return_spikes else logits

    def manifold_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ====================================================================== 3. Stage 2: Online Latent Estimators
class ReSRMA(nn.Module):
    """Novel Multi-Timescale Recurrent ALIF Spiking-RMA (ZERO online weight writes).

    Persistent state across decisions (1 tick per 40 ms decision, O(1) memory, no history buffer).
    Log-spaced membrane decays beta_i in [0.75, 0.99] (tau ~ 0.16 s to 4.0 s) let fast neurons
    catch abrupt shifts/reversals while slow neurons integrate noisy optic-flow/gait signals.
    Optional soft deadzone on reafferent errors gives wake-on-shift sparsity on nominal episodes.
    """

    def __init__(self, in_dim: int = REAFF_DIM, hidden: int = 64, latent_dim: int = 8,
                 deadzone: float = 0.0):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.latent_dim = int(latent_dim)
        self.deadzone = float(deadzone)

        self.fc_in = nn.Linear(in_dim, hidden, bias=False)
        self.fc_rec = nn.Linear(hidden, hidden, bias=False)
        self.fc_z = nn.Linear(hidden, latent_dim, bias=False)
        self.fc_e = nn.Linear(hidden, 3, bias=False)  # auxiliary interpretable physical extrinsic head

        # Fixed log-spaced multi-timescale membrane decays tau in [0.16 s, 4.0 s] at dt = 0.04 s
        taus = np.geomspace(0.16, 4.0, hidden).astype(np.float32)
        betas = np.exp(-DT / taus).astype(np.float32)
        self.register_buffer("beta", torch.from_numpy(betas))
        self.rho = 0.98
        self.beta_adapt = 0.5
        self.v_th = 0.5
        self.out_beta = 0.85

        nn.init.orthogonal_(self.fc_rec.weight, gain=0.4)
        nn.init.xavier_uniform_(self.fc_in.weight, gain=0.8)
        nn.init.normal_(self.fc_z.weight, std=0.05)
        nn.init.normal_(self.fc_e.weight, std=0.05)

    def init_state(self, batch: int, device=None, dtype=torch.float32):
        z = lambda d: torch.zeros(batch, d, device=device, dtype=dtype)
        return (z(self.hidden), z(self.hidden), z(self.hidden), z(self.latent_dim), z(3))

    def step(self, x: torch.Tensor, state):
        mem, a, prev_spk, out_z, out_e = state
        if self.deadzone > 0.0:
            x = torch.sign(x) * F.relu(torch.abs(x) - self.deadzone)
        inp = self.fc_in(x) + self.fc_rec(prev_spk)
        mem = self.beta * mem + inp
        thr = self.v_th + self.beta_adapt * a
        spk = _fast_sigmoid_spike(mem - thr)
        mem = mem - spk * thr
        a = self.rho * a + spk
        out_z = self.out_beta * out_z + (1.0 - self.out_beta) * self.fc_z(spk)
        out_e = self.out_beta * out_e + (1.0 - self.out_beta) * self.fc_e(spk)
        z = torch.tanh(out_z)
        return z, out_e, spk, (mem, a, spk, out_z, out_e)

    def forward_seq(self, x_seq: torch.Tensor):
        """x_seq: (B, L, F) -> (z_seq (B, L, d), e_seq (B, L, 3), spk_seq (B, L, H))."""
        B, L, _ = x_seq.shape
        st = self.init_state(B, x_seq.device, x_seq.dtype)
        zs, es, spks = [], [], []
        for t in range(L):
            z, e, spk, st = self.step(x_seq[:, t], st)
            zs.append(z); es.append(e); spks.append(spk)
        return torch.stack(zs, 1), torch.stack(es, 1), torch.stack(spks, 1)


class ReSMA(nn.Module):
    """Upgraded SOTA Synaptic Motor Adaptation (Schmidgall & Hays 2023 + Reafference + Surrogate BPTT).

    A compact spiking sensory layer (H=64 ALIF neurons) projects through ONLY H x d = 512 PLASTIC
    SYNAPSES W_plast_t (initialized at 0 => exact zero-preservation at t=0 / nominal!) updated online
    at every 40 ms decision by a meta-learned local three-factor plasticity rule:
      e_pre_t = gamma_pre * e_pre_{t-1} + s_pre_t
      m_t     = tanh(G_mod(r_t))                           (learned reafferent third factor in R^d)
      W_t     = clip((1 - lam) * W_{t-1}
                     + eta * (A * (e_pre_t x m_t) + B * (1 x m_t) + C * (s_pre_t x z_{t-1})),
                     -w_max, +w_max)
      z_t     = tanh(scale * (e_pre_t @ W_t) / sqrt(H))
    All encoder weights, neuromodulator weights, and rule parameters (eta, lam, A, B, C, gamma_pre)
    are meta-optimized end-to-end via differentiable surrogate BPTT.
    """

    def __init__(self, in_dim: int = REAFF_DIM, hidden: int = 64, latent_dim: int = 8,
                 w_max: float = 2.0):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.latent_dim = int(latent_dim)
        self.w_max = float(w_max)

        # Spiking sensory-reafference encoder (fixed weights at test time)
        self.fc_in = nn.Linear(in_dim, hidden, bias=True)
        # Third-factor neuromodulator driven by reafferent prediction error
        self.mod_fc1 = nn.Linear(in_dim, 32, bias=False)
        self.mod_fc2 = nn.Linear(32, latent_dim, bias=False)
        # Auxiliary physical extrinsic linear decoder from z_t
        self.z_to_e = nn.Linear(latent_dim, 3, bias=False)

        # Meta-learned per-latent-channel three-factor plasticity parameters
        self.raw_eta = nn.Parameter(torch.full((latent_dim,), -2.5))      # sigmoid -> lr ~ 0.075
        self.raw_lam = nn.Parameter(torch.full((latent_dim,), -3.0))      # sigmoid -> decay ~ 0.047 (enables unlearning!)
        self.raw_gamma = nn.Parameter(torch.full((hidden,), 1.5))         # sigmoid -> pre-trace decay ~ 0.82
        self.coef_A = nn.Parameter(torch.ones(latent_dim))                # Hebbian pre-trace x third-factor
        self.coef_B = nn.Parameter(torch.full((latent_dim,), 0.1))        # bias third-factor term
        self.coef_C = nn.Parameter(torch.zeros(latent_dim))               # recurrent post-trace stabilization
        self.readout_scale = nn.Parameter(torch.tensor(1.0))

        self.beta_mem = 0.80
        self.rho = 0.95
        self.beta_adapt = 0.3
        self.v_th = 0.4

    def init_state(self, batch: int, device=None, dtype=torch.float32):
        z = lambda *s: torch.zeros(batch, *s, device=device, dtype=dtype)
        return (z(self.hidden), z(self.hidden), z(self.hidden),
                z(self.hidden, self.latent_dim), z(self.latent_dim))

    def step(self, x: torch.Tensor, state):
        mem, a, e_pre, W, z_prev = state
        # Spiking pre-synaptic representation
        mem = self.beta_mem * mem + self.fc_in(x)
        thr = self.v_th + self.beta_adapt * a
        spk = _fast_sigmoid_spike(mem - thr)
        mem = mem - spk * thr
        a = self.rho * a + spk

        gamma = torch.sigmoid(self.raw_gamma).unsqueeze(0)                # (1, H)
        e_pre = gamma * e_pre + spk                                       # (B, H)

        # Third-factor neuromodulatory signal (bias-free => 0 when x == 0!)
        m = torch.tanh(self.mod_fc2(torch.tanh(self.mod_fc1(x))))         # (B, d)

        eta = 0.25 * torch.sigmoid(self.raw_eta).view(1, 1, -1)           # (1, 1, d)
        lam = 0.20 * torch.sigmoid(self.raw_lam).view(1, 1, -1)           # (1, 1, d)
        A = self.coef_A.view(1, 1, -1)
        B = self.coef_B.view(1, 1, -1)
        C = self.coef_C.view(1, 1, -1)

        # Local three-factor synaptic update on 512 plastic synapses
        dW = (A * e_pre.unsqueeze(2) * m.unsqueeze(1)
              + B * m.unsqueeze(1)
              + C * spk.unsqueeze(2) * z_prev.unsqueeze(1))
        W = torch.clamp((1.0 - lam) * W + eta * dW, -self.w_max, self.w_max)

        # Readout through the plastic synapses
        h_read = torch.bmm(e_pre.unsqueeze(1), W).squeeze(1) / math.sqrt(self.hidden)
        z = torch.tanh(self.readout_scale * h_read)
        e = self.z_to_e(z)
        return z, e, spk, (mem, a, e_pre, W, z)

    def forward_seq(self, x_seq: torch.Tensor):
        B, L, _ = x_seq.shape
        st = self.init_state(B, x_seq.device, x_seq.dtype)
        zs, es, spks = [], [], []
        for t in range(L):
            z, e, spk, st = self.step(x_seq[:, t], st)
            zs.append(z); es.append(e); spks.append(spk)
        return torch.stack(zs, 1), torch.stack(es, 1), torch.stack(spks, 1)


class CNNRMA(nn.Module):
    """Classic non-spiking 1D-CNN RMA baseline (Kumar et al. 2021 style) over a 25-step window."""

    def __init__(self, in_dim: int = REAFF_DIM, latent_dim: int = 8, win: int = 25):
        super().__init__()
        self.in_dim = int(in_dim)
        self.latent_dim = int(latent_dim)
        self.win = int(win)
        # Causal 1D convolutions (left-padded so output at t depends only on <= t)
        self.c1 = nn.Conv1d(in_dim, 32, kernel_size=5, stride=1, padding=0)
        self.c2 = nn.Conv1d(32, 32, kernel_size=5, stride=1, padding=0)
        self.c3 = nn.Conv1d(32, 32, kernel_size=5, stride=1, padding=0)
        self.fc_z = nn.Linear(32, latent_dim)
        self.fc_e = nn.Linear(32, 3)

    def forward_seq(self, x_seq: torch.Tensor):
        """x_seq: (B, L, F) -> (z_seq (B, L, d), e_seq (B, L, 3), dummy_spk)."""
        h = x_seq.transpose(1, 2)  # (B, F, L)
        h = F.elu(self.c1(F.pad(h, (4, 0))))
        h = F.elu(self.c2(F.pad(h, (4, 0))))
        h = F.elu(self.c3(F.pad(h, (4, 0))))
        h = h.transpose(1, 2)      # (B, L, 32)
        z = torch.tanh(self.fc_z(h))
        e = self.fc_e(h)
        return z, e, torch.zeros(x_seq.shape[0], x_seq.shape[1], 1, device=x_seq.device)


class ReSRMAv2(nn.Module):
    """v2 Dual-Bank Heterogeneous Bipolar ON/OFF Spiking State-Space RMA (ZERO online weight writes).

    Upgrades over ReSRMA v1:
      1. Dual-bank heterogeneous spiking neurons (H = 96 default):
         - Fast Reflex LIF bank (H/3 = 32 neurons, tau_m in [0.04, 0.25] s, low fatigue):
           snaps onto abrupt steer_bias and mid-episode steer_flip / yaw_flip with zero steady-state droop.
         - Slow Integration ALIF bank (2H/3 = 64 neurons, tau_m in [0.30, 4.0] s, adaptive):
           smoothly integrates noisy cmd_latency and ego-motion lidar_yaw contrasts.
      2. Neuromorphic ON/OFF bipolar ternary spikes s in {-1, 0, +1} (bias-free):
         exact odd symmetry f(-x) = -f(x) across +-steer / +-yaw, exact s == 0 at nominal,
         and still 100% multiplier-free on FPGA (conditional add/subtract).
      3. Learnable per-channel synaptic receptor decays beta_e (3,) and beta_z (d,) in [0.20, 0.96]:
         fast AMPA-like readout for steer, smooth slow NMDA-like readout for latency and yaw.
      4. Optional FPGA-exact INT8 weights + Q8.16 (24-bit) state quantization (`quantize_int8()`).
    """

    def __init__(self, in_dim: int = REAFF_DIM, hidden: int = 96, latent_dim: int = 8,
                 deadzone: float = 0.0):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.latent_dim = int(latent_dim)
        self.deadzone = float(deadzone)
        self.n_fast = self.hidden // 3
        self.n_slow = self.hidden - self.n_fast
        self.q24_state = False

        self.fc_in = nn.Linear(in_dim, hidden, bias=False)
        self.fc_rec = nn.Linear(hidden, hidden, bias=False)
        self.fc_z = nn.Linear(hidden, latent_dim, bias=False)
        self.fc_e = nn.Linear(hidden, 3, bias=False)

        # Dual-bank heterogeneous membrane decays, adaptation decays, and adaptation strengths
        taus_fast = np.geomspace(0.04, 0.25, self.n_fast).astype(np.float32)
        taus_slow = np.geomspace(0.30, 4.0, self.n_slow).astype(np.float32)
        taus = np.concatenate([taus_fast, taus_slow])
        betas = np.exp(-DT / taus).astype(np.float32)
        rhos = np.concatenate([
            np.full(self.n_fast, 0.85, dtype=np.float32),
            np.full(self.n_slow, 0.96, dtype=np.float32),
        ])
        b_adapt = np.concatenate([
            np.full(self.n_fast, 0.05, dtype=np.float32),
            np.full(self.n_slow, 0.15, dtype=np.float32),
        ])
        v_th = np.concatenate([
            np.full(self.n_fast, 0.35, dtype=np.float32),
            np.full(self.n_slow, 0.45, dtype=np.float32),
        ])
        self.register_buffer("beta", torch.from_numpy(betas))
        self.register_buffer("rho", torch.from_numpy(rhos))
        self.register_buffer("beta_adapt", torch.from_numpy(b_adapt))
        self.register_buffer("v_th", torch.from_numpy(v_th))

        # Per-channel learnable receptor decays in [0.20, 0.96]:
        # init steer fast (~0.62), lat/yaw medium-slow (~0.85)
        self.raw_beta_e = nn.Parameter(torch.tensor([0.2, 1.5, 1.5], dtype=torch.float32))
        self.raw_beta_z = nn.Parameter(torch.full((latent_dim,), 1.5, dtype=torch.float32))

        nn.init.orthogonal_(self.fc_rec.weight, gain=0.45)
        nn.init.xavier_uniform_(self.fc_in.weight, gain=0.9)
        nn.init.normal_(self.fc_z.weight, std=0.05)
        nn.init.normal_(self.fc_e.weight, std=0.05)

    def quantize_int8_(self) -> None:
        """In-place FPGA-exact symmetric int8 weight quantization + Q8.16 state rounding."""
        with torch.no_grad():
            for m in (self.fc_in, self.fc_rec, self.fc_z, self.fc_e):
                m.weight.copy_(_quant_sym_int8(m.weight))
        self.q24_state = True

    def _out_betas(self):
        be = 0.20 + 0.76 * torch.sigmoid(self.raw_beta_e)
        bz = 0.20 + 0.76 * torch.sigmoid(self.raw_beta_z)
        return be, bz

    def init_state(self, batch: int, device=None, dtype=torch.float32):
        z = lambda d: torch.zeros(batch, d, device=device, dtype=dtype)
        return (z(self.hidden), z(self.hidden), z(self.hidden), z(self.latent_dim), z(3))

    def step(self, x: torch.Tensor, state):
        mem, a, prev_spk, out_z, out_e = state
        if self.deadzone > 0.0:
            x = torch.sign(x) * F.relu(torch.abs(x) - self.deadzone)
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
            mem = _q24(mem)
            a = _q24(a)
            out_z = _q24(out_z)
            out_e = _q24(out_e)
        z = torch.tanh(out_z)
        return z, out_e, spk, (mem, a, spk, out_z, out_e)

    def forward_seq(self, x_seq: torch.Tensor):
        B, L, _ = x_seq.shape
        st = self.init_state(B, x_seq.device, x_seq.dtype)
        zs, es, spks = [], [], []
        for t in range(L):
            z, e, spk, st = self.step(x_seq[:, t], st)
            zs.append(z); es.append(e); spks.append(spk)
        return torch.stack(zs, 1), torch.stack(es, 1), torch.stack(spks, 1)


class ReSMAv2(nn.Module):
    """v2 Decoupled Dual-Bank Three-Factor Spiking SMA (704 plastic synapses; fixes v1 z_to_e bug).

    Fixes the exact v1 failure caught on steer_neg (gif_steer_neg_resma_fail.gif):
      - Bias-free bipolar ON/OFF presynaptic ALIF layer (H = 64, s in {-1, 0, +1}) -> exact +- symmetry.
      - TWO strictly orthogonal local three-factor plastic synapse banks:
          * W_e (H x 3 = 192 plastic synapses) driven by m_e(x) -> reads out physical shifts e_hat.
          * W_z (H x 8 = 512 plastic synapses) driven by m_z(x) -> reads out latency manifold z_hat.
      - Zero entanglement between steer_neg and the latency TM-FiLM manifold, exact 0 at t=0,
        and still 79x fewer plastic synapses than F2 e-prop (704 vs 55,808).
    """

    def __init__(self, in_dim: int = REAFF_DIM, hidden: int = 64, latent_dim: int = 8,
                 w_max: float = 2.0):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.latent_dim = int(latent_dim)
        self.w_max = float(w_max)
        self.n_plastic = hidden * (latent_dim + 3)

        # Bias-free bipolar spiking presynaptic encoder (exact 0 at x==0 & odd symmetry)
        self.fc_in = nn.Linear(in_dim, hidden, bias=False)
        # Orthogonal third-factor neuromodulators (bias-free => 0 at nominal)
        self.mod_e1 = nn.Linear(in_dim, 32, bias=False)
        self.mod_e2 = nn.Linear(32, 3, bias=False)
        self.mod_z1 = nn.Linear(in_dim, 32, bias=False)
        self.mod_z2 = nn.Linear(32, latent_dim, bias=False)

        # Meta-learned per-channel three-factor plasticity rules (3 e-channels + d z-channels)
        C_tot = latent_dim + 3
        self.raw_eta = nn.Parameter(torch.full((C_tot,), -2.2))
        self.raw_lam = nn.Parameter(torch.full((C_tot,), -2.8))
        self.raw_gamma = nn.Parameter(torch.full((hidden,), 1.2))
        self.coef_A = nn.Parameter(torch.ones(C_tot))
        self.coef_B = nn.Parameter(torch.full((C_tot,), 0.15))
        self.coef_C = nn.Parameter(torch.zeros(C_tot))
        self.scale_z = nn.Parameter(torch.tensor(1.0))
        self.scale_e = nn.Parameter(torch.tensor(1.5))

        # Multi-timescale presynaptic membrane decays
        taus = np.geomspace(0.08, 1.5, hidden).astype(np.float32)
        self.register_buffer("beta_mem", torch.from_numpy(np.exp(-DT / taus).astype(np.float32)))
        self.rho = 0.94
        self.beta_adapt = 0.15
        self.v_th = 0.35

    def init_state(self, batch: int, device=None, dtype=torch.float32):
        z = lambda *s: torch.zeros(batch, *s, device=device, dtype=dtype)
        return (z(self.hidden), z(self.hidden), z(self.hidden),
                z(self.hidden, self.latent_dim), z(self.hidden, 3),
                z(self.latent_dim), z(3))

    def step(self, x: torch.Tensor, state):
        mem, a, e_pre, Wz, We, z_prev, e_prev = state
        mem = self.beta_mem * mem + self.fc_in(x)
        thr = self.v_th + self.beta_adapt * a
        spk = _bipolar_spike(mem, thr)
        mem = mem - spk * thr
        a = self.rho * a + torch.abs(spk)

        gamma = torch.sigmoid(self.raw_gamma).unsqueeze(0)
        e_pre = gamma * e_pre + spk  # signed ON/OFF eligibility trace

        # Independent third-factor neuromodulators
        mz = torch.tanh(self.mod_z2(torch.tanh(self.mod_z1(x))))  # (B, d)
        me = torch.tanh(self.mod_e2(torch.tanh(self.mod_e1(x))))  # (B, 3)

        eta = 0.30 * torch.sigmoid(self.raw_eta)
        lam = 0.25 * torch.sigmoid(self.raw_lam)
        d = self.latent_dim

        # Bank 1: Wz (H x d) — exact odd symmetry & zero-preservation (fast + trace Hebbian 3-factor)
        dWz = (self.coef_A[:d].view(1, 1, -1) * e_pre.unsqueeze(2) * mz.unsqueeze(1)
               + self.coef_B[:d].view(1, 1, -1) * spk.unsqueeze(2) * mz.unsqueeze(1)
               + self.coef_C[:d].view(1, 1, -1) * spk.unsqueeze(2) * z_prev.unsqueeze(1))
        Wz = torch.clamp((1.0 - lam[:d].view(1, 1, -1)) * Wz + eta[:d].view(1, 1, -1) * dWz,
                         -self.w_max, self.w_max)

        # Bank 2: We (H x 3) — completely decoupled from z!
        dWe = (self.coef_A[d:].view(1, 1, -1) * e_pre.unsqueeze(2) * me.unsqueeze(1)
               + self.coef_B[d:].view(1, 1, -1) * spk.unsqueeze(2) * me.unsqueeze(1)
               + self.coef_C[d:].view(1, 1, -1) * spk.unsqueeze(2) * e_prev.unsqueeze(1))
        We = torch.clamp((1.0 - lam[d:].view(1, 1, -1)) * We + eta[d:].view(1, 1, -1) * dWe,
                         -self.w_max, self.w_max)

        # Symmetric presynaptic magnitude-weighted readout (uses |e_pre| + signed e_pre)
        hz = torch.bmm(e_pre.unsqueeze(1), Wz).squeeze(1) / math.sqrt(self.hidden)
        he = torch.bmm(e_pre.unsqueeze(1), We).squeeze(1) / math.sqrt(self.hidden)
        z = torch.tanh(self.scale_z * hz)
        e = self.scale_e * he
        return z, e, spk, (mem, a, e_pre, Wz, We, z, e)

    def forward_seq(self, x_seq: torch.Tensor):
        B, L, _ = x_seq.shape
        st = self.init_state(B, x_seq.device, x_seq.dtype)
        zs, es, spks = [], [], []
        for t in range(L):
            z, e, spk, st = self.step(x_seq[:, t], st)
            zs.append(z); es.append(e); spks.append(spk)
        return torch.stack(zs, 1), torch.stack(es, 1), torch.stack(spks, 1)


# ====================================================================== 4. Closed-loop Controller
class RTMAController(SNNv2Controller):
    """Closed-loop deployment wrapper for Oracle-TM, ReS-RMA, Re-SMA, CNN-RMA, and controls.

    Plugs cleanly into the SNN v2 evaluation and GIF pipeline.
    Tracks adapter spike rate, latent trajectories z_t, and physical extrinsic estimates e_hat_t.
    """

    def __init__(self, ckpt_path, stage1_ckpt: str | Path, adapter_ckpt: str | Path | None = None,
                 adapter_kind: str = "res_rma", seed: int = 0, shuffle_reaff: bool = False,
                 carry_across_episodes: bool = False, sensory_realign: bool = True,
                 jacobian_alpha: float = 0.24, e_clip: float = 1.3,
                 quantize_int8: bool = False, record_spikes: bool = False,
                 oracle_fn=None, **kw):
        super().__init__(ckpt_path, seed=seed, **kw)
        s1 = torch.load(Path(stage1_ckpt), map_location="cpu", weights_only=False)
        self.tm = ThresholdManifoldSNNv2(
            ckpt_path, latent_dim=int(s1["latent_dim"]), mode=str(s1["mode"]),
            th_max=float(s1.get("th_max", 0.6)), g_max=float(s1.get("g_max", 0.5))
        )
        self.tm.load_state_dict(s1["tm_state_dict"], strict=False)
        self.tm.eval()
        self.priv_enc = PrivEncoder(3, int(s1.get("priv_hidden", 32)), int(s1["latent_dim"]))
        self.priv_enc.load_state_dict(s1["priv_state_dict"])
        self.priv_enc.eval()
        self.motor_manifold = bool(s1.get("motor_manifold", False))
        self.latency_manifold = bool(s1.get("latency_manifold", False))
        self.jacobian_alpha = float(jacobian_alpha)
        self.e_clip = float(e_clip)
        self.quantize_int8 = bool(quantize_int8)
        self.record_spikes = bool(record_spikes)

        # Load frozen-net 1st-order Jacobian steering loadings k_j = d(vote_L - vote_R)/d(theta_j)
        from nmc.controllers.thresh_integral import loading_path
        lf = loading_path(ckpt_path)
        self._jac_v0 = [float(self.tm.net.lif[l].v_th) for l in range(self.tm.nh)]
        if self.jacobian_alpha > 0.0 and lf.exists():
            zl = np.load(lf)
            self._jac_k = [torch.from_numpy(zl[f"k_L{l}"].astype(np.float32)) for l in range(self.tm.nh)]
        else:
            self._jac_k = None

        self.adapter_kind = str(adapter_kind)
        self.shuffle_reaff = bool(shuffle_reaff)
        self.carry_across_episodes = bool(carry_across_episodes)
        self.sensory_realign = bool(sensory_realign)
        self.oracle_fn = oracle_fn
        self.reaff_ext = ReafferenceExtractor()
        self._shuf_rng = np.random.default_rng(seed + 7919)
        self._shuf_buf: list[np.ndarray] = []

        self.adapter = None
        self.use_raw = False
        if adapter_kind != "oracle" and adapter_ckpt is not None:
            ad = torch.load(Path(adapter_ckpt), map_location="cpu", weights_only=False)
            self.use_raw = bool(ad.get("use_raw", False))
            in_dim = int(ad["in_dim"])
            ldim = int(ad["latent_dim"])
            if adapter_kind in ("res_rma", "raw_s_rma"):
                self.adapter = ReSRMA(in_dim=in_dim, hidden=int(ad["hidden"]),
                                      latent_dim=ldim, deadzone=float(ad.get("deadzone", 0.0)))
            elif adapter_kind in ("res_rma_v2", "res_rma_v2_int8"):
                self.adapter = ReSRMAv2(in_dim=in_dim, hidden=int(ad["hidden"]),
                                        latent_dim=ldim, deadzone=float(ad.get("deadzone", 0.0)))
            elif adapter_kind == "re_sma":
                self.adapter = ReSMA(in_dim=in_dim, hidden=int(ad["hidden"]),
                                     latent_dim=ldim, w_max=float(ad.get("w_max", 2.0)))
            elif adapter_kind == "re_sma_v2":
                self.adapter = ReSMAv2(in_dim=in_dim, hidden=int(ad["hidden"]),
                                       latent_dim=ldim, w_max=float(ad.get("w_max", 2.0)))
            elif adapter_kind == "cnn_rma":
                self.adapter = CNNRMA(in_dim=in_dim, latent_dim=ldim, win=int(ad.get("win", 25)))
            else:
                raise ValueError(f"unknown adapter_kind {adapter_kind!r}")
            self.adapter.load_state_dict(ad["state_dict"])
            self.adapter.eval()

        # Optional FPGA-exact INT8 quantization of adapter + TM-FiLM + Jacobian loadings
        if self.quantize_int8 or adapter_kind == "res_rma_v2_int8":
            with torch.no_grad():
                if self.adapter is not None and hasattr(self.adapter, "quantize_int8_"):
                    self.adapter.quantize_int8_()
                for m in [*self.tm.u_th, self.tm.u_bo, *(self.tm.u_g or [])]:
                    m.weight.copy_(_quant_sym_int8(m.weight))
                if self._jac_k is not None:
                    self._jac_k = [_quant_sym_int8(k) for k in self._jac_k]

        self._ad_state = None
        self._cnn_buf: list[np.ndarray] = []
        self._prev_act: int | None = None
        self.last_z = np.zeros(int(s1["latent_dim"]), dtype=np.float32)
        self.last_e_hat = np.zeros(3, dtype=np.float32)
        self.adapter_spikes_total = 0.0
        self.adapter_slots_total = 0
        self.z_trace: list[np.ndarray] = []
        self.e_trace: list[np.ndarray] = []
        self.spk_trace: list[np.ndarray] = []

    def _reset_adapter_state(self):
        if self.adapter is not None and hasattr(self.adapter, "init_state"):
            self._ad_state = self.adapter.init_state(1)
        self._cnn_buf = []

    def _on_episode_start(self) -> None:
        self.reaff_ext.reset()
        self._prev_act = None
        self.z_trace = []
        self.e_trace = []
        self.spk_trace = []
        if not self.carry_across_episodes or self._ad_state is None:
            self._reset_adapter_state()

    def _infer_latent(self, obs) -> torch.Tensor:
        if self.adapter_kind == "oracle":
            e_phys = np.zeros(3, dtype=np.float32) if self.oracle_fn is None else np.asarray(self.oracle_fn(), dtype=np.float32)
            self.last_e_hat = e_phys.copy()
            e_tm = e_phys.copy()
            if self.latency_manifold:
                e_tm[0] = 0.0
                e_tm[2] = 0.0
            elif self.motor_manifold:
                e_tm[2] = 0.0
            with torch.no_grad():
                z = self.priv_enc(torch.from_numpy(e_tm).unsqueeze(0))
            self.last_z = z[0].numpy().copy()
            self.z_trace.append(self.last_z)
            self.e_trace.append(self.last_e_hat)
            return z

        reaff, raw = self.reaff_ext.step(obs, self._prev_act)
        feat = raw if self.use_raw else reaff
        if self.shuffle_reaff:
            # Causal shuffle control: replace current reafference with a random sign-flipped / shuffled draw
            self._shuf_buf.append(feat.copy())
            if len(self._shuf_buf) > 512:
                self._shuf_buf.pop(0)
            pick = self._shuf_buf[int(self._shuf_rng.integers(len(self._shuf_buf)))]
            signs = self._shuf_rng.choice([-1.0, 1.0], size=pick.shape).astype(np.float32)
            feat = pick * signs

        with torch.no_grad():
            if self.adapter_kind == "cnn_rma":
                self._cnn_buf.append(feat.copy())
                if len(self._cnn_buf) > self.adapter.win:
                    self._cnn_buf.pop(0)
                seq = np.stack(self._cnn_buf, axis=0)  # (L, F)
                z_s, e_s, _ = self.adapter.forward_seq(torch.from_numpy(seq).unsqueeze(0))
                z = z_s[:, -1, :]
                e_hat = e_s[:, -1, :]
            else:
                if self._ad_state is None:
                    self._reset_adapter_state()
                z, e_hat, spk, self._ad_state = self.adapter.step(
                    torch.from_numpy(feat).unsqueeze(0), self._ad_state
                )
                self.adapter_spikes_total += float(spk.abs().sum())
                self.adapter_slots_total += int(spk.numel())
                if self.record_spikes:
                    self.spk_trace.append(spk[0].numpy().copy())
        self.last_z = z[0].numpy().copy()
        self.last_e_hat = e_hat[0].numpy().copy()
        self.z_trace.append(self.last_z)
        self.e_trace.append(self.last_e_hat)
        return z

    def act(self, obs) -> int:
        # 1. Infer latent z_t and physical shift e_hat_t from RAW (un-realigned) onboard obs
        z = self._infer_latent(obs)
        # 2. Pathway A (Sensory Realignment): undo estimated LiDAR yaw before SNN v2 encoding
        obs_in = obs
        if self.sensory_realign:
            phi_deg = float(np.clip(self.last_e_hat[2], -self.e_clip, self.e_clip)) * float(PRIV_SCALES[2])
            if abs(phi_deg) >= 2.0:  # deadzone keeps nominal episodes bit-identical to Frozen
                obs_in = unrotate_lidar(obs, phi_deg)
        # 3. Pathway B (1st-Order Jacobian Threshold Subspace): exact steering trim from e_hat[0]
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
        x = torch.as_tensor(r).unsqueeze(1)  # (T, 1, F)
        with torch.no_grad():
            logits, spikes = self.tm.forward_logits(x, z, return_spikes=True)
        self._account(r, spikes)
        a = int(logits.argmax(-1).item())
        self._prev_act = a
        self._last = {"obs": np.asarray(obs, dtype=np.float64), "out_sum": logits * self.T,
                      "spikes": spikes, "rec": None, "action": a}
        self._after_act()
        return a

    def adapter_rate(self) -> float:
        return self.adapter_spikes_total / max(self.adapter_slots_total, 1)
