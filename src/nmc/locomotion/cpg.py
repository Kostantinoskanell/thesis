"""Trot CPG prior for the Go2 (R4 experiment L-A: CPG + spiking residual walker).

A master phase oscillator drives four leg oscillators locked in a trot (FL/RR in phase,
FR/RL in anti-phase: offsets 0, pi, pi, 0). Each joint's NOMINAL position target (in the
Isaac Lab action units: target = default + 0.25 * action) is a truncated Fourier series in
its leg's phase whose coefficients are linear in a small set of command features
(a "descending drive" that reshapes the rhythm, as in CPG models with brain-stem drive):

    nominal_j(phi, c, alpha) = m_j(c) + alpha_leg(j) * o_j(phi_leg(j), c)
    m_j(c)     = sum_f W[j, 0, f]  u_f(c)
    o_j(p, c)  = sum_{k=1..K} sum_f (W[j, 2k-1, f] cos(k p) + W[j, 2k, f] sin(k p)) u_f(c)
    u(c)       = [1, vx, vy, wz, |vx|, |vy|, |wz|]
    phi_{t+1}  = phi_t + 2 pi dt (f0(c) + df),   f0(c) = wf . u(c)

alpha (one per leg) and df are the modulation inputs; a residual policy adds joint offsets
on top. Everything is fitted by least squares to the MLP teacher's gait (`fit_cpg`), with
the teacher's gait phase estimated from its calf joints (Hilbert phase of the diagonal
calf-angle difference, 1-4.5 Hz band-pass). `project` recovers (phase, per-leg amplitude)
from any joint-target vector, which is how DAgger labels the frequency modulation.

Isaac Lab Go2 joint order: hips FL FR RL RR, thighs FL FR RL RR, calves FL FR RL RR.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

LEG_OF_JOINT = [0, 1, 2, 3] * 3
TROT_OFFSETS = [0.0, math.pi, math.pi, 0.0]
N_FEAT = 7
CALF = slice(8, 12)          # joint indices of the calves in the action / joint vector


def cmd_features(c: torch.Tensor) -> torch.Tensor:
    """c (B, 3) [vx, vy, wz] -> u (B, 7)."""
    one = torch.ones_like(c[:, :1])
    return torch.cat([one, c, c.abs()], dim=1)


def harmonics(p: torch.Tensor, K: int) -> torch.Tensor:
    """p (...,) phases -> (..., 2K+1) basis [1, cos p, sin p, ..., cos Kp, sin Kp]."""
    out = [torch.ones_like(p)]
    for k in range(1, K + 1):
        out += [torch.cos(k * p), torch.sin(k * p)]
    return torch.stack(out, dim=-1)


class TrotCPG(nn.Module):
    def __init__(self, K: int = 3, dt: float = 0.02, f_min: float = 0.5, f_max: float = 4.0):
        super().__init__()
        self.K, self.dt, self.f_min, self.f_max = K, dt, f_min, f_max
        self.register_buffer("W", torch.zeros(12, 2 * K + 1, N_FEAT))
        self.register_buffer("wf", torch.zeros(N_FEAT))
        self.register_buffer("offsets", torch.tensor(TROT_OFFSETS))
        self.register_buffer("leg", torch.tensor(LEG_OF_JOINT))
        # optional sensory phase feedback (Kuramoto-type entrainment to the measured gait phase);
        # fb_k = 0 (default) is the pure oscillator used by the main L-A arms
        self.fb_k, self.fb_offset, self.fb_ema = 0.0, 0.0, 0.02

    # ---------------------------------------------------------------- forward model
    def joint_phase(self, phi: torch.Tensor) -> torch.Tensor:
        """phi (B,) master phase -> (B, 12) phase of each joint's leg."""
        return phi[:, None] + self.offsets[self.leg][None, :]

    def components(self, phi: torch.Tensor, c: torch.Tensor):
        """-> mean m (B, 12) and oscillatory part o (B, 12) at phase phi, command c."""
        u = cmd_features(c)                                   # (B, F)
        coef = torch.einsum("jbf,nf->njb", self.W, u)         # (B, 12, 2K+1)
        h = harmonics(self.joint_phase(phi), self.K)          # (B, 12, 2K+1)
        m = coef[..., 0]
        o = (coef[..., 1:] * h[..., 1:]).sum(-1)
        return m, o

    def nominal(self, phi, c, alpha=None):
        m, o = self.components(phi, c)
        if alpha is None:
            return m + o
        return m + alpha[:, self.leg] * o

    def freq(self, c: torch.Tensor) -> torch.Tensor:
        return (cmd_features(c) @ self.wf).clamp(self.f_min, self.f_max)

    def advance(self, phi, c, dfreq=None, phi_meas=None):
        f = self.freq(c) if dfreq is None else (self.freq(c) + dfreq).clamp(self.f_min, self.f_max)
        dphi = 2 * math.pi * self.dt * f
        if phi_meas is not None and self.fb_k > 0:
            dphi = dphi + self.dt * self.fb_k * torch.sin(phi_meas + self.fb_offset - phi)
        return torch.remainder(phi + dphi, 2 * math.pi)

    def measured_phase(self, raw_obs, s_mean, f):
        """Causal estimate of the body's gait phase from the 48-d Isaac obs (joint_pos_rel at
        12:24, joint_vel at 24:36): s = calf(FL)+calf(RR)-calf(FR)-calf(RL) minus its running
        mean, phase = atan2(-ds/dt / (2 pi f), s) -- the online counterpart of hilbert_phase().
        Returns (phase, new running mean)."""
        q, qd = raw_obs[:, 20:24], raw_obs[:, 32:36]
        sig = q[:, 0] + q[:, 3] - q[:, 1] - q[:, 2]
        sd = qd[:, 0] + qd[:, 3] - qd[:, 1] - qd[:, 2]
        s_mean = (1 - self.fb_ema) * s_mean + self.fb_ema * sig
        return torch.atan2(-sd / (2 * math.pi * f), sig - s_mean), s_mean

    # ---------------------------------------------------------------- inverse model
    @torch.no_grad()
    def leg_alpha(self, a, phi, c, lam: float = 0.05):
        """Per-leg least-squares amplitude of target vector a (B, 12) at phase phi, shrunk
        towards 1 by lam (in units of the leg's own oscillation energy).
        Returns alpha (B, 4), num (B, 4), den (B, 4) (num/den for running averages)."""
        m, o = self.components(phi, c)
        num = torch.zeros(a.shape[0], 4, device=a.device, dtype=a.dtype)
        den = torch.zeros_like(num)
        num.index_add_(1, self.leg, (a - m) * o)
        den.index_add_(1, self.leg, o * o)
        reg = lam * den.mean(0, keepdim=True).clamp(min=1e-6)
        return (num + reg) / (den + reg), num, den

    @torch.no_grad()
    def project(self, a, c, n_grid: int = 64, lam: float = 0.05):
        """Phase (B,) and per-leg amplitude (B, 4) that best explain target vector a."""
        B, G = a.shape[0], n_grid
        grid = torch.linspace(0, 2 * math.pi, G + 1, device=a.device)[:-1]
        # all grid phases at once: (B*G) rows
        phi = grid.repeat(B)
        aa = a.repeat_interleave(G, 0)
        cc = c.repeat_interleave(G, 0)
        m, o = self.components(phi, cc)
        num = torch.zeros(B * G, 4, device=a.device, dtype=a.dtype)
        den = torch.zeros_like(num)
        num.index_add_(1, self.leg, (aa - m) * o)
        den.index_add_(1, self.leg, o * o)
        reg = lam * den.view(B, G, 4).mean((0, 1)).clamp(min=1e-6)
        alpha = ((num + reg) / (den + reg)).clamp(0.0, 2.0)
        err = ((aa - m - alpha[:, self.leg] * o) ** 2).sum(-1).view(B, G)
        best_err, idx = err.min(1)
        best_phi = grid[idx]
        best_alpha = alpha.view(B, G, 4)[torch.arange(B, device=a.device), idx]
        return best_phi, best_alpha, best_err


# ------------------------------------------------------------------------------- fitting
def hilbert_phase(seq_q: np.ndarray, dones: np.ndarray, dt: float = 0.02,
                  band=(1.0, 4.5), min_len: int = 60):
    """Teacher gait phase from joint positions.
    seq_q (S, E, 12) joint_pos_rel, dones (S, E) bool (episode ended AFTER step t).
    Signal = calf(FL) + calf(RR) - calf(FR) - calf(RL); band-passed, Hilbert phase.
    Returns phase (S, E) in [0, 2pi), envelope (S, E), valid mask (S, E)."""
    from scipy.signal import butter, sosfiltfilt, hilbert
    S, E, _ = seq_q.shape
    q = seq_q[..., CALF]
    s = q[..., 0] + q[..., 3] - q[..., 1] - q[..., 2]
    sos = butter(2, band, btype="band", fs=1.0 / dt, output="sos")
    phase = np.zeros((S, E), np.float32)
    env = np.zeros((S, E), np.float32)
    valid = np.zeros((S, E), bool)
    for e in range(E):
        cuts = np.flatnonzero(dones[:, e]) + 1
        bounds = [0, *cuts.tolist(), S]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a < min_len:
                continue
            x = sosfiltfilt(sos, s[a:b, e] - s[a:b, e].mean())
            z = hilbert(x)
            phase[a:b, e] = np.mod(np.angle(z), 2 * np.pi)
            env[a:b, e] = np.abs(z)
            v = np.ones(b - a, bool)
            v[:15] = False; v[-15:] = False          # filter edge effects
            valid[a:b, e] = v
    return phase, env, valid


def fit_cpg(phase, cmd, act, mask, K: int = 3, freq=None, device="cpu") -> TrotCPG:
    """Least-squares fit of the CPG coefficients.
    phase (N,), cmd (N, 3), act (N, 12) teacher action, mask (N,) bool, freq (N,) Hz."""
    cpg = TrotCPG(K=K)
    ph = torch.as_tensor(phase[mask], dtype=torch.float64)
    c = torch.as_tensor(cmd[mask], dtype=torch.float64)
    a = torch.as_tensor(act[mask], dtype=torch.float64)
    u = cmd_features(c)                                       # (N, F)
    offs = torch.tensor(TROT_OFFSETS, dtype=torch.float64)
    W = torch.zeros(12, 2 * K + 1, N_FEAT, dtype=torch.float64)
    for j in range(12):
        h = harmonics(ph + offs[LEG_OF_JOINT[j]], K)          # (N, 2K+1)
        X = (h[:, :, None] * u[:, None, :]).reshape(len(ph), -1)
        sol = torch.linalg.lstsq(X, a[:, j:j + 1]).solution
        W[j] = sol.reshape(2 * K + 1, N_FEAT)
    cpg.W.copy_(W.float())
    if freq is not None:
        f = torch.as_tensor(freq[mask], dtype=torch.float64)
        wf = torch.linalg.lstsq(u, f[:, None]).solution[:, 0]
        cpg.wf.copy_(wf.float())
    return cpg.to(device)


def save_cpg(cpg: TrotCPG, path: str, **meta):
    torch.save({"K": cpg.K, "W": cpg.W.cpu(), "wf": cpg.wf.cpu(), "meta": meta}, path)


def load_cpg(path: str, device="cpu") -> TrotCPG:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cpg = TrotCPG(K=blob["K"])
    cpg.W.copy_(blob["W"]); cpg.wf.copy_(blob["wf"])
    return cpg.to(device)
