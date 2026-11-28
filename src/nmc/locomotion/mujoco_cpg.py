"""L9: the L-A trot CPG prior re-indexed for the MuJoCo Playground Go2, + NumPy deployment of the
CPG + spiking residual walker.

The CPG maths are `nmc.locomotion.cpg.TrotCPG` unchanged; only the index conventions differ:
  action order (what the CPG's nominal targets are in) : FR, FL, RR, RL x (hip, thigh, calf)
  leg indices used by TROT_OFFSETS [0, pi, pi, 0]      : FL=0, FR=1, RL=2, RR=3
  observation joint order (q at 9:21, qd at 21:33)     : FL, FR, RL, RR x (hip, thigh, calf)
  command in the observation                            : 45:48
Gait-phase signal (as in L-A): s = calf(FL) + calf(RR) - calf(FR) - calf(RL).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from nmc.locomotion.cpg import N_FEAT, TROT_OFFSETS, TrotCPG, cmd_features, harmonics
from nmc.locomotion.np_popsan import NpPopSAN

LEG_ACT = [1, 1, 1, 0, 0, 0, 3, 3, 3, 2, 2, 2]      # action joint -> leg (FL0 FR1 RL2 RR3)
# observation indices of the calves, legs in FL, FR, RL, RR order
CALF_Q = [11, 14, 17, 20]
CALF_QD = [23, 26, 29, 32]
CMD = slice(45, 48)


class MjTrotCPG(TrotCPG):
    def __init__(self, K: int = 3, dt: float = 0.02, f_min: float = 0.5, f_max: float = 4.0):
        super().__init__(K=K, dt=dt, f_min=f_min, f_max=f_max)
        self.leg.copy_(torch.tensor(LEG_ACT))

    def measured_phase(self, raw_obs, s_mean, f):
        q, qd = raw_obs[:, CALF_Q], raw_obs[:, CALF_QD]
        sig = q[:, 0] + q[:, 3] - q[:, 1] - q[:, 2]
        sd = qd[:, 0] + qd[:, 3] - qd[:, 1] - qd[:, 2]
        s_mean = (1 - self.fb_ema) * s_mean + self.fb_ema * sig
        return torch.atan2(-sd / (2 * math.pi * f), sig - s_mean), s_mean


def calf_signal_isaac_layout(obs: np.ndarray) -> np.ndarray:
    """(S, E, 48) MuJoCo obs -> (S, E, 12) array whose [..., 8:12] are the calf angles in
    FL, FR, RL, RR order (the layout nmc.locomotion.cpg.hilbert_phase expects)."""
    q = np.zeros(obs.shape[:2] + (12,), np.float32)
    q[..., 8:12] = obs[..., CALF_Q]
    return q


def fit_cpg_mj(phase, cmd, act, mask, K: int = 3, freq=None) -> MjTrotCPG:
    cpg = MjTrotCPG(K=K)
    ph = torch.as_tensor(phase[mask], dtype=torch.float64)
    c = torch.as_tensor(cmd[mask], dtype=torch.float64)
    a = torch.as_tensor(act[mask], dtype=torch.float64)
    u = cmd_features(c)
    offs = torch.tensor(TROT_OFFSETS, dtype=torch.float64)
    W = torch.zeros(12, 2 * K + 1, N_FEAT, dtype=torch.float64)
    for j in range(12):
        h = harmonics(ph + offs[LEG_ACT[j]], K)
        X = (h[:, :, None] * u[:, None, :]).reshape(len(ph), -1)
        W[j] = torch.linalg.lstsq(X, a[:, j:j + 1]).solution.reshape(2 * K + 1, N_FEAT)
    cpg.W.copy_(W.float())
    if freq is not None:
        f = torch.as_tensor(freq[mask], dtype=torch.float64)
        cpg.wf.copy_(torch.linalg.lstsq(u, f[:, None]).solution[:, 0].float())
    return cpg


def cpg_from_blob(b: dict) -> MjTrotCPG:
    cpg = MjTrotCPG(K=int(b["K"]))
    cpg.W.copy_(torch.as_tensor(b["W"])); cpg.wf.copy_(torch.as_tensor(b["wf"]))
    cpg.fb_k = float(b.get("fb_k", 0.0)); cpg.fb_offset = float(b.get("fb_offset", 0.0))
    return cpg


DF_SCALE, ALPHA_SCALE = 0.5, 0.5


class NpCPGResidual:
    """Deploy: action = nominal(phi, c, alpha) + r, with (r, df, alpha) from a PopSAN on
    [standardised obs, sin phi, cos phi]; phi advances at f0(c) + df with Kuramoto feedback to
    the measured gait phase (fb_k rad/s). NumPy float32 (CPG in float64)."""

    kind = "cpg_snn"

    def __init__(self, blob, sd, T: int, carry: bool, name: str = "cpg_snn"):
        self.name = name
        self.net = NpPopSAN(sd, T, carry, blob["obs_mean"].numpy(), blob["obs_std"].numpy(), name=name)
        c = blob["cpg"]
        self.W = np.asarray(c["W"], np.float64)                  # (12, 2K+1, 7)
        self.wf = np.asarray(c["wf"], np.float64)
        self.K = int(c["K"])
        self.fb_k = float(c.get("fb_k", 0.0)); self.fb_offset = float(c.get("fb_offset", 0.0))
        self.fb_ema, self.f_min, self.f_max, self.dt = 0.02, 0.5, 4.0, 0.02
        self.leg = np.array(LEG_ACT)
        self.offs = np.array(TROT_OFFSETS)[self.leg]
        self.T = T
        self.sizes = self.net.sizes
        self.n_cpg_steps = 0
        self.reset(1)

    # energy / rate bookkeeping delegates to the net
    def rates(self):
        return self.net.rates()

    def fc_dims(self):
        return self.net.fc_dims()

    @property
    def counts(self):
        return self.net.counts

    def reset(self, n, mask=None):
        if mask is None or getattr(self, "phi", None) is None or self.phi.shape[0] != n:
            self.phi = np.zeros(n); self.s_mean = np.zeros(n)
            self.net.reset(n)
            self.r_abs = []
        else:
            self.phi[mask] = 0.0; self.s_mean[mask] = 0.0
            self.net.reset(n, mask=mask)

    def on_dead(self, dead):
        self.net.on_dead(dead)

    @staticmethod
    def _u(c):
        return np.concatenate([np.ones((c.shape[0], 1)), c, np.abs(c)], 1)

    def freq(self, c):
        return np.clip(self._u(c) @ self.wf, self.f_min, self.f_max)

    def nominal(self, phi, c, alpha):
        u = self._u(c)
        coef = np.einsum("jbf,nf->njb", self.W, u)                   # (B, 12, 2K+1)
        p = phi[:, None] + self.offs[None, :]
        o = np.zeros_like(p)
        for k in range(1, self.K + 1):
            o += coef[..., 2 * k - 1] * np.cos(k * p) + coef[..., 2 * k] * np.sin(k * p)
        return coef[..., 0] + alpha[:, self.leg] * o

    def act(self, obs):
        obs = np.asarray(obs, np.float64)
        x = np.concatenate([self.net.normalise(obs), np.sin(self.phi)[:, None].astype(np.float32),
                            np.cos(self.phi)[:, None].astype(np.float32)], 1)
        out = self.net.forward_norm(x, alive=getattr(self.net, "_alive", None)).astype(np.float64)
        r = out[:, :12]
        df = DF_SCALE * out[:, 12]
        alpha = np.clip(1.0 + ALPHA_SCALE * out[:, 13:17], 0.0, 2.0)
        c = obs[:, CMD]
        a = self.nominal(self.phi, c, alpha) + r
        self.r_abs.append(float(np.abs(r).mean()))
        f = np.clip(self.freq(c) + df, self.f_min, self.f_max)
        dphi = 2 * math.pi * self.dt * f
        if self.fb_k > 0:
            q, qd = obs[:, CALF_Q], obs[:, CALF_QD]
            sig = q[:, 0] + q[:, 3] - q[:, 1] - q[:, 2]
            sd = qd[:, 0] + qd[:, 3] - qd[:, 1] - qd[:, 2]
            self.s_mean = (1 - self.fb_ema) * self.s_mean + self.fb_ema * sig
            pm = np.arctan2(-sd / (2 * math.pi * f), sig - self.s_mean)
            dphi = dphi + self.dt * self.fb_k * np.sin(pm + self.fb_offset - self.phi)
        self.phi = np.mod(self.phi + dphi, 2 * math.pi)
        self.n_cpg_steps += 1
        return a

    def extra_stats(self):
        return dict(residual_abs=float(np.mean(self.r_abs)) if self.r_abs else 0.0)
