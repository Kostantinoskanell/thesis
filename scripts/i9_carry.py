"""I9 arm (c): S_star with a learned readout-only carry (pure torch; Isaac side and Windows side).

S_star (`p_dsnn+scan64+nc`, terrain_snn2.DirectSNN) resets every state at the start of each 50 Hz control step, the
12-unit membrane readout included: a_t = d_o out(s_t1) + out(s_t2) (out = W_o s + b_o, T = 2 ticks).
The carry keeps ONLY the readout membrane across control steps, with a learned per-action factor alpha:
    u_start(t) = alpha * u_end(t-1)          (alpha = clamp(alpha_raw, 0, 0.95), alpha_raw initialised to 0)
    u <- d_o u + out(s_tick)  for each of the T ticks;  a_t = u_end(t)
so a_t = d_o^T alpha a_{t-1} + [the S_star readout]. The spiking body (scan encoder, h1-h3, their leaks and thresholds)
is frozen and unchanged; alpha, W_o, b_o and the readout leak d_o are trained (scripts/i9_carry_train.py).
With alpha = 0 and the original readout this is exactly S_star (checked in `selftest`).

Integer version (`CarryInt`): nmc.fpga.dsnn_int.DSNNInt arithmetic with the readout state U carried:
    U_start = rsr(U_end_prev * ALPHA_Q15, 15)   (ALPHA_Q15 = round(alpha 2^15)), everything else identical.
"""
from __future__ import annotations

import copy
import os
import sys

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from nmc.locomotion.terrain_students import load_student  # noqa: E402

ALPHA_MAX = 0.95


def _local(path):
    """checkpoints store WSL paths (/mnt/c/...); map them when loading on Windows."""
    if not os.path.exists(path) and path.startswith("/mnt/c/"):
        return "C:/" + path[len("/mnt/c/"):]
    return path


class CarryStudent(nn.Module):
    def __init__(self, base_path: str, device="cpu"):
        super().__init__()
        self.base = load_student(base_path, device)
        for p in self.base.parameters():
            p.requires_grad_(False)
        net = self.base.net
        assert self.base.direct and net.readout == "mem" and not net.carry and net.enc is not None
        # trainable readout copies (the frozen originals stay in self.base for reference)
        self.out = copy.deepcopy(net.out)
        self.p_do = nn.Parameter(net.p_do.detach().clone())
        self.alpha_raw = nn.Parameter(torch.zeros(12, device=device))
        for p in self.out.parameters():
            p.requires_grad_(True)
        self.base_path = base_path

    @property
    def alpha(self):
        return self.alpha_raw.clamp(0.0, ALPHA_MAX)

    def normalize(self, obs):
        return self.base.normalize(obs)

    @torch.no_grad()
    def body_spikes(self, xn):
        """h3 spikes per tick (T, B, 256) of the frozen body + per-population spike counts (for rates)."""
        net = self.base.net
        st = net.zero_state(xn.shape[0], xn.device, xn.dtype)
        i_enc = net.enc.current(xn[:, net.proprio_dim:])
        i_p = net.fuse_p(xn[:, :net.proprio_dim])
        out, counts = [], [0.0] * (1 + len(net.layers))
        for _t in range(net.T):
            s_e = net.enc.tick(i_enc, st, "e_")
            counts[0] += float(s_e.sum())
            cur = net.layers[0].current(s_e) + i_p
            s = None
            for k, L in enumerate(net.layers):
                if k > 0:
                    cur = L.current(s)
                s = L.tick(cur, st, f"h{k}_")
                counts[k + 1] += float(s.sum())
            out.append(s)
        return torch.stack(out, 0), counts

    def readout(self, spk, u_prev):
        """spk (T, B, 256); u_prev (B, 12) = previous step's final membrane. Differentiable in alpha, W_o, b_o, d_o."""
        d_o = torch.sigmoid(self.p_do)
        u = self.alpha * u_prev
        for t in range(spk.shape[0]):
            u = d_o * u + self.out(spk[t])
        return u


class CarryRunner:
    """closed-loop runner with the PolicyRunner interface (act / reset / spike_rates)."""

    def __init__(self, path, N, device):
        blob = torch.load(path, map_location=device, weights_only=False)
        self.m = CarryStudent(_local(blob["base_path"]),
                              device)
        self.m.load_state_dict(blob["state_dict"])
        self.m.eval()
        self.N, self.dev = N, device
        self.u = torch.zeros(N, 12, device=device)
        self.pending = torch.ones(N, dtype=torch.bool, device=device)
        self.counts, self.count_steps = None, 0
        self.student = None

    def reset(self, mask):
        if mask is None:
            self.pending[:] = True
        else:
            self.pending |= mask

    @torch.no_grad()
    def act(self, obs, record=False):
        self.u = torch.where(self.pending.unsqueeze(1), torch.zeros_like(self.u), self.u)
        self.pending[:] = False
        spk, c = self.m.body_spikes(self.m.normalize(obs))
        self.u = self.m.readout(spk, self.u)
        import numpy as np
        c = np.asarray(c, dtype=np.float64)
        self.counts = c if self.counts is None else self.counts + c
        self.count_steps += obs.shape[0]
        return self.u

    def spike_rates(self):
        if self.counts is None:
            return None
        sizes = self.m.base.layer_sizes()
        T = self.m.base.net.T
        return [float(c / (self.count_steps * T * n)) for c, n in zip(self.counts, sizes)]


def carry_as_student(m: CarryStudent):
    """plain S_star copy with the carry model's readout weights (for DSNNInt construction)."""
    s = copy.deepcopy(m.base)
    with torch.no_grad():
        s.net.out.weight.copy_(m.out.weight)
        s.net.out.bias.copy_(m.out.bias)
        s.net.p_do.copy_(m.p_do)
    return s


class CarryInt:
    """true integer version (DSNNInt numerics + carried readout U with a Q.15 alpha)."""

    def __init__(self, path, N, device):
        from nmc.fpga.dsnn_int import DSNNInt, _rsr
        self._rsr = _rsr
        blob = torch.load(path, map_location=device, weights_only=False)
        m = CarryStudent(_local(blob["base_path"]),
                         device)
        m.load_state_dict(blob["state_dict"])
        self.q = DSNNInt(carry_as_student(m), device=device)
        self.ALPHA = torch.round(m.alpha.detach().double() * 2 ** self.q.FL).long().to(device)
        self.U = torch.zeros(N, 12, dtype=torch.long, device=device)
        self.pending = torch.ones(N, dtype=torch.bool, device=device)
        self.student = None

    def reset(self, mask):
        if mask is None:
            self.pending[:] = True
        else:
            self.pending |= mask

    @torch.no_grad()
    def act(self, obs, record=False):
        q = self.q
        self.U = torch.where(self.pending.unsqueeze(1), torch.zeros_like(self.U), self.U)
        self.pending[:] = False
        XQ = q.quant_input(obs)
        # DSNNInt.step_q with the readout state initialised from the carried U (copied, not changed)
        B = XQ.shape[0]
        rsr = self._rsr
        IE = q._mm(q.We, XQ[:, q.P:]) + q.BE
        IP = rsr(q._mm(q.Wp, XQ[:, :q.P]) * q.RP, q.SR) + q.B[0]
        z = lambda n: torch.zeros(B, n, dtype=torch.long, device=XQ.device)  # noqa: E731
        Ce, Ve, Se = z(q.sizes[0]), z(q.sizes[0]), z(q.sizes[0])
        C = [z(n) for n in q.sizes[1:]]; V = [z(n) for n in q.sizes[1:]]; S = [z(n) for n in q.sizes[1:]]
        U = rsr(self.U * self.ALPHA, q.FL)
        counts = torch.zeros(len(q.sizes), dtype=torch.float64, device=XQ.device)
        for _t in range(q.T):
            Ce = q._sat(rsr(Ce * q.DCe, q.FL) + IE, q.CUR_BITS)
            Ve = q._sat(torch.where(Se > 0, torch.zeros_like(Ve), rsr(Ve * q.DVe, q.FL)) + Ce, q.VOLT_BITS)
            Se = (Ve >= q.THe).long(); counts[0] += Se.sum()
            s_in = Se
            for k in range(3):
                I = (q._mm(q.W[k], s_in) << q.M) + (IP if k == 0 else q.B[k])
                C[k] = q._sat(rsr(C[k] * q.DC[k], q.FL) + I, q.CUR_BITS)
                V[k] = q._sat(torch.where(S[k] > 0, torch.zeros_like(V[k]), rsr(V[k] * q.DV[k], q.FL)) + C[k], q.VOLT_BITS)
                S[k] = (V[k] >= q.TH[k]).long(); counts[k + 1] += S[k].sum()
                s_in = S[k]
            U = q._sat(rsr(U * q.DO, q.FL) + (q._mm(q.Wo, s_in) << q.M) + q.BO, q.CUR_BITS)
        q._track("out_u", U)
        self.U = U
        ACT = rsr(U * q.MD, q.SD)
        q.counts += counts.cpu().numpy(); q.n_samples += B
        return (ACT.double() / 2 ** q.FA).float()

    def spike_rates(self):
        return self.q.spike_rates()


def selftest(base_path, n=256):
    """alpha = 0 and the original readout reproduce S_star exactly; the integer carry with alpha = 0 equals DSNNInt."""
    from nmc.fpga.dsnn_int import DSNNInt
    m = CarryStudent(base_path)
    g = torch.Generator().manual_seed(0)
    obs = torch.randn(n, 235, generator=g) * 0.3
    obs[:, 8] -= 1.0
    with torch.no_grad():
        a0 = m.base.step(m.normalize(obs), None)[0]
        spk, _ = m.body_spikes(m.normalize(obs))
        a1 = m.readout(spk, torch.randn(n, 12))
        a_int = DSNNInt(m.base).act(obs)
    return dict(max_abs_float=float((a0 - a1).abs().max()), int_ref_mae_vs_float=float((a_int - a0).abs().mean()))


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "assets/t1_terrain/t1s_final/S_star_g1none_it150.pt")
    print(selftest(p))
