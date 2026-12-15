"""T1C: integer-only forward pass of the T1-S perceptive spiking walker S_star (`p_dsnn+scan64+nc`,
`nmc.locomotion.terrain_snn2.DirectSNN`: 64-LIF scan encoder, LIF 256-256-256, membrane readout, T = 2, no carry).

This is the arithmetic an FPGA would run (F5 conventions: int8 weights, integer state, `rsr` = round-half-up arithmetic
shift, constant multiply-shifts for leaks and re-scaling). It is NOT fake-quant in float: after the host boundary every
value is an integer and every operation is an integer add / multiply / shift / compare.

Numerics (per 50 Hz control step; every state is reset at the step start because the actor has no carried state):
  host:  xn = clamp((obs - mean) / (std + 0.01), -6, 6)              float normalisation on the host (the PS side)
         XQ = sat16(round(xn * 2^FXI))                                int16 Q.FXI (FXI = 12; |xn| <= 6 -> fits)
  weights: per-output-row symmetric int8, exactly the QAT grid (terrain_qat.FakeQuantRow):
         s_row = max|w_row| / 127, Wq = clamp(round(w / s_row), -127, 127)
  scan encoder (64 LIF; unit u_e[j] = s_e[j] 2^-FXI):
         IE   = sum_i We[j,i] XQ[187 scan inputs] + BE[j]             once per step, held over the T ticks
  h0 (256 LIF; unit u_0[j] = s_0[j] 2^-M):
         IP   = rsr(sum_i Wp[j,i] XQ[48 proprio] * RP[j], SR) + B0[j]  RP = round(s_p / s_0 2^(M - FXI + SR)); held
  per tick t = 0..T-1, LIF layer with input current I (int):
         C = rsr(C * DC, 15) + I;  V = (S ? 0 : rsr(V * DV, 15)) + C;  S = V >= TH
         DC = round(d_c 2^15), DV = round(d_v 2^15), TH = round(theta / u) (per neuron; learned leak / threshold)
         enc: I = IE;  h0: I = (sum_{spiking e} W0[j,e] << M) + IP;  h1, h2: I = (sum_{spiking} Wk[j,i] << M) + Bk[j]
  readout (12 leaky integrators; unit u_o[a] = s_o[a] 2^-M):
         U = rsr(U * DO, 15) + (sum_{spiking h2} Wo[a,i] << M) + BO[a]
         ACT = rsr(U * MD, SD)   MD = round(u_o 2^(FA + SD))          Q.FA (FA = 12)
  host:  action = ACT / 2^FA
Biases: B = round(b / u) in the layer's unit. State words are checked against CUR_BITS / VOLT_BITS (saturating,
counted); the observed maxima are reported (`range_stats`) so the bit widths can be narrowed later (F4 practice).

Two implementations: `DSNNInt.step` (torch; integer matmuls done in float64, which is exact here because every
operand is an integer and every partial sum is < 2^53) and `DSNNInt.step_np` (numpy int64 reference). `selftest`
checks that they are bit-identical.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def quant_rows(w: torch.Tensor, bits: int = 8):
    """Per-output-row symmetric quantisation, identical to terrain_qat.FakeQuantRow (float32 arithmetic)."""
    q = 2 ** (bits - 1) - 1
    w = w.detach().float()
    sc = w.abs().amax(1, keepdim=True).clamp(min=1e-8) / q
    wq = (w / sc).round().clamp(-q, q)
    return wq.to(torch.int64), sc.squeeze(1).double()


def _rsr(x: torch.Tensor, k: int) -> torch.Tensor:
    return (x + (1 << (k - 1))) >> k if k > 0 else x


def _rsr_np(x, k):
    x = np.asarray(x, np.int64)
    return (x + (np.int64(1) << np.int64(k - 1))) >> np.int64(k) if k > 0 else x


class DSNNInt:
    def __init__(self, student, M=8, FXI=12, SR=20, FA=12, SD=24, FL=15, CUR_BITS=32, VOLT_BITS=32, device="cpu"):
        net = student.net
        assert student.direct and net.enc is not None and net.readout == "mem" and not net.carry, student.arm
        assert not net.layers[0].alif and net.layers[0].bn is None
        self.T, self.M, self.FXI, self.SR, self.FA, self.SD, self.FL = net.T, M, FXI, SR, FA, SD, FL
        self.CUR_BITS, self.VOLT_BITS = CUR_BITS, VOLT_BITS
        self.dev = device
        self.P = net.proprio_dim
        self.mean = student.obs_mean.detach().float().to(device)
        self.std = student.obs_std.detach().float().to(device)
        d = lambda t: t.to(device)  # noqa: E731

        def lif_consts(L, unit):
            dc = torch.sigmoid(L.p_dc.detach()).double()
            dv = torch.sigmoid(L.p_dv.detach()).double()
            th = (F.softplus(L.p_th.detach()) + 1e-3).double()
            return (d(torch.round(dc * 2 ** FL).long()), d(torch.round(dv * 2 ** FL).long()),
                    d(torch.round(th / unit).long()))

        # scan encoder
        We, se = quant_rows(net.enc.fc.weight)
        ue = se * 2.0 ** -FXI
        self.We, self.BE = d(We), d(torch.round(net.enc.fc.bias.detach().double() / ue).long())
        self.DCe, self.DVe, self.THe = lif_consts(net.enc, ue)
        # h0: spikes of the encoder + proprio current
        W0, s0 = quant_rows(net.layers[0].fc.weight)
        Wp, sp = quant_rows(net.fuse_p.weight)
        u0 = s0 * 2.0 ** -M
        self.W = [d(W0)]
        self.B = [d(torch.round(net.layers[0].fc.bias.detach().double() / u0).long())]
        self.RP = d(torch.round(sp / s0 * 2.0 ** (M - FXI + SR)).long())
        self.Wp = d(Wp)
        c = [lif_consts(net.layers[0], u0)]
        for L in net.layers[1:]:
            Wk, sk = quant_rows(L.fc.weight)
            uk = sk * 2.0 ** -M
            self.W.append(d(Wk))
            self.B.append(d(torch.round(L.fc.bias.detach().double() / uk).long()))
            c.append(lif_consts(L, uk))
        self.DC, self.DV, self.TH = [x[0] for x in c], [x[1] for x in c], [x[2] for x in c]
        Wo, so = quant_rows(net.out.weight)
        uo = so * 2.0 ** -M
        self.Wo, self.BO = d(Wo), d(torch.round(net.out.bias.detach().double() / uo).long())
        self.DO = d(torch.round(torch.sigmoid(net.p_do.detach()).double() * 2 ** FL).long())
        self.MD = d(torch.round(uo * 2.0 ** (FA + SD)).long())
        self.sizes = [net.enc.n] + [L.n for L in net.layers]
        self.reset_stats()

    # ------------------------------------------------------------------ helpers
    def reset_stats(self):
        self.counts = np.zeros(len(self.sizes))
        self.n_samples = 0
        self.max_abs = {}
        self.sat = 0

    def _track(self, name, x):
        m = int(x.abs().max()) if x.numel() else 0
        if m > self.max_abs.get(name, 0):
            self.max_abs[name] = m

    def _sat(self, x, bits):
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        self.sat += int(((x < lo) | (x > hi)).sum())
        return x.clamp(lo, hi)

    @staticmethod
    def _mm(Wq, X):
        """exact integer matmul X @ Wq^T via float64 (|partial sums| < 2^53)."""
        return torch.round(X.double() @ Wq.double().t()).long()

    def quant_input(self, obs235: torch.Tensor) -> torch.Tensor:
        xn = ((obs235.float().to(self.dev) - self.mean) / (self.std + 1e-2)).clamp(-6.0, 6.0)
        return torch.round(xn.double() * 2 ** self.FXI).long().clamp(-32768, 32767)

    def range_stats(self):
        bits = {k: int(np.ceil(np.log2(v + 1))) + 1 for k, v in self.max_abs.items()}
        return dict(max_abs=self.max_abs, signed_bits=bits, saturations=self.sat)

    # ------------------------------------------------------------------ torch step
    @torch.no_grad()
    def step_q(self, XQ: torch.Tensor, track=True):
        """XQ: (B, 235) int64 Q.FXI. Returns ACT (B, 12) int64 Q.FA and per-population spike counts (summed)."""
        B = XQ.shape[0]
        IE = self._mm(self.We, XQ[:, self.P:]) + self.BE
        IP = _rsr(self._mm(self.Wp, XQ[:, :self.P]) * self.RP, self.SR) + self.B[0]
        z = lambda n: torch.zeros(B, n, dtype=torch.long, device=XQ.device)  # noqa: E731
        Ce, Ve, Se = z(self.sizes[0]), z(self.sizes[0]), z(self.sizes[0])
        C = [z(n) for n in self.sizes[1:]]
        V = [z(n) for n in self.sizes[1:]]
        S = [z(n) for n in self.sizes[1:]]
        U = z(12)
        counts = torch.zeros(len(self.sizes), dtype=torch.float64, device=XQ.device)
        M, FL = self.M, self.FL
        for _t in range(self.T):
            Ce = self._sat(_rsr(Ce * self.DCe, FL) + IE, self.CUR_BITS)
            Ve = self._sat(torch.where(Se > 0, torch.zeros_like(Ve), _rsr(Ve * self.DVe, FL)) + Ce, self.VOLT_BITS)
            Se = (Ve >= self.THe).long()
            counts[0] += Se.sum()
            if track:
                self._track("enc_cur", Ce); self._track("enc_volt", Ve); self._track("enc_in", IE)
            s_in = Se
            for k in range(3):
                acc = self._mm(self.W[k], s_in)
                I = (acc << M) + (IP if k == 0 else self.B[k])
                C[k] = self._sat(_rsr(C[k] * self.DC[k], FL) + I, self.CUR_BITS)
                V[k] = self._sat(torch.where(S[k] > 0, torch.zeros_like(V[k]), _rsr(V[k] * self.DV[k], FL)) + C[k],
                                 self.VOLT_BITS)
                S[k] = (V[k] >= self.TH[k]).long()
                counts[k + 1] += S[k].sum()
                if track:
                    self._track(f"h{k}_cur", C[k]); self._track(f"h{k}_volt", V[k]); self._track(f"h{k}_acc", acc)
                s_in = S[k]
            U = self._sat(_rsr(U * self.DO, FL) + (self._mm(self.Wo, s_in) << M) + self.BO, self.CUR_BITS)
            if track:
                self._track("out_u", U)
        ACT = _rsr(U * self.MD, self.SD)
        if track:
            self._track("act", ACT); self._track("ip", IP)
        self.counts += counts.cpu().numpy()
        self.n_samples += B
        return ACT, counts

    @torch.no_grad()
    def act(self, obs235: torch.Tensor) -> torch.Tensor:
        ACT, _ = self.step_q(self.quant_input(obs235))
        return (ACT.double() / 2 ** self.FA).float()

    def spike_rates(self):
        """per-population hard spike rate per tick [enc, h1, h2, h3] (same convention as PolicyRunner)."""
        if self.n_samples == 0:
            return None
        return [float(c / (self.n_samples * self.T * n)) for c, n in zip(self.counts, self.sizes)]

    # ------------------------------------------------------------------ numpy reference
    def step_np(self, XQ: np.ndarray):
        g = lambda t: t.cpu().numpy().astype(np.int64)  # noqa: E731
        XQ = np.asarray(XQ, np.int64)
        B = XQ.shape[0]
        lo32, hi32 = -(1 << 31), (1 << 31) - 1
        cl = lambda x: np.clip(x, lo32, hi32)  # noqa: E731
        IE = XQ[:, self.P:] @ g(self.We).T + g(self.BE)
        IP = _rsr_np((XQ[:, :self.P] @ g(self.Wp).T) * g(self.RP), self.SR) + g(self.B[0])
        Ce = np.zeros((B, self.sizes[0]), np.int64); Ve = Ce.copy(); Se = Ce.copy()
        C = [np.zeros((B, n), np.int64) for n in self.sizes[1:]]
        V = [x.copy() for x in C]; S = [x.copy() for x in C]
        U = np.zeros((B, 12), np.int64)
        for _t in range(self.T):
            Ce = cl(_rsr_np(Ce * g(self.DCe), self.FL) + IE)
            Ve = cl(np.where(Se > 0, 0, _rsr_np(Ve * g(self.DVe), self.FL)) + Ce)
            Se = (Ve >= g(self.THe)).astype(np.int64)
            s_in = Se
            for k in range(3):
                I = ((s_in @ g(self.W[k]).T) << self.M) + (IP if k == 0 else g(self.B[k]))
                C[k] = cl(_rsr_np(C[k] * g(self.DC[k]), self.FL) + I)
                V[k] = cl(np.where(S[k] > 0, 0, _rsr_np(V[k] * g(self.DV[k]), self.FL)) + C[k])
                S[k] = (V[k] >= g(self.TH[k])).astype(np.int64)
                s_in = S[k]
            U = cl(_rsr_np(U * g(self.DO), self.FL) + ((s_in @ g(self.Wo).T) << self.M) + g(self.BO))
        return _rsr_np(U * g(self.MD), self.SD)


def float_fakequant_student(student):
    """Copy of the student with per-row int8 weights (float arithmetic everywhere else): the 'fake-quant' model."""
    import copy
    s = copy.deepcopy(student)
    with torch.no_grad():
        for m in s.modules():
            w = getattr(m, "weight", None)
            if isinstance(w, torch.nn.Parameter) and w.dim() == 2:
                wq, sc = quant_rows(w)
                w.copy_((wq.double() * sc[:, None]).float())
    return s


def selftest(student, n=512, seed=0):
    """bit-exactness torch vs numpy on random normalised inputs + agreement with the float / fake-quant actor."""
    g = torch.Generator().manual_seed(seed)
    m = DSNNInt(student)
    xn = (torch.randn(n, student.in_dim, generator=g) * 1.2).clamp(-6, 6)
    XQ = torch.round(xn.double() * 2 ** m.FXI).long()
    A_t, _ = m.step_q(XQ)
    A_n = m.step_np(XQ.numpy())
    exact = bool(np.array_equal(A_t.numpy(), A_n))
    with torch.no_grad():
        a_f = student.step(xn, None)[0]
        a_q = float_fakequant_student(student).step(xn, None)[0]
    a_i = A_t.double() / 2 ** m.FA
    return dict(bit_exact_torch_vs_numpy=exact, n=n,
                mae_int_vs_fakequant=float((a_i - a_q.double()).abs().mean()),
                mae_int_vs_float=float((a_i - a_f.double()).abs().mean()),
                mae_fakequant_vs_float=float((a_q - a_f).abs().mean()),
                range=m.range_stats(), rates=m.spike_rates())
