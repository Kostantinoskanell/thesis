"""F5 task 5: integer-only golden model of the L-ReS-RMA locomotion adapter (D43, src/nmc/locomotion/lrtma.py):
the 32-feature reafference extractor (`LocoReafferenceExtractor`) + the 96-neuron dual-bank bipolar ALIF adapter
(`LocoReSRMA`) with its e_hat readout. Bit-exact reference of fpga/hls/loco_adapter.cpp.

Scope = what the locked D43 configuration uses (`use_manifold=False`, scripts/lrtma_eval.py): only e_hat (6) feeds
Pathway A (`physics_compensate_action`), so the z readout (fc_z, tanh) is not built. Pathway A itself (per-leg
1/g gain, clip) stays on the host here, as does the extractor's unused `ema_qd_rms` state (no output depends on it).

Input: the walker's own int16 observation words obs_q (walker_int Q formats: linvel Q.12, gyro Q.11, gravity Q.14,
joint pos Q.13 (= 2 q in Q.12), joint vel Q.10, last action Q.12, command Q.13).
Extractor (features in Q.12, EMA states in Q.16; rsr = round-half-up shift; div = floor(num 2^12 / den) on
non-negative operands, sdiv = sign(num) div(|num|, den); isqrt = floor square root; med4 = rsr(b + c, 1) of the
sorted middle two):
  r_q   = clip(a - 2q - rsr(qd K_QD, 16), +-3) (0 on the first step), K_QD = round(0.08 2^16)
  per leg (3 joints): sums of |r|, |a|, r a, a^2, qd^2; sag = rsr(r_thigh - r_calf, 1); qd_rms = isqrt(mean qd^2 + 1)
  EMA  e += rsr(A (x - e), 16), A = round(0.04 2^16) (gait) / round(0.03 2^16) (slow); means of 3 by a constant
  ratios stiff = clip(div(ema_rq, ema_act + 0.25) - 0.35, -1, 2.5); under = clip(sdiv(ema_urn, ema_urd + 0.08) - 0.2,
  -1, 2.5); slip_v = clip(div(ema_v, ema_c + 0.25) - 0.2, -0.5, 2.5); slip_w = clip(div(ema_w, ema_cw + 0.3) - 0.15,
  -0.5, 2.5); planar = isqrt(ex^2 + ey^2 + 17), cmd_xy = isqrt(cx^2 + cy^2 + 17) (Q.24 + 1e-6)
Adapter (state Q.16, saturated to int24 like D43's `_q24`; int8 per-tensor weights; spikes s in {-1, 0, +1}):
  inp  = rsr(sum_i Wi x_i MI, SI) + rsr(sum_k s_k Wr MR, SR)
  mem  = sat24(rsr(BETA mem, 16) + inp);  thr = VTH + rsr(BA a, 16)
  s    = +1 if mem > thr, -1 if mem < -thr, else 0;  mem = sat24(mem - s thr)
  a    = sat24(rsr(RHO a, 16) + |s| 2^16)
  oute = sat24(rsr(BE oute, 16) + rsr(sum_j s_j We MBE, SE));  e_hat = max(oute, 0)  (Q.16)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nmc.fpga.fixed_point import quantise_weights

ACT2OBS = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8], dtype=np.int64)
NF = 32
NH = 96
NE = 6
FQ = 12          # feature format
FSQ = 16         # EMA / adapter state format
OUT_WORDS = NE + 2 + 4
HDR_WORDS = 16
MAGIC = 0x4C414441   # "LADA"


def rsr(x, k):
    x = np.asarray(x, np.int64)
    if k > 0:
        return (x + (np.int64(1) << np.int64(k - 1))) >> np.int64(k)
    return x


def clip(x, lo, hi):
    return np.clip(np.asarray(x, np.int64), lo, hi)


def udiv(num, den):
    """floor(num 2^12 / den), num >= 0, den > 0."""
    return (np.asarray(num, np.int64) << np.int64(FQ)) // np.asarray(den, np.int64)


def sdiv(num, den):
    num = np.asarray(num, np.int64)
    q = udiv(np.abs(num), den)
    return np.where(num < 0, -q, q)


def isqrt(x):
    """floor(sqrt(x)) for 0 <= x < 2^40 (exact integer Newton/bitwise result)."""
    x = np.asarray(x, np.int64)
    r = np.floor(np.sqrt(x.astype(np.float64))).astype(np.int64)
    r = np.where((r + 1) * (r + 1) <= x, r + 1, r)
    r = np.where(r * r > x, r - 1, r)
    return r


def med4(v):
    s = np.sort(v, axis=1)
    return rsr(s[:, 1] + s[:, 2], 1)


def fletcher(x):
    x = np.asarray(x, np.int64) & 0xFFFFFFFF
    w = np.arange(x.shape[1], 0, -1, dtype=np.int64)
    return (x * w[None, :]).sum(1) & 0xFFFFFFFF


Q = lambda v, f: int(round(v * 2 ** f))
K_QD = Q(0.08, 16)
K3_20 = Q(1 / 3, 20)       # Q.12 sum of 3 -> Q.16 mean: rsr(sum K3_20, 16)
K3_16 = Q(1 / 3, 16)       # Q.24 sum of 3 -> Q.16 mean: rsr(sum K3_16, 24); Q.20 sum -> Q.20 mean: rsr(., 16)
A_G = Q(0.04, 16)
A_S = Q(0.03, 16)
K04 = Q(0.4, 16)
K0075 = Q(0.075, 16)


@dataclass
class AdapterIntParams:
    Wi: np.ndarray      # (96, 32) int8
    Wr: np.ndarray      # (96, 96) int8
    We: np.ndarray      # (6, 96) int8
    MI: int
    SI: int
    MR: int
    SR: int
    BETA: np.ndarray    # (96,) Q.16
    RHO: np.ndarray
    BA: np.ndarray
    VTH: np.ndarray
    BE: np.ndarray      # (6,) Q.16
    MBE: np.ndarray     # (6,)
    SE: int
    scales: dict

    def header(self):
        h = np.zeros(HDR_WORDS, np.int64)
        h[:7] = [MAGIC, 1, self.MI, self.SI, self.MR, self.SR, self.SE]
        return h


def _shift_for(m: float, base: int, mbits: int = 17) -> int:
    """Largest S with round(m 2^(base + S)) < 2^mbits (17-bit unsigned requant multiplier)."""
    S = 0
    while round(m * 2 ** (base + S + 1)) < 2 ** mbits:
        S += 1
    while S > 0 and round(m * 2 ** (base + S)) >= 2 ** mbits:
        S -= 1
    return S


def build_adapter_params(ckpt: str) -> AdapterIntParams:
    import torch
    ad = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = {k: v.numpy().astype(np.float64) for k, v in ad["state_dict"].items()}
    assert int(ad["in_dim"]) == NF and int(ad["hidden"]) == NH and not ad.get("use_raw", False)
    qi, si = quantise_weights(sd["fc_in.weight"], 8); qr, sr = quantise_weights(sd["fc_rec.weight"], 8)
    qe, se = quantise_weights(sd["fc_e.weight"], 8)
    si, sr, se = float(si[0]), float(sr[0]), float(se[0])
    be = 0.40 + 0.58 / (1.0 + np.exp(-sd["raw_beta_e"]))
    SI, SR = _shift_for(si, FSQ - FQ), _shift_for(sr, FSQ)
    SE = _shift_for(float(((1.0 - be) * se).max()), 16)
    p = AdapterIntParams(
        Wi=qi, Wr=qr, We=qe,
        MI=Q(si, FSQ - FQ + SI), SI=SI, MR=Q(sr, FSQ + SR), SR=SR,
        BETA=np.rint(sd["beta"] * 2 ** 16).astype(np.int64), RHO=np.rint(sd["rho"] * 2 ** 16).astype(np.int64),
        BA=np.rint(sd["beta_adapt"] * 2 ** 16).astype(np.int64), VTH=np.rint(sd["v_th"] * 2 ** 16).astype(np.int64),
        BE=np.rint(be * 2 ** 16).astype(np.int64), MBE=np.rint((1.0 - be) * se * 2 ** (16 + SE)).astype(np.int64),
        SE=SE, scales=dict(s_in=si, s_rec=sr, s_e=se))
    assert 2 ** 15 <= p.MI < 2 ** 17 and 2 ** 15 <= p.MR < 2 ** 17 and np.all((p.MBE > 0) & (p.MBE < 2 ** 17))
    for v in (p.BETA, p.RHO, p.BA, p.VTH, p.BE):
        assert np.all((v >= 0) & (v <= 2 ** 16))
    return p


S24 = (1 << 23) - 1


class LocoAdapterInt:
    """Batched integer extractor + adapter. step(obs_q (B,48) int16 values, first (B,) bool) -> dict."""

    def __init__(self, p: AdapterIntParams):
        self.p = p
        self.ranges = {}
        self.sat = 0
        self.reset(1)

    def _rng(self, name, x):
        x = np.asarray(x)
        lo, hi = int(x.min()), int(x.max())
        r = self.ranges.get(name)
        self.ranges[name] = [lo, hi] if r is None else [min(r[0], lo), max(r[1], hi)]

    def reset(self, n, mask=None):
        z = lambda *s: np.zeros((n,) + s, np.int64)
        if mask is None or getattr(self, "_n", None) != n:
            self._n = n
            self.e_rq, self.e_act, self.e_urn, self.e_urd, self.e_sag = z(4), z(4), z(4), z(4), z(4)
            self.e_vel, self.e_v, self.e_c, self.e_w, self.e_cw, self.e_slip = z(3), z(), z(), z(), z(), z()
            self.mem, self.a, self.spk, self.oute = z(NH), z(NH), z(NH), z(NE)
        else:
            m = np.asarray(mask, bool)
            for x in (self.e_rq, self.e_act, self.e_urn, self.e_urd, self.e_sag, self.e_vel, self.e_v, self.e_c,
                      self.e_w, self.e_cw, self.e_slip, self.mem, self.a, self.spk, self.oute):
                x[m] = 0

    def _sat24(self, x):
        x = np.asarray(x, np.int64)
        self.sat += int(np.count_nonzero((x > S24) | (x < -S24 - 1)))
        return np.clip(x, -S24 - 1, S24)

    def features(self, obs_q, first):
        o = np.asarray(obs_q, np.int64)
        B = o.shape[0]
        if first is not None and np.any(first):
            self.reset(B, mask=np.asarray(first, bool))
        lv = o[:, 0:3]
        gy = o[:, 3:6] << 1
        gr = rsr(o[:, 6:9], 2)
        q2 = o[:, 9:21][:, ACT2OBS]
        qd = o[:, 21:33][:, ACT2OBS]
        a = o[:, 33:45]
        c = rsr(o[:, 45:48], 1)
        r = clip(a - q2 - rsr(qd * K_QD, 16), -3 * 4096, 3 * 4096)
        if first is not None:
            r = np.where(np.asarray(first, bool)[:, None], 0, r)
        self._rng("r_q", r)
        rl, al, ql = r.reshape(B, 4, 3), a.reshape(B, 4, 3), qd.reshape(B, 4, 3)
        rq_abs = rsr(np.abs(rl).sum(2) * K3_20, 16)
        act_abs = rsr(np.abs(al).sum(2) * K3_20, 16)
        urn = rsr((rl * al).sum(2) * K3_16, 24)
        urd = rsr((al * al).sum(2) * K3_16, 24)
        sag = rsr(rl[:, :, 1] - rl[:, :, 2], 1) << 4
        qd2m = rsr((ql * ql).sum(2) * K3_16, 16)
        qd_rms = isqrt(qd2m + 1)                                         # Q.10
        self._rng("urn_x", urn); self._rng("urd_x", urd); self._rng("qd2m", qd2m)
        ema = lambda e, x, A: e + rsr(A * (x - e), 16)
        self.e_rq = ema(self.e_rq, rq_abs, A_G); self.e_act = ema(self.e_act, act_abs, A_G)
        self.e_urn = ema(self.e_urn, urn, A_G); self.e_urd = ema(self.e_urd, urd, A_G)
        self.e_sag = ema(self.e_sag, sag, A_G)
        stiff = clip(udiv(self.e_rq, self.e_act + Q(0.25, 16)) - Q(0.35, 12), -4096, Q(2.5, 12))
        stiff_rel = stiff - med4(stiff)[:, None]
        under = clip(sdiv(self.e_urn, self.e_urd + Q(0.08, 16)) - Q(0.2, 12), -4096, Q(2.5, 12))
        under_rel = under - med4(under)[:, None]
        ex, ey, ew = lv[:, 0] - c[:, 0], lv[:, 1] - c[:, 1], gy[:, 2] - c[:, 2]
        ve = clip(np.stack([ex, ey, ew], 1), -Q(2.5, 12), Q(2.5, 12))
        self.e_vel = ema(self.e_vel, ve << 4, A_S)
        pe = isqrt(ex * ex + ey * ey + 17)
        cxy = isqrt(c[:, 0] * c[:, 0] + c[:, 1] * c[:, 1] + 17)
        we, cw = np.abs(ew), np.abs(c[:, 2])
        self.e_v = ema(self.e_v, pe << 4, A_S); self.e_c = ema(self.e_c, cxy << 4, A_S)
        self.e_w = ema(self.e_w, we << 4, A_S); self.e_cw = ema(self.e_cw, cw << 4, A_S)
        slip_v = clip(udiv(self.e_v, self.e_c + Q(0.25, 16)) - Q(0.2, 12), -Q(0.5, 12), Q(2.5, 12))
        slip_w = clip(udiv(self.e_w, self.e_cw + Q(0.3, 16)) - Q(0.15, 12), -Q(0.5, 12), Q(2.5, 12))
        qd_mean = rsr(qd_rms.sum(1), 2)
        slip_inst = clip(rsr(pe * qd_mean, 12), 0, 3 * 4096)
        self.e_slip = ema(self.e_slip, slip_inst << 4, A_S)
        f31 = clip(rsr(self.e_slip, 4) + rsr(self.e_sag.sum(1) * K0075, 20) + rsr(np.abs(gr[:, 0]), 1),
                   -2 * 4096, 3 * 4096)
        x = np.concatenate([rsr(r * K04, 16), stiff, rsr(3 * stiff_rel, 1), under, rsr(3 * under_rel, 1),
                            rsr(self.e_vel[:, 2:3], 4), slip_v[:, None], slip_w[:, None], f31[:, None]], 1)
        for nm, v in [("e_rq", self.e_rq), ("e_act", self.e_act), ("e_urn", self.e_urn), ("e_urd", self.e_urd),
                      ("e_sag", self.e_sag), ("e_vel", self.e_vel), ("e_v", self.e_v), ("e_c", self.e_c),
                      ("e_w", self.e_w), ("e_cw", self.e_cw), ("e_slip", self.e_slip), ("pe", pe), ("cxy", cxy),
                      ("qd_rms", qd_rms), ("feat", x)]:
            self._rng(nm, v)
        return x

    def step(self, obs_q, first=None):
        p = self.p
        x = self.features(obs_q, first)
        acc_i = x @ p.Wi.T
        acc_r = self.spk @ p.Wr.T
        inp = rsr(acc_i * p.MI, p.SI) + rsr(acc_r * p.MR, p.SR)
        mem = self._sat24(rsr(p.BETA[None] * self.mem, 16) + inp)
        thr = p.VTH[None] + rsr(p.BA[None] * self.a, 16)
        s = np.where(mem > thr, 1, np.where(mem < -thr, -1, 0)).astype(np.int64)
        mem = self._sat24(mem - s * thr)
        a = self._sat24(rsr(p.RHO[None] * self.a, 16) + (np.abs(s) << 16))
        acc_e = s @ p.We.T
        oute = self._sat24(rsr(p.BE[None] * self.oute, 16) + rsr(acc_e * p.MBE[None], p.SE))
        for nm, v in [("acc_i", acc_i), ("acc_r", acc_r), ("inp", inp), ("mem", mem), ("thr", thr), ("a", a),
                      ("acc_e", acc_e), ("oute", oute)]:
            self._rng(nm, v)
        self.mem, self.a, self.spk, self.oute = mem, a, s, oute
        e_hat = np.maximum(oute, 0)
        return dict(e_hat=e_hat, feat=x, n_pos=(s > 0).sum(1), n_neg=(s < 0).sum(1),
                    chk=np.stack([fletcher(x), fletcher(mem), fletcher(a), fletcher(oute)], 1))

    @staticmethod
    def out_words(o, b):
        w = np.concatenate([o["e_hat"][b], [o["n_pos"][b], o["n_neg"][b]], o["chk"][b]]).astype(np.int64)
        return (w & 0xFFFFFFFF).astype(np.uint32)
