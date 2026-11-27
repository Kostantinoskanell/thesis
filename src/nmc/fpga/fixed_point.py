"""D1 -- bit-exact integer golden model of SNN v2 (+ plasticity datapath) for the FPGA core.

Everything in this module is integer arithmetic on numpy int64 arrays (no float on the
datapath; floats only appear when *building* the integer constants from a checkpoint and
when converting integer results back to real units for comparison). The HLS C++ core in
fpga/hls/ implements exactly the same arithmetic and is checked against this model
bit-for-bit on exported test vectors (scripts/f1_export_vectors.py, fpga/hls/tb_snn_core.cpp).

Reference float model: nmc.controllers.snn_v2.SNNv2Controller (== LIFNet._run_membrane),
archive/P2_snn_v2/README.md section 1:
    x (105) = [41 direct analog features in [0,1], 64 sigma-delta event channels n/3]
    layer 0/1 (ALIF, 512):  m = beta m + I;  thr = v_th + beta_a a;  z = [m > thr];
                            m -= z thr;  a = rho a + z          (beta .95, rho .98, beta_a 1.5)
    readout (4, leaky):     o = beta o + W z;  S += o;  logits = S / T;  action = argmax
    T = 5 ticks, all state reset per decision; the layer-0 current is constant over the ticks.

Number formats (FxpConfig; "LSB" = least significant bit, rsr = round-half-up right shift)
---------------------------------------------------------------------------------------
* weights: symmetric int<w_bits> per layer, Wq = clip(rint(W / s), -qmax, qmax),
  qmax = 2^(w_bits-1) - 1, s = max|W| / qmax per tensor (or per output row for the hidden
  layers with per_channel=True). Round-half-to-even at quantisation time (offline).
* direct inputs: unsigned int<x_bits>, full scale 1.0 = 2^x_bits - 1 (s_x = 1/(2^x_bits - 1)),
  xq = clip(rint(f * (2^x_bits - 1))). Event channels carry n/nmax; with nmax = 3 and an even
  x_bits, (2^x_bits - 1) is divisible by 3, so events are EXACT: xq = n * (2^x_bits - 1)/3.
* membrane of layer l: signed int<mem_bits>, saturating (AP_SAT), in units
  u_l = s_l * s_in_l * 2^-F_l (threshold folding: the real value is M * u_l). s_in = s_x for
  layer 0 and 1 (binary spikes) for the others; F_l = frac_bits[l] extra fraction bits.
  Equivalent absolute format: ap_fixed<mem_bits, mem_bits + log2(u_l)> (non-power-of-two
  LSB). The threshold, the adaptation gain and every ThreshAdapt offset are therefore
  per-layer (per-neuron with per_channel) integer constants:
      TH0_j = rint(v_th / u_j),  KA_j = rint(beta_a / u_j).
* leak: M <- rsr(BQ * M, leak_bits) + I,  BQ = rint(beta * 2^leak_bits)  (one DSP multiply).
* adaptation a: unsigned fixed point with adapt_frac_bits (Fa) fraction bits,
      A <- rsr(RQ * A, leak_bits) + z * 2^Fa,  RQ = rint(rho * 2^leak_bits),
  threshold  THR = TH_j + rsr(KA_j * A, Fa).
* spike: z = M > THR (strict, as the float Heaviside); reset: M <- M - z * THR.
* readout: O <- sat(rsr(BQ * O, leak_bits) + (sum_j Wq_kj z_j) << F_2);  S <- sat_out(S + O);
  action = first index of max(S) (torch/numpy argmax tie rule). logits_real = S * u_2 / T.
* rsr(x, k) = (x + 2^(k-1)) >> k with an arithmetic (floor) shift = AP_RND for k > 0.

Sigma-delta LiDAR encoder (integer, SigmaDeltaInt): nearness is quantised to units of
theta / 2^sd_frac_bits (uint16 for theta = 0.01, k = 8: 1.0 = 25600), the accumulator
integrates the per-decision change, n = min(|acc| >> k, nmax) events of sign(acc), and the
accumulator is re-anchored to 0 on an event (send-on-delta), exactly the float rule
(nmc.encoding.lidar_events, mode "sd", leak 1) on a quantised nearness.

Plasticity datapath
-------------------
* ThreshAdaptInt -- the M14 / P3 homeostatic threshold rule (all rates in spike-count units,
  alpha = eta = lam = powers of two -> shifts, 1/(T sigma*) a per-neuron constant). State
  widths: rbar/r* 16 fraction bits, threshold offset 24 fraction bits (int24). Narrower state
  underflows: 8-bit state + round-to-nearest never moves at eta = 2^-10; a 16-bit offset leaves a
  lambda-decay deadband (|dth| < 2^-9 never decays). Variants TA_STATE8 / TA_STATE8_SR /
  TA_DTH8_SR and stochastic=True (sr_shift) are tested in archive/F1_fixed_point section 4.
* e-prop (EPropInt) -- for SNN v2 the e-prop update of a layer whose input is constant over
  the T ticks (the input layer) and of the leaky readout is RANK-1 per decision:
      dW0_ji = eta * P_j * x_i,   P_j = sum_t L0_tj c_t psi_tj (g_t - beta_a h_{t-1,j}),
      h_tj = psi_tj g_t + (rho - psi_tj beta_a) h_{t-1,j},   g_t = sum_{k<=t} beta^k,
      dWo_kj = eta * Lout_k * ebar_j,   ebar_j = (1/T) sum_t zbar_tj,  zbar_t = beta zbar_{t-1} + z_t
  (derivation: zbar_t,i = g_t x_i because x is constant, so every per-synapse trace of
  archive/P2_snn_v2 section 3.1 factorises into x_i times a per-neuron trace). No per-synapse
  eligibility memory is needed. The generic weight-update unit is the ABCD rule
      dW_ji = eta * m * (A post_j pre_i + B pre_i + C post_j + D)
  (abcd_update); e-prop is A = 1, B = C = D = 0, post = P (third factor folded in), pre = x.
  Weights are kept as shadow registers with G guard bits below the int<w_bits> LSB (or are
  updated by stochastic rounding with a counter-based hash = LFSR stand-in, or by plain
  nearest rounding, which loses every sub-LSB update).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

N_LIDAR = 32
N_DIRECT = 41
N_EVENT = 64


# ============================================================================ helpers
def rsr(x, k: int):
    """Round-half-up arithmetic right shift (AP_RND): (x + 2^(k-1)) >> k; k <= 0 -> left shift."""
    x = np.asarray(x, dtype=np.int64)
    if k > 0:
        return (x + (np.int64(1) << np.int64(k - 1))) >> np.int64(k)
    if k < 0:
        return x << np.int64(-k)
    return x


def sat(x, bits: int, counter: list | None = None):
    """Saturate a signed integer array to `bits` bits (AP_SAT). counter[0] += #saturated."""
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    x = np.asarray(x, dtype=np.int64)
    if counter is not None:
        counter[0] += int(np.count_nonzero((x < lo) | (x > hi)))
    return np.clip(x, lo, hi)


def quantise_weights(W: np.ndarray, bits: int, per_channel: bool = False):
    """Symmetric int<bits> quantisation. Returns (Wq int64, scale (rows,) float64)."""
    W = np.asarray(W, dtype=np.float64)
    qmax = (1 << (bits - 1)) - 1
    if per_channel:
        s = np.maximum(np.abs(W).max(axis=1), 1e-12) / qmax
    else:
        s = np.full(W.shape[0], max(float(np.abs(W).max()), 1e-12) / qmax)
    Wq = np.clip(np.rint(W / s[:, None]), -qmax, qmax).astype(np.int64)
    return Wq, s


def hash_u32(a, b, c):
    """Counter-based 32-bit hash (murmur3 fmix32 of a linear mix) -- the stochastic-rounding
    random source (stand-in for a per-lane LFSR; identical in C++). Inputs: uint-like arrays."""
    m = np.uint64(0xFFFFFFFF)
    h = (np.asarray(a, np.uint64) * np.uint64(0x9E3779B1) + np.asarray(b, np.uint64) * np.uint64(0x85EBCA77)
         + np.asarray(c, np.uint64) * np.uint64(0xC2B2AE3D)) & m
    h ^= h >> np.uint64(16)
    h = (h * np.uint64(0x85EBCA6B)) & m
    h ^= h >> np.uint64(13)
    h = (h * np.uint64(0xC2B2AE35)) & m
    h ^= h >> np.uint64(16)
    return h.astype(np.int64)


# ============================================================================ config
@dataclass(frozen=True)
class FxpConfig:
    w_bits: int = 8                      # weight bits (all layers unless w_bits_layers)
    w_bits_layers: tuple | None = None   # per-layer override (l0, l1, readout)
    per_channel: bool = False            # per-output-row scale for the two hidden layers
    x_bits: int = 8                      # direct-input bits (even -> events exact)
    frac_bits: tuple = (0, 8, 8)         # F_l: extra membrane fraction bits per layer
    mem_bits: int = 32                   # membrane / readout register width (saturating)
    out_bits: int = 40                   # readout sum register S width (saturating)
    leak_bits: int = 16                  # fraction bits of beta, rho
    adapt_frac_bits: int = 12            # Fa: fraction bits of the adaptation variable
    sd_frac_bits: int = 8                # nearness quantum = theta / 2^sd_frac_bits

    def bits_of(self, l: int) -> int:
        return int(self.w_bits_layers[l]) if self.w_bits_layers else int(self.w_bits)

    def label(self) -> str:
        wb = "/".join(map(str, self.w_bits_layers)) if self.w_bits_layers else str(self.w_bits)
        return f"int{wb}{'pc' if self.per_channel else ''}"


PRESETS = {
    "int8": FxpConfig(w_bits=8),
    "int6": FxpConfig(w_bits=6),
    "int4": FxpConfig(w_bits=4),
    # saturation stress test of the C-sim (narrow membrane / readout-sum registers)
    "int8_sat": FxpConfig(w_bits=8, mem_bits=18, out_bits=20),
    # high-precision sanity config: must converge to the float model
    "int16": FxpConfig(w_bits=16, x_bits=16, frac_bits=(0, 8, 8), mem_bits=40, out_bits=48,
                       leak_bits=20, adapt_frac_bits=16, sd_frac_bits=12),
}


# ============================================================================ encoders
def quantise_direct(obs, x_bits: int = 8) -> np.ndarray:
    """41 direct features (encode_nav_obs_direct, float32) -> uint<x_bits> (ARM-side preprocessing)."""
    from nmc.encoding.spike_encoding import encode_nav_obs_direct
    f = encode_nav_obs_direct(obs, 1)[0].astype(np.float64)
    full = (1 << x_bits) - 1
    return np.clip(np.rint(f * full), 0, full).astype(np.int64)


def quantise_nearness(obs, theta: float = 0.01, k: int = 8) -> np.ndarray:
    """32 LiDAR rays (range/8 m in obs[:32]) -> nearness in units of theta/2^k (uint16 for k=8)."""
    o = np.asarray(obs, dtype=np.float64)
    near = np.clip(1.0 - o[:N_LIDAR], 0.0, 1.0)
    return np.rint(near * ((1 << k) / theta)).astype(np.int64)


class SigmaDeltaInt:
    """Integer sigma-delta / send-on-delta encoder (mode "sd", leak 1). step(near_q) -> event
    counts (64,) int: [ON(32), OFF(32)], each in 0..nmax. reset() at episode start."""

    def __init__(self, k: int = 8, nmax: int = 3):
        self.k, self.nmax = int(k), int(nmax)
        self.reset()

    def reset(self):
        self.prev = None
        self.acc = np.zeros(N_LIDAR, np.int64)

    def step(self, near_q: np.ndarray) -> np.ndarray:
        near_q = np.asarray(near_q, np.int64)
        out = np.zeros(2 * N_LIDAR, np.int64)
        if self.prev is None:
            self.prev = near_q.copy()
            return out
        self.acc = self.acc + (near_q - self.prev)
        n = np.minimum(np.abs(self.acc) >> self.k, self.nmax)
        fire = n > 0
        out[:N_LIDAR] = np.where(fire & (self.acc > 0), n, 0)
        out[N_LIDAR:] = np.where(fire & (self.acc < 0), n, 0)
        self.acc = np.where(fire, 0, self.acc)
        self.prev = near_q.copy()
        return out


# ============================================================================ network
@dataclass
class FxpParams:
    """All integer constants of one quantised network (what is loaded into the FPGA)."""
    cfg: FxpConfig
    Wq: list                    # [W0q (512,105), W1q (512,512), W2q (4,512)] int64
    scale: list                 # per-row weight scales (float64, for real-unit conversion)
    unit: list                  # per-row membrane LSB in real units (float64)
    TH0: list                   # [l0 (512,), l1 (512,)] int64 base thresholds
    KA: list                    # [l0, l1] int64 adaptation gains
    BQ: int                     # rint(beta 2^leak_bits)
    RQ: int                     # rint(rho 2^leak_bits)
    ev_unit: int                # xq of one event (= (2^x_bits - 1) / nmax)
    T: int = 5
    nmax: int = 3
    theta: float = 0.01
    meta: dict = field(default_factory=dict)


def build_params(weights, cfg: FxpConfig, T: int = 5, beta: float = 0.95, rho: float = 0.98,
                 beta_a: float = 1.5, v_th: float = 1.0, nmax: int = 3, theta: float = 0.01,
                 meta: dict | None = None) -> FxpParams:
    """weights = [W0 (512,105), W1 (512,512), W2 (4,512)] float."""
    if cfg.x_bits % 2 or ((1 << cfg.x_bits) - 1) % nmax:
        raise ValueError("x_bits must make (2^x_bits - 1) divisible by nmax (even x_bits for nmax 3)")
    sx = 1.0 / ((1 << cfg.x_bits) - 1)
    Wq, scale, unit, TH0, KA = [], [], [], [], []
    for l, W in enumerate(weights):
        pc = cfg.per_channel and l < 2
        q, s = quantise_weights(W, cfg.bits_of(l), per_channel=pc)
        Wq.append(q)
        scale.append(s)
        u = s * (sx if l == 0 else 1.0) / float(1 << cfg.frac_bits[l])
        unit.append(u)
        if l < 2:
            TH0.append(np.rint(v_th / u).astype(np.int64))
            KA.append(np.rint(beta_a / u).astype(np.int64))
    # static int64 overflow guard of the reference arithmetic (the HLS widths are derived
    # from the same bounds): leak product, adaptation product, readout sum
    if cfg.mem_bits + cfg.leak_bits > 62 or cfg.out_bits > 62:
        raise ValueError("mem_bits + leak_bits and out_bits must be <= 62 (int64 products)")
    a_max = T << cfg.adapt_frac_bits
    if max(int(k.max()) for k in KA) * a_max >= 1 << 62 or max(int(t.max()) for t in TH0) >= 1 << (cfg.mem_bits - 1):
        raise ValueError("KA * A or the threshold overflows: reduce frac_bits / adapt_frac_bits")
    return FxpParams(cfg=cfg, Wq=Wq, scale=scale, unit=unit, TH0=TH0, KA=KA,
                     BQ=int(round(beta * (1 << cfg.leak_bits))),
                     RQ=int(round(rho * (1 << cfg.leak_bits))),
                     ev_unit=((1 << cfg.x_bits) - 1) // nmax, T=T, nmax=nmax, theta=theta,
                     meta=dict(meta or {}))


def params_from_checkpoint(path, cfg: FxpConfig) -> FxpParams:
    import torch
    from nmc.encoding.lidar_events import parse_spec
    ck = torch.load(Path(path), weights_only=False)
    sd = ck["state_dict"]
    W = [sd[f"fc.{i}.weight"].double().numpy() for i in range(3)]
    ev = parse_spec(ck["events"])
    if ev["mode"] != "sd" or ev["leak"] != 1.0:
        raise ValueError("integer model implements the sd encoder with leak 1 only")
    return build_params(W, cfg, T=int(ck["tsteps"]), nmax=int(ev["nmax"]), theta=float(ev["theta"]),
                        meta={"ckpt": str(path)})


class FxpSNNv2:
    """Integer forward pass. forward(xq) with xq (105,) int (direct uint + event units)."""

    def __init__(self, p: FxpParams):
        self.p = p
        self.cfg = p.cfg
        self.W1T = np.ascontiguousarray(p.Wq[1].T)      # (pre, post): spike -> row gather
        self.W2T = np.ascontiguousarray(p.Wq[2].T)
        self.dTH = [np.zeros_like(p.TH0[0]), np.zeros_like(p.TH0[1])]   # ThreshAdapt offsets (membrane LSB)
        self.sat_count = [0]
        self.max_abs_mem = [0, 0, 0]
        self.max_abs_S = 0

    def make_input(self, direct_q: np.ndarray, events: np.ndarray) -> np.ndarray:
        return np.concatenate([np.asarray(direct_q, np.int64), np.asarray(events, np.int64) * self.p.ev_unit])

    def thresholds(self, l: int) -> np.ndarray:
        return self.p.TH0[l] + self.dTH[l]

    def forward(self, xq: np.ndarray, record: bool = False) -> dict:
        p, c = self.p, self.cfg
        T, Lb, Fa = p.T, c.leak_bits, c.adapt_frac_bits
        F0, F1, F2 = c.frac_bits
        mb = c.mem_bits
        I0 = (p.Wq[0] @ np.asarray(xq, np.int64)) << np.int64(F0)     # held layer-0 current
        M = [np.zeros(512, np.int64), np.zeros(512, np.int64)]
        A = [np.zeros(512, np.int64), np.zeros(512, np.int64)]
        O = np.zeros(p.Wq[2].shape[0], np.int64)
        S = np.zeros_like(O)
        counts = [np.zeros(512, np.int64), np.zeros(512, np.int64)]
        th_base = [self.thresholds(0), self.thresholds(1)]
        rec = {"v": [[], []], "z": [[], []], "I0": I0} if record else None
        z_prev = None
        for t in range(T):
            for l in range(2):
                cur = I0 if l == 0 else (self.W1T[np.flatnonzero(z_prev)].sum(0) << np.int64(F1))
                Ml = sat(rsr(p.BQ * M[l], Lb) + cur, mb, self.sat_count)
                thr = th_base[l] + rsr(p.KA[l] * A[l], Fa)
                z = Ml > thr
                if record:
                    rec["v"][l].append(Ml - thr)
                    rec["z"][l].append(z.copy())
                Ml = Ml - np.where(z, thr, 0)
                M[l] = Ml
                A[l] = rsr(p.RQ * A[l], Lb) + (z.astype(np.int64) << np.int64(Fa))
                counts[l] += z
                self.max_abs_mem[l] = max(self.max_abs_mem[l], int(np.abs(Ml).max()))
                z_prev = z
            cur_o = self.W2T[np.flatnonzero(z_prev)].sum(0) if z_prev.any() else np.zeros_like(O)
            O = sat(rsr(p.BQ * O, Lb) + (cur_o << np.int64(F2)), mb, self.sat_count)
            S = sat(S + O, c.out_bits, self.sat_count)
            self.max_abs_mem[2] = max(self.max_abs_mem[2], int(np.abs(O).max()))
        self.max_abs_S = max(self.max_abs_S, int(np.abs(S).max()))
        out = {"S": S, "action": int(np.argmax(S)), "counts": counts,
               "logits": S * p.unit[2][0] / T}
        if record:
            out["rec"] = rec
        return out


# ============================================================================ ThreshAdapt
@dataclass(frozen=True)
class ThreshAdaptConfig:
    rate_frac_bits: int = 16      # Fr: rbar, r* in spike-count units with Fr fraction bits
    inv_frac_bits: int = 16       # Fi: 1/(T sigma*) constant
    z_frac_bits: int = 12         # Fz
    dth_frac_bits: int = 24       # Fd: threshold offset (absolute, v_th units); int24 register.
                                  # 16 leaves a deadband: rsr(D, lam_shift) = 0 for |D| < 2^7 LSB,
                                  # so |dth| < 2^-9 never decays (error <= 2^-8; archive/F1 section 4)
    alpha_shift: int = 3          # alpha = 2^-3
    eta_shift: int = 8            # eta = 2^-8
    lam_shift: int = 8            # lam = 2^-8
    dmax: float = 2.0 ** -2
    z_clip: int = 3
    stochastic: bool = False      # stochastic rounding of the alpha / lam / eta shifts (hash RNG)
    seed: int = 0


# 8-bit plasticity state (rbar uint8 with 5 fraction bits = counts 0..7.97; dth int8 with 8
# fraction bits = +-0.5 > dmax): demonstrates the sub-LSB underflow of the eta / lam steps
TA_STATE8 = ThreshAdaptConfig(rate_frac_bits=5, z_frac_bits=4, dth_frac_bits=8)
TA_STATE8_SR = ThreshAdaptConfig(rate_frac_bits=5, z_frac_bits=4, dth_frac_bits=8, stochastic=True)
# int8 threshold offset with stochastic rounding, rate state widened to 11 bits (8 fraction bits):
# removes the bias that the 5-fraction-bit quantisation of r* leaves in TA_STATE8_SR
TA_DTH8_SR = ThreshAdaptConfig(rate_frac_bits=8, z_frac_bits=4, dth_frac_bits=8, stochastic=True)


def sr_shift(x, k: int, r):
    """Stochastic-rounding right shift: floor((x + U) / 2^k), U uniform in [0, 2^k) (from r)."""
    x = np.asarray(x, np.int64)
    if k <= 0:
        return rsr(x, k)
    return (x + (np.asarray(r, np.int64) & ((1 << k) - 1))) >> np.int64(k)


class ThreshAdaptInt:
    """Integer M14 threshold adaptation for the two hidden layers of an FxpSNNv2.
    Float reference: nmc.controllers.snn_v2.ThreshAdaptSNNv2 (defaults). update(counts) once
    per decision after the forward pass (the float controller's _learn), then the new
    thresholds TH_j = TH0_j + rsr(D_j * TH0_j, Fd) are written into the network (v_th = 1, so
    (v_th + dth)/u = TH0 (1 + dth) up to rounding)."""

    def __init__(self, model: FxpSNNv2, r_star: list, sigma: list, cfg: ThreshAdaptConfig = ThreshAdaptConfig(),
                 sigma_floor: float | None = None):
        self.m, self.c = model, cfg
        T = model.p.T
        floor = 1.0 / T if sigma_floor is None else sigma_floor
        Fr, Fi = cfg.rate_frac_bits, cfg.inv_frac_bits
        self.Rstar = [np.rint(np.asarray(r, np.float64) * T * (1 << Fr)).astype(np.int64) for r in r_star]
        self.INV = [np.rint((1 << Fi) / (T * np.maximum(np.asarray(s, np.float64), floor))).astype(np.int64)
                    for s in sigma]
        self.R = [r.copy() for r in self.Rstar]
        self.D = [np.zeros_like(r) for r in self.Rstar]
        self.DMAX = int(round(cfg.dmax * (1 << cfg.dth_frac_bits)))
        self.n_step = 0
        self.ZMAX = cfg.z_clip << cfg.z_frac_bits
        self.apply()

    def update(self, counts: list) -> None:
        c = self.c
        Fr, Fi, Fz, Fd = c.rate_frac_bits, c.inv_frac_bits, c.z_frac_bits, c.dth_frac_bits
        for l in range(2):
            if c.stochastic:
                idx = np.arange(len(self.R[l]), dtype=np.int64)
                rnd = [hash_u32(idx, self.n_step, c.seed * 64 + 8 * l + q) for q in range(3)]
                sh = lambda x, k, q: sr_shift(x, k, rnd[q])
            else:
                sh = lambda x, k, q: rsr(x, k)
            self.R[l] = self.R[l] + sh((np.asarray(counts[l], np.int64) << np.int64(Fr)) - self.R[l], c.alpha_shift, 0)
            zq = np.clip(rsr((self.R[l] - self.Rstar[l]) * self.INV[l], Fr + Fi - Fz), -self.ZMAX, self.ZMAX)
            D = self.D[l] - sh(self.D[l], c.lam_shift, 1) + sh(zq << np.int64(Fd - Fz), c.eta_shift, 2)
            self.D[l] = np.clip(D, -self.DMAX, self.DMAX)
        self.n_step += 1
        self.apply()

    def apply(self):
        Fd = self.c.dth_frac_bits
        for l in range(2):
            self.m.dTH[l] = rsr(self.D[l] * self.m.p.TH0[l], Fd)

    def reset(self):
        self.R = [r.copy() for r in self.Rstar]
        self.D = [np.zeros_like(r) for r in self.Rstar]
        self.apply()

    def dth_real(self, l: int) -> np.ndarray:
        return self.D[l] / float(1 << self.c.dth_frac_bits)


# ============================================================================ e-prop / ABCD
@dataclass(frozen=True)
class EPropIntConfig:
    sig_frac_bits: int = 16       # Fs: learning signals, traces, psi, c_t, g_t (Q.16)
    psi_lut_bits: int = 10        # psi LUT: 2^10 entries over |v| in [0, psi_vmax)
    psi_vmax: float = 4.0         # |v| >= vmax -> last entry
    guard_bits: int = 16          # G: shadow-weight bits below the int<w_bits> LSB
    post_frac_bits: int = 16      # Fp: extra bits of the per-row post factor
    round_mode: str = "shadow"    # "shadow" | "stochastic" | "nearest"
    anchor_frac_bits: int = 16
    slope: float = 25.0


def const_q(v, bits: int = 18):
    """Real constants -> (int64 mantissas, common shift) with `bits` significant bits for the
    largest |v|: v ~= mant / 2^shift (a DSP multiply + shift in hardware)."""
    v = np.asarray(v, np.float64)
    shift = int(bits - 1 - np.floor(np.log2(max(float(np.abs(v).max()), 1e-300))))
    return np.rint(v * 2.0 ** shift).astype(np.int64), shift


def psi_lut(cfg: EPropIntConfig) -> np.ndarray:
    n = 1 << cfg.psi_lut_bits
    v = (np.arange(n) + 0.5) * cfg.psi_vmax / n          # bin centres
    return np.rint((1.0 / (cfg.slope * v + 1.0) ** 2) * (1 << cfg.sig_frac_bits)).astype(np.int64)


def abcd_update(post: np.ndarray, pre: np.ndarray, A: int = 1, B: int = 0, C: int = 0, D: int = 0,
                coef_frac_bits: int = 0, out_shift: int = 0) -> np.ndarray:
    """Generic ABCD weight-update datapath (integer): dW_ji = rsr((A post_j pre_i + B pre_i +
    C post_j + D) , coef_frac_bits + out_shift). post (n_post,), pre (n_pre,) int; the
    learning rate / modulator are folded into `post` (per-row constant), as in hardware where
    the post-factor is computed once per row and the row is streamed past one MAC lane."""
    post = np.asarray(post, np.int64)[:, None]
    pre = np.asarray(pre, np.int64)[None, :]
    acc = A * post * pre + B * pre + C * post + D
    return rsr(acc, coef_frac_bits + out_shift)


class EPropInt:
    """Integer e-prop engine for SNN v2, plastic layers = input layer (0) and readout (2),
    hidden_feedback = "pd", adapt_trace = True (the EPropSNNv2 defaults). Holds shadow weights
    W_sh = Wq << G for the plastic layers (int<w_bits + G>) and writes rsr(W_sh, G) back into
    the forward model after every update (round_mode "shadow"); "stochastic" keeps no shadow and
    rounds every update stochastically to the int<w_bits> LSB; "nearest" rounds to nearest.

    step(fwd_out, xq, Lout_q) with fwd_out = FxpSNNv2.forward(..., record=True) and
    Lout_q = delta (onehot - pi) in Q.Fs (computed on the ARM from the 4 logits + TD error)."""

    def __init__(self, model: FxpSNNv2, eta=(0.005, 0.005), anchor: float = 0.005,
                 w_bound_scale: float = 2.0, cfg: EPropIntConfig = EPropIntConfig(),
                 beta: float = 0.95, rho: float = 0.98, beta_a: float = 1.5, seed: int = 0):
        self.m, self.c, self.seed = model, cfg, int(seed)
        p = model.p
        T, Fs, G = p.T, cfg.sig_frac_bits, cfg.guard_bits
        self.T = T
        one = 1 << Fs
        self.LUT = psi_lut(cfg)
        self.lut_shift_v = cfg.psi_vmax / (1 << cfg.psi_lut_bits)       # |v| per LUT bin
        # v (membrane LSB) -> LUT index: idx = (|v_mem| * VQ_j) >> 24, VQ_j = u_j / bin * 2^24
        self.VQ = [np.rint(p.unit[l] / self.lut_shift_v * (1 << 24)).astype(np.int64) for l in range(2)]
        self.cq = np.array([int(round(sum(beta ** (tp - t) for tp in range(t, T)) / T * one)) for t in range(T)])
        self.gq = np.array([int(round(sum(beta ** k for k in range(t + 1)) * one)) for t in range(T)])
        self.BQs = int(round(beta * one))
        self.RQs = int(round(rho * one))
        self.BAs = int(round(beta_a * one))
        self.invT = int(round(one / T))
        # real-valued constants as (mantissa, shift) pairs with >= 18 significant bits
        self.S2m, self.S2sh = const_q(p.scale[2][:1])                    # readout scale
        self.S1m, self.S1sh = const_q(p.scale[1])                        # layer-1 row scales
        sx = 1.0 / ((1 << p.cfg.x_bits) - 1)
        # post factors in weight-LSB * 2^(G + Fp) units: post0_j = P_j * eta0 * sx / s0_j
        self.K0m, self.K0sh = const_q(eta[0] * sx / p.scale[0])
        self.K2m, self.K2sh = const_q(np.array([eta[1] / p.scale[2][0]]))
        self.Fp = cfg.post_frac_bits
        self.W_sh = {0: p.Wq[0] << np.int64(G), 2: p.Wq[2] << np.int64(G)}
        self.W0_sh = {k: v.copy() for k, v in self.W_sh.items()}
        self.WB = {k: int(round(w_bound_scale * np.abs(v).max())) for k, v in self.W0_sh.items()}
        self.ANC = int(round(anchor * (1 << cfg.anchor_frac_bits)))
        self.n_step = 0
        self.last = {}

    def psi(self, l: int, v: np.ndarray) -> np.ndarray:
        idx = (np.abs(v) * self.VQ[l]) >> np.int64(24)
        return self.LUT[np.minimum(idx, len(self.LUT) - 1)]

    def signals(self, fwd: dict, Lout_q: np.ndarray):
        """Integer post factors (P0 per layer-0 neuron, Q.Fs) and readout pre-trace ebar (Q.Fs)."""
        p, c, T, Fs = self.m.p, self.c, self.T, self.c.sig_frac_bits
        rec = fwd["rec"]
        Lout_q = np.asarray(Lout_q, np.int64)
        # L1_j = sum_k Wo_kj Lout_k  (real) -> Q.Fs:  s2 * sum Woq Lout
        W2q = self.cur_weight(2)
        L1 = rsr((W2q.T @ Lout_q) * self.S2m[0], self.S2sh)
        P = np.zeros(512, np.int64)
        h = np.zeros(512, np.int64)
        zbar = np.zeros(512, np.int64)
        ebar = np.zeros(512, np.int64)
        W1q = p.Wq[1]
        for t in range(T):
            psi1 = self.psi(1, rec["v"][1][t])
            q = rsr(rsr(psi1 * L1, Fs) * self.S1m, self.S1sh - 16)       # psi1 L1 s1  (Q.Fs+16)
            L0 = rsr(W1q.T @ q, 16)                                       # (512,) Q.Fs
            psi0 = self.psi(0, rec["v"][0][t])
            e = rsr(psi0 * (self.gq[t] - rsr(self.BAs * h, Fs)), Fs)     # psi (g_t - beta_a h_{t-1})
            P = P + rsr(rsr(L0 * self.cq[t], Fs) * e, Fs)
            h = rsr(psi0 * self.gq[t], Fs) + rsr((self.RQs - rsr(psi0 * self.BAs, Fs)) * h, Fs)
            zbar = rsr(self.BQs * zbar, Fs) + (rec["z"][1][t].astype(np.int64) << np.int64(Fs))
            ebar = ebar + zbar
        ebar = rsr(ebar * self.invT, Fs)
        return P, ebar, L1

    def cur_weight(self, l: int) -> np.ndarray:
        return self.m.p.Wq[l]

    def _round_apply(self, l: int, dW_sh: np.ndarray):
        """dW_sh in weight-LSB * 2^G units."""
        c, G = self.c, self.c.guard_bits
        if c.round_mode == "shadow":
            W = self.W_sh[l] + dW_sh
            W = W + rsr((self.W0_sh[l] - W) * self.ANC, c.anchor_frac_bits)
            W = np.clip(W, -self.WB[l], self.WB[l])
            self.W_sh[l] = W
            Wq = rsr(W, G)
        else:
            if c.round_mode == "stochastic":
                idx = np.arange(dW_sh.size, dtype=np.int64).reshape(dW_sh.shape)
                r = hash_u32(idx, self.n_step, self.seed * 8 + l) & ((1 << G) - 1)
                d = (dW_sh + r) >> np.int64(G)                            # floor(x + U[0,1)) LSB
            else:
                d = rsr(dW_sh, G)
            Wq0 = self.W0_sh[l] >> np.int64(G)
            Wq = self.m.p.Wq[l] + d
            Wq = Wq + rsr((Wq0 - Wq) * self.ANC, c.anchor_frac_bits)
            wb = self.WB[l] >> G
            Wq = np.clip(Wq, -wb, wb)
        qmax = (1 << (self.m.cfg.bits_of(l) - 1)) - 1
        Wq = np.clip(Wq, -qmax, qmax)          # int<w_bits> storage of the forward weights
        self.m.p.Wq[l] = Wq
        if l == 2:
            self.m.W2T = np.ascontiguousarray(Wq.T)

    def step(self, fwd: dict, xq: np.ndarray, Lout_q: np.ndarray, apply: bool = True) -> dict:
        c = self.c
        Fs, G, Fp = c.sig_frac_bits, c.guard_bits, self.Fp
        P, ebar, L1 = self.signals(fwd, Lout_q)
        post0 = rsr(P * self.K0m, Fs + self.K0sh - G - Fp)    # weight-LSB 2^(G+Fp) per input unit
        dW0 = abcd_update(post0, xq, coef_frac_bits=Fp)       # A = 1: rank-1 outer product
        post2 = rsr(np.asarray(Lout_q, np.int64) * self.K2m[0], Fs + self.K2sh - G - Fp)
        dW2 = abcd_update(post2, ebar, coef_frac_bits=Fs + Fp)    # ebar is Q.Fs
        self.last = {"dW0_sh": dW0, "dW2_sh": dW2, "P": P, "ebar": ebar, "L1": L1}
        if apply:
            self._round_apply(0, dW0)
            self._round_apply(2, dW2)
        self.n_step += 1
        return self.last

    def dW_real(self) -> dict:
        """Last update in real weight units (for comparison with the float controller)."""
        G, p = self.c.guard_bits, self.m.p
        return {0: self.last["dW0_sh"] * p.scale[0][:, None] / float(1 << G),
                2: self.last["dW2_sh"] * p.scale[2][:, None] / float(1 << G)}


# ============================================================================ controller
def calib_of(ckpt_path):
    p = Path(ckpt_path)
    cz = np.load(p.with_name(p.stem + "_calib.npz"))
    return [cz["r_star_L0"], cz["r_star_L1"]], [cz["sigma_L0"], cz["sigma_L1"]]


class FxpSNNv2Controller:
    """Closed-loop controller driven by the integer golden model (act / observe /
    reset_episode, the SNNv2Controller interface used by scripts/p2_runner.py-style loops).
    thresh_adapt=True adds the integer ThreshAdapt rule (float analogue: ThreshAdaptSNNv2)."""

    def __init__(self, ckpt_path, cfg: FxpConfig | str = "int8", seed: int = 0, thresh_adapt: bool = False,
                 ta_cfg: ThreshAdaptConfig = ThreshAdaptConfig(), device: str = "cpu"):
        if isinstance(cfg, str):
            cfg = PRESETS[cfg]
        self.cfg = cfg
        self.params = params_from_checkpoint(ckpt_path, cfg)
        self.model = FxpSNNv2(self.params)
        self.T = self.params.T
        self.enc = SigmaDeltaInt(cfg.sd_frac_bits, self.params.nmax)
        self.ta = None
        if thresh_adapt:
            rs, sg = calib_of(ckpt_path)
            self.ta = ThreshAdaptInt(self.model, rs, sg, ta_cfg)
        self._pending_reset = True
        self.n_decisions = 0
        self.layer_spikes = [0, 0]
        self._last = None
        self.seed = seed

    def reset_episode(self):
        self.enc.reset()
        self._pending_reset = False

    def encode(self, obs) -> np.ndarray:
        if self._pending_reset:
            self.reset_episode()
        dq = quantise_direct(obs, self.cfg.x_bits)
        ev = self.enc.step(quantise_nearness(obs, self.params.theta, self.cfg.sd_frac_bits))
        return self.model.make_input(dq, ev)

    def act(self, obs) -> int:
        xq = self.encode(obs)
        out = self.model.forward(xq)
        self.n_decisions += 1
        for l in range(2):
            self.layer_spikes[l] += int(out["counts"][l].sum())
        self._last = out
        return out["action"]

    def observe(self, reward, next_obs, done) -> None:
        if self.ta is not None and self._last is not None:
            self.ta.update(self._last["counts"])
        if done:
            self._pending_reset = True

    def logits(self) -> np.ndarray:
        return self._last["logits"]

    def mean_hidden_rate(self) -> float:
        n = max(self.n_decisions, 1) * self.T * 512
        return float(np.mean([s / n for s in self.layer_spikes]))

    def weight_norms(self) -> dict:
        if self.ta is None:
            return {}
        return {f"dth_absmean_L{l}": float(np.abs(self.ta.dth_real(l)).mean()) for l in range(2)}


def config_dict(cfg: FxpConfig) -> dict:
    return asdict(cfg)
