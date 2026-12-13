"""F5: integer-only golden model of the spiking Go2 walker `t2c_sp` (PopSAN, T = 2, carried state).

The float walker is `nmc.locomotion.np_popsan.NpPopSAN` (L9). L9 phase 2a showed that int8 weights + an int16
state grid are TOST-equivalent to float, but that transform (`scripts/l9_variants.py`, "q8+s16") still computes in
float: dequantised weights Wq * s, float biases, float observation normalisation, a float Gaussian encoder
exp(-z^2/2) and a float decoder. This module defines the integer-only version that the HLS IP
(`fpga/hls/walker_infer.cpp`) implements bit-exactly. Every operation below is an integer add / subtract /
compare / shift, except three constant multiplies (encoder |d| x K, decoder DACC x MD, and the decoder's
spike-count x int8 weight, where the count is 0..T and needs no multiplier for T = 2).

Numerics (all integers; rsr = round-half-up arithmetic shift right, the F1 rule):
  host:  obs_q[i] = sat16(round(obs[i] * 2^FX[i]))           int16, per-input-group Q format FX (header)
  enc:   n = 10 i + p (48 inputs x 10 Gaussian fields)
         d    = obs_q[i] - C[n]                              C = round((mean_i + mu_ip (std_i + 0.01)) 2^FX_i)
         zq   = rsr(|d| * K[n], SK)                          K = round(2^(FZ+SK-FX_i) / (sigma_ip (std_i + 0.01)))
         ae   = LUT[min(zq, LUTN - 1)]                        LUT[j] = round(exp(-(j / 2^FZ)^2 / 2) 2^FE)
         (the normalisation (obs - mean) / (std + 0.01) and the field (x - mu) / sigma are folded into C, K)
  per tick t = 0..T-1:
    enc IF (soft reset):  V = min(V + ae, 2^VENC_BITS - 1);  e = V > THE;  V -= e * THE    THE = round(0.99 2^FE)
         (the float encoder drifts without bound while an input sits at a field centre: ae = 1 > 0.99 adds
         0.01 per tick; V is therefore saturated, uint20 = 64 threshold units, counted in `status`)
    LIF layer k (4 layers 480-128-128-128-120, unit u_k = s_k / 2^M, s_k = the int8 per-tensor scale):
         ACC  = sum over spiking inputs i of Wq_k[i][j]       (event-driven, int8 adds)
         CUR  = sat(rsr(CUR, 1) + (ACC << M) + B_k[j], CUR_BITS)       d_c = 0.5; B = round(b / u_k)
         VOLT = sat((spk_prev ? 0 : rsr(3 VOLT, 2)) + CUR, VOLT_BITS)  d_v = 0.75, hard reset
         spk  = VOLT > TH_k                                   TH_k = round(v_th / u_k), v_th = 0.5
  decoder (120 = 12 actions x 10 output neurons, cnt = spikes over the T ticks, 0..T):
         DACC_a = sum_p cnt_ap * WDq[a][p]                    int8 decoder weights (per tensor, scale s_d)
         ACT_a  = sat16(rsr(DACC_a * MD + BD_a, SD))          MD = round(s_d / T 2^(FA+SD)), BD = round(b_a 2^(FA+SD))
  host:  action = ACT / 2^FA  (joint targets = default pose + 0.5 action, as in L9)

The carried state (V, CUR, VOLT, spk of every layer) persists across control steps (carry = True) and is zeroed by
the STEP flag `new_episode`. Output words per STEP (== the IP's s_out frame, `out_words()`):
  ACT[12] (int32), spike counts over the T ticks [enc, L0, L1, L2, L3], Fletcher checksums (s2 of a running
  s1 + s2 sum, mod 2^32, i.e. sum_j (N - j) x_j) of the final V, and of CUR and VOLT of every layer.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nmc.fpga.fixed_point import quantise_weights

MAGIC = 0x57414C4B   # "WALK"
VERSION = 1
N_OBS = 48
N_FIELD = 10
N_ENC = N_OBS * N_FIELD
LAYERS = (480, 128, 128, 128, 120)  # encoder, L0, L1, L2, L3 sizes (fc k: LAYERS[k] -> LAYERS[k+1])
N_ACT = 12
OUT_POP = 10
# observation groups (index ranges) and their default Q formats: linvel, gyro, gravity, joint pos - default,
# joint vel, last action, command
OBS_GROUPS = [(0, 3), (3, 6), (6, 9), (9, 21), (21, 33), (33, 45), (45, 48)]
FX_DEFAULT = (12, 11, 14, 13, 10, 12, 13)
OUT_WORDS = N_ACT + 5 + 9
HDR_FIELDS = ["MAGIC", "VERSION", "T", "M", "FZ", "FE", "SK", "LUTN", "THE", "CUR_BITS", "VOLT_BITS",
              "TH0", "TH1", "TH2", "TH3", "MD", "SD", "FA"] + [f"FX{g}" for g in range(len(OBS_GROUPS))] + ["VENC_BITS"]
HDR_WORDS = 32


def rsr(x, k: int):
    """Round-half-up arithmetic shift right (AP_RND), k >= 0."""
    x = np.asarray(x, dtype=np.int64)
    if k > 0:
        return (x + (np.int64(1) << np.int64(k - 1))) >> np.int64(k)
    return x


def sat(x, bits: int, counter: list | None = None):
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    x = np.asarray(x, dtype=np.int64)
    if counter is not None:
        counter[0] += int(np.count_nonzero((x < lo) | (x > hi)))
    return np.clip(x, lo, hi)


def fletcher(x: np.ndarray) -> np.ndarray:
    """(B, N) int -> (B,) uint32: s2 of s1 += x_j; s2 += s1 (mod 2^32) = sum_j (N - j) x_j mod 2^32."""
    x = np.asarray(x, np.int64) & 0xFFFFFFFF
    N = x.shape[1]
    w = np.arange(N, 0, -1, dtype=np.int64)
    return ((x * w[None, :]).sum(1)) & 0xFFFFFFFF


@dataclass
class WalkerIntParams:
    T: int
    M: int
    FZ: int
    FE: int
    SK: int
    LUTN: int
    THE: int
    CUR_BITS: int
    VOLT_BITS: int
    VENC_BITS: int
    TH: list                 # 4 per-layer thresholds
    MD: int
    SD: int
    FA: int
    FX: np.ndarray           # (48,) per-input Q format
    FXG: tuple               # per-group
    C: np.ndarray            # (480,) int
    K: np.ndarray            # (480,) int >= 0
    LUT: np.ndarray          # (LUTN,) int
    Wq: list                 # 4 x (in, out) int8 values (int64 array)
    B: list                  # 4 x (out,) int
    WD: np.ndarray           # (12, 10) int8
    BD: np.ndarray           # (12,) int
    scales: dict = field(default_factory=dict)   # float scales, documentation only

    def header(self) -> np.ndarray:
        h = np.zeros(HDR_WORDS, np.int64)
        vals = [MAGIC, VERSION, self.T, self.M, self.FZ, self.FE, self.SK, self.LUTN, self.THE, self.CUR_BITS,
                self.VOLT_BITS, *self.TH, self.MD, self.SD, self.FA, *self.FXG, self.VENC_BITS]
        h[:len(vals)] = vals
        return h


def build_params(net, M: int = 3, FZ: int = 8, FE: int = 14, LUTN: int | None = None, CUR_BITS: int = 18,
                 VOLT_BITS: int = 18, VENC_BITS: int = 20, FA: int = 12, SD: int = 20, fx_groups=FX_DEFAULT,
                 k_bits: int = 24) -> WalkerIntParams:
    """Integer constants from a float NpPopSAN (`net`, as loaded by nmc.locomotion.l9_io.load_policy)."""
    assert net.T >= 1 and net.carry, "t2c_sp: carried state"
    assert [w.shape[0] for w in net.W] + [net.W[-1].shape[1]] == list(LAYERS)
    assert float(net.d_c) == 0.5 and float(net.d_v) == 0.75
    FX = np.zeros(N_OBS, np.int64)
    for (a, b), f in zip(OBS_GROUPS, fx_groups):
        FX[a:b] = f
    sd = net.std.astype(np.float64) + 0.01
    mu = net.mu.astype(np.float64)
    sig = net.sigma.astype(np.float64)
    c = net.mean.astype(np.float64)[:, None] + mu * sd[:, None]          # (48, 10)
    k = 1.0 / (sig * sd[:, None])
    fx = FX[:, None].astype(np.float64)
    C = np.rint(c * 2.0 ** fx).astype(np.int64).reshape(-1)
    # largest SK with every K < 2^k_bits
    SK = 0
    while np.all(np.rint(k * 2.0 ** (FZ + SK + 1 - fx)) < 2 ** k_bits) and SK < 40:
        SK += 1
    K = np.rint(k * 2.0 ** (FZ + SK - fx)).astype(np.int64).reshape(-1)
    if LUTN is None:
        LUTN = 5 << FZ
    j = np.arange(LUTN, dtype=np.float64) / 2.0 ** FZ
    LUT = np.rint(np.exp(-0.5 * j * j) * 2.0 ** FE).astype(np.int64)
    THE = int(round(0.99 * 2 ** FE))
    Wq, B, TH, scales = [], [], [], {}
    for li, (w, b) in enumerate(zip(net.W, net.b)):
        q, s = quantise_weights(np.asarray(w, np.float64).T, 8, per_channel=False)   # rows = outputs (F1)
        s = float(s[0])
        u = s / 2.0 ** M
        Wq.append(q.T.copy())                                   # (in, out)
        B.append(np.rint(np.asarray(b, np.float64) / u).astype(np.int64))
        TH.append(int(round(float(net.vth[li][0]) / u)))
        assert np.all(net.vth[li] == net.vth[li][0])
        scales[f"s{li}"] = s
    qd, sdec = quantise_weights(np.asarray(net.dec_w, np.float64), 8, per_channel=False)
    sdec = float(sdec[0])
    MD = int(round(sdec / net.T * 2.0 ** (FA + SD)))
    BD = np.rint(np.asarray(net.dec_b, np.float64) * 2.0 ** (FA + SD)).astype(np.int64)
    scales["s_dec"] = sdec
    p = WalkerIntParams(T=int(net.T), M=M, FZ=FZ, FE=FE, SK=SK, LUTN=int(LUTN), THE=THE, CUR_BITS=CUR_BITS,
                        VOLT_BITS=VOLT_BITS, VENC_BITS=VENC_BITS, TH=TH, MD=MD, SD=SD, FA=FA, FX=FX, FXG=tuple(fx_groups), C=C, K=K,
                        LUT=LUT, Wq=Wq, B=B, WD=qd, BD=BD, scales=scales)
    check_domain(p)
    return p


def check_domain(p: WalkerIntParams):
    """The width domain the HLS types are derived for (walker_infer.cpp checks the same at LOAD in C-sim)."""
    assert 1 <= p.T <= 4
    assert 0 <= p.M <= 6 and 4 <= p.FZ <= 10 and 8 <= p.FE <= 14 and 1 <= p.SK <= 40
    assert 1 <= p.LUTN <= 2048 and np.all((p.LUT >= 0) & (p.LUT <= 2 ** p.FE))
    assert 0 < p.THE < 2 ** p.FE
    assert 8 <= p.CUR_BITS <= 18 and 8 <= p.VOLT_BITS <= 18 and p.FE + 1 <= p.VENC_BITS <= 20
    assert np.all(np.abs(p.C) < 2 ** 16), "C int17"
    assert np.all((p.K >= 0) & (p.K < 2 ** 24)), "K uint24"
    for li in range(4):
        assert 0 < p.TH[li] < 2 ** (p.VOLT_BITS - 1)
        assert np.all(np.abs(p.B[li]) < 2 ** (p.CUR_BITS - 2)), "bias"
        assert np.all(np.abs(p.Wq[li]) <= 127)
    assert np.all(np.abs(p.WD) <= 127)
    assert 0 < p.MD < 2 ** 24 and 1 <= p.SD <= 40 and np.all(np.abs(p.BD) < 2 ** 40)
    assert 0 <= p.FA <= 14
    assert all(0 <= f <= 15 for f in p.FXG)


class WalkerInt:
    """Batched integer walker. Same policy interface as NpPopSAN (reset / act / on_dead / rates)."""

    kind = "snn"

    def __init__(self, params: WalkerIntParams, name: str = "walker_int", record: bool = False):
        self.p = params
        self.name = name
        self.T = params.T
        self.sizes = list(LAYERS)
        self.record = record
        self.obs_sat = 0
        self.sat = [0]
        self.ranges = {}          # signal -> [min, max] over every STEP (width evidence)
        self.reset(1)

    def _rng(self, name, x):
        x = np.asarray(x)
        if x.size == 0:
            return
        lo, hi = int(x.min()), int(x.max())
        r = self.ranges.get(name)
        self.ranges[name] = [lo, hi] if r is None else [min(r[0], lo), max(r[1], hi)]

    def fc_dims(self):
        return [(LAYERS[k], LAYERS[k + 1]) for k in range(4)]

    def _zero(self, n):
        self.V = np.zeros((n, N_ENC), np.int64)
        self.CUR = [np.zeros((n, LAYERS[k + 1]), np.int64) for k in range(4)]
        self.VOLT = [np.zeros((n, LAYERS[k + 1]), np.int64) for k in range(4)]
        self.SPK = [np.zeros((n, LAYERS[k + 1]), bool) for k in range(4)]

    def reset(self, n: int, mask=None):
        if mask is None or getattr(self, "_n", None) != n:
            self._n = n
            self._zero(n)
            self._alive = None
            self._first = np.ones(n, bool)
            self.counts = np.zeros(5)
            self.slots = 0
            self.trace = []
        else:
            m = np.asarray(mask, bool)
            self.V[m] = 0
            for L in (self.CUR, self.VOLT, self.SPK):
                for x in L:
                    x[m] = 0
            self._first[m] = True

    def on_dead(self, dead):
        self._alive = ~np.asarray(dead, bool)

    def rates(self):
        denom = np.array(self.sizes, np.float64) * self.T * max(self.slots, 1)
        return (self.counts / denom).tolist()

    # ------------------------------------------------------------------ host-side conversions
    def quantise_obs(self, obs) -> np.ndarray:
        o = np.asarray(obs, np.float64)
        q = np.rint(o * 2.0 ** self.p.FX[None, :]).astype(np.int64)
        c = [0]
        q = sat(q, 16, c)
        self.obs_sat += c[0]
        return q

    def action_float(self, act_q) -> np.ndarray:
        return np.asarray(act_q, np.float64) / 2.0 ** self.p.FA

    # ------------------------------------------------------------------ the IP's STEP
    def step_int(self, obs_q: np.ndarray, new_episode: np.ndarray | None = None) -> dict:
        p = self.p
        Bn = obs_q.shape[0]
        if new_episode is not None and np.any(new_episode):
            m = np.asarray(new_episode, bool)
            self.V[m] = 0
            for L in (self.CUR, self.VOLT, self.SPK):
                for x in L:
                    x[m] = 0
        oi = np.repeat(np.asarray(obs_q, np.int64), N_FIELD, axis=1)              # (B, 480), n = 10 i + p
        d = oi - p.C[None, :]
        zq = rsr(np.abs(d) * p.K[None, :], p.SK)
        ae = p.LUT[np.minimum(zq, p.LUTN - 1)]
        self._rng("obs_q", obs_q); self._rng("enc_d", d); self._rng("enc_zq", zq); self._rng("enc_ae", ae)
        V = self.V
        cnt = [np.zeros((Bn, s), np.int64) for s in LAYERS]
        sc = self.sat
        for _t in range(p.T):
            V = V + ae
            self._rng("enc_v_pre", V)
            vmax = (1 << p.VENC_BITS) - 1
            sc[0] += int(np.count_nonzero(V > vmax))
            V = np.minimum(V, vmax)
            e = V > p.THE
            V = V - e * p.THE
            cnt[0] += e
            x = e
            for k in range(4):
                acc = x.astype(np.int64) @ p.Wq[k]
                cur = sat(rsr(self.CUR[k], 1) + (acc << p.M) + p.B[k][None, :], p.CUR_BITS, sc)
                vprev = np.where(self.SPK[k], 0, rsr(3 * self.VOLT[k], 2))
                volt = sat(vprev + cur, p.VOLT_BITS, sc)
                s = volt > p.TH[k]
                self._rng(f"acc{k}", acc); self._rng(f"cur{k}", cur); self._rng(f"volt{k}", volt)
                self._rng(f"cur_pre{k}", rsr(self.CUR[k], 1) + (acc << p.M) + p.B[k][None, :])
                self._rng(f"volt_pre{k}", vprev + cur)
                self.CUR[k], self.VOLT[k], self.SPK[k] = cur, volt, s
                cnt[k + 1] += s
                x = s
        self.V = V
        c3 = cnt[4].reshape(Bn, N_ACT, OUT_POP)
        dacc = (c3 * p.WD[None]).sum(-1)
        self._rng("dacc", dacc); self._rng("dprod", dacc * p.MD + p.BD[None, :])
        act = sat(rsr(dacc * p.MD + p.BD[None, :], p.SD), 16, sc)
        self._rng("act", act)
        out = dict(act=act, spikes=np.stack([c.sum(1) for c in cnt], 1), dacc=dacc,
                   chk=np.stack([fletcher(V)] + [f for k in range(4)
                                                  for f in (fletcher(self.CUR[k]), fletcher(self.VOLT[k]))], 1),
                   cnt=cnt)
        return out

    @staticmethod
    def out_words(out: dict, b: int) -> np.ndarray:
        """The IP's STEP output frame (OUT_WORDS uint32) for env b."""
        w = np.concatenate([out["act"][b], out["spikes"][b], out["chk"][b]]).astype(np.int64) & 0xFFFFFFFF
        return w.astype(np.uint32)

    # ------------------------------------------------------------------ policy interface
    def act(self, obs) -> np.ndarray:
        obs = np.asarray(obs, np.float64)
        B = obs.shape[0]
        if self.V.shape[0] != B:
            self.reset(B)
        oq = self.quantise_obs(obs)
        first = self._first.copy()
        out = self.step_int(oq, new_episode=first)
        self._first[:] = False
        am = np.ones(B, bool) if self._alive is None else self._alive
        for li in range(5):
            self.counts[li] += out["cnt"][li][am].sum()
        self.slots += int(am.sum())
        self.last_layer_rates = [c / self.T for c in out["cnt"][1:]]
        if self.record:
            self.trace.append(dict(obs_q=oq, first=first, out=out, alive=am.copy()))
        return self.action_float(out["act"])
