"""F2 -- golden model of the stand-alone plasticity engine (ThreshAdapt + rank-1 e-prop with
per-lane LFSR stochastic rounding), the bit-exact reference of fpga/hls/plast_engine.cpp.

Additive companion of nmc.fpga.fixed_point (F1); nothing in that module is changed. It adds:

* ``xorshift32`` / ``LaneRNG`` -- the hardware random source: one 32-bit xorshift register per
  datapath lane (LANES = 16), advanced once per visited synapse (no multiplier; 3 shift-XORs,
  ~100 LUT/FF per lane). F1's ``hash_u32`` (two 32x32 multiplies per draw) was a software
  stand-in; it would cost ~4 DSP48 per lane in PL, which is why F2 replaces it.
  Visiting order (= the HLS loop order): rows outer, columns inner in chunks of LANES; the
  synapse in column c uses lane c % LANES; a lane advances only when it is active (the last
  chunk of a 105-wide W0 row has 9 active lanes). Draw = state after the step; the dither is
  its top G bits (u = state >> (32 - G)).
* ``EPropSRInt`` -- ``fixed_point.EPropInt`` with the D29 write-back for a Zynq-7020: NO shadow
  register; the int8 weight W, the anchor copy A (int8) and the update are combined in the
  sub-LSB domain (G fraction bits) exactly as the shadow mode would on a shadow equal to W << G,
  then rounded stochastically:
      t  = (W << G) + dW_sh
      t' = t + rsr(((A << G) - t) * ANC, ANCF)                 (elastic anchor, same as "shadow")
      W' = clip(W + floor((t' - (W << G) + u) / 2^G), +-wb, +-qmax),  u = lane dither in [0, 2^G)
  E[W'] = W + d / 2^G (unbiased), so both the sub-LSB e-prop step and the sub-LSB anchor pull
  survive. (F1's ``round_mode="stochastic"`` rounds dW stochastically but the anchor to nearest
  at int8 resolution, so its anchor only acts when |W0 - W| >= 100 LSB: a silent deadband this
  variant removes.)
* ``PlasticEngineInt`` -- the engine as the PL sees it: per decision, from the forward core's
  recordings only (membrane distances v = M - THR per tick and layer, layer-1 spikes, input xq)
  plus 4 third-factor words Lout from the ARM: (1) spike counts c_j = #{t: v_tj > 0},
  (2) ThreshAdapt update (fixed_point.ThreshAdaptInt, 24-bit offsets = D29), (3) rank-1 e-prop
  signals + SR write-back of W0 and the readout. Output words = checksums (see ``out_words``).
* ``FxpPlasticController`` -- closed-loop act / observe controller (integer forward + engine)
  whose ARM side computes the third factor from a float linear TD critic (the EPropSNNv2
  critic) and quantises it to Q.16; it records every frame and Lout word so the HLS C-sim can
  replay an episode that the golden model actually drove (scripts/f2_export_vectors.py).
"""
from __future__ import annotations

import numpy as np

from nmc.fpga import fixed_point as fx

LANES = 16
M32 = 0xFFFFFFFF


# ============================================================================ RNG
def xorshift32(x):
    """Marsaglia xorshift32 (13, 17, 5) on uint32 values held in uint64 / python ints."""
    x = np.asarray(x, np.uint64)
    m = np.uint64(M32)
    x = x ^ ((x << np.uint64(13)) & m)
    x = x ^ (x >> np.uint64(17))
    x = x ^ ((x << np.uint64(5)) & m)
    return x


def lane_seeds(seed: int, lanes: int = LANES) -> np.ndarray:
    """Non-zero per-lane seeds (loaded into the engine by PE_LOAD; any non-zero values work)."""
    s = fx.hash_u32(np.arange(lanes), 0x5EED, int(seed)) | 1
    return s.astype(np.uint64)


class LaneRNG:
    """LANES independent xorshift32 registers; ``draw(rows, cols)`` returns the (rows, cols)
    uint32 draws in the hardware visiting order (row-major, column c on lane c % LANES)."""

    def __init__(self, seeds):
        self.s = np.asarray(seeds, np.uint64).copy()
        if self.s.shape != (LANES,) or (self.s == 0).any():
            raise ValueError("need LANES non-zero seeds")

    def draw(self, rows: int, cols: int) -> np.ndarray:
        per = np.array([len(range(k, cols, LANES)) for k in range(LANES)])   # draws per row, lane k
        tot = rows * per
        seq = np.zeros((LANES, int(tot.max())), np.uint64)
        s = self.s.copy()
        for n in range(int(tot.max())):
            act = tot > n
            s[act] = xorshift32(s[act])
            seq[act, n] = s[act]
        self.s = s
        out = np.zeros((rows, cols), np.uint64)
        for k in range(LANES):
            if per[k]:
                out[:, k::LANES] = seq[k, :tot[k]].reshape(rows, per[k])
        return out

    def checksum(self) -> int:
        x = 0
        for v in self.s:
            x ^= int(v)
        return x


# ============================================================================ e-prop with SR
class EPropSRInt(fx.EPropInt):
    """Rank-1 integer e-prop (fixed_point.EPropInt signals, unchanged) with the shadow-free
    lane-LFSR stochastic-rounding write-back described in the module docstring. The anchor copy
    is the int8 weight at construction (= PE_LOAD in hardware)."""

    def __init__(self, model: fx.FxpSNNv2, eta=(0.005, 0.005), anchor: float = 0.005,
                 w_bound_scale: float = 2.0, cfg: fx.EPropIntConfig = fx.EPropIntConfig(), seed: int = 0, **kw):
        super().__init__(model, eta=eta, anchor=anchor, w_bound_scale=w_bound_scale, cfg=cfg, seed=seed, **kw)
        if not 0 < cfg.guard_bits <= 32:
            raise ValueError("SR dither width G must be in 1..32")
        self.rng = LaneRNG(lane_seeds(seed))
        self.seeds = self.rng.s.copy()
        self.anchor_q = {l: self.W0_sh[l] >> np.int64(cfg.guard_bits) for l in (0, 2)}
        self.wb_q = {l: self.WB[l] >> cfg.guard_bits for l in (0, 2)}
        self.n_changed = {0: 0, 2: 0}
        self.last_d = {}

    def _round_apply(self, l: int, dW_sh: np.ndarray):
        c, G = self.c, self.c.guard_bits
        W = self.m.p.Wq[l]
        Wg = W << np.int64(G)
        t = Wg + dW_sh
        t = t + fx.rsr(((self.anchor_q[l] << np.int64(G)) - t) * self.ANC, c.anchor_frac_bits)
        self.last_d[l] = t - Wg                        # E[W' - W] = last_d / 2^G (before clipping)
        u = (self.rng.draw(*W.shape) >> np.uint64(32 - G)).astype(np.int64)
        Wn = W + ((t - Wg + u) >> np.int64(G))
        qmax = (1 << (self.m.cfg.bits_of(l) - 1)) - 1
        Wn = np.clip(np.clip(Wn, -self.wb_q[l], self.wb_q[l]), -qmax, qmax)
        self.n_changed[l] = int(np.count_nonzero(Wn != W))
        self.m.p.Wq[l] = Wn
        if l == 2:
            self.m.W2T = np.ascontiguousarray(Wn.T)


# ============================================================================ engine
def chk(v) -> int:
    """sum_n (n + 1) v_n mod 2^32 over the flattened array (the C++ checksum)."""
    v = np.asarray(v, np.int64).ravel()
    return int(np.sum((np.arange(v.size, dtype=np.int64) + 1) * v) & M32)


PE_OUT_WORDS = 7     # dchk_L0, dchk_L1, chk_W0, chk_W2, n_changed_W0, n_changed_W2, rng_xor


class PlasticEngineInt:
    """ThreshAdapt (24-bit offsets) + rank-1 e-prop with SR, driven by the forward recordings.
    ``learn(fwd, xq, Lout_q, ta=True, ep=True)`` after each FxpSNNv2.forward(record=True)."""

    def __init__(self, model: fx.FxpSNNv2, r_star, sigma, ta_cfg: fx.ThreshAdaptConfig = fx.ThreshAdaptConfig(),
                 eta=(0.07719, 0.002694), anchor: float = 0.005,
                 ep_cfg: fx.EPropIntConfig = fx.EPropIntConfig(guard_bits=16), seed: int = 0):
        self.m = model
        self.ta = fx.ThreshAdaptInt(model, r_star, sigma, ta_cfg)
        self.ep = EPropSRInt(model, eta=eta, anchor=anchor, cfg=ep_cfg, seed=seed)

    @staticmethod
    def counts_from_rec(fwd) -> list:
        return [(np.array(fwd["rec"]["v"][l]) > 0).sum(0).astype(np.int64) for l in range(2)]

    def learn(self, fwd: dict, xq, Lout_q, ta: bool = True, ep: bool = True) -> np.ndarray:
        cnt = self.counts_from_rec(fwd)
        for l in range(2):     # the engine sees only the recordings; they determine the counts
            assert (cnt[l] == fwd["counts"][l]).all()
        if ta:
            self.ta.update(cnt)
        self.ep.n_changed = {0: 0, 2: 0}
        if ep:
            self.ep.step(fwd, np.asarray(xq, np.int64), np.asarray(Lout_q, np.int64), apply=True)
        return self.out_words(ta)

    def out_words(self, ta: bool = True) -> np.ndarray:
        p = self.m.p
        return np.array([chk(self.ta.D[0]) if ta else 0, chk(self.ta.D[1]) if ta else 0,
                         chk(p.Wq[0]), chk(p.Wq[2]), self.ep.n_changed[0], self.ep.n_changed[2],
                         self.ep.rng.checksum()], np.int64)


# ============================================================================ closed loop
def lout_q16(delta: float, logits: np.ndarray, action: int) -> np.ndarray:
    """ARM side: Lout = delta (onehot - softmax(logits)) in Q.16, saturated to int32."""
    y = np.asarray(logits, np.float64)
    pi = np.exp(y - y.max())
    pi /= pi.sum()
    oh = np.zeros(len(y))
    oh[action] = 1.0
    return np.clip(np.rint(delta * (oh - pi) * 65536), -(2 ** 31), 2 ** 31 - 1).astype(np.int64)


class FxpPlasticController:
    """Closed-loop integer SNN v2 + plasticity engine (act / observe / reset_episode).

    act(obs): ARM quantises the observation -> frame; PL: sigma-delta + forward (recording).
    observe(r, next_obs, done): ARM: float TD critic -> delta -> Lout (Q.16); PL: engine.learn.
    Every frame / Lout / output word is appended to ``self.log`` for HLS replay."""

    def __init__(self, ckpt_path, cfg="int8", ta: bool = True, ep: bool = True,
                 ta_cfg: fx.ThreshAdaptConfig = fx.ThreshAdaptConfig(eta_shift=10),
                 eta=(0.07719, 0.002694), anchor: float = 0.005, seed: int = 0,
                 critic_lr: float = 0.05, gamma: float = 0.97):
        from nmc.controllers.snn_v2 import _TDCritic
        if isinstance(cfg, str):
            cfg = fx.PRESETS[cfg]
        self.cfg = cfg
        self.params = fx.params_from_checkpoint(ckpt_path, cfg)
        self.model = fx.FxpSNNv2(self.params)
        rs, sg = fx.calib_of(ckpt_path)
        self.engine = PlasticEngineInt(self.model, rs, sg, ta_cfg=ta_cfg, eta=eta, anchor=anchor, seed=seed)
        self.ta_on, self.ep_on = bool(ta), bool(ep)
        self.enc = fx.SigmaDeltaInt(cfg.sd_frac_bits, self.params.nmax)
        self.critic = _TDCritic(critic_lr, gamma)
        self._pending_reset = True
        self._new_ep = True
        self._last = None
        self.log = {"frames": [], "lout": [], "fwd": [], "pe": [], "delta": []}

    def reset_episode(self):
        self.enc.reset()
        self._pending_reset = False
        self._new_ep = True

    def act(self, obs) -> int:
        if self._pending_reset:
            self.reset_episode()
        dq = fx.quantise_direct(obs, self.cfg.x_bits)
        nq = fx.quantise_nearness(obs, self.params.theta, self.cfg.sd_frac_bits)
        self.log["frames"].append(np.concatenate([[int(self._new_ep)], dq, nq]))
        if self._new_ep:
            self.enc.reset()
        self._new_ep = False
        ev = self.enc.step(nq)
        xq = self.model.make_input(dq, ev)
        out = self.model.forward(xq, record=True)
        self._last = {"out": out, "xq": xq, "ev": ev, "obs": np.asarray(obs, np.float64)}
        self.log["fwd"].append((ev, out["S"].copy(), out["action"], [c.copy() for c in out["counts"]]))
        return out["action"]

    def observe(self, reward, next_obs, done) -> None:
        L = self._last
        d = self.critic.td(L["obs"], reward, next_obs, done)
        Lq = lout_q16(d, L["out"]["logits"], L["out"]["action"])
        pe = self.engine.learn(L["out"], L["xq"], Lq, ta=self.ta_on, ep=self.ep_on)
        self.log["lout"].append(Lq)
        self.log["pe"].append(pe)
        self.log["delta"].append(d)
        if done:
            self._pending_reset = True
