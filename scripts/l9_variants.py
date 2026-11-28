"""L9 phase-2 policy transforms (applied at deployment; the checkpoint is never modified).

Variant grammar (one string, tokens separated by '+'):
  q<b>[pc]          symmetric int<b> weight quantisation of every synaptic layer + the population
                    decoder (F1 `quantise_weights`, per tensor or per output row), simulated in
                    float (dequantised); biases / encoder fields stay at accumulator precision.
  s16               neuron state (encoder IF residual, LIF current and voltage) on an int16 grid
                    with LSB = v_th / 2^9 (+-64 v_th range, saturating) -- the E1/L8 energy model's
                    state precision.
  dev:<spec>@<k>    memristive programming of every synaptic layer (frozen device, no learning):
                    <spec> is a D-A device name body, e.g. 'L16 nl2 s2 d5' (eprop_device grammar),
                    k = device-instance seed. Write-and-verify to the nearest of L levels inside
                    each device's own [a, b] (d2d), residual programming error N(0, prog = c2c).
                    Nonlinearity only affects later pulse updates, so it is inert for frozen
                    weights (kept in the name for comparability with D-A). r<x> adds read noise
                    per control step.
  ta                M14 ThreshAdapt on hidden layers 0 and 1 (P3 defaults: alpha 2^-3, eta 2^-8,
                    lam 2^-8, dmax 2^-2, z_clip 3, sigma floor 1/T), per episode from dth = 0;
                    r*, sigma* from clean selection-set rollouts (<ckpt>_l9calib.npz).
  tag               ThreshAdapt + efference-copy gate (D30 analogue for a walker): the gate signal
                    is the walker's own left/right mirror asymmetry of its joint targets (6-d,
                    EMA 2^-6), normalised by its clean calibration RMS; closure
                    c = clip((g - lo)/(hi - lo), 0, 1) with lo = clean 95th percentile, hi = 2 lo;
                    update x (1 - c), reverse dth *= (1 - 2^-5 c).
"""
from __future__ import annotations

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np

from nmc.fpga.fixed_point import quantise_weights


def _deq(W_in_out: np.ndarray, bits: int, per_channel: bool) -> np.ndarray:
    """W stored (in, out); quantise per output row of W^T (F1 convention: rows = outputs)."""
    Wq, s = quantise_weights(W_in_out.T, bits, per_channel=per_channel)
    return (Wq * s[:, None]).T.astype(np.float32)


def _snn(pol):
    """Return the NpPopSAN inside a policy (itself or the CPG wrapper's net), or None."""
    if getattr(pol, "kind", "") == "snn":
        return pol
    if getattr(pol, "kind", "") == "cpg_snn":
        return pol.net
    return None


def quantise(pol, bits: int, per_channel: bool):
    net = _snn(pol)
    if net is not None:
        net.W = [_deq(w, bits, per_channel) for w in net.W]
        net.dec_w = _deq(net.dec_w.T, bits, per_channel).T.copy()
        return pol
    if hasattr(pol, "weights"):          # teacher MLP (float64, (in, out))
        pol.weights = [_deq(w, bits, per_channel).astype(np.float64) for w in pol.weights]
        return pol
    pol.W = [_deq(w, bits, per_channel) for w in pol.W]   # MLP student
    return pol


def state16(pol):
    net = _snn(pol)
    if net is None:
        return pol
    lsb = np.float32(0.5 / 2 ** 9)
    lim = np.float32(32767) * lsb

    def q(_name, x):
        return np.clip(np.round(x / lsb) * lsb, -lim, lim).astype(np.float32)
    net.state_quant = q
    return pol


def device(pol, spec: str, inst: int):
    from nmc.controllers.eprop_device import DeviceArray, parse_device_name
    parsed = parse_device_name(f"Frozen dev {spec} SNN")
    if parsed is None:
        raise ValueError(f"bad device spec {spec!r}")
    _, cfg = parsed
    net = _snn(pol)
    if net is None:
        raise ValueError("device programming implemented for spiking policies only")
    ss = np.random.SeedSequence([7919, int(inst)])
    arrays = []
    newW = []
    for k, w in enumerate(net.W):
        r = [np.random.default_rng(s) for s in ss.spawn(4)]
        ss = np.random.SeedSequence([7919, int(inst), k + 1])
        da = DeviceArray(w.T.astype(np.float64), cfg, *r)      # rows = outputs (D-A convention)
        arrays.append(da)
        newW.append(da.read(noisy=False).T.astype(np.float32))
    net.W = newW
    if cfg.read > 0:
        net._dev_arrays = arrays
        base_forward = net.forward_norm

        def forward_with_read_noise(x, alive=None):
            net.W = [a.read(noisy=True).T.astype(np.float32) for a in arrays]
            return base_forward(x, alive)
        net.forward_norm = forward_with_read_noise
    pol.device_cfg = cfg
    return pol


# ----------------------------------------------------------------------------- homeostasis
MIRROR = np.array([[1, 4, 1], [2, 5, 1], [7, 10, 1], [8, 11, 1], [0, 3, -1], [6, 9, -1]])
# action order FR(0-2) FL(3-5) RR(6-8) RL(9-11) x (hip, thigh, calf); hips are mirrored (sign -1 -> sum)


def mirror_asym(a: np.ndarray) -> np.ndarray:
    i, j, sgn = MIRROR[:, 0], MIRROR[:, 1], MIRROR[:, 2]
    return a[:, i] - sgn * a[:, j]


def calib_path(ckpt: str) -> str:
    return os.path.splitext(ckpt)[0] + "_l9calib.npz"


class ThreshAdaptWalker:
    """Wraps a spiking walker policy; per-env, per-neuron threshold offsets on hidden layers."""

    def __init__(self, pol, calib: dict, layers=(0, 1), alpha=2.0 ** -3, eta=2.0 ** -8, lam=2.0 ** -8,
                 dmax=2.0 ** -2, z_clip=3.0, gate: bool = False, gate_beta=2.0 ** -6, gate_rev=2.0 ** -5):
        if not isinstance(gate, bool):
            raise TypeError(f"gate must be bool, got {gate!r}")
        self.pol, self.net = pol, _snn(pol)
        self.name, self.kind = pol.name, pol.kind
        self.T = self.net.T
        self.sizes = self.net.sizes
        self.layers = list(layers)
        self.alpha, self.eta, self.lam, self.dmax, self.z_clip = alpha, eta, lam, dmax, z_clip
        self.r_star = {l: calib[f"r_star_L{l}"] for l in self.layers}
        self.sigma = {l: np.maximum(calib[f"sigma_L{l}"], 1.0 / self.T) for l in self.layers}
        self.v0 = {l: self.net.vth[l].copy() for l in self.layers}
        self.gate, self.gate_beta, self.gate_rev = gate, gate_beta, gate_rev
        self.g_scale = float(calib["gate_rms"]); self.g_lo = float(calib["gate_p95"]); self.g_hi = 2 * self.g_lo
        self.log = dict(closed=[], dth_abs=[])

    def fc_dims(self):
        return self.pol.fc_dims()

    def rates(self):
        return self.pol.rates()

    def reset(self, n, mask=None):
        self.pol.reset(n, mask)
        self.n = n
        self.rbar = {l: np.tile(self.r_star[l], (n, 1)) for l in self.layers}
        self.dth = {l: np.zeros((n, len(self.r_star[l]))) for l in self.layers}
        self.s = np.zeros((n, 6))
        self._set()

    def on_dead(self, dead):
        self.pol.on_dead(dead)
        self.alive = ~dead

    def _set(self):
        for l in self.layers:
            self.net.vth[l] = (self.v0[l][None, :] + self.dth[l]).astype(np.float32)

    def act(self, obs):
        a = self.pol.act(obs)
        c = np.zeros(self.n)
        if self.gate:
            self.s += self.gate_beta * (mirror_asym(a) - self.s)
            g = np.linalg.norm(self.s, axis=1) / self.g_scale
            c = np.clip((g - self.g_lo) / (self.g_hi - self.g_lo), 0.0, 1.0)
        m = (1.0 - c)[:, None]
        for l in self.layers:
            r = self.net.last_layer_rates[l]
            self.rbar[l] += self.alpha * (r - self.rbar[l])
            z = np.clip((self.rbar[l] - self.r_star[l]) / self.sigma[l], -self.z_clip, self.z_clip)
            self.dth[l] = np.clip((1.0 - self.lam) * self.dth[l] + self.eta * m * z, -self.dmax, self.dmax)
            if self.gate:
                self.dth[l] *= (1.0 - self.gate_rev * c)[:, None]
        self._set()
        al = getattr(self, "alive", np.ones(self.n, bool))
        self.log["closed"].append(float(c[al].mean()) if al.any() else 0.0)
        self.log["dth_abs"].append(float(np.mean([np.abs(self.dth[l][al]).mean() for l in self.layers])) if al.any() else 0.0)
        return a

    def extra_stats(self):
        return dict(gate_closed_mean=float(np.mean(self.log["closed"])),
                    dth_abs_final=self.log["dth_abs"][-1] if self.log["dth_abs"] else 0.0,
                    dth_abs_mean=float(np.mean(self.log["dth_abs"])))


def apply_variant(pol, variant: str):
    adapt_cb = None
    for tok in [t for t in variant.split("+") if t]:
        m = re.fullmatch(r"q(\d+)(pc)?", tok)
        if m:
            pol = quantise(pol, int(m.group(1)), bool(m.group(2)))
            continue
        if tok == "s16":
            pol = state16(pol); continue
        m = re.fullmatch(r"dev:(.+)@(\d+)", tok)
        if m:
            pol = device(pol, m.group(1), int(m.group(2))); continue
        if tok in ("ta", "tag"):
            ck = getattr(pol, "_ckpt_path", None)
            if ck is None:
                raise ValueError("ThreshAdapt needs the checkpoint path (set pol._ckpt_path)")
            calib = dict(np.load(calib_path(ck)))
            pol = ThreshAdaptWalker(pol, calib, gate=(tok == "tag"))
            continue
        raise ValueError(f"unknown variant token {tok!r}")
    return pol, adapt_cb
