"""D-A (R4): device-aware plasticity -- e-prop with the plastic weights stored in memristive
synapses (archive/DA_device_plasticity/README.md).

The ideal e-prop controller (eprop_snn.EPropNavController) keeps every plastic weight as a
float64 and applies the exact update dW = eta * L_j * e_ij (+ anchor pull, clip) once per
decision. On a memristive crossbar the weight is a conductance that can only be changed by
programming pulses, with few levels, a state-dependent (nonlinear) and asymmetric step, and
stochastic writes. This module wraps the ideal controller so that ONLY the weight storage /
write path changes; the forward pass, eligibility traces, TD critic, credit assignment and
symmetric feedback are inherited unchanged.

Device model (per plastic weight = one device + a shared fixed reference)
-----------------------------------------------------------------------
* Normalised conductance g in [a, b]; nominal a = Gmin = 0, b = Gmax = 1 (only the linear
  map to weights matters, so absolute siemens values and the on/off ratio drop out).
* Weight map (offset / reference-column mapping, as in NeuroSim's single-device + reference
  scheme): W = Wr * (2 g - 1), Wr = range_scale * max|W0| of that layer (symmetric range that
  covers every pretrained weight at range_scale = 1). One device per weight; signed weights
  come from subtracting a fixed mid-scale reference current (g_ref = 0.5), which is common to
  a whole column and is not programmed during learning.
* Nonlinear, asymmetric pulse response (Chen, Lin, Seo, Cao, Yu, "NeuroSim", IEEE TCAD 2018;
  Yu, Proc. IEEE 2018): with P = N - 1 pulses spanning the full range and x = pulses / P,
    potentiation  g_P(x) = a + (b - a) * (1 - exp(-nu_P x)) / (1 - exp(-nu_P))
    depression    g_D(x) = b - (b - a) * (1 - exp(-nu_D x)) / (1 - exp(-nu_D))
  nu = 0 is the linear limit. Applying n pulses from the current state moves along the
  curve from the state's equivalent pulse number (closed form below), so potentiation steps
  shrink near Gmax and depression steps shrink near Gmin; for nu > 0 an up-step and a
  down-step from the same state differ (asymmetry), and nu_P != nu_D is allowed.
* Cycle-to-cycle write noise: each pulse adds N(0, sigma_c2c) (fraction of the nominal
  range); n pulses add N(0, sigma_c2c * sqrt|n|) (NeuroSim RealDevice::Write convention).
* Device-to-device variability, fixed per device and seeded per (net, seed) unit: a, b each
  ~ N(nominal, sigma_d2d), nu ~ nu * LogNormal(0, 2 sigma_d2d).
* Optional read noise: N(0, sigma_read) on g at every read (once per decision).
* Update -> pulses: the ideal (anchored) e-prop update dW is converted open-loop into an
  integer pulse count n = SR(dW / dW_step), dW_step = 2 Wr / (N - 1), with unbiased
  stochastic rounding SR (Gupta et al., ICML 2015; stochastic pulse coding of the RPU,
  Gokmen & Vlasov, Front. Neurosci. 2016). Per-decision e-prop updates are mostly far below
  one level, so deterministic rounding would silence learning; SR keeps E[n * dW_step] = dW.
  The controller does not know the device state, so the nonlinearity and noise make the
  realised step differ from the intended one -- exactly the effect under test.
* Initial programming of the pretrained weights: write-and-verify (Alibart, Gao & Strukov,
  Nanotechnology 2012) to the nearest of N uniformly spaced target conductances, clipped to
  that device's own [a, b], plus a residual programming error N(0, sigma_prog)
  (default sigma_prog = sigma_c2c: the last verify pulse's stochasticity).
* levels = None is the continuous, noise-free, linear limit used to verify that the wrapper
  reproduces ideal e-prop (with range_scale = the ideal controller's w_bound_scale = 2 the
  device bounds coincide with the ideal clip).

The anchor target W0 is the original float pretrained weight (a digital reference copy, as
in the ideal controller). Only the plastic layers (0 and -1) are device-backed; the frozen
512x512 middle layer stays ideal in every arm, including the device-programmed frozen one.

Naming (registered in scripts/powered_retest.py, parsed by parse_device_name):
    "<Frozen|e-prop> dev L<N|inf> [nl<P>[-<D>]] [s<c2c%>] [d<d2d%>] [r<read%>] [p<prog%>]
     [w<range_scale>] SNN"
  e.g. "e-prop dev L16 nl2 s2 d5 SNN" = 16 levels, nu_P = nu_D = 2, c2c 2%, d2d 5%;
       "Frozen dev L16 nl2 s2 d5 SNN" = the same devices (same seeds -> identical programmed
       weights), no learning: the matched baseline for that e-prop arm.
       "Anchor dev L16 nl2 s2 d5 SNN" = same devices, eta = 0: only the anchor pull
       anchor * (W0 - W) is written. Control for "stochastic-rounding dither towards the float
       W0" (the anchor keeps pulling each programmed device towards its unquantised value,
       which SR turns into occasional pulses), i.e. a device-only effect without TD credit.
  Missing tokens are 0 (ideal); w defaults to 1 (range = +-max|W0|).

D-A2 accumulate-then-write (archive/DA2_accumulate_write/README.md, sota_decisions D26), opt-in
by the extra tokens "acc<bits>" [th<theta>]:
  * a per-synapse digital accumulator (the "buffer") integrates the ideal (anchored) e-prop
    update in units of one nominal device step, q = dW / dW_step;
  * a device write is issued only when |acc| >= theta steps (default theta = 0.5, D26:
    "write when |acc| >= dG/2"); n = sign(acc) * floor(|acc| - theta + 1) pulses (theta = 0.5:
    round-to-nearest; theta = 1: truncation), and the NOMINAL written amount n is subtracted
    from acc (carry of the residual; open loop, the device state is not read back), as in the
    mixed-precision schemes of Nandakumar et al. (Front. Neurosci. 2020) and Demirag et al.
    (ISCAS 2021, e-prop on PCM);
  * acc<bits> with bits >= 4: two's-complement fixed point, 1 sign + 2 integer bits + (bits - 3)
    fractional bits (range [-4, 4) steps, saturating), the incoming update stochastically
    rounded to the buffer LSB (rounding token "rn" = round-to-nearest instead); acc0 = float64
    buffer (the ideal-buffer reference).
  e.g. "e-prop dev L16 nl2 s2 d5 acc16 SNN". The devices are the same as without the tokens
  (same seeds), so the tier-1 "Frozen dev L16 nl2 s2 d5 SNN" stays the matched baseline.
  Without the tokens the code path is unchanged (stochastic rounding of every update).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from nmc.controllers.eprop_snn import EPropNavController


@dataclass
class DeviceConfig:
    levels: int | None = 16          # number of levels N (P = N-1 pulses full range); None = continuous
    nl_p: float = 0.0                # potentiation nonlinearity nu_P (0 = linear)
    nl_d: float = 0.0                # depression nonlinearity nu_D
    c2c: float = 0.0                 # cycle-to-cycle sigma per pulse, fraction of nominal range
    d2d: float = 0.0                 # device-to-device sigma of Gmin/Gmax (fraction of range); nu: 2x relative
    read: float = 0.0                # read-noise sigma, fraction of range, per decision
    prog: float | None = None        # programming-error sigma (None -> = c2c)
    range_scale: float = 1.0         # Wr = range_scale * max|W0| per layer
    rounding: str = "stochastic"     # "stochastic" | "nearest"
    # D-A2 accumulate-then-write (None = off: every update is stochastically rounded to pulses)
    acc_bits: int | None = None      # 0 = float64 buffer; >= 4 = fixed point, LSB = 2^-(bits-3) step
    acc_theta: float = 0.5           # write threshold in nominal device steps
    acc_round: str = "stochastic"    # rounding of the update into a fixed-point buffer
    acc_strict: bool = False         # fire only if |acc| > theta (token "gt"); default >= theta
    acc_verify: bool = False         # token "wv": read-back carry (write-verify), see _verify_carry
    acc_cancel_k: int = 0            # token "cs<k>": withhold a write that would reverse this
                                     # synapse's previous write within k decisions (0 = off)
    dither_p: float = 0.0            # token "dith<p>": learning-free +-1 dither writes, prob p per
                                     # synapse per decision, in zero-mean +s/-s pairs (0 = off)

    @property
    def prog_sigma(self) -> float:
        return self.c2c if self.prog is None else self.prog


_NAME_RE = re.compile(r"^(Frozen|e-prop|Anchor) dev L(\d+|inf)((?: [a-z]+[0-9.\-]*)*) SNN$")


def parse_device_name(name: str):
    """'e-prop dev L16 nl2 s2 d5 SNN' -> (mode, DeviceConfig(...)), mode in {"e-prop",
    "Frozen", "Anchor"}; None if no match. Use mode == "e-prop" / != "Frozen" as needed."""
    m = _NAME_RE.match(name)
    if not m:
        return None
    mode = m.group(1)
    cfg = DeviceConfig(levels=None if m.group(2) == "inf" else int(m.group(2)))
    for tok in m.group(3).split():
        if tok == "rn":                      # D-A2: round-to-nearest into the buffer
            cfg.acc_round = "nearest"
            continue
        if tok == "gt":                      # D-A2 amendment: strict threshold |acc| > theta
            cfg.acc_strict = True
            continue
        if tok == "wv":                      # D-A2 amendment 2: write-verify (read-back carry)
            cfg.acc_verify = True
            continue
        mt = re.match(r"([a-z]+)([0-9.\-]+)$", tok)
        if mt is None:
            raise ValueError(f"unknown device token {tok!r} in {name!r}")
        key, val = mt.groups()
        if key == "acc":
            cfg.acc_bits = int(val)
            if cfg.acc_bits != 0 and cfg.acc_bits < 4:
                raise ValueError("acc<bits>: bits must be 0 (float) or >= 4")
        elif key == "th":
            cfg.acc_theta = float(val)
        elif key == "cs":
            cfg.acc_cancel_k = int(val)
        elif key == "dith":
            cfg.dither_p = float(val)
        elif key == "nl":
            p, _, d = val.partition("-")
            cfg.nl_p = float(p)
            cfg.nl_d = float(d) if d else float(p)
        elif key == "s":
            cfg.c2c = float(val) / 100.0
        elif key == "d":
            cfg.d2d = float(val) / 100.0
        elif key == "r":
            cfg.read = float(val) / 100.0
        elif key == "p":
            cfg.prog = float(val) / 100.0
        elif key == "w":
            cfg.range_scale = float(val)
        else:
            raise ValueError(f"unknown device token {tok!r} in {name!r}")
    if cfg.levels is not None and cfg.levels < 2:
        raise ValueError("levels must be >= 2")
    if cfg.acc_bits is None and (cfg.acc_theta != 0.5 or cfg.acc_round != "stochastic" or cfg.acc_strict
                                or cfg.acc_verify or cfg.acc_cancel_k or cfg.dither_p):
        raise ValueError(f"th/rn tokens need acc<bits> in {name!r}")
    if cfg.acc_bits is not None and cfg.levels is None:
        raise ValueError("accumulate-then-write needs a finite level count")
    return mode, cfg


def _frac(nu: np.ndarray, dx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For the curve f(x) = (1 - e^{-nu x}) / (1 - e^{-nu}): moving dx >= 0 along it from a
    state u gives u' = u * e^{-nu dx} + (1 - e^{-nu dx}) / (1 - e^{-nu}). Returns
    (e^{-nu dx}, (1 - e^{-nu dx}) / (1 - e^{-nu})), with the exact linear limit at nu = 0."""
    lin = nu <= 1e-9
    nus = np.where(lin, 1.0, nu)
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.exp(-nus * dx)
        fr = -np.expm1(-nus * dx) / -np.expm1(-nus)
    return np.where(lin, 1.0, e), np.where(lin, dx, fr)


def pulse_response(u: np.ndarray, n: np.ndarray, P: int, nu_p, nu_d) -> np.ndarray:
    """Deterministic device update in device-normalised coordinates u = (g - a)/(b - a) in
    [0, 1]: n > 0 potentiation pulses, n < 0 depression pulses, P = N - 1 pulses per full
    range. Pure function (used by the array and by the unit tests / pulse-curve plots)."""
    u = np.asarray(u, dtype=np.float64)
    dx = np.abs(np.asarray(n, dtype=np.float64)) / P
    nu_p = np.broadcast_to(np.asarray(nu_p, dtype=np.float64), u.shape)
    nu_d = np.broadcast_to(np.asarray(nu_d, dtype=np.float64), u.shape)
    ep, fp = _frac(nu_p, dx)
    ed, fd = _frac(nu_d, dx)
    up = u * ep + fp                       # potentiation: towards 1
    ud = 1.0 - ((1.0 - u) * ed + fd)       # depression: mirrored curve, towards 0
    out = np.where(n > 0, up, np.where(n < 0, ud, u))
    return np.clip(out, 0.0, 1.0)


class DeviceArray:
    """One crossbar holding the plastic weights of one layer."""

    def __init__(self, W0: np.ndarray, cfg: DeviceConfig, rng_d2d: np.random.Generator,
                 rng_prog: np.random.Generator, rng_write: np.random.Generator,
                 rng_read: np.random.Generator, rng_acc: np.random.Generator | None = None):
        self.cfg = cfg
        self.shape = W0.shape
        self.Wr = cfg.range_scale * float(np.abs(W0).max())
        self.rng_write, self.rng_read = rng_write, rng_read
        # device-to-device variability (fixed per device)
        if cfg.d2d > 0:
            self.a = rng_d2d.normal(0.0, cfg.d2d, self.shape)
            self.b = 1.0 + rng_d2d.normal(0.0, cfg.d2d, self.shape)
            self.b = np.maximum(self.b, self.a + 0.5)        # keep a usable window
            self.nu_p = cfg.nl_p * np.exp(rng_d2d.normal(0.0, 2 * cfg.d2d, self.shape))
            self.nu_d = cfg.nl_d * np.exp(rng_d2d.normal(0.0, 2 * cfg.d2d, self.shape))
        else:
            self.a = np.zeros(self.shape)
            self.b = np.ones(self.shape)
            self.nu_p = np.full(self.shape, cfg.nl_p)
            self.nu_d = np.full(self.shape, cfg.nl_d)
        self._linear_ideal = (cfg.d2d == 0 and cfg.nl_p == 0 and cfg.nl_d == 0)
        # write-and-verify programming of the pretrained weights
        gt = (W0 / self.Wr + 1.0) / 2.0                     # nominal target conductance
        if cfg.levels is not None:
            gt = np.round(gt * (cfg.levels - 1)) / (cfg.levels - 1)
        if cfg.prog_sigma > 0:
            gt = gt + rng_prog.normal(0.0, cfg.prog_sigma, self.shape)
        self.g = np.clip(gt, self.a, self.b)
        self.g_prog = self.g.copy()
        self.n_pulses = 0            # total |pulses| issued
        self.n_events = 0            # device-write events (n != 0)
        # D-A2 accumulate-then-write buffer (only allocated when enabled)
        self.acc = None
        if cfg.acc_bits is not None:
            if cfg.levels is None:
                raise ValueError("accumulate-then-write needs a finite level count")
            self.acc = np.zeros(self.shape)              # in nominal device steps
            self.rng_acc = rng_acc if rng_acc is not None else np.random.default_rng(0)
            if cfg.acc_bits > 0:
                self.acc_lsb = 2.0 ** -(cfg.acc_bits - 3)
                self.acc_max = 4.0 - self.acc_lsb
            self.n_acc_sat = 0       # saturation events of the fixed-point buffer
            self.last_sign = np.zeros(self.shape)   # sign of each synapse's last write
            self.n_reversals = 0     # writes opposite in sign to that synapse's previous write
            # D-A2 amendment 3 (only used when the tokens are present)
            self.t = 0                               # decisions seen by this array
            self.t_last = np.full(self.shape, -10 ** 9)
            self.n_suppressed = 0    # withheld reversing writes (cs<k>)
            self.dith_state = np.zeros(self.shape)  # sign of an open dither pair (0 = none)
            self.n_dither = 0        # dither pulses issued (dith<p>)
            self.rng_dith = np.random.default_rng([0xD17, int(rng_acc.integers(0, 2 ** 31))]) \
                if (cfg.dither_p > 0 and rng_acc is not None) else None

    # weights ------------------------------------------------------------------------
    def read(self, noisy: bool = False) -> np.ndarray:
        g = self.g
        if noisy and self.cfg.read > 0:
            g = g + self.rng_read.normal(0.0, self.cfg.read, self.shape)
        return self.Wr * (2.0 * g - 1.0)

    # write --------------------------------------------------------------------------
    def update(self, dW: np.ndarray) -> None:
        cfg = self.cfg
        if cfg.levels is None:                                 # continuous limit
            if self._linear_ideal and cfg.c2c == 0:
                self.g = np.clip(self.g + dW / (2.0 * self.Wr), 0.0, 1.0)
                return
            P = 1.0
            n = dW / (2.0 * self.Wr)                           # "pulses" = fraction of range
        elif self.acc is not None:                             # D-A2 accumulate-then-write
            P = cfg.levels - 1
            n = self._accumulate(dW / (2.0 * self.Wr) * P)
            if cfg.dither_p > 0:
                n = self._dither(n)
            if n is None:
                return
            g_old = self.g
        else:
            P = cfg.levels - 1
            q = dW / (2.0 * self.Wr) * P
            if cfg.rounding == "stochastic":
                fl = np.floor(q)
                n = fl + (self.rng_write.random(self.shape) < (q - fl))
            else:
                n = np.round(q)
            nz = n != 0
            k = int(nz.sum())
            if k == 0:
                return
            self.n_pulses += int(np.abs(n).sum())
            self.n_events += k
        rngw = self.b - self.a
        u = (self.g - self.a) / rngw
        u = pulse_response(u, n, P, self.nu_p, self.nu_d)
        g = self.a + rngw * u
        if cfg.c2c > 0:
            # per pulse -> sqrt|n| for n pulses; continuous limit: one write event
            sig = cfg.c2c * (np.sqrt(np.abs(n)) if cfg.levels is not None else 1.0)
            g = g + np.where(n != 0, self.rng_write.normal(0.0, 1.0, self.shape) * sig, 0.0)
        self.g = np.clip(g, self.a, self.b)
        if self.acc is not None and cfg.acc_verify:
            self._verify_carry(n, g_old, P)

    def _verify_carry(self, n: np.ndarray, g_old: np.ndarray, P: int) -> None:
        """D-A2 amendment 2, write-verify as a read-back carry: after the pulses, read the
        device and replace the nominal carry (acc -= n) by the REALISED change, acc -= dg * P
        (dg in nominal-range units, so dg * P is in nominal steps). Nonlinear step sizes, c2c
        noise and clipping at the device bounds are thus corrected over the following writes
        instead of being forgotten. The correction is rounded to the buffer LSB (nearest)."""
        corr = np.where(n != 0, n - (self.g - g_old) * P, 0.0)
        if self.cfg.acc_bits > 0:
            corr = np.round(corr / self.acc_lsb) * self.acc_lsb
            self.acc = np.clip(self.acc + corr, -self.acc_max - self.acc_lsb, self.acc_max)
        else:
            self.acc = self.acc + corr

    def _accumulate(self, q: np.ndarray):
        """Add the update q (nominal device steps) to the buffer; return the integer pulse
        counts to write now (None if no device fires) and carry the nominal residual."""
        cfg = self.cfg
        if cfg.acc_bits == 0:
            acc = self.acc + q
        else:
            x = q / self.acc_lsb
            if cfg.acc_round == "stochastic":
                fl = np.floor(x)
                x = fl + (self.rng_acc.random(self.shape) < (x - fl))
            else:
                x = np.round(x)
            acc = self.acc + x * self.acc_lsb       # exact: integer multiples of a power of 2
            sat = np.abs(acc) > self.acc_max
            if sat.any():
                self.n_acc_sat += int(sat.sum())
                acc = np.clip(acc, -self.acc_max - self.acc_lsb, self.acc_max)
        # NB (D-A2 finding): with ">=" and theta = 0.5 a buffer sitting exactly at +-0.5 steps
        # fires, lands at -+0.5 and fires again next decision (tie toggling); "gt" avoids it
        fire = (np.abs(acc) > cfg.acc_theta) if cfg.acc_strict else (np.abs(acc) >= cfg.acc_theta)
        if not fire.any():
            self.acc = acc
            return None
        n = np.where(fire, np.sign(acc) * np.floor(np.abs(acc) - cfg.acc_theta + 1.0), 0.0)
        if cfg.acc_cancel_k > 0:
            # D-A2 amendment 3: withhold a write that would undo this synapse's previous write
            # within k decisions. The buffer is NOT debited, so the write is re-evaluated at every
            # decision and goes through once k decisions have passed (or the buffer falls back).
            self.t += 1
            sup = fire & (np.sign(n) == -self.last_sign) & (self.t - self.t_last <= cfg.acc_cancel_k)
            if sup.any():
                self.n_suppressed += int(sup.sum())
                n = np.where(sup, 0.0, n)
            self.t_last = np.where(n != 0, self.t, self.t_last)
        self.acc = acc - n                          # nominal carry (open loop)
        k = int((n != 0).sum())
        if k == 0:
            return None
        self.n_pulses += int(np.abs(n).sum())
        self.n_events += k
        sg = np.sign(n)
        self.n_reversals += int(((sg != 0) & (sg == -self.last_sign)).sum())
        self.last_sign = np.where(sg != 0, sg, self.last_sign)
        return n

    def _dither(self, n):
        """D-A2 amendment 3 (A11): learning-free dither. With probability p per synapse per decision
        a +-1 pulse is added; pulses come in pairs (random sign s, then -s at the synapse's next
        dither event), so the nominal dither is zero-mean. Not counted as learning writes."""
        if self.rng_dith is None:
            raise ValueError("dither needs rng_acc")
        ev = self.rng_dith.random(self.shape) < self.cfg.dither_p
        if not ev.any():
            return n
        s0 = np.where(self.rng_dith.random(self.shape) < 0.5, 1.0, -1.0)
        d = np.where(ev, np.where(self.dith_state == 0, s0, -self.dith_state), 0.0)
        self.dith_state = np.where(ev, np.where(self.dith_state == 0, s0, 0.0), self.dith_state)
        k = int((d != 0).sum())
        self.n_dither += k
        self.n_pulses += k
        out = d if n is None else n + d
        self.n_events += int(((out != 0) & ((n == 0) if n is not None else True)).sum())
        return out if np.any(out != 0) else None


class EPropDeviceController(EPropNavController):
    """Ideal e-prop with device-backed plastic weights (see module docstring).

    learn=False gives the device-programmed frozen arm: same programmed devices (same seeds)
    as the matching e-prop arm, no writes. device_seed should identify the paired unit, e.g.
    (net, seed), so every arm with the same device config gets identical devices.
    """

    def __init__(self, ckpt_path: str, device: DeviceConfig, device_seed=(0, 0),
                 learn: bool = True, **kw):
        super().__init__(ckpt_path, **kw)
        self.device = device
        if not isinstance(learn, bool):          # guard: a mode string ("Frozen") is truthy
            raise TypeError(f"learn must be bool, got {learn!r}")
        self.learn = learn
        ds = [int(x) for x in np.atleast_1d(device_seed)]
        mk = lambda k: np.random.default_rng([0xDA, *ds, k])
        rng_d2d, rng_prog, rng_write, rng_read = mk(1), mk(2), mk(3), mk(4)
        rng_acc = mk(5) if device.acc_bits is not None else None   # D-A2 buffer rounding only
        self.arrays: dict[int, DeviceArray] = {}
        for i in self.plastic_layers:
            arr = DeviceArray(self.W0[i], device, rng_d2d, rng_prog, rng_write, rng_read,
                              rng_acc=rng_acc)
            self.arrays[i] = arr
            self.layers[i].W[...] = arr.read()
            if learn:
                self.layers[i].consolidate = self._make_consolidate(i)
            else:                     # no updates -> skip the eligibility bookkeeping
                self.layers[i].track_eligibility = False
                self.layers[i].reset_state()
        self.W_prog = {i: self.layers[i].W.copy() for i in self.plastic_layers}

    def _make_consolidate(self, i: int):
        layer, arr = self.layers[i], self.arrays[i]

        def consolidate(post_learning_signal, anchor=0.0, W0=None):
            # the ideal update (identical arithmetic to ALIFEpropLayer.consolidate) ...
            W = layer.W
            Wt = W + layer.cfg.eta * post_learning_signal[:, None] * layer.e_acc
            if anchor > 0.0 and W0 is not None:
                Wt = Wt + anchor * (W0 - Wt)
            # ... written to the devices as pulses; the device bounds replace the float clip
            arr.update(Wt - W)
            layer.W[...] = arr.read()
            layer.e_acc[:] = 0.0
        return consolidate

    def act(self, obs) -> int:
        if self.device.read > 0:
            for i, arr in self.arrays.items():
                self.layers[i].W[...] = arr.read(noisy=True)
        return super().act(obs)

    def observe(self, reward: float, next_obs, done: bool) -> None:
        if self.learn:
            super().observe(reward, next_obs, done)

    def weight_norms(self) -> dict:
        """--weight-log side-car: drift from the float W0 and from the programmed state,
        and cumulative pulse counts (write energy / endurance proxy)."""
        d = {}
        for i, arr in self.arrays.items():
            W = arr.read()
            d[f"dW_L{i}"] = float(np.linalg.norm(W - self.W0[i]))
            d[f"dWrel_L{i}"] = d[f"dW_L{i}"] / max(float(np.linalg.norm(self.W0[i])), 1e-12)
            d[f"dWprog_L{i}"] = float(np.linalg.norm(W - self.W_prog[i]))
            d[f"pulses_L{i}"] = arr.n_pulses
            d[f"events_L{i}"] = arr.n_events
            if arr.acc is not None:                  # D-A2 buffer statistics
                d[f"accabs_L{i}"] = float(np.abs(arr.acc).mean())
                d[f"accmax_L{i}"] = float(np.abs(arr.acc).max())
                d[f"accsat_L{i}"] = arr.n_acc_sat
                d[f"rev_L{i}"] = arr.n_reversals          # cumulative, like pulses/events
                if arr.cfg.acc_cancel_k:
                    d[f"supp_L{i}"] = arr.n_suppressed
                if arr.cfg.dither_p:
                    d[f"dith_L{i}"] = arr.n_dither
        return d
