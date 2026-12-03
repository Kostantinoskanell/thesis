"""L9c experiment 1: write-verify programming with k retries (additive; L9's scripts/l9_variants.py unchanged).

Variant token handled by scripts/l9c_walktest.py:

  devwv:<spec> k<K>@<inst>      e.g. 'devwv:L16 s2 d5 k3@0'

Programming model = L9 / L9b / D-A frozen device (scripts/l9_variants.device, eprop_device.DeviceArray)
EXACTLY, same seeds per (layer, instance), followed by K verify-and-retry passes:

  * target  g* = nearest of L uniform levels of the nominal conductance (W / Wr + 1) / 2, Wr = max|W|
    per layer (what DeviceArray already programs before its residual error);
  * pass 0  = DeviceArray's own programming: g = clip(g* + N(0, sigma_prog), a, b)   (identical to 'dev:')
  * verify  = read back g (exact read; these configs have no read noise) and accept a device iff
    |g - g*| <= tol, tol = half a level step = 0.5 / (L - 1)  (i.e. it reads back as its target level);
  * retry r = 1..K: every device that failed the verify is re-programmed from scratch,
    g = clip(g* + N(0, sigma_prog), a, b), with a fresh draw from a dedicated stream
    default_rng([7919, inst, layer + 1, 0x5EED, r]) of the FULL layer shape (so the draws of retry r do
    not depend on K: K = 1 is a prefix of K = 3 and all K share the chip's d2d windows and pass-0 errors
    -- the comparison k0/k1/k3 is paired per device).
  * The last attempt is kept (a real write-verify loop cannot go back to an earlier state). Devices
    whose target lies outside their own d2d window [a, b] can never pass (clip); they are still
    retried, which is what a real controller would do without a window map.

K = 0 gives weights bit-identical to the L9 'dev:<spec>@<inst>' variant (checked by `selftest`).
Programming overhead is reported per policy: fraction of devices failing after each pass and the
mean number of programming attempts per device (1 + retries) -- a one-time cost, not per control step.
"""
from __future__ import annotations

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

TOKEN = re.compile(r"devwv:(.+) k(\d+)@(\d+)")


def wv_device(pol, spec: str, inst: int, k: int):
    from l9_variants import _snn
    from nmc.controllers.eprop_device import DeviceArray, parse_device_name
    parsed = parse_device_name(f"Frozen dev {spec} SNN")
    if parsed is None:
        raise ValueError(f"bad device spec {spec!r}")
    _, cfg = parsed
    if cfg.read > 0:
        raise ValueError("write-verify variant implemented for read-noise-free configs only")
    if cfg.levels is None:
        raise ValueError("write-verify needs a finite level count")
    if not isinstance(k, int) or k < 0:
        raise TypeError(f"k must be a non-negative int, got {k!r}")
    net = _snn(pol)
    if net is None:
        raise ValueError("device programming implemented for spiking policies only")
    L = cfg.levels
    tol = 0.5 / (L - 1)
    sig = cfg.prog_sigma
    # --- identical seeding to l9_variants.device ---------------------------------------
    ss = np.random.SeedSequence([7919, int(inst)])
    newW, fail_after, attempts, n_dev = [], np.zeros(k + 1), 0.0, 0
    for li, w in enumerate(net.W):
        r = [np.random.default_rng(s) for s in ss.spawn(4)]
        ss = np.random.SeedSequence([7919, int(inst), li + 1])
        W0 = w.T.astype(np.float64)
        da = DeviceArray(W0, cfg, *r)
        gstar = np.round((W0 / da.Wr + 1.0) / 2.0 * (L - 1)) / (L - 1)
        g = da.g.copy()
        bad = np.abs(g - gstar) > tol
        fail_after[0] += bad.sum()
        att = np.ones(g.shape)
        for rr in range(1, k + 1):
            rng = np.random.default_rng([7919, int(inst), li + 1, 0x5EED, rr])
            fresh = gstar + (rng.normal(0.0, sig, g.shape) if sig > 0 else 0.0)
            att += bad
            g = np.where(bad, np.clip(fresh, da.a, da.b), g)
            bad = np.abs(g - gstar) > tol
            fail_after[rr] += bad.sum()
        da.g = g
        attempts += att.sum(); n_dev += g.size
        newW.append(da.read(noisy=False).T.astype(np.float32))
    net.W = newW
    pol.device_cfg = cfg
    stats = dict(wv_k=k, wv_tol=tol, wv_fail_frac_after_pass=(fail_after / n_dev).tolist(),
                 wv_attempts_per_device=attempts / n_dev, wv_n_devices=n_dev)
    prev = getattr(pol, "extra_stats", None)

    def extra_stats():
        out = dict(prev()) if callable(prev) else {}
        out.update(stats)
        return out
    pol.extra_stats = extra_stats
    return pol


def apply_l9c_variant(pol, variant: str):
    """Tokens joined by '+': 'devwv:...' handled here, everything else by l9_variants.apply_variant."""
    from l9_variants import apply_variant
    adapt_cb = None
    rest = []
    for tok in [t for t in variant.split("+") if t]:
        m = TOKEN.fullmatch(tok)
        if m:
            if rest:
                pol, adapt_cb = apply_variant(pol, "+".join(rest)); rest = []
            pol = wv_device(pol, m.group(1), int(m.group(3)), int(m.group(2)))
        else:
            rest.append(tok)
    if rest:
        pol, adapt_cb = apply_variant(pol, "+".join(rest))
    return pol, adapt_cb


def selftest():
    """k = 0 must equal L9's 'dev:' bit for bit; retries must only reduce |g - g*| violations."""
    from l9_walktest import build_policy
    path = os.path.join(ROOT, "data", "l9_final", "t2c_sp_s0.pt")
    for spec in ("L16 s2 d5", "L32 s2 d5", "L16"):
        for inst in (0, 3):
            a, _ = build_policy("x", path, f"dev:{spec}@{inst}")
            b, _ = build_policy("x", path, "")
            b, _ = apply_l9c_variant(b, f"devwv:{spec} k0@{inst}")
            same = all(np.array_equal(x, y) for x, y in zip(a.W, b.W))
            fr = []
            for k in (1, 3):
                c, _ = build_policy("x", path, "")
                c, _ = apply_l9c_variant(c, f"devwv:{spec} k{k}@{inst}")
                fr.append(c.extra_stats()["wv_fail_frac_after_pass"])
            print(f"{spec}@{inst}: k0 == dev: {same}; fail fraction after passes k1 {np.round(fr[0], 4)}, k3 {np.round(fr[1], 4)}")
            assert same
            assert fr[1][:2] == fr[0], "K=1 must be a prefix of K=3"


if __name__ == "__main__":
    selftest()
