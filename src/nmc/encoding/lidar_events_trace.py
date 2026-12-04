"""M12p (archive/M12p_motion_input): a slow synaptic trace on SNN v2's sigma-delta LiDAR events.

Additive module: nmc.encoding.lidar_events is NOT modified. This file defines a new event-spec
mode "sdtrace" and dispatch helpers that fall back to the original encoder for every other spec,
so SNN v2 (spec "sd:theta=0.01,nmax=3,leak=1.0") is untouched.

What it computes (per decision, dt = 0.04 s):

    ev_t    = the unchanged "sd" sigma-delta event vector [ON(32), OFF(32)] = n / nmax
    tr_t    = lam * tr_{t-1} + ev_t          (per channel, 64 channels, tr = 0 at episode start)
    output  = [ev_t (64), tr_t (64)]         -> 128 event channels (41 analog + 128 = 169 inputs)

The trace is a first-order (current-based, CUBA) synapse with a slow time constant
tau = -dt / ln(lam) (lam = 0.9 -> 0.38 s) driven by the SAME events that SNN v2 already receives
through its fast (one-decision) pathway. It is input-side state like the sigma-delta accumulator
(reset at episode start), not network state: the ALIF network is still reset at every decision,
so the copycat failure of carried membrane state (T2 carry/) does not apply directly.

Why it carries motion information: one decision of sd events says "this ray's nearness changed by
>= theta since its last event"; at 0.15-0.4 m/s a mover produces an event on a ray only every
3-10 decisions, so a single decision's event vector is mostly 0. The trace integrates the last
~10 decisions per ray: its magnitude ~ the ray's range rate (ON trace for approach, OFF for
recession), and its spatial pattern across rays (fresh ON at the leading edge, ON + OFF in the wake)
encodes the bearing direction of a crossing mover.

Hardware reading: W_slow @ tr_t = sum over past events of lam^age * W_slow[:, j]; on an event-driven
core this is one slow current accumulator per layer-1 neuron (I_slow <- lam * I_slow + W_slow[:, j]
per input event), i.e. the existing per-event synaptic accumulate plus one decay per neuron per
decision. No dense multiply over the 64 trace channels is required.

Spec grammar: "sdtrace:theta=0.01,nmax=3,leak=1.0,lam=0.9" (sd keys + lam).
"""
from __future__ import annotations

import numpy as np

from nmc.encoding import lidar_events as _le

MODE = "sdtrace"
TRACE_DEFAULTS = {"lam": 0.9}
_SD_KEYS = ("theta", "nmax", "leak")


def is_trace_spec(spec) -> bool:
    return isinstance(spec, str) and spec.partition(":")[0] == MODE


def parse_trace_spec(spec: str) -> dict:
    mode, _, rest = spec.partition(":")
    if mode != MODE:
        raise ValueError(f"not an {MODE} spec: {spec!r}")
    sd_kv, cfg = [], dict(TRACE_DEFAULTS)
    for kv in filter(None, rest.split(",")):
        k, v = kv.split("=")
        if k in TRACE_DEFAULTS:
            cfg[k] = float(v)
        elif k in _SD_KEYS:
            sd_kv.append(kv)
        else:
            raise ValueError(f"key {k!r} not used by mode {MODE}")
    if not 0.0 <= cfg["lam"] < 1.0:
        raise ValueError(f"lam must be in [0, 1), got {cfg['lam']}")
    cfg["sd_spec"] = _le.canonical("sd:" + ",".join(sd_kv))
    return cfg


def canonical_trace(spec: str) -> str:
    c = parse_trace_spec(spec)
    return MODE + ":" + c["sd_spec"].partition(":")[2] + f",lam={c['lam']}"


class TraceEventEncoder:
    """Same interface as lidar_events.LidarEventEncoder (step / reset / last_events / last_lgmd /
    n_out / spec). The fast half of the output is bit-identical to the "sd" encoder's output."""

    def __init__(self, spec: str):
        self.spec = canonical_trace(spec)
        self.cfg = parse_trace_spec(self.spec)
        self.lam = float(self.cfg["lam"])
        self.base = _le.LidarEventEncoder(self.cfg["sd_spec"])
        self.n_base = self.base.n_out                      # 64
        self.n_out = 2 * self.n_base                       # 128
        self.mode = MODE
        self.reset()

    def reset(self):
        self.base.reset()
        self.trace = np.zeros(self.n_base, np.float32)

    @property
    def last_events(self):
        return self.base.last_events

    @property
    def last_lgmd(self):
        return self.base.last_lgmd

    def step(self, obs) -> np.ndarray:
        ev = self.base.step(obs)                           # float32 (64,)
        self.trace = (np.float32(self.lam) * self.trace + ev).astype(np.float32)
        return np.concatenate([ev, self.trace]).astype(np.float32)


# ------------------------------------------------------------------ dispatch (fallback = original)
def make_encoder(spec: str):
    return TraceEventEncoder(spec) if is_trace_spec(spec) else _ORIG["LidarEventEncoder"](spec)


def canonical_any(spec: str) -> str:
    return canonical_trace(spec) if is_trace_spec(spec) else _ORIG["canonical"](spec)


def n_channels_any(spec: str) -> int:
    return 2 * 2 * _le.N_LIDAR if is_trace_spec(spec) else _ORIG["n_channels"](spec)


def encode_episode_any(X: np.ndarray, spec: str, return_counts: bool = False):
    if not is_trace_spec(spec):
        return _ORIG["encode_episode"](X, spec, return_counts=return_counts)
    enc = TraceEventEncoder(spec)
    out = np.zeros((len(X), enc.n_out), np.float32)
    cnt = np.zeros(len(X), np.int64)
    for k in range(len(X)):
        out[k] = enc.step(X[k])
        cnt[k] = int(enc.last_events.sum() + enc.last_lgmd.sum())
    return (out, cnt) if return_counts else out


_ORIG = {"LidarEventEncoder": _le.LidarEventEncoder, "canonical": _le.canonical,
         "n_channels": _le.n_channels, "encode_episode": _le.encode_episode}


def install_dispatch():
    """Process-local: make nmc.encoding.lidar_events understand "sdtrace" specs (used ONLY by the
    M12p training wrapper scripts/m12p_train.py, so the unmodified T2 trainer / t2_data can build
    the trace inputs). Every other spec still goes to the original functions (checked in tests)."""
    _le.LidarEventEncoder = make_encoder
    _le.canonical = canonical_any
    _le.n_channels = n_channels_any
    _le.encode_episode = encode_episode_any


def uninstall_dispatch():
    for k, v in _ORIG.items():
        setattr(_le, k, v)
