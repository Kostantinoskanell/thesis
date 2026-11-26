"""Event-style LiDAR motion encoders for the spiking navigator (R3 plan S3, EfCo-LiDAR).

All encoders run on the (possibly fault-corrupted) 37-d navigation observation

    obs = [lidar(32) in [0,1] (range / 8 m), goal_dx, goal_dy, heading_err, vx, yaw_rate]

one decision at a time (25 Hz, dt = 0.04 s), carrying a small per-ray state across
decisions (input preprocessing, not network state; reset at episode start). They are used
identically OFFLINE (scripts/t2_data.py: faults applied to the clean observation first,
then `encode_episode`, which simply loops `LidarEventEncoder.step`) and ONLINE (the
evaluator's Student calls `step` on every corrupted observation).

Ray layout (Go2NavEnv): ray i points at yaw + ANG[i], ANG = linspace(-pi, pi, 32,
endpoint=False); ray 16 looks straight ahead, ray 0 straight behind, angles CCW.

Modes (spec string "<mode>[:key=val,...]", e.g. "ego:theta=0.01,edge_mode=nearest"):

  sd        Sigma-delta / send-on-delta events of the raw nearness change. Per ray an
            accumulator A_j integrates the per-decision change (prediction = previous scan,
            i.e. no ego-motion model), so A_j = nearness now - nearness at the last event.
            When |A_j| >= theta the ray emits n = min(floor(|A_j| / theta), nmax) events of
            the sign of A_j (ON = nearness up = range down = approaching, OFF = receding) and
            its reference is re-anchored (A_j := 0): the reference only changes when an
            event fires.
  ego       Ego-motion-cancelled (efference-copy) events. The previous scan's 32 hit points
            are rigidly moved by the robot's own displacement over the step (forward
            d = mean(vx_prev, vx) * dt along the mid-step heading, yaw dth = mean(w_prev, w) * dt;
            both are the robot's measured, never-faulted proprioceptive v and omega in the
            observation) and re-sampled at the 32 ray angles: the scan a STATIC world would
            produce now. Only the residual (measured - predicted) is integrated by the same
            sigma-delta accumulator. Re-sampling between two warped neighbours that differ by
            more than `edge` in nearness (an occlusion / silhouette edge in the PREDICTED scan)
            follows `edge_mode`:
              nearest  take the angularly nearer neighbour (edges are never blurred)
              interp   linear interpolation anyway
              fg       the nearer (foreground) neighbour
              interval the measurement is explained if it lies between the two neighbours:
                       residual = its distance to the interval [min, max] (0 inside). At 32
                       rays an edge's sub-ray position is unknown, so a static edge crossing
                       a ray is a sampling event, not motion; a mover is still seen when it
                       comes nearer than (or recedes beyond) both neighbours
              mask     no residual at that ray this decision
            Rays whose current or predicted reading is "no return" are handled like any
            other value (nearness 0), so a mover entering free space produces events.
  ego_lgmd  `ego` + 8 LGMD-style looming sectors (4 rays each, sector 4 = rays 14-17 around
            straight ahead). Excitation E_s = sum of the sector's ON event counts weighted by
            min(1, r0 / range); delayed (one-decision) lateral inhibition from both neighbours
            and the sector itself; a leaky looming membrane with spike-frequency adaptation
            emits up to `lnmax` spikes per decision (reset by subtraction).

Output vector per decision (float32, constant across the SNN's T ticks):
  [ON(32), OFF(32)] = n / nmax  (+ LGMD(8) = spikes / lnmax for ego_lgmd)
`LidarEventEncoder.last_events` / `.last_lgmd` hold the integer event counts of the last
step (for event-rate / energy accounting).
"""
from __future__ import annotations

import numpy as np

N_LIDAR = 32
MAX_RANGE = 8.0
DT = 0.04
ANG = np.linspace(-np.pi, np.pi, N_LIDAR, endpoint=False)
N_SECT = 8
# sector s = rays (4s - 2 .. 4s + 1) mod 32; sector 4 = rays 14..17 (straight ahead)
SECTORS = np.array([[(4 * s - 2 + m) % N_LIDAR for m in range(4)] for s in range(N_SECT)])

MODES = ("sd", "ego", "ego_lgmd")
DEFAULTS = {
    # sigma-delta quantiser (shared by all modes)
    "theta": 0.01,       # nearness threshold (= 8 cm of range)
    "nmax": 3,           # max events per ray and polarity per decision
    "leak": 1.0,         # accumulator leak per decision (1 = pure send-on-delta)
    # ego-motion prediction
    "edge": 0.15,        # nearness jump between warped neighbours that counts as an edge
    "edge_mode": "nearest",
    # LGMD looming sectors
    "r0": 1.0,           # proximity weight min(1, r0 / range[m])
    "w_lat": 0.25,       # delayed inhibition from each neighbouring sector
    "w_self": 0.25,      # delayed inhibition from the sector itself
    "lam": 0.6,          # looming membrane leak
    "theta_l": 1.0,      # looming spike threshold
    "lnmax": 3,          # max looming spikes per sector per decision
    "lam_a": 0.8,        # adaptation leak
    "g_a": 0.5,          # adaptation increment per looming spike
}
_INT = ("nmax", "lnmax")
_STR = ("edge_mode",)
_KEYS = {"sd": ("theta", "nmax", "leak"),
         "ego": ("theta", "nmax", "leak", "edge", "edge_mode"),
         "ego_lgmd": ("theta", "nmax", "leak", "edge", "edge_mode", "r0", "w_lat", "w_self",
                      "lam", "theta_l", "lnmax", "lam_a", "g_a")}


def parse_spec(spec: str) -> dict:
    """"ego_lgmd:theta=0.01,edge=0.2" -> full config dict (defaults filled in)."""
    mode, _, rest = spec.partition(":")
    if mode not in MODES:
        raise ValueError(f"unknown event mode {mode!r} (one of {MODES})")
    cfg = {"mode": mode, **{k: DEFAULTS[k] for k in _KEYS[mode]}}
    for kv in filter(None, rest.split(",")):
        k, v = kv.split("=")
        if k not in _KEYS[mode]:
            raise ValueError(f"key {k!r} not used by mode {mode}")
        cfg[k] = int(v) if k in _INT else (v if k in _STR else float(v))
    if cfg.get("edge_mode", "nearest") not in ("nearest", "interp", "fg", "interval", "mask"):
        raise ValueError(f"bad edge_mode {cfg['edge_mode']!r}")
    return cfg


def canonical(spec: str) -> str:
    """Canonical spec string (all keys, fixed order) -- stored in checkpoints / cache names."""
    c = parse_spec(spec)
    return c["mode"] + ":" + ",".join(f"{k}={c[k]}" for k in _KEYS[c["mode"]])


def n_channels(spec: str) -> int:
    return 2 * N_LIDAR + (N_SECT if parse_spec(spec)["mode"] == "ego_lgmd" else 0)


def warp_predict(near_prev: np.ndarray, tx: float, ty: float, dth: float, edge: float,
                 edge_mode: str):
    """Static-world prediction of the current scan from the previous one.

    near_prev (32,) nearness in [0, 1] (0 = no return). The robot translated by (tx, ty) [m]
    (previous robot frame) and turned by dth [rad] (CCW). Hit points are moved rigidly
    into the new robot frame; no-return rays stay at max range and only rotate. The warped
    samples are sorted by angle and re-sampled at the ray angles. Returns (pred (32,),
    masked (32,) bool); with edge_mode "interval" pred is a (lo, hi) pair (lo == hi
    away from edges)."""
    rng_m = (1.0 - near_prev) * MAX_RANGE
    free = near_prev <= 0.0
    x = rng_m * np.cos(ANG) - tx
    y = rng_m * np.sin(ANG) - ty
    c, s = np.cos(dth), np.sin(dth)
    xn, yn = c * x + s * y, -s * x + c * y            # rotate by -dth into the new frame
    ang = np.where(free, ANG - dth, np.arctan2(yn, xn))
    ang = (ang + np.pi) % (2 * np.pi) - np.pi
    near = np.where(free, 0.0, np.clip(1.0 - np.hypot(xn, yn) / MAX_RANGE, 0.0, 1.0))
    order = np.argsort(ang, kind="stable")
    a, v = ang[order], near[order]
    a_ext = np.concatenate([a[-1:] - 2 * np.pi, a, a[:1] + 2 * np.pi])
    v_ext = np.concatenate([v[-1:], v, v[:1]])
    hi = np.searchsorted(a_ext, ANG, side="right")
    lo = hi - 1
    span = np.maximum(a_ext[hi] - a_ext[lo], 1e-12)
    w = (ANG - a_ext[lo]) / span
    va, vb = v_ext[lo], v_ext[hi]
    pred = va + w * (vb - va)
    is_edge = np.abs(va - vb) > edge
    masked = np.zeros(N_LIDAR, bool)
    lo_v, hi_v = None, None
    if edge_mode == "interval":
        lo_v = np.where(is_edge, np.minimum(va, vb), pred)
        hi_v = np.where(is_edge, np.maximum(va, vb), pred)
    if edge_mode == "nearest":
        pred = np.where(is_edge, np.where(w < 0.5, va, vb), pred)
    elif edge_mode == "fg":
        pred = np.where(is_edge, np.maximum(va, vb), pred)
    elif edge_mode == "mask":
        masked = is_edge
    if lo_v is not None:
        return (lo_v, hi_v), masked
    return pred, masked


class LidarEventEncoder:
    """Stateful per-episode encoder; call reset() at episode start (or build a new one)."""

    def __init__(self, spec: str):
        self.spec = canonical(spec)
        self.cfg = parse_spec(self.spec)
        self.mode = self.cfg["mode"]
        self.n_out = n_channels(self.spec)
        self.ego_override = None       # tuning hook: (tx, ty, dth) for the next step only
        self.reset()

    def reset(self):
        self.prev = None               # previous observation (float64)
        self.acc = np.zeros(N_LIDAR)
        self.exc_prev = np.zeros(N_SECT)
        self.u = np.zeros(N_SECT)
        self.adapt = np.zeros(N_SECT)
        self.last_events = np.zeros(2 * N_LIDAR, np.int64)
        self.last_lgmd = np.zeros(N_SECT, np.int64)
        self.last_masked = np.zeros(N_LIDAR, bool)

    def step(self, obs) -> np.ndarray:
        cfg = self.cfg
        o = np.asarray(obs, dtype=np.float64)
        near = np.clip(1.0 - o[:N_LIDAR], 0.0, 1.0)
        out = np.zeros(self.n_out, np.float32)
        self.last_events = np.zeros(2 * N_LIDAR, np.int64)
        self.last_lgmd = np.zeros(N_SECT, np.int64)
        self.last_masked = np.zeros(N_LIDAR, bool)
        if self.prev is None:          # first decision of the episode: no change yet
            self.prev = o
            return out
        near_prev = np.clip(1.0 - self.prev[:N_LIDAR], 0.0, 1.0)
        if self.mode == "sd":
            pred, masked = near_prev, np.zeros(N_LIDAR, bool)
        else:
            if self.ego_override is not None:
                tx, ty, dth = self.ego_override
                self.ego_override = None
            else:
                d = 0.5 * (self.prev[35] + o[35]) * DT      # forward along the mid-step heading
                dth = 0.5 * (self.prev[36] + o[36]) * DT
                tx, ty = d * np.cos(0.5 * dth), d * np.sin(0.5 * dth)
            pred, masked = warp_predict(near_prev, tx, ty, dth, cfg["edge"], cfg["edge_mode"])
        if isinstance(pred, tuple):        # edge_mode interval: distance to [lo, hi]
            lo_v, hi_v = pred
            res = np.where(near > hi_v, near - hi_v, np.where(near < lo_v, near - lo_v, 0.0))
        else:
            res = near - pred
        res = np.where(masked, 0.0, res)
        self.acc = cfg["leak"] * self.acc + res
        n = np.minimum(np.floor(np.abs(self.acc) / cfg["theta"]), cfg["nmax"]).astype(np.int64)
        fire = n > 0
        on = np.where(fire & (self.acc > 0), n, 0)
        off = np.where(fire & (self.acc < 0), n, 0)
        self.acc = np.where(fire, 0.0, self.acc)          # send-on-delta: re-anchor on event
        self.last_events = np.concatenate([on, off])
        self.last_masked = masked
        out[:2 * N_LIDAR] = self.last_events / cfg["nmax"]
        if self.mode == "ego_lgmd":
            rng_m = np.maximum((1.0 - near) * MAX_RANGE, 1e-3)
            wexc = np.minimum(1.0, cfg["r0"] / rng_m)
            exc = (on * wexc)[SECTORS].sum(1)
            inh = cfg["w_lat"] * (np.roll(self.exc_prev, 1) + np.roll(self.exc_prev, -1)) \
                + cfg["w_self"] * self.exc_prev
            drive = np.maximum(exc - inh, 0.0)
            self.u = np.maximum(cfg["lam"] * self.u + drive - self.adapt, 0.0)
            nl = np.minimum(np.floor(self.u / cfg["theta_l"]), cfg["lnmax"]).astype(np.int64)
            self.u = self.u - nl * cfg["theta_l"]
            self.adapt = cfg["lam_a"] * self.adapt + cfg["g_a"] * nl
            self.exc_prev = exc
            self.last_lgmd = nl
            out[2 * N_LIDAR:] = nl / cfg["lnmax"]
        self.prev = o
        return out


def encode_episode(X: np.ndarray, spec: str, return_counts: bool = False):
    """Offline twin of the online encoder: X (n, 37) observations of ONE episode in order
    (faults already applied). Returns (n, C) float32 [, (n,) int input-event counts incl.
    LGMD spikes]."""
    enc = LidarEventEncoder(spec)
    out = np.zeros((len(X), enc.n_out), np.float32)
    cnt = np.zeros(len(X), np.int64)
    for k in range(len(X)):
        out[k] = enc.step(X[k])
        cnt[k] = int(enc.last_events.sum() + enc.last_lgmd.sum())
    return (out, cnt) if return_counts else out
