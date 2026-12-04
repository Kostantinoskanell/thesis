"""P2 shift registry: shift name + severity + params + onset -> Go2NavConfig (and env).

This is the ONLY coordination point between the P2 runner (scripts/p2_runner.py) and the
environment work of R4 phase 0' (E1 trap layouts, E2 body shifts, E3 miscalibration). To add a
shift, register a builder:

    @register("mount_yaw", doc="LiDAR mount rotated by `severity` degrees")
    def _mount_yaw(severity, onset_s, **params):
        return Go2NavConfig(shift_type="mount_yaw", lidar_yaw_deg=severity,
                            **common(onset_s))

A builder gets the severity (float), the onset in seconds (float; the default per shift is
DEFAULT_ONSET_S unless the builder ignores it) and free keyword params (parsed from
`--shift-params k=v,k2=v2`; numbers are converted), and returns a Go2NavConfig. If a shift
needs more than a config (an env subclass or wrapper), register an env factory too:

    @register_env("my_shift")
    def _make(cfg): return MyGo2NavEnv(cfg)

Existing entries reproduce scripts/powered_retest.py's env_cfg EXACTLY for the same
arguments (none, sensor, sensor_bias, sensor_range, goal_drift; onset 0.5 s), plus terrain.
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmc.envs.go2_nav_env import Go2NavConfig, Go2NavEnv   # noqa: E402

DEFAULT_ONSET_S = 0.5          # P1: shift injected at 0.5 s of every episode
EPISODE_LEN_S = 60.0
SHIFTS: dict = {}
ENV_FACTORIES: dict = {}


def register(name: str, doc: str = ""):
    def deco(fn):
        SHIFTS[name] = fn
        fn.__shift_doc__ = doc or (fn.__doc__ or "").strip()
        return fn
    return deco


def register_env(name: str):
    def deco(fn):
        ENV_FACTORIES[name] = fn
        return fn
    return deco


def common(onset_s: float) -> dict:
    return dict(shift_time_s=float(onset_s), episode_len_s=EPISODE_LEN_S)


def parse_params(s: str | None) -> dict:
    """'start=8,mode=ice' -> {'start': 8, 'mode': 'ice'} (ints / floats / bools converted)."""
    out = {}
    for kv in filter(None, (s or "").split(",")):
        k, v = kv.split("=", 1)
        k, v = k.strip(), v.strip()
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
            continue
        for cast in (int, float):
            try:
                out[k] = cast(v)
                break
            except ValueError:
                pass
        else:
            out[k] = v
    return out


def format_params(params: dict) -> str:
    return ",".join(f"{k}={params[k]}" for k in sorted(params))


def make_env_cfg(shift: str, severity: float, onset_s: float | None = None, **params) -> Go2NavConfig:
    if shift not in SHIFTS:
        raise ValueError(f"unknown shift {shift!r}; registered: {sorted(SHIFTS)}")
    fn = SHIFTS[shift]
    onset = DEFAULT_ONSET_S if onset_s is None else float(onset_s)
    sig = inspect.signature(fn)
    accepts_kw = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
    unknown = [k for k in params if k not in sig.parameters and not accepts_kw]
    if unknown:
        raise ValueError(f"shift {shift!r} does not take params {unknown}")
    return fn(float(severity), onset, **params)


def make_env(shift: str, cfg: Go2NavConfig):
    return ENV_FACTORIES.get(shift, Go2NavEnv)(cfg)


# ----------------------------------------------------------------------------- existing shifts
@register("none", doc="no shift (severity ignored)")
def _none(severity, onset_s, **_):
    return Go2NavConfig(shift_time_s=1e9, episode_len_s=EPISODE_LEN_S)


@register("sensor", doc="LiDAR dropout: a contiguous block of round(severity*32) beams reads max "
                        "range from the onset; params: start = first dead beam index (default 8, "
                        "as P1; -1 = random per episode)")
def _sensor(severity, onset_s, start: int = 8):
    return Go2NavConfig(shift_type="sensor", sensor_dropout_frac=severity,
                        sensor_dropout_start=int(start), **common(onset_s))


@register("sensor_bias", doc="every beam under-reports range by `severity` m")
def _sensor_bias(severity, onset_s):
    return Go2NavConfig(shift_type="sensor_bias", lidar_bias_m=severity, **common(onset_s))


@register("sensor_range", doc="effective LiDAR range shrinks to `severity` m")
def _sensor_range(severity, onset_s):
    return Go2NavConfig(shift_type="sensor_range", sensor_range_m=severity, **common(onset_s))


@register("goal_drift", doc="heading estimate biased by `severity` rad")
def _goal_drift(severity, onset_s):
    return Go2NavConfig(shift_type="goal_drift", goal_drift_rad=severity, **common(onset_s))


@register("terrain", doc="floor friction set to `severity` at the onset; params: mode = ice | sand "
                         "(default: ice if severity < 0.6 else sand; only the floor colour differs)")
def _terrain(severity, onset_s, mode: str | None = None):
    m = mode or ("ice" if severity < 0.6 else "sand")
    return Go2NavConfig(shift_type="terrain", terrain_mode=m, terrain_friction={m: float(severity)},
                        **common(onset_s))


# ----------------------------------------------------------------------------- R4 phase 0' shifts
# Implemented in src/nmc/envs/go2_nav_env.py (+ src/nmc/envs/trap_layouts.py), screened in
# archive/R4_shifts/README.md (frozen SNN v2, onset 3 s, screening seeds 50000+). The chosen
# severities are in R4_CHOSEN below. NB the screen used onset_s = 3.0; pass it explicitly
# (the registry default DEFAULT_ONSET_S = 0.5 is P1's).
R4_ONSET_S = 3.0
# Chosen severities (frozen SNN v2 20-60% success on screening seeds 50000-50019, onset 3 s; no-shift
# baseline on the same seeds 72%). Notes on realism / learnability in archive/R4_shifts/README.md:
# steer_bias, lidar_yaw, cmd_latency fail by navigation errors (no falls); actuator_asym, torque_loss,
# payload, terrain mostly by FALLS (a locomotion-level failure); range_noise is weak (58%, saturates);
# scan_rate has no effect at any tested severity (kept only as a null-control shift).
R4_CHOSEN = {
    "steer_bias": 0.7, "actuator_asym": 0.6, "torque_loss": 0.57, "payload": 9.0,
    "cmd_latency": 25, "terrain": 0.2,
    "lidar_yaw": 30.0, "range_noise": 1.0, "lidar_stale": 30, "scan_rate": 2,
}


@register("actuator_asym", doc="E2a: the PD servos (kp, kd, torque limit) of one side's legs scaled "
                               "by `severity` (<1 = weaker) -> the robot pulls to one side; params: "
                               "legs = 'FL+RL' (default, left side) or e.g. 'FL'; mode = pd | limit")
def _actuator_asym(severity, onset_s, legs: str = "FL+RL", mode: str = "pd"):
    return Go2NavConfig(shift_type="actuator_asym", asym_scale=severity,
                        asym_legs=tuple(legs.split("+")), body_scale_mode=mode, **common(onset_s))


@register("steer_bias", doc="E2a': walker-level asymmetry: `severity` rad/s added to the yaw-rate "
                            "command of every action (the robot curves under 'forward', no "
                            "balance loss; + = pulls left)")
def _steer_bias(severity, onset_s):
    return Go2NavConfig(shift_type="steer_bias", steer_bias_rad_s=severity, **common(onset_s))


@register("torque_loss", doc="E2b: all 12 PD servos (kp, kd, torque limit) scaled by `severity`; "
                             "params: mode = pd | limit")
def _torque_loss(severity, onset_s, mode: str = "pd"):
    return Go2NavConfig(shift_type="torque_loss", torque_scale=severity, body_scale_mode=mode,
                        **common(onset_s))


@register("payload", doc="E2b': `severity` kg added to the trunk at its centre of mass")
def _payload(severity, onset_s):
    return Go2NavConfig(shift_type="payload", payload_kg=severity, **common(onset_s))


@register("cmd_latency", doc="E2c: the navigator's action reaches the walker round(severity) "
                             "decisions (x 40 ms) late")
def _cmd_latency(severity, onset_s):
    return Go2NavConfig(shift_type="cmd_latency", cmd_latency_steps=int(round(severity)),
                        **common(onset_s))


@register("lidar_yaw", doc="E3a: LiDAR mount rotated by `severity` degrees (CCW; rays cast rotated, "
                           "observation indices unchanged)")
def _lidar_yaw(severity, onset_s):
    return Go2NavConfig(shift_type="lidar_yaw", lidar_yaw_deg=severity, **common(onset_s))


@register("range_noise", doc="E3b: zero-mean Gaussian LiDAR range noise, sd `severity` m")
def _range_noise(severity, onset_s):
    return Go2NavConfig(shift_type="range_noise", range_noise_m=severity, **common(onset_s))


@register("lidar_stale", doc="E3c: the LiDAR part of the observation is round(severity) decisions "
                             "(x 40 ms) old")
def _lidar_stale(severity, onset_s):
    return Go2NavConfig(shift_type="lidar_stale", lidar_delay_steps=int(round(severity)),
                        **common(onset_s))


@register("scan_rate", doc="E3d: a new scan only every round(severity) decisions, held in between "
                           "(2 = halved scan rate)")
def _scan_rate(severity, onset_s):
    return Go2NavConfig(shift_type="scan_rate", lidar_hold_steps=int(round(severity)),
                        **common(onset_s))


@register("trap", doc="E1: fixed trap layout id = int(severity) (nmc.envs.trap_layouts; the E1 set "
                      "is trap_layouts.E1_LAYOUTS); no mid-episode shift, onset ignored. Episode "
                      "variation (start jitter, mover phase) comes from the reset seed.")
def _trap(severity, onset_s):
    return Go2NavConfig(layout_id=int(round(severity)), shift_time_s=1e9,
                        episode_len_s=EPISODE_LEN_S)


# ----------------------------------------------------------------------------- E4 world shifts
# Implemented in src/nmc/envs/go2_nav_env.py (additive, defaults bit-identical; archive/E4_world_shifts/).
# Random maps only; pass onset_s = R4_ONSET_S (3.0) explicitly like the R4 shifts. Severities are chosen
# in archive/E4_world_shifts/choice.json (frozen SNN v2 screen on fresh seeds 52000+).
@register("fast_movers", doc="E4a: every moving obstacle's velocity x `severity` from the onset "
                             "(base speeds U(0.15, 0.4) m/s; the robot walks ~0.5 m/s)")
def _fast_movers(severity, onset_s):
    return Go2NavConfig(shift_type="fast_movers", mover_speed_scale=float(severity), **common(onset_s))


@register("pursuer", doc="E4b: one extra obstacle injected at the onset >= `spawn_min_m` (default 3) m "
                         "from the robot that heads straight at the robot at `severity` m/s (pure "
                         "pursuit, passes through static obstacles, red)")
def _pursuer(severity, onset_s, spawn_min_m: float = 3.0):
    return Go2NavConfig(shift_type="pursuer", pursuer_speed_m_s=float(severity),
                        pursuer_spawn_min_m=float(spawn_min_m), **common(onset_s))


@register("crowd", doc="E4c: round(severity) extra moving obstacles (speed U(0.15, 0.4) m/s, random "
                       "heading) injected at the onset >= `spawn_min_m` (default 2) m from the robot")
def _crowd(severity, onset_s, spawn_min_m: float = 2.0):
    return Go2NavConfig(shift_type="crowd", crowd_extra_movers=int(round(severity)),
                        world_spawn_min_m=float(spawn_min_m), **common(onset_s))


def describe() -> str:
    return "\n".join(f"  {k:14s} {getattr(v, '__shift_doc__', '')}" for k, v in sorted(SHIFTS.items()))


if __name__ == "__main__":
    print("registered shifts:\n" + describe())
