"""Observation-level sensor faults for fault-aware data collection (T2).

Exactly the corruption semantics of Go2NavEnv's mid-episode shifts and of the M11
augmentation (scripts/m11_dr_data.py), applied to a CLEAN 37-d observation:

  obs = [lidar(32) in [0,1] (range/8 m), goal_dx, goal_dy, heading_err, vx, yaw_rate]

  dropout      : contiguous block of round(frac*32) beams reads 1.0 ("nothing there")
  sensor_bias  : every beam under-reports by b metres: lidar -> max(lidar - b/8, 0)
  sensor_range : beams beyond r metres read 1.0
  goal_drift   : heading estimate biased by delta: heading_err -> wrap(heading_err - delta)
                 (env: apparent_yaw = yaw + delta)

Used so that the STUDENT sees corrupted inputs while the privileged teacher labels from
the clean state (TAME-Nav 2026; Sensor Dropout, Liu et al. 2017; the "clean labels"
recipe in archive/R2_literature_2026-11-25).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_LIDAR = 32
MAX_RANGE = 8.0
FAMILIES = ("dropout", "sensor_bias", "sensor_range", "goal_drift")
# severity ranges (same as M11, which bracket the P1 test severities)
SEV = {"dropout": (0.10, 0.35), "sensor_bias": (0.5, 3.0),
       "sensor_range": (1.5, 6.0), "goal_drift": (0.15, 1.2)}


@dataclass
class Fault:
    family: str = "none"
    severity: float = 0.0
    onset: int = 0               # decision step at which the fault starts
    start_beam: int = 0          # dropout block start
    sign: float = 1.0            # goal_drift direction

    def as_row(self):
        return [FAMILIES.index(self.family) if self.family in FAMILIES else -1,
                self.severity, self.onset, self.start_beam, self.sign]


def sample_fault(rng: np.random.Generator, p_none=0.2, families=FAMILIES,
                 onset_range=(0, 900)) -> Fault:
    if rng.random() < p_none:
        return Fault()
    fam = str(rng.choice(list(families)))
    lo, hi = SEV[fam]
    return Fault(family=fam, severity=float(rng.uniform(lo, hi)),
                 onset=int(rng.integers(*onset_range)),
                 start_beam=int(rng.integers(0, N_LIDAR)),
                 sign=float(rng.choice([-1.0, 1.0])))


def apply_fault(obs: np.ndarray, f: Fault, step: int) -> np.ndarray:
    """Return a corrupted COPY of a clean observation (works on (37,) or (n, 37) with
    a scalar step)."""
    if f.family == "none" or step < f.onset:
        return obs.copy()
    o = np.array(obs, dtype=np.float32, copy=True)
    lid = o[..., :N_LIDAR]
    if f.family == "dropout":
        k = int(round(f.severity * N_LIDAR))
        dead = (f.start_beam + np.arange(k)) % N_LIDAR
        lid[..., dead] = 1.0
    elif f.family == "sensor_bias":
        lid[...] = np.maximum(lid - f.severity / MAX_RANGE, 0.0)
    elif f.family == "sensor_range":
        lid[lid > f.severity / MAX_RANGE] = 1.0
    elif f.family == "goal_drift":
        h = o[..., 34] - f.sign * f.severity
        o[..., 34] = np.arctan2(np.sin(h), np.cos(h))
    o[..., :N_LIDAR] = lid
    return o


def motion_channels(lidar_hist: np.ndarray, lag: int = 4, gain: float = 25.0) -> np.ndarray:
    """Event-camera-like ON/OFF LiDAR change channels (T2 ablation).

    lidar_hist: (L, 32) most-recent-last LiDAR frames (L >= lag + 1 not required; the
    oldest available frame is used at episode start). Delta over `lag` decisions
    (lag 4 = 0.16 s): ON = range decreasing (something approaching / ego-motion toward
    it), OFF = range increasing. Scaled by `gain` and clipped to [0, 1]; an obstacle
    closing at ~0.9 m/s gives ~0.45.
    """
    cur = lidar_hist[-1]
    old = lidar_hist[max(0, len(lidar_hist) - 1 - lag)]
    d = (cur - old) * gain
    return np.concatenate([np.clip(-d, 0.0, 1.0), np.clip(d, 0.0, 1.0)]).astype(np.float32)
