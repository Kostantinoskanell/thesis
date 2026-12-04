"""T2 dataset builder: turns collected rounds (data/t2/round*.npz) into student inputs and
labels.

* Inputs are rebuilt OFFLINE from the clean observations + the per-episode fault spec,
  so any variant (clean / faults, with / without ON-OFF motion channels) uses the same
  states.
* Teacher-driven rounds (beta = 1) do not depend on what the student saw, so each episode
  is additionally re-corrupted with `n_resample` freshly sampled faults (more fault
  variety from the same expensive MPC labels). Student-driven rounds keep the fault that
  was actually active, because the visited states depend on it.
* Labels: hard = teacher action; soft = softmax(-(q - min q) / temp) over the MPC's
  per-first-action costs (Rusu et al. 2016 policy distillation).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nmc.envs.faults import Fault, FAMILIES, sample_fault, apply_fault, motion_channels  # noqa: E402


def fault_from_row(row) -> Fault:
    fam = FAMILIES[int(row[0])] if int(row[0]) >= 0 else "none"
    return Fault(family=fam, severity=float(row[1]), onset=int(row[2]),
                 start_beam=int(row[3]), sign=float(row[4]))


def episode_inputs(obs_clean, fault: Fault, motion: bool, events: str | None = None):
    """Faulted observations (+ motion channels, or + R3 S3 LiDAR event channels: `events` is a
    nmc.encoding.lidar_events spec, run on the FAULTED observations in episode order, exactly
    as the evaluator's Student does online)."""
    X = np.stack([apply_fault(o, fault, k) for k, o in enumerate(obs_clean)])
    if events:
        assert not motion, "events and motion channels are exclusive"
        from nmc.encoding.lidar_events import encode_episode
        return np.concatenate([X.astype(np.float32), encode_episode(X, events)], axis=1)
    if not motion:
        return X.astype(np.float32)
    M = np.stack([motion_channels(X[max(0, k - 7):k + 1, :32]) for k in range(len(X))])
    return np.concatenate([X, M], axis=1).astype(np.float32)


def soft_labels(q, temp=0.5):
    z = -(q - q.min(axis=1, keepdims=True)) / temp
    p = np.exp(z)
    return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)


def build(rounds, faults=True, motion=False, n_resample=2, temp=0.5, seed=0,
          families=FAMILIES, events=None):
    """Returns X, y_hard, y_soft, episode ids (unique across rounds/copies), round index.
    events: optional LiDAR event-encoder spec (R3 S3), appended after the 37 obs columns."""
    rng = np.random.default_rng(seed)
    Xs, Yh, Ys, E, R = [], [], [], [], []
    eid = 0
    for r in rounds:
        # NMC_T2_DATA: optional local copy of data/t2 (WSL training reads /mnt/c slowly)
        ddir = Path(os.environ.get("NMC_T2_DATA", ROOT / "data" / "t2"))
        d = np.load(ddir / f"round{r}.npz", allow_pickle=True)
        teacher_driven = float(d["beta"]) >= 1.0
        if "no_resample" in d.files and bool(d["no_resample"]):
            teacher_driven = False      # P4 rounds: never stack extra sampled faults (additive)
        for k in range(len(d["seeds"])):
            m = d["ep"] == k
            obs, q, a = d["obs"][m], d["q"][m], d["a_teacher"][m].astype(np.int64)
            recorded = fault_from_row(d["fault"][k])
            if not faults:
                specs = [Fault()]
            elif teacher_driven:
                specs = [recorded] + [sample_fault(rng, families=families,
                                                   onset_range=(0, max(1, len(obs))))
                                      for _ in range(n_resample)]
            else:
                specs = [recorded]
            for f in specs:
                if f.family not in ("none",) + tuple(families):
                    f = Fault()
                Xs.append(episode_inputs(obs, f, motion, events))
                Yh.append(a); Ys.append(soft_labels(q, temp))
                E.append(np.full(len(obs), eid)); R.append(np.full(len(obs), r))
                eid += 1
    return (np.concatenate(Xs), np.concatenate(Yh), np.concatenate(Ys),
            np.concatenate(E), np.concatenate(R))
