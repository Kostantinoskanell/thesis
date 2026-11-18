"""M11 -- domain-randomised (DR) training data, leave-one-family-out.

The mandatory control for any online-plasticity claim (review R1, section 6): if a
FROZEN ALIF navigator trained on a distribution of sensor faults already handles an
unseen fault family, plasticity is not needed. ALIF networks can also adapt through
their adaptation state without weight change (Subramoney et al. 2024), so this is
both a control and the "in-context adaptation" candidate.

Every observation-level shift in Go2NavEnv is a deterministic function of the clean
observation, so the teacher-labelled DAgger dataset can be re-used exactly (as in the
ceiling test); the only approximation is the state distribution (states visited
without the fault).

  dropout     : contiguous block of round(frac*32) beams -> 1.0   frac ~ U[0.10, 0.35]
  sensor_bias : d -> max(d - b, 0), i.e. obs -> max(obs - b/8, 0)   b ~ U[0.5, 3.0] m
  sensor_range: obs > r/8 -> 1.0                                    r ~ U[1.5, 6.0] m
  goal_drift  : heading_err -> wrap(heading_err - delta)            |delta| ~ U[0.15, 1.2]
Clean samples are kept with probability p_clean (base-task retention).

Run: python scripts/m11_dr_data.py --holdout sensor_bias
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

FAMILIES = ["dropout", "sensor_bias", "sensor_range", "goal_drift"]
N_LIDAR, MAX_RANGE = 32, 8.0
HEADING_IDX = N_LIDAR + 2          # obs = [lidar(32), goal_dx, goal_dy, heading_err, vx, yaw_rate]


def apply(obs: np.ndarray, fam: str, rng: np.random.Generator) -> np.ndarray:
    o = obs.copy()
    lid = o[:N_LIDAR]
    if fam == "dropout":
        k = int(round(rng.uniform(0.10, 0.35) * N_LIDAR))
        dead = (rng.integers(0, N_LIDAR) + np.arange(k)) % N_LIDAR
        lid[dead] = 1.0
    elif fam == "sensor_bias":
        b = rng.uniform(0.5, 3.0)
        lid[:] = np.maximum(lid - b / MAX_RANGE, 0.0)
    elif fam == "sensor_range":
        r = rng.uniform(1.5, 6.0)
        lid[lid > r / MAX_RANGE] = 1.0
    elif fam == "goal_drift":
        d = rng.uniform(0.15, 1.2) * rng.choice([-1.0, 1.0])
        h = o[HEADING_IDX] - d
        o[HEADING_IDX] = np.arctan2(np.sin(h), np.cos(h))
    else:
        raise ValueError(fam)
    o[:N_LIDAR] = lid
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/imitation_go2_dagger.npz")
    ap.add_argument("--holdout", required=True, choices=FAMILIES + ["none"])
    ap.add_argument("--copies", type=int, default=3)
    ap.add_argument("--p-clean", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    z = np.load(args.data)
    obs, act = z["obs"].astype(np.float32), z["action"]
    train_fams = [f for f in FAMILIES if f != args.holdout]
    out_o, out_a, tags = [], [], []
    for _ in range(args.copies):
        for o, a in zip(obs, act):
            if rng.random() < args.p_clean:
                out_o.append(o); tags.append("clean")
            else:
                f = train_fams[rng.integers(len(train_fams))]
                out_o.append(apply(o, f, rng)); tags.append(f)
            out_a.append(a)
    out = Path(f"data/imitation_go2_dagger_dr_ho-{args.holdout}.npz")
    np.savez_compressed(out, obs=np.asarray(out_o, np.float32), action=np.asarray(out_a))
    u, c = np.unique(tags, return_counts=True)
    print(f"{out}: {len(out_o)} samples; " + ", ".join(f"{k}={v}" for k, v in zip(u, c)))


if __name__ == "__main__":
    main()
