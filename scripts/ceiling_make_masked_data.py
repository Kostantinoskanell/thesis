"""Ceiling test, step 1: build the 'offline-retrain on the shifted sensor' dataset.

The privileged A* teacher labels (actions) do not depend on the LiDAR, so the
stored DAgger dataset can be re-used under the sensor-dropout shift by applying
the env's own dead-beam rule to the stored observations: a contiguous block of
k = round(frac * 32) beams starting at `start` reads 1.0 (max range, "nothing")
-- exactly go2_nav_env._inject_sensor_dropout. Approximation: the states are the
ones visited WITHOUT the fault (a full DAgger-under-shift would visit slightly
different states). Screen-level only.

Run:  python scripts/ceiling_make_masked_data.py --frac 0.20 --start 8
"""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/imitation_go2_dagger.npz")
ap.add_argument("--out", default="data/imitation_go2_dagger_masked020.npz")
ap.add_argument("--frac", type=float, default=0.20)
ap.add_argument("--start", type=int, default=8)
ap.add_argument("--n-lidar", type=int, default=32)
args = ap.parse_args()

z = np.load(args.data)
obs, act = z["obs"].copy(), z["action"]
k = int(round(args.frac * args.n_lidar))
dead = (args.start + np.arange(k)) % args.n_lidar
obs[:, dead] = 1.0
np.savez_compressed(args.out, obs=obs, action=act)
print(f"dead beams {dead.tolist()}  ->  {args.out}  ({len(obs)} samples)")
