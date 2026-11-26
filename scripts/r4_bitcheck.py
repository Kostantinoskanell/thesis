"""R4 phase 0': default-path bit-identity check for the go2_nav_env.py additions.

Runs a fixed set of (config, controller, seed) episodes and prints, per episode, a SHA-1 of
the full observation/reward/action trajectory plus the outcome. Run once on the git-HEAD env
(before the change) and once on the working tree; the outputs must be identical.

  python scripts/r4_bitcheck.py > before.txt   (on HEAD)
  python scripts/r4_bitcheck.py > after.txt    (working tree)
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig
from t2_eval_students import Student

CFGS = {
    "none": dict(shift_time_s=1e9),
    "obstacles": dict(shift_type="obstacles", shift_time_s=5.0),
    "sensor": dict(shift_type="sensor", sensor_dropout_frac=0.3, shift_time_s=2.0),
    "terrain_ice": dict(shift_type="terrain", terrain_mode="ice", shift_time_s=2.0,
                        terrain_friction={"ice": 0.28, "sand": 1.2}),
    "sensor_bias": dict(shift_type="sensor_bias", lidar_bias_m=1.5, shift_time_s=2.0),
    "goal_drift": dict(shift_type="goal_drift", goal_drift_rad=0.6, shift_time_s=2.0),
    "noise": dict(sensor_noise_std=0.05, shift_time_s=1e9),
}
SPECS = ["snn:assets/t2/s3/s5/seq_T5_reset_dm_sd_s5r2.pt", "mlp:assets/t2/mlp_r9_motion.pt"]
SEEDS = [50000, 50001, 50002]


def main():
    for name, kw in CFGS.items():
        env = Go2NavEnv(Go2NavConfig(episode_len_s=30.0, **kw))
        for spec in SPECS:
            for seed in SEEDS:
                obs, _ = env.reset(seed=seed)
                st = Student(spec, seed)
                h = hashlib.sha1(obs.tobytes())
                k = 0
                while True:
                    a = st.act(obs)
                    obs, r, te, tr, info = env.step(a)
                    h.update(obs.tobytes()); h.update(np.float64(r).tobytes()); h.update(bytes([a]))
                    k += 1
                    if te or tr:
                        break
                print(f"{name:12s} {spec.split('/')[-1]:28s} {seed} steps={k} reached={int(info['reached'])} "
                      f"coll={int(info['collision'])} fell={int(info['fell'])} sha1={h.hexdigest()}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
