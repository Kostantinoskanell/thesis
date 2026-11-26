"""R4 phase 0': open-loop physical sanity of the E2 body shifts.

Empty arena (no obstacles), the robot is commanded 'forward' (action 0) for 12 s after the
shift onset at 1 s. Reports forward speed, heading drift (deg) and lateral drift, and whether
the walker falls, for each shift severity. Writes archive/R4_shifts/body_sanity.md.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig

CASES = [("none", {})] + \
    [(f"steer_bias {s} rad/s", dict(shift_type="steer_bias", steer_bias_rad_s=s)) for s in (0.35, 0.7)] + \
    [(f"actuator_asym left x{s} (pd)", dict(shift_type="actuator_asym", asym_scale=s))
     for s in (0.8, 0.7, 0.6, 0.55, 0.5)] + \
    [(f"actuator_asym left x{s} (limit only)", dict(shift_type="actuator_asym", asym_scale=s,
                                                  body_scale_mode="limit")) for s in (0.6, 0.4)] + \
    [(f"actuator_asym FL only x{s}", dict(shift_type="actuator_asym", asym_legs=("FL",), asym_scale=s))
     for s in (0.5, 0.25)] + \
    [(f"torque_loss x{s} (pd)", dict(shift_type="torque_loss", torque_scale=s)) for s in (0.8, 0.7, 0.6, 0.57, 0.5)] + \
    [(f"torque_loss x{s} (limit only)", dict(shift_type="torque_loss", torque_scale=s,
                                            body_scale_mode="limit")) for s in (0.6, 0.4)] + \
    [(f"payload {m} kg", dict(shift_type="payload", payload_kg=m)) for m in (3, 5, 7, 9, 12)]


def run(kw, seed, action=0, secs=12.0):
    env = Go2NavEnv(Go2NavConfig(n_static_obstacles=0, n_dynamic_obstacles=0, shift_time_s=1.0,
                                 episode_len_s=60, **kw))
    env.reset(seed=seed)
    # face +x from the arena's -x side so 12 s of walking fit
    yaw = 0.15 * (seed - 2.5)        # small per-seed start-yaw jitter (else runs are identical)
    q = env.data.qpos; q[0:2] = [-4.0, 0.0]; q[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    import mujoco; mujoco.mj_forward(env.model, env.data)
    xs, fell = [], False
    for k in range(int(secs * 25)):
        _, _, term, _, info = env.step(action)
        pos, yaw = env._robot_pose()
        xs.append((env.t, pos[0], pos[1], yaw))
        if info["fell"]:
            fell = True; break
        if info["collision"]:
            break
    env.close()
    a = np.array(xs)
    post = a[a[:, 0] >= 2.0]
    v = (np.hypot(*(post[-1, 1:3] - post[0, 1:3])) / (post[-1, 0] - post[0, 0])) if len(post) > 2 else 0
    dyaw = np.degrees(np.unwrap(a[:, 3])[-1] - a[0, 3])
    return v, dyaw, a[-1, 2], fell, a[-1, 0]


def main():
    lines = ["| case | fwd speed m/s (from 2 s) | heading change (deg, mean of runs) | fell | mean t_end (s) |",
             "|---|---|---|---|---|"]
    for name, kw in CASES:
        r = [run(kw, s) for s in (1, 2, 3, 4)]
        v = np.mean([x[0] for x in r]); dy = np.mean([x[1] for x in r])
        fell = sum(x[3] for x in r); te = np.mean([x[4] for x in r])
        lines.append(f"| {name} | {v:.2f} | {dy:+.0f} | {fell}/4 | {te:.1f} |")
        print(lines[-1], flush=True)
    (ROOT / "archive" / "R4_shifts" / "body_sanity.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
