"""P4: identify the walker's steady velocities per discrete action under steer_bias b (rad/s added
to the yaw-rate command), for the shift-aware MPC teacher (src/nmc/controllers/mpc_teacher_shift.py).
Empty arena, robot teleported to the centre, constant action for 4 s, mean of 1.5-4 s.
Output: archive/P4_dr_ceiling/sysid_steer.json"""
import json, os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import mujoco
from concurrent.futures import ProcessPoolExecutor


def run(args):
    b, a, seed = args
    from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig
    env = Go2NavEnv(Go2NavConfig(n_static_obstacles=0, n_dynamic_obstacles=0, shift_type="steer_bias",
                                 steer_bias_rad_s=b, shift_time_s=0.0, episode_len_s=60))
    env.reset(seed=seed)
    env.data.qpos[0:2] = 0.0
    mujoco.mj_forward(env.model, env.data)
    v, w = [], []
    for k in range(100):
        env.step(a)
        if k >= 38:
            s = env.bot.base_state(); v.append(s["vx"]); w.append(s["yaw_rate"])
    env.close()
    return b, a, seed, float(np.mean(v)), float(np.mean(w))


if __name__ == "__main__":
    B = [0.0, 0.21, 0.42, 0.63, 0.84, -0.42, -0.84]
    jobs = [(b, a, s) for b in B for a in range(4) for s in (1, 2)]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
        res = list(ex.map(run, jobs))
    out = {}
    for b in B:
        out[str(b)] = {"V": [float(np.mean([r[3] for r in res if r[0] == b and r[1] == a])) for a in range(4)],
                       "W": [float(np.mean([r[4] for r in res if r[0] == b and r[1] == a])) for a in range(4)]}
        print(b, np.round(out[str(b)]["V"], 3), np.round(out[str(b)]["W"], 3))
    (ROOT / "archive/P4_dr_ceiling/sysid_steer.json").write_text(json.dumps(out, indent=1))
