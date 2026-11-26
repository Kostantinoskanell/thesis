"""R3 S3: record held-out TRAINING-distribution episodes with per-ray ground truth, for tuning
the LiDAR event encoders (src/nmc/encoding/lidar_events.py) -- never the evaluation seeds.

Same episode distribution as the T2 rounds: Go2NavEnv (3 moving + 8 static obstacles, no
mid-episode shift), one fault per episode sampled from the episode seed (p_none = 0.2), the
student sees the corrupted observation. Driver: the MLP r9 + motion student (81%, closest to
the states the students visit). Seeds 200000 + i: disjoint from the evaluation seeds
(30000-30149), rounds 0-9 (20000-29xxx) and the S5 rounds (121000-153099).

Stored per step: clean obs (37), executed action, and per ray the MuJoCo ray hit:
kind (0 = no return, 1 = wall, 2 = static obstacle, 3 = moving obstacle), mover index (-1 if
none), and range [m]; plus robot pose and mover positions / velocities (for TTC / renders).

Usage: python scripts/s3_record_heldout.py --episodes 60 --workers 4
Output: data/t2_s3/heldout.npz (git-ignored)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
SEED0 = 200000


def ray_truth(env):
    import mujoco
    pos, yaw = env._robot_pose()
    n, rmax = env.cfg.n_lidar_beams, env.cfg.lidar_max_range_m
    angles = yaw + np.linspace(-np.pi, np.pi, n, endpoint=False)
    dyn = {env.model.geom(f"obst_{d['name']}_g").id: j for j, d in enumerate(env._active_d)}
    sta = {env.model.geom(f"obst_{s}_g").id for s in env._active_s}
    gid = np.zeros(1, dtype=np.int32)
    pnt = np.array([pos[0], pos[1], 0.2])
    kind = np.zeros(n, np.int8); mover = np.full(n, -1, np.int8); rng = np.full(n, rmax)
    for i, a in enumerate(angles):
        d = mujoco.mj_ray(env.model, env.data, pnt, np.array([np.cos(a), np.sin(a), 0.0]),
                          env._raygroup, 1, -1, gid)
        if d < 0 or d >= rmax:
            continue
        rng[i] = d
        g = int(gid[0])
        if g in dyn:
            kind[i], mover[i] = 3, dyn[g]
        elif g in sta:
            kind[i] = 2
        else:
            kind[i] = 1
    return kind, mover, rng


def run(seed, max_s=60.0):
    import torch
    torch.set_num_threads(1)
    from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig
    from nmc.envs.faults import sample_fault, apply_fault
    from t2_eval_students import Student
    f = sample_fault(np.random.default_rng(seed))
    env = Go2NavEnv(Go2NavConfig(shift_time_s=1e9, episode_len_s=max_s))
    obs = env.reset(seed=seed)
    obs = obs[0] if isinstance(obs, tuple) else obs
    st = Student("mlp:assets/t2/mlp_r9_motion.pt", seed)
    rec = {k: [] for k in ("obs", "a", "kind", "mover", "range", "pose", "movers")}
    k, info = 0, {}
    while True:
        kind, mover, rng = ray_truth(env)
        pos, yaw = env._robot_pose()
        _, _, _, obst = env.privileged_state()
        a = st.act(apply_fault(obs, f, k))
        rec["obs"].append(np.asarray(obs, np.float32)); rec["a"].append(a)
        rec["kind"].append(kind); rec["mover"].append(mover); rec["range"].append(rng)
        rec["pose"].append([pos[0], pos[1], yaw])
        rec["movers"].append([o for o in obst if (o[3] != 0.0 or o[4] != 0.0)][:3])
        obs, r, term, trunc, info = env.step(a)
        k += 1
        if term or trunc:
            break
    env.close()
    return seed, f.as_row(), {k_: np.asarray(v) for k_, v in rec.items()}, \
        (int(bool(info.get("reached"))), info.get("collision_kind") or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="data/t2_s3/heldout.npz")
    args = ap.parse_args()
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(run, SEED0 + i) for i in range(args.episodes)]
        for i, fu in enumerate(as_completed(futs)):
            res.append(fu.result())
            print(f"[{i + 1}/{args.episodes}] seed {res[-1][0]} steps {len(res[-1][2]['a'])} "
                  f"outcome {res[-1][3]} {time.time() - t0:.0f}s", flush=True)
    res.sort(key=lambda r: r[0])
    out = {"seeds": np.array([r[0] for r in res]), "fault": np.array([r[1] for r in res], np.float32),
           "reached": np.array([r[3][0] for r in res]), "kind_end": np.array([r[3][1] for r in res])}
    ep = np.concatenate([np.full(len(r[2]["a"]), j) for j, r in enumerate(res)])
    out["ep"] = ep
    for key in ("obs", "a", "kind", "mover", "range", "pose"):
        out[key] = np.concatenate([r[2][key] for r in res])
    mv = np.zeros((len(ep), 3, 5), np.float32)
    row = 0
    for r in res:
        for m in r[2]["movers"]:
            m = np.asarray(m, np.float32).reshape(-1, 5)
            mv[row, :len(m)] = m
            row += 1
    out["movers"] = mv
    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **out)
    print(f"wrote {p} ({len(ep)} steps, {len(res)} episodes) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
