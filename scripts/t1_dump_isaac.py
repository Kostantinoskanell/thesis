"""T1 sim2sim debugging: dump Isaac ground truth (obs, actions, full state, torques, physical parameters)
for a few teacher episodes on a flat eval cell, so the MuJoCo bridge (terrain_mujoco.py) can be checked
term by term (obs reconstruction from state, one-step dynamics, open-loop action replay).

  t1_wsl.sh t1_dump_isaac.py --ckpt /path/model.pt --out /mnt/c/.../isaac_dump.npz [--cell flat --envs 4 --steps 300]
"""
from __future__ import annotations

import argparse
import sys

sys.path.insert(0, "/mnt/c/Users/hapos/Desktop/thesis/src")
sys.path.insert(0, "/mnt/c/Users/hapos/Desktop/thesis/scripts")

from isaaclab.app import AppLauncher  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--cell", default="flat")
ap.add_argument("--envs", type=int, default=4)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--seed", type=int, default=7)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import nmc.locomotion.terrain_register  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from nmc.locomotion.terrain_isaac_cfg import eval_cells, eval_terrain_generator  # noqa: E402
from nmc.locomotion.terrain_students import load_teacher  # noqa: E402

DEV = "cuda:0"


def main():
    cells = [c for c in eval_cells() if c[0] == args.cell]
    N = args.envs
    env_cfg = parse_env_cfg("T1-Go2-Eval-v0", device=DEV, num_envs=N)
    env_cfg.scene.terrain.terrain_generator = eval_terrain_generator(4, cells)
    env_cfg.seed = args.seed
    env = gym.make("T1-Go2-Eval-v0", cfg=env_cfg).unwrapped
    robot = env.scene["robot"]
    teacher = load_teacher(args.ckpt).to(DEV)
    obs, _ = env.reset(seed=args.seed)
    obs = obs["policy"]
    rec = {k: [] for k in ["obs", "act", "pos", "quat", "lin_w", "ang_w", "lin_b", "ang_b", "q", "qd",
                           "tau_applied", "tau_computed", "done"]}
    for _ in range(args.steps):
        with torch.no_grad():
            a = teacher(obs)
        d = robot.data
        rec["obs"].append(obs.cpu().numpy())
        rec["act"].append(a.cpu().numpy())
        rec["pos"].append(d.root_pos_w.cpu().numpy())
        rec["quat"].append(d.root_quat_w.cpu().numpy())
        rec["lin_w"].append(d.root_lin_vel_w.cpu().numpy())
        rec["ang_w"].append(d.root_ang_vel_w.cpu().numpy())
        rec["lin_b"].append(d.root_lin_vel_b.cpu().numpy())
        rec["ang_b"].append(d.root_ang_vel_b.cpu().numpy())
        rec["q"].append(d.joint_pos.cpu().numpy())
        rec["qd"].append(d.joint_vel.cpu().numpy())
        obs_d, _, term, trunc, _ = env.step(a)
        obs = obs_d["policy"]
        rec["tau_applied"].append(d.applied_torque.cpu().numpy())
        rec["tau_computed"].append(d.computed_torque.cpu().numpy())
        rec["done"].append((term | trunc).cpu().numpy())
    out = {k: np.stack(v) for k, v in rec.items()}
    v = robot.root_physx_view
    out["masses"] = v.get_masses()[0].cpu().numpy()
    out["inertias"] = v.get_inertias()[0].cpu().numpy()
    out["coms"] = v.get_coms()[0].cpu().numpy()
    out["body_names"] = np.array(robot.body_names)
    out["joint_names"] = np.array(robot.joint_names)
    out["default_q"] = robot.data.default_joint_pos[0].cpu().numpy()
    for nm, fn in [("armature", "get_dof_armatures"), ("dof_friction", "get_dof_friction_coefficients"),
                   ("max_vel", "get_dof_max_velocities"), ("max_force", "get_dof_max_forces"),
                   ("stiffness_physx", "get_dof_stiffnesses"), ("damping_physx", "get_dof_dampings"),
                   ("limits", "get_dof_limits")]:
        try:
            out[nm] = getattr(v, fn)()[0].cpu().numpy()
        except Exception as e:  # noqa: BLE001
            print(f"[t1_dump] {fn} unavailable: {e}", flush=True)
    try:
        out["materials"] = v.get_material_properties()[0].cpu().numpy()
    except Exception as e:  # noqa: BLE001
        print(f"[t1_dump] materials unavailable: {e}", flush=True)
    for an, act in robot.actuators.items():
        print(f"[t1_dump] actuator {an}: {type(act).__name__} kp {act.stiffness[0].tolist()} kd {act.damping[0].tolist()} "
              f"effort {act.effort_limit[0].tolist()} vel {act.velocity_limit[0].tolist()}", flush=True)
    print(f"[t1_dump] sim dt {env.sim.get_physics_dt()} decimation {env.cfg.decimation} "
          f"action scale {env.cfg.actions.joint_pos.scale}", flush=True)
    print(f"[t1_dump] obs terms {env.observation_manager.active_terms['policy']} "
          f"dims {env.observation_manager.group_obs_term_dim['policy']}", flush=True)
    np.savez_compressed(args.out, **out)
    print(f"[t1_dump] wrote {args.out}: steps {args.steps} envs {N}, done frac {out['done'].mean():.3f}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
