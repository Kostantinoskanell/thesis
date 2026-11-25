"""L8 closed-loop walk test for a batch of spiking walkers (+ the MLP teacher), in Isaac Lab.

Same test as L4/L5 (`l4_rstdp_terrain.py --mode baseline --force-command 0.5,0,0`):
Play task (no obs noise, no pushes), default friction, 1 env, the velocity command the
policy reads is held at (vx, vy, yaw) = (0.5, 0, 0), episodes of 1000 control steps
(20 s). Differences: (1) evaluates many checkpoints in one Isaac launch, (2) records
metrics for EVERY episode (L4 dumped only the first), (3) counts hard spikes per layer
during the closed-loop rollout so spike rates / SynOps come from real walking states,
(4) supports carried membrane state (reset only at episode start), (5) logs mechanical
power for a cost-of-transport estimate.

A fall = the episode terminated before its 1000-step time-out (base contact / bad
orientation termination). The first episode of each policy is dumped in the L4 npz
format, so l4_traj_metrics.py / l4_render_traj_mujoco.py work on it unchanged.

Spec format: name:path:T:carry   (carry in {0,1}); 'mlp' as path = the MLP teacher.
Run (via wsl_isaac_l4-style launcher, see scripts/wsl_isaac_l8.sh):
  python scripts/l8_walktest.py --episodes 3 --out-json /mnt/c/.../walktest.json \
     --spec t5:/mnt/c/.../data/l8_t5.pt:5:0 --spec mlp:mlp:0:0
"""
from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, "/mnt/c/Users/hapos/Desktop/thesis/src")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--spec", action="append", required=True)
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--force-command", default="0.5,0,0")
parser.add_argument("--command-list", default=None,
                    help="'vx,vy,wz;vx,vy,wz;...' -- episode k holds command k (cycled); overrides --force-command")
parser.add_argument("--mlp-ckpt", default="/home/hapos/IsaacLab/logs/rsl_rl/unitree_go2_flat/2026-07-24_00-41-58/model_1199.pt")
parser.add_argument("--out-json", required=True)
parser.add_argument("--traj-dir", default="/mnt/c/Users/hapos/Desktop/thesis/data")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from nmc.locomotion.popsan_actor import PopSpikingActorNet

TASK = "Isaac-Velocity-Flat-Unitree-Go2-Play-v0"
DEV = "cuda:0"


def load_spiking(path, T):
    blob = torch.load(path, map_location=DEV, weights_only=True)
    mean, std = blob.pop("_obs_mean").to(DEV), blob.pop("_obs_std").to(DEV)
    net = PopSpikingActorNet(obs_dim=48, act_dim=12, hidden=(128, 128, 128), in_pop=10,
                             out_pop=10, T=T, decoder_tanh=False).to(DEV)
    net.load_state_dict(blob); net.eval()
    return net, mean, std


def load_mlp(ckpt):
    mlp = nn.Sequential(nn.Linear(48, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(),
                        nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 12)).to(DEV)
    asd = torch.load(ckpt, map_location=DEV, weights_only=False)["actor_state_dict"]
    mlp.load_state_dict({k[4:]: v for k, v in asd.items() if k.startswith("mlp.")})
    mlp.eval()
    return mlp


def run_policy(env, name, path, T, carry, cmds):
    force_cmd = cmds[0]
    robot = env.unwrapped.scene["robot"]
    mass = float(robot.data.default_mass[0].sum())
    is_mlp = path == "mlp"
    if is_mlp:
        net = load_mlp(args_cli.mlp_ckpt); mean = std = None
        n_layers = 0
    else:
        net, mean, std = load_spiking(path, T)
        sizes = [net.obs_dim * net.in_pop] + [fc.out_features for fc in net.fc]
        n_layers = len(sizes)
    counts = np.zeros(n_layers)
    n_steps_spk = 0
    state = None
    episodes, traj = [], {k: [] for k in ("base_pos", "base_quat", "base_lin_vel", "joint_pos", "command")}
    ep = dict(h=[], vx=[], vy=[], wz=[], pos=[], power=[])
    obs_dict, _ = env.reset()
    ep_len = 0
    while len(episodes) < args_cli.episodes:
        raw = obs_dict["policy"].clone()
        raw[0, 9:12] = force_cmd
        with torch.no_grad():
            if is_mlp:
                action = net(raw)
            else:
                norm = (raw - mean) / (std + 1e-2)
                action, new_state, _, c = net.step(norm, state if carry else None, record=True)
                state = new_state if carry else None
                counts += np.array(c); n_steps_spk += 1
        obs_dict, _, terminated, truncated, _ = env.step(action)
        ep_len += 1
        bp = robot.data.root_pos_w[0].cpu().numpy()
        bv = robot.data.root_lin_vel_b[0].cpu().numpy()
        wz = float(robot.data.root_ang_vel_b[0, 2])
        p_mech = float((robot.data.applied_torque[0] * robot.data.joint_vel[0]).clamp(min=0).sum())
        ep["h"].append(bp[2]); ep["vx"].append(bv[0]); ep["vy"].append(bv[1]); ep["wz"].append(wz)
        ep["pos"].append(bp[:2].copy()); ep["power"].append(p_mech)
        if len(episodes) == 0:
            traj["base_pos"].append(bp.copy())
            traj["base_quat"].append(robot.data.root_quat_w[0].cpu().numpy().copy())
            traj["base_lin_vel"].append(bv.copy())
            traj["joint_pos"].append(robot.data.joint_pos[0].cpu().numpy().copy())
            traj["command"].append(raw[0, 9:12].cpu().numpy().copy())
        if bool(terminated[0] or truncated[0]):
            h, vx = np.array(ep["h"]), np.array(ep["vx"])
            pos = np.array(ep["pos"])
            # drop the last sample (post-reset pose) from path/height stats
            h, vx, pos = h[:-1], vx[:-1], pos[:-1]
            path_len = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())
            steady = slice(200, None) if len(vx) > 250 else slice(0, None)
            vmean = float(np.mean(ep["vx"][:-1]))
            vy_a, wz_a = np.array(ep["vy"][:-1]), np.array(ep["wz"][:-1])
            c = force_cmd.cpu().numpy()
            xy_err = float(np.hypot(vx[steady] - c[0], vy_a[steady] - c[1]).mean())
            wz_err = float(np.abs(wz_a[steady] - c[2]).mean())
            pmean = float(np.mean(ep["power"][:-1]))
            cot = pmean / (mass * 9.81 * max(path_len / (len(vx) * 0.02), 1e-3))
            episodes.append(dict(command=c.tolist(), xy_err=xy_err, wz_err=wz_err, len=ep_len, fell=bool(terminated[0]) and ep_len < 1000,
                                 height_mean=float(h.mean()), height_min=float(h.min()),
                                 vx_mean=vmean, vx_err=float(np.abs(vx[steady] - float(force_cmd[0])).mean()),
                                 vy_abs=float(np.abs(np.array(ep["vy"][:-1])).mean()),
                                 wz_abs=float(np.abs(np.array(ep["wz"][:-1])).mean()),
                                 path_m=path_len, mech_power_w=pmean, cot_mech=float(cot)))
            print(f"[{name}] ep {len(episodes)}: len {ep_len} fell {episodes[-1]['fell']} "
                  f"h {h.mean():.3f} vx {vmean:.3f} path {path_len:.2f} CoT {cot:.2f}", flush=True)
            if len(episodes) == 1:
                np.savez(f"{args_cli.traj_dir}/l8_{name}_walktest.npz",
                         **{k: np.array(v) for k, v in traj.items()},
                         joint_names=np.array(list(robot.data.joint_names)))
            ep = dict(h=[], vx=[], vy=[], wz=[], pos=[], power=[])
            ep_len = 0
            state = None   # carried state starts from zero at every episode
            force_cmd = cmds[len(episodes) % len(cmds)]
    res = dict(name=name, path=path, T=T, carry=bool(carry), mass_kg=mass, episodes=episodes)
    if not is_mlp:
        res["layer_sizes"] = sizes
        res["layer_rates"] = [float(counts[i] / (n_steps_spk * T * sizes[i])) for i in range(n_layers)]
        res["n_inference_steps"] = n_steps_spk
    return res


def main():
    torch.manual_seed(args_cli.seed)
    env_cfg = parse_env_cfg(TASK, device=DEV, num_envs=1)
    env = gym.make(TASK, cfg=env_cfg)
    cmd_strs = args_cli.command_list.split(";") if args_cli.command_list else [args_cli.force_command]
    cmds = [torch.tensor([float(x) for x in cs.split(",")], device=DEV) for cs in cmd_strs]
    results = []
    for spec in args_cli.spec:
        name, path, T, carry = spec.split(":")
        results.append(run_policy(env, name, path, int(T), int(carry), cmds))
        with open(args_cli.out_json, "w") as f:
            json.dump(results, f, indent=1)
    env.close()
    print(f"[L8] wrote {args_cli.out_json}", flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
