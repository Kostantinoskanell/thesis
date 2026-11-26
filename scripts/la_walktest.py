"""L-A closed-loop walk test in Isaac Lab: CPG-residual walkers vs the MLP teacher and the L8
spiking walkers, on exactly the L8 protocol (Play task, 1 env, held commands, 1000-step
episodes, fall = termination before the time-out, path excludes the post-reset sample,
mechanical CoT = mean positive joint power / (m g v)).

Spec: name:kind:path:T:carry
  kind mlp      the MLP teacher (path ignored, use 'mlp')
  kind snn      an L8 PopSAN walker (48-d obs, 12 joint targets)
  kind cpg      an L-A CPG-residual checkpoint (spiking or MLP net, read from the file)
  kind cpgonly  the fitted CPG alone (alpha 1, df 0, no residual, no feedback); path = la_cpg.pt

Extra per-episode metrics: action jitter (mean |a_t - a_{t-1}|), and for CPG policies the mean
|residual|, df and per-leg alpha. --dump-episodes k,l,... saves those episodes' trajectories
(L4 npz format) as <traj-dir>/la_<name>_ep<k>.npz for the MuJoCo replay GIFs.

Run via scripts/wsl_la.sh:
  la_walktest.py --episodes 5 --command-list '0.5,0,0;1.0,0,0;0.3,0.3,0;0.5,0,0.6;-0.4,0,0' \
     --out-json .../cmdset.json --spec mlp:mlp:mlp:0:0 --spec la3:cpg:.../la_snn_t3c.pt:3:1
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
parser.add_argument("--command-list", default=None)
parser.add_argument("--mlp-ckpt", default="/home/hapos/IsaacLab/logs/rsl_rl/unitree_go2_flat/2026-07-24_00-41-58/model_1199.pt")
parser.add_argument("--out-json", required=True)
parser.add_argument("--traj-dir", default="/mnt/c/Users/hapos/Desktop/thesis/data/la_traj")
parser.add_argument("--dump-episodes", default="0")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from nmc.locomotion.cpg import load_cpg
from nmc.locomotion.cpg_residual import CPGResidualPolicy
from nmc.locomotion.popsan_actor import PopSpikingActorNet

TASK = "Isaac-Velocity-Flat-Unitree-Go2-Play-v0"
DEV = "cuda:0"


def load_mlp(ckpt):
    mlp = nn.Sequential(nn.Linear(48, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(),
                        nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 12)).to(DEV)
    asd = torch.load(ckpt, map_location=DEV, weights_only=False)["actor_state_dict"]
    mlp.load_state_dict({k[4:]: v for k, v in asd.items() if k.startswith("mlp.")})
    mlp.eval()
    return mlp


class L8Walker:
    def __init__(self, path, T, carry):
        blob = torch.load(path, map_location=DEV, weights_only=True)
        self.mean, self.std = blob.pop("_obs_mean").to(DEV), blob.pop("_obs_std").to(DEV)
        self.net = PopSpikingActorNet(obs_dim=48, act_dim=12, hidden=(128, 128, 128), in_pop=10,
                                      out_pop=10, T=T, decoder_tanh=False).to(DEV)
        self.net.load_state_dict(blob); self.net.eval()
        self.carry, self.state, self.last = carry, None, {}

    def reset(self, n, mask=None):
        self.state = None

    @torch.no_grad()
    def act(self, raw, record=False):
        a, st, _, c = self.net.step((raw - self.mean) / (self.std + 1e-2),
                                    self.state if self.carry else None, record=True)
        self.state = st if self.carry else None
        return a, c


class MLPTeacher:
    def __init__(self):
        self.net, self.last = load_mlp(args_cli.mlp_ckpt), {}

    def reset(self, n, mask=None):
        pass

    @torch.no_grad()
    def act(self, raw, record=False):
        return self.net(raw), None


class CPGOnly:
    def __init__(self, path):
        self.cpg, self.last, self.phi = load_cpg(path, DEV), {}, None

    def reset(self, n, mask=None):
        self.phi = torch.zeros(n, device=DEV)

    @torch.no_grad()
    def act(self, raw, record=False):
        c = raw[:, 9:12]
        a = self.cpg.nominal(self.phi, c)
        self.phi = self.cpg.advance(self.phi, c)
        return a, None


def make_policy(kind, path, T, carry):
    if kind == "mlp":
        return MLPTeacher()
    if kind == "snn":
        return L8Walker(path, T, carry)
    if kind == "cpg":
        return CPGResidualPolicy(path, T=T, carry=bool(carry), device=DEV)
    if kind == "cpgonly":
        return CPGOnly(path)
    raise ValueError(kind)


def run_policy(env, name, kind, path, T, carry, cmds, dump):
    force_cmd = cmds[0]
    robot = env.unwrapped.scene["robot"]
    mass = float(robot.data.default_mass[0].sum())
    pol = make_policy(kind, path, T, carry)
    pol.reset(1)
    spiking = kind == "snn" or (kind == "cpg" and pol.kind == "snn")
    sizes = None
    if spiking:
        net = pol.net
        sizes = [net.obs_dim * net.in_pop] + [fc.out_features for fc in net.fc]
    counts = np.zeros(len(sizes)) if sizes else None
    n_inf = 0
    episodes = []
    new_traj = lambda: {k: [] for k in ("base_pos", "base_quat", "base_lin_vel", "joint_pos", "command", "action", "phi")}
    traj = new_traj()
    ep = dict(h=[], vx=[], vy=[], wz=[], pos=[], power=[], jit=[], r=[], df=[], alpha=[])
    obs_dict, _ = env.reset()
    ep_len, prev_a = 0, None
    while len(episodes) < args_cli.episodes:
        raw = obs_dict["policy"].clone()
        raw[0, 9:12] = force_cmd
        action, c = pol.act(raw, record=spiking)
        if spiking:
            counts += np.array(c); n_inf += 1
        if prev_a is not None:
            ep["jit"].append(float((action - prev_a).abs().mean()))
        prev_a = action.clone()
        if kind == "cpg":
            ep["r"].append(float(pol.last["r"].abs().mean())); ep["df"].append(float(pol.last["df"][0]))
            ep["alpha"].append(pol.last["alpha"][0].cpu().numpy())
        obs_dict, _, terminated, truncated, _ = env.step(action)
        ep_len += 1
        bp = robot.data.root_pos_w[0].cpu().numpy()
        bv = robot.data.root_lin_vel_b[0].cpu().numpy()
        wz = float(robot.data.root_ang_vel_b[0, 2])
        p_mech = float((robot.data.applied_torque[0] * robot.data.joint_vel[0]).clamp(min=0).sum())
        ep["h"].append(bp[2]); ep["vx"].append(bv[0]); ep["vy"].append(bv[1]); ep["wz"].append(wz)
        ep["pos"].append(bp[:2].copy()); ep["power"].append(p_mech)
        if len(episodes) in dump:
            traj["base_pos"].append(bp.copy())
            traj["base_quat"].append(robot.data.root_quat_w[0].cpu().numpy().copy())
            traj["base_lin_vel"].append(bv.copy())
            traj["joint_pos"].append(robot.data.joint_pos[0].cpu().numpy().copy())
            traj["command"].append(raw[0, 9:12].cpu().numpy().copy())
            traj["action"].append(action[0].cpu().numpy().copy())
            traj["phi"].append(float(pol.last["phi"][0]) if kind == "cpg" else 0.0)
        if bool(terminated[0] or truncated[0]):
            h, vx = np.array(ep["h"])[:-1], np.array(ep["vx"])[:-1]
            pos = np.array(ep["pos"])[:-1]
            path_len = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())
            steady = slice(200, None) if len(vx) > 250 else slice(0, None)
            vy_a, wz_a = np.array(ep["vy"][:-1]), np.array(ep["wz"][:-1])
            cc = force_cmd.cpu().numpy()
            pmean = float(np.mean(ep["power"][:-1]))
            v_avg = path_len / (len(vx) * 0.02)
            cot = pmean / (mass * 9.81 * max(v_avg, 1e-3))
            e = dict(command=cc.tolist(), len=ep_len, fell=bool(terminated[0]) and ep_len < 1000,
                     xy_err=float(np.hypot(vx[steady] - cc[0], vy_a[steady] - cc[1]).mean()),
                     wz_err=float(np.abs(wz_a[steady] - cc[2]).mean()),
                     height_mean=float(h.mean()), height_min=float(h.min()),
                     vx_mean=float(vx.mean()), vx_err=float(np.abs(vx[steady] - cc[0]).mean()),
                     vy_abs=float(np.abs(vy_a).mean()), wz_abs=float(np.abs(wz_a).mean()),
                     path_m=path_len, mech_power_w=pmean, cot_mech=float(cot),
                     action_jitter=float(np.mean(ep["jit"])) if ep["jit"] else 0.0)
            if kind == "cpg":
                e.update(residual_abs=float(np.mean(ep["r"])), df_mean=float(np.mean(ep["df"])),
                         df_std=float(np.std(ep["df"])), alpha_mean=np.mean(ep["alpha"], 0).tolist())
            episodes.append(e)
            print(f"[{name}] ep {len(episodes)} cmd {cc.tolist()}: len {ep_len} fell {e['fell']} h {e['height_mean']:.3f} "
                  f"vx {e['vx_mean']:.3f} xy_err {e['xy_err']:.3f} path {path_len:.2f} P {pmean:.1f} W CoT {cot:.2f} "
                  f"jit {e['action_jitter']:.3f}" + (f" |r| {e['residual_abs']:.3f}" if kind == "cpg" else ""), flush=True)
            k = len(episodes) - 1
            if k in dump:
                np.savez(f"{args_cli.traj_dir}/la_{name}_ep{k}.npz",
                         **{kk: np.array(v) for kk, v in traj.items()},
                         joint_names=np.array(list(robot.data.joint_names)))
            traj = new_traj()
            ep = dict(h=[], vx=[], vy=[], wz=[], pos=[], power=[], jit=[], r=[], df=[], alpha=[])
            ep_len, prev_a = 0, None
            pol.reset(1)
            force_cmd = cmds[len(episodes) % len(cmds)]
    res = dict(name=name, kind=kind, path=path, T=T, carry=bool(carry), mass_kg=mass, episodes=episodes)
    if spiking:
        res["layer_sizes"] = sizes
        res["layer_rates"] = [float(counts[i] / (n_inf * T * sizes[i])) for i in range(len(sizes))]
        res["n_inference_steps"] = n_inf
    return res


def main():
    torch.manual_seed(args_cli.seed)
    os.makedirs(args_cli.traj_dir, exist_ok=True)
    env_cfg = parse_env_cfg(TASK, device=DEV, num_envs=1)
    env = gym.make(TASK, cfg=env_cfg)
    cmd_strs = args_cli.command_list.split(";") if args_cli.command_list else [args_cli.force_command]
    cmds = [torch.tensor([float(x) for x in cs.split(",")], device=DEV) for cs in cmd_strs]
    dump = {int(x) for x in args_cli.dump_episodes.split(",") if x != ""}
    results = []
    for spec in args_cli.spec:
        name, kind, path, T, carry = spec.split(":")
        results.append(run_policy(env, name, kind, path, int(T), int(carry), cmds, dump))
        with open(args_cli.out_json, "w") as f:
            json.dump(results, f, indent=1)
    env.close()
    print(f"[LA] wrote {args_cli.out_json}", flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
