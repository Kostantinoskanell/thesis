"""L-A batched walk test: many policies x many held commands in ONE Isaac Lab launch.

Same protocol as l8_walktest.py / la_walktest.py (Play task: no obs noise, no pushes; held
commands; one 1000-step = 20 s episode per env from the env reset; fall = termination before
the time-out; path excludes the post-reset sample; mechanical CoT = mean positive joint power /
(m g v)), but instead of one env run sequentially per policy and command, env block p*C + k
runs policy p under command k, all in parallel (Isaac Lab filters collisions between envs, so
the robots do not interact). Each env's FIRST episode is scored; envs that fall are reset by
Isaac and keep running (their later steps are ignored for walking metrics). Spike rates are
counted over the policy's envs while they are in their first episode.

Command list default: fwd 0.5 x 3 (the L4/L5/L8 forward test, 3 episodes with different reset
draws), fwd 1.0, diag (0.3, 0.3), arc (0.5, yaw 0.6), back -0.4.
Spec: name:kind:path:T:carry (kinds as in la_walktest.py: mlp, snn, cpg, cpgonly).

Run via scripts/wsl_la.sh:
  la_walktest_multi.py --out-json .../walk_all.json --dump '0,6' --spec ... --spec ...
"""
from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, "/mnt/c/Users/hapos/Desktop/thesis/src")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--spec", action="append", required=True)
parser.add_argument("--command-list", default="0.5,0,0;0.5,0,0;0.5,0,0;1.0,0,0;0.3,0.3,0;0.5,0,0.6;-0.4,0,0")
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--mlp-ckpt", default="/home/hapos/IsaacLab/logs/rsl_rl/unitree_go2_flat/2026-07-24_00-41-58/model_1199.pt")
parser.add_argument("--out-json", required=True)
parser.add_argument("--traj-dir", default="/mnt/c/Users/hapos/Desktop/thesis/data/la_traj")
parser.add_argument("--dump", default="0,6", help="command indices whose trajectories are saved")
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


class MLPTeacher:
    kind = "mlp"

    def __init__(self):
        mlp = nn.Sequential(nn.Linear(48, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(),
                            nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 12)).to(DEV)
        asd = torch.load(args_cli.mlp_ckpt, map_location=DEV, weights_only=False)["actor_state_dict"]
        mlp.load_state_dict({k[4:]: v for k, v in asd.items() if k.startswith("mlp.")})
        self.net = mlp.eval()
        self.last = {}

    def reset(self, n, mask=None):
        pass

    @torch.no_grad()
    def act(self, raw, record=False):
        return self.net(raw), None


class L8Walker:
    kind = "snn"

    def __init__(self, path, T, carry):
        blob = torch.load(path, map_location=DEV, weights_only=True)
        self.mean, self.std = blob.pop("_obs_mean").to(DEV), blob.pop("_obs_std").to(DEV)
        self.net = PopSpikingActorNet(obs_dim=48, act_dim=12, hidden=(128, 128, 128), in_pop=10,
                                      out_pop=10, T=T, decoder_tanh=False).to(DEV)
        self.net.load_state_dict(blob); self.net.eval()
        self.carry, self.state, self.last = carry, None, {}

    def reset(self, n, mask=None):
        if mask is None or self.state is None:
            self.state = None
            return
        keep = (~mask).float().unsqueeze(-1)
        self.state = {"v_enc": self.state["v_enc"] * keep,
                      **{k: [s * keep for s in self.state[k]] for k in ("cur", "volt", "spk")}}

    @torch.no_grad()
    def act(self, raw, record=False):
        a, st, _, c = self.net.step((raw - self.mean) / (self.std + 1e-2),
                                    self.state if self.carry else None, record=True)
        self.state = st if self.carry else None
        return a, c


class CPGOnly:
    kind = "cpgonly"

    def __init__(self, path):
        self.cpg, self.last, self.phi = load_cpg(path, DEV), {}, None

    def reset(self, n, mask=None):
        if self.phi is None or mask is None:
            self.phi = torch.zeros(n, device=DEV)
        else:
            self.phi = torch.where(mask, torch.zeros_like(self.phi), self.phi)

    @torch.no_grad()
    def act(self, raw, record=False):
        c = raw[:, 9:12]
        a = self.cpg.nominal(self.phi, c)
        self.last = dict(phi=self.phi.clone())
        self.phi = self.cpg.advance(self.phi, c)
        return a, None


def make_policy(kind, path, T, carry):
    if kind == "mlp":
        return MLPTeacher()
    if kind == "snn":
        return L8Walker(path, T, bool(carry))
    if kind == "cpg":
        return CPGResidualPolicy(path, T=T, carry=bool(carry), device=DEV)
    if kind == "cpgonly":
        return CPGOnly(path)
    raise ValueError(kind)


def main():
    torch.manual_seed(args_cli.seed)
    os.makedirs(args_cli.traj_dir, exist_ok=True)
    specs = [s.split(":") for s in args_cli.spec]
    cmds = torch.tensor([[float(x) for x in cs.split(",")] for cs in args_cli.command_list.split(";")], device=DEV)
    C, P = cmds.shape[0], len(specs)
    N = P * C
    env_cfg = parse_env_cfg(TASK, device=DEV, num_envs=N)
    env = gym.make(TASK, cfg=env_cfg)
    robot = env.unwrapped.scene["robot"]
    mass = float(robot.data.default_mass[0].sum())
    pols = []
    for name, kind, path, T, carry in specs:
        p = make_policy(kind, path, int(T), int(carry))
        p.reset(C)
        spiking = kind == "snn" or (kind == "cpg" and p.kind == "snn")
        sizes = ([p.net.obs_dim * p.net.in_pop] + [fc.out_features for fc in p.net.fc]) if spiking else None
        pols.append(dict(name=name, kind=kind, path=path, T=int(T), carry=bool(int(carry)), pol=p,
                         spiking=spiking, sizes=sizes, counts=np.zeros(len(sizes)) if sizes else None, slots=0))
    cmd_all = cmds.repeat(P, 1)                                   # env p*C + k -> cmds[k]
    dump = {int(x) for x in args_cli.dump.split(",") if x != ""}
    alive = torch.ones(N, dtype=torch.bool, device=DEV)
    ep_len = torch.zeros(N, dtype=torch.long, device=DEV)
    fell = torch.zeros(N, dtype=torch.bool, device=DEV)
    rec = {k: [] for k in ("h", "vx", "vy", "wz", "power", "act", "alive", "r", "df", "alpha", "phi",
                           "quat", "jpos", "bpos")}
    obs_dict, _ = env.reset()
    for t in range(args_cli.steps):
        raw = obs_dict["policy"].clone()
        raw[:, 9:12] = cmd_all
        actions = torch.zeros(N, 12, device=DEV)
        r_t = torch.zeros(N, device=DEV); df_t = torch.zeros(N, device=DEV)
        al_t = torch.ones(N, 4, device=DEV); phi_t = torch.zeros(N, device=DEV)
        for i, d in enumerate(pols):
            sl = slice(i * C, (i + 1) * C)
            a, c = d["pol"].act(raw[sl], record=d["spiking"])
            actions[sl] = a
            if d["spiking"]:
                # counts are batch sums; scale by the alive fraction (dead envs restart walking)
                frac = float(alive[sl].float().mean())
                d["counts"] += np.array(c) / C * frac * C
                d["slots"] += int(alive[sl].sum())
            if d["kind"] == "cpg":
                lst = d["pol"].last
                r_t[sl] = lst["r"].abs().mean(1); df_t[sl] = lst["df"]; al_t[sl] = lst["alpha"]; phi_t[sl] = lst["phi"]
            elif d["kind"] == "cpgonly":
                phi_t[sl] = d["pol"].last["phi"]
        obs_dict, _, terminated, truncated, _ = env.step(actions)
        done = terminated | truncated
        ep_len += alive.long()
        fell |= alive & terminated & (ep_len < args_cli.steps)
        rec["h"].append(robot.data.root_pos_w[:, 2].cpu().numpy())
        rec["bpos"].append(robot.data.root_pos_w.cpu().numpy())
        rec["vx"].append(robot.data.root_lin_vel_b[:, 0].cpu().numpy())
        rec["vy"].append(robot.data.root_lin_vel_b[:, 1].cpu().numpy())
        rec["wz"].append(robot.data.root_ang_vel_b[:, 2].cpu().numpy())
        rec["power"].append((robot.data.applied_torque * robot.data.joint_vel).clamp(min=0).sum(1).cpu().numpy())
        rec["quat"].append(robot.data.root_quat_w.cpu().numpy())
        rec["jpos"].append(robot.data.joint_pos.cpu().numpy())
        rec["act"].append(actions.cpu().numpy()); rec["alive"].append(alive.cpu().numpy())
        rec["r"].append(r_t.cpu().numpy()); rec["df"].append(df_t.cpu().numpy())
        rec["alpha"].append(al_t.cpu().numpy()); rec["phi"].append(phi_t.cpu().numpy())
        if done.any():
            for d in pols:
                if hasattr(d["pol"], "reset"):
                    i = pols.index(d)
                    d["pol"].reset(C, done[i * C:(i + 1) * C])
        alive &= ~done
        if t % 200 == 0:
            print(f"[multi] step {t}: alive {int(alive.sum())}/{N}", flush=True)
        if not alive.any():
            break
    env.close()
    R = {k: np.stack(v) for k, v in rec.items()}
    S = R["h"].shape[0]
    names = list(robot.data.joint_names)
    results = []
    for i, d in enumerate(pols):
        episodes = []
        for k in range(C):
            e = i * C + k
            L = int(ep_len[e])
            n = L - 1                       # drop the post-reset sample
            sl = slice(0, max(n, 1))
            cc = cmds[k].cpu().numpy()
            h, vx, vy, wz = R["h"][sl, e], R["vx"][sl, e], R["vy"][sl, e], R["wz"][sl, e]
            pos = R["bpos"][sl, e, :2]
            path_len = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()) if n > 1 else 0.0
            steady = slice(200, None) if n > 250 else slice(0, None)
            pmean = float(R["power"][sl, e].mean())
            v_avg = path_len / (max(n, 1) * 0.02)
            act = R["act"][sl, e]
            ep = dict(command=cc.tolist(), len=L, fell=bool(fell[e]),
                      xy_err=float(np.hypot(vx[steady] - cc[0], vy[steady] - cc[1]).mean()),
                      wz_err=float(np.abs(wz[steady] - cc[2]).mean()),
                      height_mean=float(h.mean()), height_min=float(h.min()),
                      vx_mean=float(vx.mean()), vx_err=float(np.abs(vx[steady] - cc[0]).mean()),
                      vy_abs=float(np.abs(vy).mean()), wz_abs=float(np.abs(wz).mean()),
                      path_m=path_len, mech_power_w=pmean, cot_mech=float(pmean / (mass * 9.81 * max(v_avg, 1e-3))),
                      action_jitter=float(np.abs(np.diff(act, axis=0)).mean()) if n > 2 else 0.0)
            if d["kind"] == "cpg":
                ep.update(residual_abs=float(R["r"][sl, e].mean()), df_mean=float(R["df"][sl, e].mean()),
                          df_std=float(R["df"][sl, e].std()), alpha_mean=R["alpha"][sl, e].mean(0).tolist())
            episodes.append(ep)
            print(f"[{d['name']}] cmd {cc.tolist()}: len {L} fell {ep['fell']} h {ep['height_mean']:.3f} "
                  f"xy_err {ep['xy_err']:.3f} yaw_err {ep['wz_err']:.3f} P {pmean:.1f} W CoT {ep['cot_mech']:.3f} "
                  f"jit {ep['action_jitter']:.3f}" + (f" |r| {ep['residual_abs']:.3f}" if d["kind"] == "cpg" else ""),
                  flush=True)
            if k in dump:
                np.savez(f"{args_cli.traj_dir}/la_{d['name']}_ep{k}.npz",
                         base_pos=R["bpos"][sl, e], base_quat=R["quat"][sl, e],
                         base_lin_vel=np.stack([vx, vy, np.zeros_like(vx)], 1), joint_pos=R["jpos"][sl, e],
                         command=np.repeat(cc[None], max(n, 1), 0), action=act, phi=R["phi"][sl, e],
                         joint_names=np.array(names))
        res = dict(name=d["name"], kind=d["kind"], path=d["path"], T=d["T"], carry=d["carry"], mass_kg=mass,
                   episodes=episodes)
        if d["spiking"]:
            res["layer_sizes"] = d["sizes"]
            res["layer_rates"] = [float(d["counts"][j] / (d["slots"] * d["T"] * d["sizes"][j])) for j in range(len(d["sizes"]))]
            res["n_inference_env_steps"] = d["slots"]
        results.append(res)
    with open(args_cli.out_json, "w") as f:
        json.dump(results, f, indent=1)
    print(f"[LA] wrote {args_cli.out_json}", flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
