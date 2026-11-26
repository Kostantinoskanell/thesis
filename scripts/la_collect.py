"""L-A data collection in Isaac Lab (training task: obs noise + pushes, as the L4 BC/DAgger data).

--mode teacher : the MLP teacher drives under HELD commands drawn from a broad distribution
                 (forward, backward, lateral/diagonal, arcs, mixed), re-drawn every --hold
                 steps per env (staggered). Saves step-major sequences for the CPG fit + BC.
--mode dagger  : a CPG-residual student (`CPGResidualPolicy`) drives (optionally blended with
                 the teacher, --beta), the teacher labels every visited state, and
                 `CPGLabeller` turns the label into (residual, df, alpha) relative to the
                 student's ACTUAL CPG phase.

Run via scripts/wsl_la.sh (WSL isaac env):
  la_collect.py --mode teacher --num-envs 256 --steps 900 --out .../data/la_teacher.npz
  la_collect.py --mode dagger --student .../data/la_snn_t3c_r0.pt --T 3 --carry 1 --out ...
"""
from __future__ import annotations

import argparse
import sys

sys.path.insert(0, "/mnt/c/Users/hapos/Desktop/thesis/src")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["teacher", "dagger"], required=True)
parser.add_argument("--num-envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=900)
parser.add_argument("--hold", type=int, default=300)
parser.add_argument("--student", default=None)
parser.add_argument("--T", type=int, default=None)
parser.add_argument("--carry", type=int, default=1)
parser.add_argument("--beta", type=float, default=0.0, help="executed = beta*teacher + (1-beta)*student")
parser.add_argument("--task", default="Isaac-Velocity-Flat-Unitree-Go2-v0")
parser.add_argument("--mlp-ckpt", default="/home/hapos/IsaacLab/logs/rsl_rl/unitree_go2_flat/2026-07-24_00-41-58/model_1199.pt")
parser.add_argument("--out", required=True)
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
from nmc.locomotion.cpg_residual import CPGLabeller, CPGResidualPolicy

DEV = "cuda:0"


def load_teacher(ckpt):
    mlp = nn.Sequential(nn.Linear(48, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(),
                        nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 12)).to(DEV)
    asd = torch.load(ckpt, map_location=DEV, weights_only=False)["actor_state_dict"]
    mlp.load_state_dict({k[4:]: v for k, v in asd.items() if k.startswith("mlp.")})
    mlp.eval()
    return mlp


def sample_cmds(n, g):
    """Mixture: 20% forward, 15% backward, 15% lateral/diagonal, 20% arcs, 30% mixed."""
    u = lambda lo, hi: torch.empty(n, device=DEV).uniform_(lo, hi, generator=g)
    kind = torch.rand(n, device=DEV, generator=g)
    vx, vy, wz = u(-0.6, 1.1), u(-0.4, 0.4), u(-0.8, 0.8)      # mixed
    fwd, back = kind < 0.20, (kind >= 0.20) & (kind < 0.35)
    lat, arc = (kind >= 0.35) & (kind < 0.50), (kind >= 0.50) & (kind < 0.70)
    vx = torch.where(fwd, u(0.2, 1.1), vx); vy = torch.where(fwd, u(-0.1, 0.1), vy); wz = torch.where(fwd, u(-0.1, 0.1), wz)
    vx = torch.where(back, u(-0.6, -0.2), vx); vy = torch.where(back, u(-0.1, 0.1), vy); wz = torch.where(back, u(-0.1, 0.1), wz)
    vx = torch.where(lat, u(-0.3, 0.6), vx); vy = torch.where(lat, u(-0.4, 0.4), vy); wz = torch.where(lat, u(-0.1, 0.1), wz)
    vx = torch.where(arc, u(0.2, 0.8), vx); vy = torch.where(arc, u(-0.1, 0.1), vy); wz = torch.where(arc, u(-0.8, 0.8), wz)
    return torch.stack([vx, vy, wz], dim=1)


def main():
    torch.manual_seed(args_cli.seed)
    g = torch.Generator(device=DEV); g.manual_seed(args_cli.seed)
    env_cfg = parse_env_cfg(args_cli.task, device=DEV, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    teacher = load_teacher(args_cli.mlp_ckpt)
    E = args_cli.num_envs
    student = labeller = None
    if args_cli.mode == "dagger":
        student = CPGResidualPolicy(args_cli.student, T=args_cli.T, carry=bool(args_cli.carry), device=DEV)
        student.reset(E)
        labeller = CPGLabeller(student.cpg, E, DEV)

    obs_dict, _ = env.reset()
    cmds = sample_cmds(E, g)
    timer = torch.randint(0, args_cli.hold, (E,), device=DEV, generator=g)
    buf = {k: [] for k in ("obs", "act", "done", "phi", "label", "phase_err")}
    n_term = 0
    for t in range(args_cli.steps):
        raw = obs_dict["policy"].clone()
        raw[:, 9:12] = cmds
        with torch.no_grad():
            a_t = teacher(raw)
            if student is not None:
                a_s, _ = student.act(raw)
                phi = student.last["phi"]
                lab, info = labeller.label(a_t, phi, cmds)
                executed = args_cli.beta * a_t + (1 - args_cli.beta) * a_s
                buf["phi"].append(phi.cpu().numpy()); buf["label"].append(lab.cpu().numpy())
                buf["phase_err"].append(info["phase_err"].cpu().numpy())
            else:
                executed = a_t
        buf["obs"].append(raw.cpu().numpy()); buf["act"].append(a_t.cpu().numpy())
        obs_dict, _, terminated, truncated, _ = env.step(executed)
        done = terminated | truncated
        n_term += int(terminated.sum())
        buf["done"].append(done.cpu().numpy())
        timer += 1
        redraw = done | (timer >= args_cli.hold)
        if redraw.any():
            idx = redraw.nonzero(as_tuple=False).flatten()
            cmds[idx] = sample_cmds(idx.numel(), g)
            timer[idx] = 0
        if done.any() and student is not None:
            student.reset(E, done)
            labeller.reset(done)
        if t % 100 == 0:
            msg = f"[la_collect] step {t}  terminations so far {n_term}"
            if buf["phase_err"]:
                msg += f"  |phase err| {np.abs(buf['phase_err'][-1]).mean():.2f}"
            print(msg, flush=True)
    env.close()
    out = {k: np.stack(v) for k, v in buf.items() if v}
    np.savez(args_cli.out, **out, n_terminations=n_term)
    print(f"[la_collect] saved {args_cli.out}: " + ", ".join(f"{k}{v.shape}" for k, v in out.items())
          + f"; terminations {n_term}", flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
