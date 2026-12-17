"""I3v2 — Train specialized purely-spiking DirectSNN gaits (`ice` and `dead_rl` 3-legged limp) from T1 S*
via pure PPO RL in Isaac Lab (WSL2 RTX 4060 GPU, 2048 parallel Go2s) for the Spiking Quality-Diversity
Damage-Recovery Repertoire!

Usage (via scripts/t1_wsl.sh):
  scripts/t1_wsl.sh i3v2_train_qd_gaits.py --mode ice     --iters 140 --out /mnt/c/Users/hapos/Desktop/thesis/data/i3v2_qd/sstar_ice_qd.pt
  scripts/t1_wsl.sh i3v2_train_qd_gaits.py --mode dead_rl --iters 160 --out /mnt/c/Users/hapos/Desktop/thesis/data/i3v2_qd/sstar_deadRL_qd.pt
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time

sys.path.insert(0, "/mnt/c/Users/hapos/Desktop/thesis/src")
sys.path.insert(0, "/mnt/c/Users/hapos/Desktop/thesis/scripts")

from isaaclab.app import AppLauncher  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=("ice", "dead_rl"), required=True)
ap.add_argument("--init", default="/mnt/c/Users/hapos/Desktop/thesis/assets/t1_terrain/t1s_final/S_star_g1none_it150.pt")
ap.add_argument("--out", required=True)
ap.add_argument("--iters", type=int, default=150)
ap.add_argument("--num-envs", type=int, default=2048)
ap.add_argument("--steps", type=int, default=24)
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--minibatches", type=int, default=4)
ap.add_argument("--lr", type=float, default=1.2e-4)
ap.add_argument("--std0", type=float, default=0.30)
ap.add_argument("--lam", type=float, default=0.15)
ap.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import isaaclab.terrains as terrain_gen  # noqa: E402
import nmc.locomotion.terrain_register  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from nmc.locomotion.terrain_students import load_student, save_student, _mlp  # noqa: E402
from t1_isaac_common import random_episode_lengths  # noqa: E402

DEV = "cuda:0"


class Critic(nn.Module):
    def __init__(self, d=240):
        super().__init__()
        self.mlp = _mlp(d, (512, 256, 128), 1)

    def forward(self, x):
        return self.mlp(x).squeeze(-1)


def main():
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = os.path.dirname(args.out)
    os.makedirs(out_dir, exist_ok=True)
    N, S = args.num_envs, args.steps

    # Build flat-terrain Go2 env (matching T1-Go2-Rough-Teacher-v0 obs/action/reward layout cleanly!)
    env_cfg = parse_env_cfg("T1-Go2-Rough-Teacher-v0", device=DEV, num_envs=N)
    env_cfg.seed = 4000 + args.seed
    # Flat plane for fast, focused ice & 3-legged gait discovery (preserves exact 187-pt height scan = 0!)
    env_cfg.scene.terrain.terrain_type = "plane"
    env_cfg.scene.terrain.terrain_generator = None
    env_cfg.curriculum.terrain_levels = None
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.45, 0.75)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (-0.15, 0.15)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)
    # Zero out stock Gaussian velocity rewards (which pay +15 for standing still at vx=0!)
    # We replace them with a clean strictly-positive forward-velocity reward below.
    env_cfg.rewards.track_ang_vel_z_exp.weight = 0.0
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 0.0
    env_cfg.rewards.base_height_l2.weight = -1.5
    if args.mode == "ice":
        env_cfg.events.physics_material.params["static_friction_range"] = (0.08, 0.22)
        env_cfg.events.physics_material.params["dynamic_friction_range"] = (0.06, 0.18)
        # Also lower plane material friction directly
        env_cfg.scene.terrain.physics_material.static_friction = 0.12
        env_cfg.scene.terrain.physics_material.dynamic_friction = 0.10
    else:
        # dead_rl: normal friction, relaxed height target slightly (0.26 m) so 3-legged tripod can balance!
        env_cfg.rewards.base_height_l2.params["target_height"] = 0.27
        env_cfg.rewards.base_height_l2.weight = -6.0

    env = gym.make("T1-Go2-Rough-Teacher-v0", cfg=env_cfg).unwrapped
    robot = env.scene["robot"]
    rl_ids = [i for i, n in enumerate(robot.joint_names) if n.startswith("RL_")]
    print(f"[i3v2] mode={args.mode} N={N} joints={robot.joint_names} rl_ids={rl_ids}", flush=True)

    # Apply permanent Rear-Left leg failure across all N parallel robots (50% completely dead 0.0, 50% 0.0-0.20!)
    rl_mask = None
    if args.mode == "dead_rl":
        g_rl = torch.where(
            torch.rand(N, device=DEV) < 0.55,
            torch.zeros(N, device=DEV),
            torch.rand(N, device=DEV) * 0.22,
        )
        for aname, act_obj in robot.actuators.items():
            # Find which indices inside this actuator correspond to RL_ joints
            if hasattr(act_obj, "joint_indices"):
                jidx = act_obj.joint_indices
                if isinstance(jidx, slice):
                    jlist = list(range(len(robot.joint_names)))[jidx]
                else:
                    jlist = [int(x) for x in jidx]
                local_rl = [k for k, ji in enumerate(jlist) if ji in rl_ids]
                if local_rl:
                    for attr in ("stiffness", "damping", "effort_limit", "effort_limit_sim"):
                        if hasattr(act_obj, attr) and getattr(act_obj, attr) is not None:
                            t = getattr(act_obj, attr)
                            if torch.is_tensor(t) and t.ndim == 2:
                                t[:, local_rl] = t[:, local_rl] * g_rl.unsqueeze(1)
                    print(f"[i3v2] scaled actuator '{aname}' local_rl={local_rl} by g_RL (55% 0.0, 45% 0..0.22)", flush=True)
        # Also write zeroed stiffness/damping/effort to sim buffers for RL joints so physics sees true dead leg!
        try:
            stiff = robot.data.joint_stiffness.clone()
            damp = robot.data.joint_damping.clone()
            stiff[:, rl_ids] *= g_rl.unsqueeze(1)
            damp[:, rl_ids] *= g_rl.unsqueeze(1)
            robot.write_joint_stiffness_to_sim(stiff)
            robot.write_joint_damping_to_sim(damp)
        except Exception as exc:
            print(f"[i3v2] note write_joint_stiffness_to_sim: {exc}", flush=True)
        rl_mask = torch.ones((N, 12), device=DEV)
        rl_mask[:, rl_ids] = g_rl.unsqueeze(1)

    student = load_student(args.init, DEV)
    student.eval()
    assert student.spiking
    critic = Critic().to(DEV)
    log_std = nn.Parameter(torch.full((12,), math.log(0.22), device=DEV))
    params = list(student.parameters()) + [log_std] + list(critic.parameters())
    opt = torch.optim.Adam(params, lr=1.0e-4)

    obs, _ = env.reset()
    random_episode_lengths(env)
    pol, cri = obs["policy"], obs["critic"]
    hist = student.new_hist(N, DEV)
    state = student.zero_state(N, DEV)
    first = torch.ones(N, dtype=torch.bool, device=DEV)
    ep_ret = torch.zeros(N, device=DEV)
    ep_len = torch.zeros(N, device=DEV)

    D = student.in_dim
    X = torch.zeros(S, N, D, device=DEV)
    C = torch.zeros(S, N, cri.shape[1], device=DEV)
    A = torch.zeros(S, N, 12, device=DEV)
    MU = torch.zeros(S, N, 12, device=DEV)
    LP = torch.zeros(S, N, device=DEV)
    V = torch.zeros(S, N, device=DEV)
    R = torch.zeros(S, N, device=DEV)
    DN = torch.zeros(S, N, device=DEV)

    logf = os.path.join(out_dir, f"log_{args.mode}.csv")
    best_ret = -1e9
    t_start = time.time()

    with open(logf, "w", newline="") as flog:
        wr = csv.writer(flog)
        wr.writerow(["iter", "ep_ret", "ep_len", "mean_vx", "falls", "timeouts", "act_rate", "sec"])
        for it in range(args.iters):
            t0 = time.time()
            std = log_std.exp().clamp(min=0.06)
            rets, lens = [], []
            n_fall = n_to = 0
            vx_sum = 0.0
            with torch.no_grad():
                for t in range(S):
                    hist = student.push_hist(hist, pol, first)
                    x = student.normalize(student.raw_feats(pol, hist))
                    mu, _, _, _ = student.step(x, student.zero_state(N, DEV))
                    a = mu + std * torch.randn_like(mu)
                    X[t], C[t], MU[t], A[t] = x, cri, mu, a
                    LP[t] = torch.distributions.Normal(mu, std).log_prob(a).sum(-1)
                    V[t] = critic(cri)
                    a_env = a * rl_mask if rl_mask is not None else a
                    obs_d, rew, term, trunc, _ = env.step(a_env)
                    # Clean strictly-positive forward-locomotion reward:
                    # Standing still (vx=0) earns only +0.05/s (+1.0/ep, >=0 -> no suicide trap!),
                    # Walking forward (vx=0.6 m/s) earns +4.0/s (+80.0/ep -> 80x better than parking!).
                    v_x = obs_d["policy"][:, 0]
                    v_y = obs_d["policy"][:, 1]
                    w_z = obs_d["policy"][:, 5]
                    cmd_x = obs_d["policy"][:, 9]
                    cmd_z = obs_d["policy"][:, 11]
                    vx_sum += float(v_x.mean())
                    r_walk = (
                        0.05
                        + 6.0 * torch.clamp(v_x, 0.0, 0.75)
                        - 0.8 * torch.abs(v_y)
                        - 0.4 * torch.abs(w_z - cmd_z)
                    )
                    rew = 0.02 * torch.clamp(r_walk, min=0.01) + torch.clamp(rew, max=0.0) * 0.25
                    rew = torch.clamp(rew, min=0.0005)
                    done = term | trunc
                    R[t] = rew + 0.99 * V[t] * trunc.float()
                    DN[t] = done.float()
                    ep_ret += rew
                    ep_len += 1
                    if done.any():
                        rets.append(ep_ret[done].clone()); lens.append(ep_len[done].clone())
                        n_fall += int((term & ~trunc).sum()); n_to += int(trunc.sum())
                        ep_ret[done] = 0; ep_len[done] = 0
                    pol, cri = obs_d["policy"], obs_d["critic"]
                    first = done
                last_v = critic(cri)

            # GAE
            with torch.no_grad():
                adv = torch.zeros(S, N, device=DEV)
                gae = torch.zeros(N, device=DEV)
                for t in reversed(range(S)):
                    nv = last_v if t == S - 1 else V[t + 1]
                    nt = 1.0 - DN[t]
                    gae = R[t] + 0.99 * nv * nt - V[t] + 0.99 * 0.95 * nt * gae
                    adv[t] = gae
                ret = adv + V
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            actor_on = it >= 15  # 15-iter critic warmup so S* walking gait isn't jolted by random critic!
            act_m = 0.0; nupd = 0
            for _ep in range(args.epochs):
                perm = torch.randperm(N, device=DEV)
                for idx in perm.split(N // args.minibatches):
                    B = len(idx)
                    mu_f, _, ac, en = student.step(X[:, idx].reshape(S * B, -1), student.zero_state(S * B, DEV))
                    mu = mu_f.reshape(S, B, -1)
                    stdn = log_std.exp().clamp(min=0.06)
                    dist = torch.distributions.Normal(mu, stdn)
                    lp = dist.log_prob(A[:, idx]).sum(-1)
                    ratio = torch.exp(lp - LP[:, idx])
                    a_ = adv[:, idx]
                    pg = -torch.min(ratio * a_, ratio.clamp(0.8, 1.2) * a_).mean()
                    v = critic(C[:, idx])
                    vl = ((v - ret[:, idx]) ** 2).mean()
                    loss = vl + (pg + args.lam * (ac + en) if actor_on else 0.0)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    act_m += float(ac.detach()); nupd += 1
            with torch.no_grad():
                log_std.clamp_(min=math.log(0.06), max=math.log(0.40))
            ep_r = float(torch.cat(rets).mean()) if rets else float("nan")
            ep_l = float(torch.cat(lens).mean()) if lens else float("nan")
            mean_vx = vx_sum / S
            wr.writerow([it, round(ep_r, 3), round(ep_l, 1), round(mean_vx, 3), n_fall, n_to, round(act_m / nupd, 4), round(time.time() - t0, 2)])
            flog.flush()
            if it % 15 == 0 or it == args.iters - 1:
                print(f"  [{args.mode}] it {it:3d}/{args.iters} ({time.time()-t_start:4.0f}s) | ep_ret={ep_r:6.2f} vx={mean_vx:.2f}m/s len={ep_l:5.1f} falls={n_fall:4d} to={n_to:4d} act={act_m/nupd:.3f}", flush=True)
            if actor_on and not math.isnan(ep_r) and ep_r > best_ret:
                best_ret = ep_r
                save_student(args.out, student)
    # Always save final if never improved
    if not os.path.exists(args.out):
        save_student(args.out, student)
    print(f"[i3v2] DONE {args.mode} -> best ep_ret={best_ret:.2f} saved {args.out}", flush=True)
    env.close()
    app.close()


if __name__ == "__main__":
    main()
