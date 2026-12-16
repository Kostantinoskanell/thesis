"""I9 arm (c): train the readout-only carry of S_star (scripts/i9_carry.py) by on-policy DAgger (beta = 0).

The carry student acts in S_star's training env (T1-Go2-Rough-Teacher-v0: training terrains + curriculum, stock
observation noise, random commands with heading control, as S_star's DAgger); every visited state is labelled with the
MLP teacher's deterministic action on the same policy observation (as scripts/t1_dagger.py). The spiking body is frozen,
so per step only the h3 spike patterns of the T = 2 ticks (2 x 256 bits), the label, the reset flag and the carried
membrane at the chunk start are stored. Training = truncated BPTT of the 12-unit readout recurrence over each 32-step
chunk (membrane reset at episode starts), MSE to the teacher labels. Trainable: alpha (12, init 0), W_o, b_o, d_o.
`--no-alpha` = control c0: alpha frozen at 0 (readout refit only; no carry).

Per iteration: 32 env steps x N envs into a GPU ring buffer of `--buffer` chunks, then G Adam steps on random
(chunk, env-batch) blocks. lr cosine (alpha group lr_a, readout group lr_r) to 10 %. The FINAL iteration is the arm
(no selection). Resumable (ckpt.pt every 10 iterations; log.csv append-only).

  t1_wsl.sh i9_carry_train.py --base .../S_star_g1none_it150.pt --out-dir .../i9/carry --iters 100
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
ap.add_argument("--base", required=True)
ap.add_argument("--teacher", default="/mnt/c/Users/hapos/Desktop/thesis/assets/t1_terrain/teacher/teacher_final.pt")
ap.add_argument("--out-dir", required=True)
ap.add_argument("--iters", type=int, default=100)
ap.add_argument("--num-envs", type=int, default=1024)
ap.add_argument("--chunk", type=int, default=32)
ap.add_argument("--buffer", type=int, default=4)
ap.add_argument("--grad-steps", type=int, default=32)
ap.add_argument("--env-batch", type=int, default=512)
ap.add_argument("--lr-a", type=float, default=3e-3)
ap.add_argument("--lr-r", type=float, default=3e-4)
ap.add_argument("--no-alpha", action="store_true")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--task", default="T1-Go2-Rough-Teacher-v0")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import nmc.locomotion.terrain_register  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from nmc.locomotion.terrain_students import load_teacher  # noqa: E402
from i9_carry import CarryStudent  # noqa: E402
from t1_isaac_common import random_episode_lengths  # noqa: E402

DEV = "cuda:0"


def save(path, m, it):
    torch.save({"state_dict": m.state_dict(), "base_path": args.base, "iters": it, "no_alpha": args.no_alpha,
                "alpha": m.alpha.detach().cpu().tolist()}, path)


def main():
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    N, L, K = args.num_envs, args.chunk, args.buffer
    env_cfg = parse_env_cfg(args.task, device=DEV, num_envs=N)
    env_cfg.seed = 7400 + args.seed
    env = gym.make(args.task, cfg=env_cfg).unwrapped
    teacher = load_teacher(args.teacher, DEV)
    m = CarryStudent(args.base, DEV)
    if args.no_alpha:
        m.alpha_raw.requires_grad_(False)
    groups = [{"params": list(m.out.parameters()) + [m.p_do], "lr": args.lr_r, "base": args.lr_r}]
    if not args.no_alpha:
        groups.append({"params": [m.alpha_raw], "lr": args.lr_a, "base": args.lr_a})
    opt = torch.optim.Adam(groups)
    it0 = 0
    ck = os.path.join(args.out_dir, "ckpt.pt")
    if os.path.exists(ck):
        blob = torch.load(ck, map_location=DEV, weights_only=False)
        m.load_state_dict(blob["model"]); opt.load_state_dict(blob["opt"]); it0 = blob["it"]
        print(f"[i9_carry] resumed at iteration {it0}", flush=True)
    T = m.base.net.T
    spk_buf = torch.zeros(K, L, T, N, 256, dtype=torch.bool, device=DEV)
    lab_buf = torch.zeros(K, L, N, 12, device=DEV)
    rst_buf = torch.zeros(K, L, N, dtype=torch.bool, device=DEV)
    u0_buf = torch.zeros(K, N, 12, device=DEV)
    fill = 0
    logf = os.path.join(args.out_dir, "log.csv")
    new = not os.path.exists(logf)
    fl = open(logf, "a", newline="")
    wl = csv.writer(fl)
    if new:
        wl.writerow(["it", "lr_r", "mse_onpolicy", "mse_train", "alpha_mean", "alpha_min", "alpha_max",
                     "falls_per_1k_steps", "rew_step", "terrain_level", "sec"])
    obs, _ = env.reset()
    random_episode_lengths(env)
    obs = obs["policy"]
    u = torch.zeros(N, 12, device=DEV)
    pending = torch.ones(N, dtype=torch.bool, device=DEV)
    for it in range(it0, args.iters):
        t0 = time.time()
        fr = 0.1 + 0.45 * (1 + math.cos(math.pi * it / max(1, args.iters - 1)))
        for g in opt.param_groups:
            g["lr"] = g["base"] * fr
        slot = it % K
        mse_on, n_fall, rew = 0.0, 0, 0.0
        with torch.no_grad():
            u = torch.where(pending.unsqueeze(1), torch.zeros_like(u), u)
            u0_buf[slot] = u
            for t in range(L):
                rst_buf[slot, t] = pending
                u = torch.where(pending.unsqueeze(1), torch.zeros_like(u), u)
                pending = torch.zeros_like(pending)
                spk, _ = m.body_spikes(m.normalize(obs))
                u = m.readout(spk, u)
                a_t = teacher(obs)
                spk_buf[slot, t] = spk.bool()
                lab_buf[slot, t] = a_t
                mse_on += float(((u - a_t) ** 2).mean())
                obs_d, r, term, trunc, _ = env.step(u)
                obs = obs_d["policy"]
                pending = term | trunc
                n_fall += int(term.sum()); rew += float(r.mean())
        fill = min(K, fill + 1)
        mse_tr = 0.0
        for _g in range(args.grad_steps):
            k = int(torch.randint(0, fill, (1,)))
            idx = torch.randperm(N, device=DEV)[: args.env_batch]
            uu = u0_buf[k, idx]
            loss = 0.0
            for t in range(L):
                uu = torch.where(rst_buf[k, t, idx].unsqueeze(1), torch.zeros_like(uu), uu)
                uu = m.readout(spk_buf[k, t][:, idx].float(), uu)
                loss = loss + ((uu - lab_buf[k, t, idx]) ** 2).mean()
            loss = loss / L
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            mse_tr += loss.item()
        al = m.alpha.detach()
        lvl = float(env.scene.terrain.terrain_levels.float().mean())
        wl.writerow([it, f"{args.lr_r * fr:.3e}", f"{mse_on / L:.5f}", f"{mse_tr / args.grad_steps:.5f}",
                     f"{al.mean():.4f}", f"{al.min():.4f}", f"{al.max():.4f}", f"{1000 * n_fall / (L * N):.3f}",
                     f"{rew / L:.4f}", f"{lvl:.2f}", f"{time.time() - t0:.1f}"])
        fl.flush()
        if it % 5 == 0 or it == args.iters - 1:
            print(f"[i9_carry] it {it} mse_on {mse_on / L:.5f} mse_tr {mse_tr / args.grad_steps:.5f} alpha "
                  f"{[round(float(x), 3) for x in al]} falls/1k {1000 * n_fall / (L * N):.2f} lvl {lvl:.2f} "
                  f"{time.time() - t0:.1f}s", flush=True)
        if (it + 1) % 10 == 0 or it == args.iters - 1:
            torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "it": it + 1}, ck)
    save(os.path.join(args.out_dir, "carry_final.pt"), m, args.iters)
    print("[i9_carry] DONE", flush=True)
    fl.close()
    env.close()


if __name__ == "__main__":
    main()
    app.close()
