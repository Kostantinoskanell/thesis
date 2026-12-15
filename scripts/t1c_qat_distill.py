"""T1C C3: quantisation-aware self-distillation of S_star into an int8-weight copy of itself (DAgger-style, on-policy).

Student = S_star with per-row int8 fake-quant on every weight matrix (nmc.locomotion.terrain_qat.enable_qat, STE).
Label   = the FLOAT S_star's deterministic action on the same (normalised) observation. S_star has no carried state
          (`nc`), so every control step is an independent (input, label) pair; no BPTT is needed.
Rollout = the QAT student itself acts (beta = 0: on-policy DAgger), so the buffer holds the states the quantised
          walker actually visits, including its own drift.
Env     = T1-Go2-Rough-Teacher-v0 (training terrains + curriculum, stock observation noise, random velocity commands),
          the env S_star was distilled and fine-tuned on.
Loss    = MSE(a_student, a_float_S_star). No firing penalty (hidden or encoder; the encoder penalty killed the scan
          encoder in S1 and degraded S3, debug-log 2026-12-14_t1s-rl-degrades-stairs.md). Leak / threshold parameters
          stay trainable; normalisation is frozen.
Per iteration: 32 env steps x N envs into a GPU ring buffer, then G Adam steps of B samples (buffer 8 chunks); lr cosine
lr0 -> lr1 (1e-5 -> 1e-6; run 1 at 1e-4 -> 1e-5 diverged, PLAN amendment A1). Resumable (ckpt.pt every 25 iterations; log.csv append-only). Output: qat_final.pt (QAT baked: the
weights ARE the int8 grid), plus qat_it<k>.pt snapshots every 50 iterations (not used for selection: the final
iteration is the pre-declared arm).

  t1_wsl.sh t1c_qat_distill.py --init .../S_star_g1none_it150.pt --out-dir .../t1c/qat --iters 150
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
ap.add_argument("--init", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--iters", type=int, default=150)
ap.add_argument("--num-envs", type=int, default=2048)
ap.add_argument("--chunk", type=int, default=32)
ap.add_argument("--buffer", type=int, default=8)
ap.add_argument("--grad-steps", type=int, default=64)
ap.add_argument("--batch", type=int, default=4096)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--lr-final", type=float, default=1e-6)
ap.add_argument("--bits", type=int, default=8)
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
from torch.nn.utils import parametrize  # noqa: E402

from nmc.locomotion.terrain_qat import enable_qat  # noqa: E402
from nmc.locomotion.terrain_students import load_student, save_student  # noqa: E402
from t1_isaac_common import random_episode_lengths  # noqa: E402

DEV = "cuda:0"


def baked(student):
    """QAT student -> plain student with the int8-grid weights. NOT terrain_qat.bake_qat: its deepcopy shares the
    dynamically created Parametrized* class with the live student, and remove_parametrizations on the copy deletes the
    class's `weight` property, so the live student crashes at its next forward (run 1, debug-log
    2026-12-15_t1c-qat-run1.md)."""
    fresh = load_student(args.init, DEV)
    sd = fresh.state_dict()
    for k, v in student.state_dict().items():
        if ".parametrizations.weight.original" not in k:
            sd[k] = v
    fresh.load_state_dict(sd)
    with torch.no_grad():
        for name, mod in student.named_modules():
            if parametrize.is_parametrized(mod, "weight"):
                fresh.get_submodule(name).weight.copy_(mod.weight.detach())
    return fresh


def main():
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    N, L = args.num_envs, args.chunk
    env_cfg = parse_env_cfg(args.task, device=DEV, num_envs=N)
    env_cfg.seed = 7300 + args.seed
    env = gym.make(args.task, cfg=env_cfg).unwrapped
    target = load_student(args.init, DEV)
    for p in target.parameters():
        p.requires_grad_(False)
    student = load_student(args.init, DEV)
    nq = enable_qat(student, args.bits)
    student.obs_mean.requires_grad_(False)
    opt = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=args.lr)
    it0 = 0
    ck = os.path.join(args.out_dir, "ckpt.pt")
    if os.path.exists(ck):
        blob = torch.load(ck, map_location=DEV, weights_only=False)
        student.load_state_dict(blob["student"])
        opt.load_state_dict(blob["opt"])
        it0 = blob["it"]
        print(f"[t1c_qat] resumed at iteration {it0}", flush=True)
    print(f"[t1c_qat] int{args.bits} fake-quant on {nq} weight matrices; N={N}", flush=True)
    D = target.in_dim
    cap = args.buffer * L * N
    bx = torch.zeros(cap, D, device=DEV)
    by = torch.zeros(cap, 12, device=DEV)
    fill, ptr = 0, 0
    logf = os.path.join(args.out_dir, "log.csv")
    new = not os.path.exists(logf)
    fl = open(logf, "a", newline="")
    wl = csv.writer(fl)
    if new:
        wl.writerow(["it", "lr", "mse_onpolicy", "mse_train", "enc_rate", "hid_rate", "falls_per_1k_steps", "rew_step",
                     "terrain_level", "sec"])
    obs, _ = env.reset()
    random_episode_lengths(env)
    obs = obs["policy"]
    for it in range(it0, args.iters):
        t0 = time.time()
        lr = args.lr_final + 0.5 * (args.lr - args.lr_final) * (1 + math.cos(math.pi * it / max(1, args.iters - 1)))
        for g in opt.param_groups:
            g["lr"] = lr
        mse_on, n_fall, rew, enc_r, hid_r = 0.0, 0, 0.0, 0.0, 0.0
        with torch.no_grad():
            for _t in range(L):
                xn = target.normalize(obs)
                a_s, _, act, enc = student.step(xn, None)
                a_t = target.step(xn, None)[0]
                mse_on += float(((a_s - a_t) ** 2).mean())
                enc_r += float(enc); hid_r += float(act)
                bx[ptr:ptr + N] = xn
                by[ptr:ptr + N] = a_t
                ptr = (ptr + N) % cap
                fill = min(cap, fill + N)
                obs_d, r, term, trunc, _ = env.step(a_s)
                obs = obs_d["policy"]
                n_fall += int(term.sum())
                rew += float(r.mean())
        mse_tr = 0.0
        for _g in range(args.grad_steps):
            idx = torch.randint(0, fill, (args.batch,), device=DEV)
            a = student.step(bx[idx], None)[0]
            loss = ((a - by[idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            mse_tr += loss.item()
        lvl = float(env.scene.terrain.terrain_levels.float().mean())
        wl.writerow([it, f"{lr:.3e}", f"{mse_on / L:.5f}", f"{mse_tr / args.grad_steps:.5f}", f"{enc_r / L:.4f}",
                     f"{hid_r / L:.4f}", f"{1000 * n_fall / (L * N):.3f}", f"{rew / L:.4f}", f"{lvl:.2f}",
                     f"{time.time() - t0:.1f}"])
        fl.flush()
        if it % 10 == 0 or it == args.iters - 1:
            print(f"[t1c_qat] it {it} lr {lr:.2e} mse_on {mse_on / L:.5f} mse_tr {mse_tr / args.grad_steps:.5f} "
                  f"enc {enc_r / L:.3f} hid {hid_r / L:.3f} falls/1k {1000 * n_fall / (L * N):.2f} lvl {lvl:.2f} "
                  f"{time.time() - t0:.1f}s", flush=True)
        if (it + 1) % 25 == 0 or it == args.iters - 1:
            torch.save({"student": student.state_dict(), "opt": opt.state_dict(), "it": it + 1}, ck)
        if (it + 1) % 50 == 0:
            save_student(os.path.join(args.out_dir, f"qat_it{it + 1}.pt"), baked(student), {"qat_bits": args.bits})
    save_student(os.path.join(args.out_dir, "qat_final.pt"), baked(student),
                 {"qat_bits": args.bits, "iters": args.iters, "init": args.init})
    print("[t1c_qat] DONE", flush=True)
    fl.close()
    env.close()


if __name__ == "__main__":
    main()
    app.close()
