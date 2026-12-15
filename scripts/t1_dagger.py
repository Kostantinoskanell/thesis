"""T1 DAgger distillation of the rough-terrain teacher into student arms, online in Isaac Lab
(T1-Go2-Rough-Teacher-v0: training terrains, terrain curriculum ON, stock observation noise).

Several arms train in ONE process on disjoint, equal slices of the vectorised env (--envs-per-arm each),
so they share the simulator cost. Every arm gets the same number of envs, samples, gradient steps, lr
schedule and beta schedule, so the comparison stays fair. Arms only differ in architecture, inputs and
firing penalty.

Per iteration and per arm: roll out L=32 steps with the mixture policy (per-env Bernoulli(beta) choice of
the teacher, resampled at each episode start); label every visited state with the teacher's deterministic
action; push the chunk (arm input, label, episode-start flags) into the arm's CPU ring buffer (aggregation).
Then do G gradient steps of truncated BPTT (sequence = one chunk column, burn-in 8, state zeroed at episode
starts) on random (chunk, env) sequences.
Loss = MSE + lam*hidden firing + enc_lam*encoder firing (spiking arms).
Recipe v2 ("attempt A", 2026-12-14; PLAN §7.1):
* G = 64 Adam steps of 128 windows per iteration, captured as CUDA graphs; no gradient clipping (as L9);
* beta = 1 for the first 15 % of iterations, then linear to 0 at 45 %;
* lam = 0.015 (L9 stage A) until 15 %, then linear to 0.3 (and enc_lam 0 -> 0.3) by 45 %.
Recipe v1 (6 steps x 1024, clip 1.0, beta 10 %/40 %, lam ramp over the first 15 %) under-trained the SNN arms.

Resumable: --out-dir/ckpt.pt (all arms: model, optimiser, iteration) every 25 iterations; log.csv is
append-only. On resume the replay buffers restart empty (documented deviation; obs normalisation is kept).
Outputs --out-dir/<arm>_s<seed>.pt (final students).

  t1_wsl.sh t1_dagger.py --arms p_snn,p_mlp,b_snn,b_mlp,b_gru --seed 0 --teacher /path/model.pt \
      --out-dir /mnt/c/.../assets/t1_terrain/students/s0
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
ap.add_argument("--arms", required=True, help="comma list of p_snn,p_mlp,b_snn,b_mlp,b_gru")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--teacher", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--iters", type=int, default=600)
ap.add_argument("--envs-per-arm", type=int, default=512)
ap.add_argument("--chunk", type=int, default=32)
ap.add_argument("--buffer", type=int, default=64, help="ring buffer size in chunks (per arm)")
ap.add_argument("--grad-steps", type=int, default=64)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--burn-in", type=int, default=8)
ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--lr-final", type=float, default=5e-5)
ap.add_argument("--lam", type=float, default=0.3, help="hidden firing penalty for spiking arms")
ap.add_argument("--enc-lam", type=float, default=0.3, help="encoder firing penalty for spiking arms")
ap.add_argument("--lam-hold", type=float, default=0.15, help="lam = 0.015 (L9 stage A) until this fraction")
ap.add_argument("--lam-full", type=float, default=0.45, help="lam ramps linearly to its final value by this fraction")
ap.add_argument("--beta-hold", type=float, default=0.15)
ap.add_argument("--beta-zero", type=float, default=0.45)
ap.add_argument("--no-graph", action="store_true", help="disable CUDA-graph training steps")
ap.add_argument("--smoke", action="store_true", help="stop after 6 iterations, write *_smoke.pt")
ap.add_argument("--allow-subset", action="store_true", help="resume a subset of the arms in ckpt.pt")
ap.add_argument("--stop-at", type=int, default=0, help="pilot: stop after this many iterations (schedules still use --iters)")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import nmc.locomotion.terrain_register  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from nmc.locomotion.terrain_students import TerrainStudent, load_teacher, save_student  # noqa: E402
from t1_isaac_common import random_episode_lengths  # noqa: E402

DEV = "cuda:0"


def beta_at(it, n):
    f = it / max(n, 1)
    if f < args.beta_hold:
        return 1.0
    if f >= args.beta_zero:
        return 0.0
    return 1.0 - (f - args.beta_hold) / (args.beta_zero - args.beta_hold)


class Arm:
    def __init__(self, name, k, n):
        self.name = name
        self.sl = slice(k * n, (k + 1) * n)
        self.n = n
        self.spiking = name.split("+")[0].endswith("snn")  # variants: p_snn+T4 etc.
        self.lam = args.lam if self.spiking else 0.0
        self.enc_lam = args.enc_lam if self.spiking else 0.0
        self.student = TerrainStudent(name).to(DEV)
        self.opt = torch.optim.Adam(self.student.parameters(), lr=args.lr)
        D, L = self.student.in_dim, args.chunk
        self.D = D
        self.buf_x = torch.zeros(args.buffer, L, n, D, dtype=torch.float16, pin_memory=True)
        self.buf_y = torch.zeros(args.buffer, L, n, 12, dtype=torch.float16, pin_memory=True)
        self.buf_f = torch.zeros(args.buffer, L, n, dtype=torch.bool, pin_memory=True)
        self.n_chunks = self.head = 0
        self.hist = self.student.new_hist(n, DEV)
        self.state = self.student.zero_state(n, DEV)
        self.use_t = torch.ones(n, dtype=torch.bool, device=DEV)
        self.cx = self.cy = self.cf = None
        self.stats = [0, 0, 0, 0]

    def begin_chunk(self):
        L = args.chunk
        self.cx = torch.zeros(L, self.n, self.D, device=DEV)
        self.cy = torch.zeros(L, self.n, 12, device=DEV)
        self.cf = torch.zeros(L, self.n, dtype=torch.bool, device=DEV)
        self.stats = [0, 0, 0, 0]

    def act(self, t, obs, a_t, first, beta):
        s = self.student
        if first.any():
            self.use_t = torch.where(first, torch.rand(self.n, device=DEV) < beta, self.use_t)
        self.hist = s.push_hist(self.hist, obs, first)
        self.state = s.mask_state(self.state, (~first).float())
        x = s.raw_feats(obs, self.hist)
        self.cx[t], self.cy[t], self.cf[t] = x, a_t, first
        if s.norm_fitted > 0:
            s.eval()  # rollout: batch-norm variants (T1-S) use running stats; no-op for the other arms
            a_s, self.state, _, _ = s.step(s.normalize(x), self.state)
            s.train()
            return torch.where(self.use_t.unsqueeze(1), a_t, a_s)
        return a_t

    def count(self, term, done):
        u = self.use_t
        self.stats[0] += int((term & ~u).sum()); self.stats[1] += int((done & ~u).sum())
        self.stats[2] += int((term & u).sum()); self.stats[3] += int((done & u).sum())

    def end_chunk(self):
        self.buf_x[self.head].copy_(self.cx.half().cpu())
        self.buf_y[self.head].copy_(self.cy.half().cpu())
        self.buf_f[self.head].copy_(self.cf.cpu())
        self.head = (self.head + 1) % args.buffer
        self.n_chunks = min(self.n_chunks + 1, args.buffer)
        if self.student.norm_fitted == 0 and self.n_chunks >= 3:
            xs = self.buf_x[: self.n_chunks].float().reshape(-1, self.D)
            idx = torch.randperm(xs.shape[0])[:200000]
            self.student.fit_norm(xs[idx].to(DEV))
            print(f"[t1_dagger] {self.name}: fitted obs normalisation on {len(idx)} teacher-driven states", flush=True)

    def _build_graph(self):
        """Capture one full training step (BPTT over a window + Adam) as a CUDA graph (as in L9's
        l9_distill.py): SNN steps are kernel-launch bound (~240 ms eager vs ~26 ms graphed at batch 128).
        lr / lam / enc_lam live in device tensors so the schedules can change without re-capture."""
        s, B, L, D = self.student, args.batch, args.chunk, self.D
        self.sX = torch.zeros(B, L, D, device=DEV)
        self.sY = torch.zeros(B, L, 12, device=DEV)
        self.sF = torch.zeros(B, L, device=DEV)
        self.t_lam = torch.zeros((), device=DEV)
        self.t_enc = torch.zeros((), device=DEV)
        self.t_lr = torch.tensor(args.lr, device=DEV)
        opt_state = self.opt.state_dict()
        self.opt = torch.optim.Adam(s.parameters(), lr=self.t_lr, capturable=True)
        if opt_state["state"]:
            self.opt.load_state_dict(opt_state)
            for g in self.opt.param_groups:
                g["lr"] = self.t_lr
                g["capturable"] = True
            for st in self.opt.state.values():
                for k, v in st.items():
                    if torch.is_tensor(v):
                        st[k] = v.to(DEV)

        def step():
            Xn = s.normalize(self.sX)
            st = s.zero_state(B, DEV)
            mse = act = enc = 0.0
            for t in range(L):
                st = s.mask_state(st, 1.0 - self.sF[:, t])
                a, st, ac, ea = s.step(Xn[:, t], st)
                if t >= args.burn_in:
                    mse = mse + ((a - self.sY[:, t]) ** 2).mean()
                    act = act + ac
                    enc = enc + ea
            n = L - args.burn_in
            mse, act, enc = mse / n, act / n, enc / n
            loss = mse + self.t_lam * act + self.t_enc * enc
            loss.backward()
            self.opt.step()
            z = torch.zeros((), device=DEV)
            f = lambda v: v.detach() if torch.is_tensor(v) else z
            return torch.stack([loss.detach(), mse.detach(), f(act), f(enc)])

        snap = {k: v.clone() for k, v in s.state_dict().items()}
        osnap = {id(p): {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
                 for p, st in self.opt.state.items()}
        self.sX.normal_(); self.sY.normal_()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self.opt.zero_grad(set_to_none=True)
                step()
        torch.cuda.current_stream().wait_stream(side)
        # set_to_none=True: the captured backward then WRITES fresh grads each replay (with zeroed-but-existing
        # grads it would accumulate across replays -- caught in the v2 smoke: MLP MSE rose 1.6 -> 2.4)
        self.graph = torch.cuda.CUDAGraph()
        self.opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph):
            self.g_out = step()
        # undo the warm-up updates (weights and optimiser moments)
        with torch.no_grad():
            for k, v in s.state_dict().items():
                v.copy_(snap[k])
            for p, st in self.opt.state.items():
                old = osnap.get(id(p))
                for k, v in st.items():
                    if torch.is_tensor(v):
                        if old is not None and torch.is_tensor(old.get(k)):
                            v.copy_(old[k])
                        else:
                            v.zero_()

    def learn(self, it):
        s, L = self.student, args.chunk
        f = it / max(args.iters - 1, 1)
        lr = args.lr_final + 0.5 * (args.lr - args.lr_final) * (1 + math.cos(math.pi * f))
        if f <= args.lam_hold:
            ramp = 0.0
        else:
            ramp = min(1.0, (f - args.lam_hold) / max(args.lam_full - args.lam_hold, 1e-9))
        lam_t = (0.015 + (self.lam - 0.015) * ramp) if self.lam > 0 else 0.0
        enc_t = self.enc_lam * ramp
        losses = []
        if s.norm_fitted > 0 and self.n_chunks >= 3:
            use_graph = not args.no_graph
            if use_graph and getattr(self, "graph", None) is None:
                self._build_graph()
            if use_graph:
                self.t_lr.fill_(lr); self.t_lam.fill_(lam_t); self.t_enc.fill_(enc_t)
            else:
                for g in self.opt.param_groups:
                    g["lr"] = lr
            acc = torch.zeros(4, device=DEV)
            for _ in range(args.grad_steps):
                ci = torch.randint(0, self.n_chunks, (args.batch,))
                ei = torch.randint(0, self.n, (args.batch,))
                X = self.buf_x[ci, :, ei]
                Y = self.buf_y[ci, :, ei]
                F = self.buf_f[ci, :, ei]
                if use_graph:
                    self.sX.copy_(X, non_blocking=False); self.sY.copy_(Y); self.sF.copy_(F)
                    self.graph.replay()
                    acc += self.g_out
                else:
                    X, Y, F = X.to(DEV).float(), Y.to(DEV).float(), F.to(DEV).float()
                    Xn = s.normalize(X)
                    st = s.zero_state(args.batch, DEV)
                    mse = act = enc = 0.0
                    n = 0
                    for t in range(L):
                        st = s.mask_state(st, 1.0 - F[:, t])
                        a, st, ac, ea = s.step(Xn[:, t], st)
                        if t >= args.burn_in:
                            mse = mse + ((a - Y[:, t]) ** 2).mean(); act = act + ac; enc = enc + ea; n += 1
                    mse, act, enc = mse / n, act / n, enc / n
                    loss = mse + lam_t * act + enc_t * enc
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    self.opt.step()
                    acc += torch.tensor([float(loss), float(mse), float(act), float(enc)], device=DEV)
            losses = (acc / args.grad_steps).tolist()
        lm = losses if losses else [float("nan")] * 4
        return lr, lam_t, lm


def main():
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    names = args.arms.split(",")
    n = args.envs_per_arm
    N = n * len(names)
    env_cfg = parse_env_cfg("T1-Go2-Rough-Teacher-v0", device=DEV, num_envs=N)
    env_cfg.seed = 1000 + args.seed
    env = gym.make("T1-Go2-Rough-Teacher-v0", cfg=env_cfg).unwrapped
    teacher = load_teacher(args.teacher, DEV)
    arms = [Arm(nm, k, n) for k, nm in enumerate(names)]
    start_it = 0
    ck = os.path.join(args.out_dir, "ckpt.pt")
    if os.path.exists(ck):
        blob = torch.load(ck, map_location=DEV, weights_only=False)
        if args.allow_subset:  # stop rule (PLAN 7.2): scrapped SNN arms are dropped mid-run; the kept arms keep their
            assert set(names) <= set(blob["arms"]), (blob["arms"], names)  # weights / optimiser / budget
        else:
            assert blob["arms"] == names, (blob["arms"], names)
        for a in arms:
            a.student.load_state_dict(blob["state_dict"][a.name])
            a.opt.load_state_dict(blob["opt"][a.name])
        start_it = blob["iteration"]
        print(f"[t1_dagger] resumed {names} s{args.seed} at iteration {start_it} (replay buffers restart empty)",
              flush=True)
    if start_it >= args.iters:
        print("[t1_dagger] already finished", flush=True)
        return

    obs, _ = env.reset()
    obs = obs["policy"]
    random_episode_lengths(env)
    first = torch.ones(N, dtype=torch.bool, device=DEV)
    levels = env.scene.terrain.terrain_levels

    logf = os.path.join(args.out_dir, "log.csv")
    new = not os.path.exists(logf)
    flog = open(logf, "a", newline="")
    wr = csv.writer(flog)
    if new:
        wr.writerow(["iter", "arm", "beta", "lr", "lam", "loss", "mse", "act", "enc_act", "level", "falls_student",
                     "eps_student", "falls_teacher", "eps_teacher", "sec_iter"])
    for it in range(start_it, args.iters):
        t0 = time.time()
        beta = beta_at(it, args.iters)
        for a in arms:
            a.begin_chunk()
        with torch.no_grad():
            for t in range(args.chunk):
                a_t = teacher(obs)
                act = torch.empty_like(a_t)
                for a in arms:
                    act[a.sl] = a.act(t, obs[a.sl], a_t[a.sl], first[a.sl], beta)
                obs_d, _, term, trunc, _ = env.step(act)
                obs = obs_d["policy"]
                done = term | trunc
                for a in arms:
                    a.count(term[a.sl], done[a.sl])
                first = done
        t_roll = time.time() - t0
        rows = []
        for a in arms:
            a.end_chunk()
            lr, lam_t, lm = a.learn(it)
            lvl = float(levels[a.sl].float().mean())
            rows.append((a, lr, lam_t, lm, lvl))
        sec = time.time() - t0
        for a, lr, lam_t, lm, lvl in rows:
            wr.writerow([it, a.name, round(beta, 3), f"{lr:.2e}", round(lam_t, 4),
                         *[round(float(v), 5) for v in lm], round(lvl, 3), *a.stats, round(sec, 2)])
        flog.flush()
        if it % 10 == 0 or args.smoke:
            msg = " | ".join(f"{a.name} mse {lm[1]:.4f} act {lm[2]:.3f} lvl {lvl:.2f} sf {a.stats[0]}/{a.stats[1]}"
                             for a, lr, lam_t, lm, lvl in rows)
            print(f"[t1_dagger] s{args.seed} it {it} beta {beta:.2f} {sec:.1f}s (rollout {t_roll:.1f}s) :: {msg}",
                  flush=True)
        if (it + 1) % 25 == 0 or it + 1 == args.iters:
            torch.save({"state_dict": {a.name: a.student.state_dict() for a in arms},
                        "opt": {a.name: a.opt.state_dict() for a in arms}, "iteration": it + 1, "arms": names},
                       ck + ".tmp")
            os.replace(ck + ".tmp", ck)
        if args.smoke and it >= start_it + 5:
            break
        if args.stop_at and it + 1 >= args.stop_at:
            break
    for a in arms:
        fn = f"{a.name}_s{args.seed}" + ("_smoke" if args.smoke else "") + ".pt"
        save_student(os.path.join(args.out_dir, fn), a.student,
                     {"iters": args.iters, "seed": args.seed, "teacher": args.teacher, "lam": a.lam,
                      "enc_lam": a.enc_lam, "envs_per_arm": n})
    print("[t1_dagger] DONE", flush=True)
    flog.close()
    env.close()


if __name__ == "__main__":
    main()
    app.close()
