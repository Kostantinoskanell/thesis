"""T1-S teacher-guided RL (PLAN §8.3): PPO fine-tune of a distilled SPIKING actor on the Isaac Lab terrain curriculum,
with an asymmetric privileged critic (MLP, training only, never deployed) and an imitation term toward the teacher's
action on STUDENT-VISITED states (DAgger-style, TGRL-style balancing, Shenfeld et al. ICML 2023).

  loss = PPO-clip + c_v * clipped value loss - c_e * entropy + alpha_k * MSE(mu_student, a_teacher) + lam_k * firing

alpha_k modes (--imit):
  none     : alpha = 0 (plain PPO fine-tune, L7 style)
  anneal   : alpha_k = alpha0 * max(0, 1 - k / (anneal_frac * iters)) + alpha_end
  lagrange : TGRL-style balancing as a constrained problem, max J_R s.t. E[MSE(mu, a_T)] <= eps: dual ascent
             alpha <- clip(alpha + eta * (MSE_k - eps), 0, alpha_max) (teacher pressure rises when the student drifts
             beyond the budget, relaxes otherwise). TGRL's auxiliary reward-only policy is NOT trained (one 8 GB GPU);
             stated wherever results are reported.
firing: lam_k ramps from lam0 to lam1 over the first ramp_frac of iterations (LA / L9 practice), hidden + encoder.

Spiking actor = TerrainStudent (carried membrane state). Rollouts store the actor state at the chunk start; the update
replays each env's 24-step chunk from that state (truncated BPTT, masks at resets). Rollout and replay run the same
torch code on the same GPU; their mean-action parity is still checked on the actual rollout and diverged (step, env)
samples are dropped from the policy-gradient term (L9c lesson, debug-log 2026-12-03, tol 1e-3).
Critic: teacher's critic (240-512-256-128-1 ELU on the privileged critic obs) as warm start.
Resumable: ckpt.pt every --save-every iterations (actor, std, critic, optimiser, alpha, lr, iteration, terrain levels);
log.csv append-only.

  t1_wsl.sh t1s_tgrl.py --init .../p_dsnn_s0.pt --teacher .../teacher_final.pt --out-dir .../tgrl/run --iters 300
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
ap.add_argument("--init", required=True, help="distilled student checkpoint (save_student format)")
ap.add_argument("--teacher", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--iters", type=int, default=300)
ap.add_argument("--stop-at", type=int, default=0, help="stop after this many iterations (schedules use --iters)")
ap.add_argument("--num-envs", type=int, default=4096)
ap.add_argument("--steps", type=int, default=24)
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--minibatches", type=int, default=4)
ap.add_argument("--lr", type=float, default=5e-5)  # smoke: 3e-4 gave KL 3.5 on the first actor update
ap.add_argument("--lr-min", type=float, default=1e-6)
ap.add_argument("--lr-max", type=float, default=3e-4)
ap.add_argument("--desired-kl", type=float, default=0.01)
ap.add_argument("--lr-schedule", default="fixed", choices=["fixed", "adaptive"],
                help="fixed (default): the KL of a T=2 spiking actor is dominated by single-spike flips (a +-1e-5 "
                     "weight perturbation gives KL 0.06), so the KL-adaptive rule drives lr to its floor (debug-log "
                     "2026-12-14_t1s-tgrl-smoke-lr). KL is still logged.")
ap.add_argument("--clip", type=float, default=0.2)
ap.add_argument("--gamma", type=float, default=0.99)
ap.add_argument("--gae-lam", type=float, default=0.95)
ap.add_argument("--value-coef", type=float, default=1.0)
ap.add_argument("--entropy-coef", type=float, default=0.0)
ap.add_argument("--max-grad-norm", type=float, default=1.0)
ap.add_argument("--std0", type=float, default=0.25)
ap.add_argument("--std-min", type=float, default=0.05)
ap.add_argument("--imit", choices=("none", "anneal", "lagrange"), default="lagrange")
ap.add_argument("--alpha0", type=float, default=1.0)
ap.add_argument("--alpha-end", type=float, default=0.0)
ap.add_argument("--anneal-frac", type=float, default=0.8)
ap.add_argument("--imit-eps", type=float, default=0.05, help="lagrange: MSE budget (teacher action units)")
ap.add_argument("--alpha-lr", type=float, default=2.0, help="lagrange: dual step size per iteration")
ap.add_argument("--alpha-max", type=float, default=10.0)
ap.add_argument("--lam0", type=float, default=0.015)
ap.add_argument("--lam1", type=float, default=0.3)
ap.add_argument("--lam-ramp", type=float, default=0.3)
ap.add_argument("--pg-mask-tol", type=float, default=1e-3)
ap.add_argument("--critic-warmup", type=int, default=5, help="iterations with actor frozen (critic adapts first)")
ap.add_argument("--save-every", type=int, default=25)
ap.add_argument("--seed", type=int, default=0)
# ---- spiking RMA, ROA-style (PLAN 8.4)
ap.add_argument("--task", default="T1-Go2-Rough-Teacher-v0")
ap.add_argument("--qat", type=int, default=0, help="int<bits> fake-quant QAT of the deployed actor (0 = off); "
                                                   "saved actors have the quantised weights baked in")
ap.add_argument("--rma", default="", help="e.g. rma-snn-z16 / rma-gru-z16: wrap the init actor in RMAStudent")
ap.add_argument("--adapt-coef", type=float, default=1.0, help="adapter regression ||z_hat - sg(z)||^2")
ap.add_argument("--roa-lam", type=float, default=1.0, help="final ROA regulariser weight on ||z - sg(z_hat)||^2")
ap.add_argument("--roa-ramp", type=float, default=0.5, help="regulariser ramps 0 -> roa_lam over this run fraction")
ap.add_argument("--est-frac", type=float, default=0.5, help="final fraction of envs acting on z_hat (not z)")
ap.add_argument("--adapter-lr", type=float, default=1e-3,
                help="RMA: separate Adam group for the adapter + privileged encoder (supervised regression; PLAN 8.3e)")
ap.add_argument("--est-ramp", type=float, default=0.5, help="est fraction ramps 0 -> est_frac over this run fraction")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import nmc.locomotion.terrain_register  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from nmc.locomotion.terrain_students import load_student, load_teacher, save_student, _mlp  # noqa: E402
from t1_isaac_common import random_episode_lengths  # noqa: E402

DEV = "cuda:0"


def tensor_tree(fn, st):
    return {k: fn(v) for k, v in st.items()} if isinstance(st, dict) else fn(st)


class Critic(nn.Module):
    def __init__(self, d=240):
        super().__init__()
        self.mlp = _mlp(d, (512, 256, 128), 1)

    def forward(self, x):
        return self.mlp(x).squeeze(-1)


def main():
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    N, S = args.num_envs, args.steps
    env_cfg = parse_env_cfg(args.task, device=DEV, num_envs=N)
    env_cfg.seed = 2000 + args.seed
    env = gym.make(args.task, cfg=env_cfg).unwrapped
    teacher = load_teacher(args.teacher, DEV)
    student = load_student(args.init, DEV)
    rma = bool(args.rma)
    if rma and not student.arm.startswith("rma-"):
        from nmc.locomotion.terrain_rma import RMAStudent
        r = RMAStudent(f"{args.rma}:{student.arm}").to(DEV)
        r.init_from(student)
        student = r
        print(f"[t1s_tgrl] RMA actor {student.arm} initialised from {args.init} (z weights zero)", flush=True)
    student.eval()  # mode only matters for batch-norm variants: running stats frozen so rollout == replay
    assert student.spiking, "T1-S RL is for spiking actors only"
    critic = Critic().to(DEV)
    tsd = torch.load(args.teacher, map_location=DEV, weights_only=False)["critic_state_dict"]
    critic.mlp.load_state_dict({k[len("mlp."):]: v for k, v in tsd.items() if k.startswith("mlp.")})
    log_std = nn.Parameter(torch.full((12,), math.log(args.std0), device=DEV))
    if args.qat:
        from nmc.locomotion.terrain_qat import enable_qat, bake_qat
        print(f"[t1s_tgrl] QAT int{args.qat}: {enable_qat(student, args.qat)} weight matrices fake-quantised", flush=True)
    deploy = (lambda m: bake_qat(m)) if args.qat else (lambda m: m)
    params = list(student.parameters()) + [log_std] + list(critic.parameters())
    if rma:   # group 0 = base policy + std + critic at the RL lr; group 1 = adapter + privileged encoder
        side = list(student.adapter.parameters()) + list(student.encoder.parameters())
        sid = {id(p) for p in side}
        opt = torch.optim.Adam([{"params": [p for p in params if id(p) not in sid], "lr": args.lr},
                                {"params": side, "lr": args.adapter_lr}])
    else:
        opt = torch.optim.Adam(params, lr=args.lr)
    lr, alpha, start_it = args.lr, (args.alpha0 if args.imit != "none" else 0.0), 0
    terrain = env.scene.terrain
    ck = os.path.join(args.out_dir, "ckpt.pt")
    if os.path.exists(ck):
        b = torch.load(ck, map_location=DEV, weights_only=False)
        student.load_state_dict(b["student"]); critic.load_state_dict(b["critic"])
        with torch.no_grad():
            log_std.copy_(b["log_std"])
        opt.load_state_dict(b["opt"])
        lr, alpha, start_it = b["lr"], b["alpha"], b["iteration"]
        if args.lr_schedule == "fixed":   # fixed lr = the command-line value (allows a branch at another lr, PLAN 8.3d)
            lr = args.lr
            opt.param_groups[0]["lr"] = lr
        if b.get("terrain_levels") is not None and terrain.terrain_origins is not None:
            terrain.terrain_levels[:] = b["terrain_levels"].to(terrain.terrain_levels.device)
            terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        print(f"[t1s_tgrl] resumed at iteration {start_it} (terrain levels restored)", flush=True)
    if start_it >= args.iters:
        print("[t1s_tgrl] already finished", flush=True)
        return

    obs, _ = env.reset()
    random_episode_lengths(env)
    pol, cri = obs["policy"], obs["critic"]
    ext = obs["extrinsics"] if rma else None
    hist = student.new_hist(N, DEV)
    state = student.zero_state(N, DEV)
    first = torch.ones(N, dtype=torch.bool, device=DEV)
    ep_ret = torch.zeros(N, device=DEV)
    ep_len = torch.zeros(N, device=DEV)

    D = student.in_dim
    X = torch.zeros(S, N, D, device=DEV)
    C = torch.zeros(S, N, cri.shape[1], device=DEV)
    A = torch.zeros(S, N, 12, device=DEV)
    AT = torch.zeros(S, N, 12, device=DEV)
    MU = torch.zeros(S, N, 12, device=DEV)
    LP = torch.zeros(S, N, device=DEV)
    V = torch.zeros(S, N, device=DEV)
    R = torch.zeros(S, N, device=DEV)
    DN = torch.zeros(S, N, device=DEV)
    F = torch.zeros(S, N, device=DEV)
    E = torch.zeros(S, N, ext.shape[1], device=DEV) if rma else None
    EST = torch.zeros(N, dtype=torch.bool, device=DEV)

    logf = os.path.join(args.out_dir, "log.csv")
    new = not os.path.exists(logf)
    flog = open(logf, "a", newline="")
    wr = csv.writer(flog)
    if new:
        wr.writerow(["iter", "imit", "alpha", "lr", "lam", "std", "rew_step", "ep_ret", "ep_len", "eps", "falls",
                     "timeouts", "level", "imit_mse", "kl", "pg_loss", "v_loss", "act", "enc", "masked_frac",
                     "sec_iter", "sec_roll", "adapt_mse", "est_frac", "roa_lam"])

    def act_step(x, st, e, est):
        """-> mu, state, hidden act, enc act, (z_hat, z_priv) or None. RMA: envs with est=True act on z_hat."""
        if not rma:
            mu, st, ac, en = student.step(x, st)
            return mu, st, ac, en, None
        zp = student.encoder(e)
        zh, ast, _ = student.adapt(x, st)
        zz = torch.where(est.unsqueeze(1), zh.detach(), zp)
        bst, _ = student._split(st)
        mu, bst, ac, en = student.base.step(student.with_z(x, zz), bst)
        nst = {"b_" + k: v for k, v in bst.items()}
        nst.update({"a_" + k: v for k, v in ast.items()})
        return mu, nst, ac, en, (zh, zp)

    # stateless actor (no carried state, no adapter): replay all S steps as one flat batch (exact, ~S x faster)
    with torch.no_grad():
        _xt = torch.randn(4, student.in_dim, device=DEV)
        _s1 = tensor_tree(lambda v: torch.randn_like(v), student.zero_state(4, DEV))
        stateless = (not rma) and bool(torch.equal(student.step(_xt, _s1)[0],
                                                    student.step(_xt, student.zero_state(4, DEV))[0]))
    print(f"[t1s_tgrl] stateless actor: {stateless} (flat replay)", flush=True)

    split = rma and student.base_stateless()
    print(f"[t1s_tgrl] RMA split replay (adapter sequential, base flat): {split}", flush=True)

    def replay(idx, st0):
        if split:
            _, ast0 = student._split(tensor_tree(lambda v: v[idx], st0))
            return student.replay_split(X[:, idx], E[:, idx], EST[idx], F[:, idx], ast0)
        if stateless:
            B = len(idx)
            mu, _, ac, en = student.step(X[:, idx].reshape(S * B, -1), student.zero_state(S * B, DEV))
            z0 = X.new_zeros(())
            return mu.reshape(S, B, -1), ac, en, z0, z0
        st = tensor_tree(lambda v: v[idx], st0) if st0 is not None else None
        mus, acts, encs = [], 0.0, 0.0
        ad = rg = X.new_zeros(())
        for t in range(S):
            st = student.mask_state(st, 1.0 - F[t, idx])
            mu, st, ac, en, z = act_step(X[t, idx], st, E[t, idx] if rma else None, EST[idx])
            mus.append(mu)
            acts = acts + ac
            encs = encs + en
            if z is not None:
                zh, zp = z
                ad = ad + ((zh - zp.detach()) ** 2).mean()
                rg = rg + ((zp - zh.detach()) ** 2).mean()
        return torch.stack(mus), acts / S, encs / S, ad / S, rg / S

    for it in range(start_it, args.iters):
        t0 = time.time()
        frac = it / max(args.iters - 1, 1)
        lam = args.lam0 + (args.lam1 - args.lam0) * min(1.0, frac / max(args.lam_ramp, 1e-9))
        if args.imit == "anneal":
            alpha = args.alpha0 * max(0.0, 1.0 - frac / args.anneal_frac) + args.alpha_end
        est_frac = args.est_frac * min(1.0, frac / max(args.est_ramp, 1e-9)) if rma else 0.0
        roa_lam = args.roa_lam * min(1.0, frac / max(args.roa_ramp, 1e-9)) if rma else 0.0
        EST = torch.rand(N, device=DEV) < est_frac
        st0 = student.detach_state(state)
        std = log_std.exp().clamp(min=args.std_min)
        n_eps = n_fall = n_to = 0
        rets, lens = [], []
        # ---------------- rollout
        with torch.no_grad():
            for t in range(S):
                hist = student.push_hist(hist, pol, first)
                state = student.mask_state(state, (~first).float())
                x = student.normalize(student.raw_feats(pol, hist))
                mu, state, _, _, _ = act_step(x, state, ext, EST)
                if rma:
                    E[t] = ext
                a = mu + std * torch.randn_like(mu)
                X[t], C[t], MU[t], A[t], F[t] = x, cri, mu, a, first.float()
                AT[t] = teacher(pol)
                LP[t] = torch.distributions.Normal(mu, std).log_prob(a).sum(-1)
                V[t] = critic(cri)
                obs_d, rew, term, trunc, _ = env.step(a)
                done = term | trunc
                r = rew.clone()
                r = r + args.gamma * V[t] * trunc.float()   # bootstrap time-outs (rsl_rl practice)
                R[t], DN[t] = r, done.float()
                ep_ret += rew
                ep_len += 1
                if done.any():
                    rets.append(ep_ret[done].clone()); lens.append(ep_len[done].clone())
                    n_eps += int(done.sum()); n_fall += int((term & ~trunc).sum()); n_to += int(trunc.sum())
                    ep_ret[done] = 0; ep_len[done] = 0
                pol, cri = obs_d["policy"], obs_d["critic"]
                if rma:
                    ext = obs_d["extrinsics"]
                first = done
            last_v = critic(cri)
        t_roll = time.time() - t0
        # ---------------- GAE
        with torch.no_grad():
            adv = torch.zeros(S, N, device=DEV)
            gae = torch.zeros(N, device=DEV)
            for t in reversed(range(S)):
                nv = last_v if t == S - 1 else V[t + 1]
                nonterm = 1.0 - DN[t]
                delta = R[t] + args.gamma * nv * nonterm - V[t]
                gae = delta + args.gamma * args.gae_lam * nonterm * gae
                adv[t] = gae
            ret = adv + V
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        # ---------------- parity mask (replay vs rollout mean action, per env from first divergence on)
        with torch.no_grad():
            mask = torch.ones(S, N, device=DEV)
            for idx in torch.arange(N, device=DEV).split(N // args.minibatches):
                mu_r = replay(idx, st0)[0]
                div = ((mu_r - MU[:, idx]).abs().amax(-1) > args.pg_mask_tol).float()
                mask[:, idx] = 1.0 - (torch.cumsum(div, 0) > 0).float()
            masked_frac = float(1.0 - mask.mean())
        # ---------------- update
        kl_m = pg_m = v_m = im_m = act_m = enc_m = ad_m = 0.0
        nupd = 0
        actor_on = it >= start_it + args.critic_warmup if start_it == 0 else True
        for _ep in range(args.epochs):
            perm = torch.randperm(N, device=DEV)
            for idx in perm.split(N // args.minibatches):
                mu, ac, en, ad, rg = replay(idx, st0)
                stdn = log_std.exp().clamp(min=args.std_min)
                dist = torch.distributions.Normal(mu, stdn)
                lp = dist.log_prob(A[:, idx]).sum(-1)
                ratio = torch.exp(lp - LP[:, idx])
                m = mask[:, idx]
                a_ = adv[:, idx]
                s1 = ratio * a_
                s2 = ratio.clamp(1 - args.clip, 1 + args.clip) * a_
                pg = -(torch.min(s1, s2) * m).sum() / m.sum().clamp(min=1)
                v = critic(C[:, idx])
                vc = V[:, idx] + (v - V[:, idx]).clamp(-args.clip, args.clip)
                vl = torch.max((v - ret[:, idx]) ** 2, (vc - ret[:, idx]) ** 2).mean()
                ent = dist.entropy().sum(-1).mean()
                im = ((mu - AT[:, idx]) ** 2).mean()
                fire = ac + en
                loss = args.value_coef * vl
                if actor_on:
                    loss = loss + pg - args.entropy_coef * ent + alpha * im + lam * fire
                if rma:   # adapter regression from the start; ROA regulariser on the encoder ramps in
                    loss = loss + args.adapt_coef * ad + roa_lam * rg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, args.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    std_old = std
                    kl = (torch.log(stdn / std_old) + (std_old ** 2 + (MU[:, idx] - mu) ** 2) / (2 * stdn ** 2)
                          - 0.5).sum(-1).mean()
                if actor_on and args.lr_schedule == "adaptive" and args.desired_kl > 0:
                    if kl > 2 * args.desired_kl:
                        lr = max(args.lr_min, lr / 1.5)
                    elif kl < args.desired_kl / 2:
                        lr = min(args.lr_max, lr * 1.5)
                    opt.param_groups[0]["lr"] = lr
                kl_m += float(kl); pg_m += float(pg); v_m += float(vl); im_m += float(im)
                act_m += float(ac); enc_m += float(en); ad_m += float(ad); nupd += 1
        im_m /= nupd
        if args.imit == "lagrange" and actor_on:
            alpha = float(min(args.alpha_max, max(0.0, alpha + args.alpha_lr * (im_m - args.imit_eps))))
        with torch.no_grad():
            log_std.clamp_(min=math.log(args.std_min))
        sec = time.time() - t0
        ep_r = float(torch.cat(rets).mean()) if rets else float("nan")
        ep_l = float(torch.cat(lens).mean()) if lens else float("nan")
        lvl = float(terrain.terrain_levels.float().mean())
        wr.writerow([it, args.imit, round(alpha, 4), f"{lr:.2e}", round(lam, 4), round(float(log_std.exp().mean()), 4),
                     round(float(R.mean()), 4), round(ep_r, 3), round(ep_l, 1), n_eps, n_fall, n_to, round(lvl, 3),
                     round(im_m, 5), round(kl_m / nupd, 5), round(pg_m / nupd, 5), round(v_m / nupd, 5),
                     round(act_m / nupd, 4), round(enc_m / nupd, 4), round(masked_frac, 5), round(sec, 2),
                     round(t_roll, 2), round(ad_m / nupd, 5), round(est_frac, 3), round(roa_lam, 3)])
        flog.flush()
        if it % 5 == 0:
            print(f"[t1s_tgrl] it {it} {sec:.1f}s (roll {t_roll:.1f}) rew/step {float(R.mean()):.3f} ep_ret {ep_r:.2f} "
                  f"len {ep_l:.0f} falls {n_fall}/{n_eps} lvl {lvl:.2f} imit {im_m:.4f} alpha {alpha:.3f} "
                  f"kl {kl_m / nupd:.4f} lr {lr:.1e} act {act_m / nupd:.3f} masked {masked_frac:.4f}", flush=True)
        if (it + 1) % args.save_every == 0 or it + 1 == args.iters or (args.stop_at and it + 1 >= args.stop_at):
            torch.save({"student": student.state_dict(), "critic": critic.state_dict(), "log_std": log_std.detach(),
                        "opt": opt.state_dict(), "lr": lr, "alpha": alpha, "iteration": it + 1,
                        "terrain_levels": terrain.terrain_levels.detach().cpu()}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            save_student(os.path.join(args.out_dir, f"actor_it{it + 1}.pt"), deploy(student),
                         {"iteration": it + 1, "imit": args.imit, "seed": args.seed})
        if args.stop_at and it + 1 >= args.stop_at:
            break
    save_student(os.path.join(args.out_dir, "actor_final.pt"), deploy(student), {"iteration": it + 1, "imit": args.imit})
    print("[t1s_tgrl] DONE", flush=True)
    flog.close()
    env.close()


if __name__ == "__main__":
    main()
    app.close()
