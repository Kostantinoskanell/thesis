"""I3 stage 1 (c4, cheap form): PPO fine-tune of the spiking walker WITH the fault present (privileged: the network
is re-trained for exactly this fault). Upper-bound style check of "can this body walk with this leg at all".

Adapted copy of scripts/l9_ppo.py (that file is not edited): same actor (PopSAN, carried state, Gaussian exploration
with a learned log-std), asymmetric privileged critic, PPO clip + value + decaying BC to the (fault-unaware) MLP
teacher, Playground joystick reward terms. Differences:
  * the batch runs with a fixed weak/dead leg (Go2Batch + mujoco_walker.Shift: kp, kd, torque limit x g);
  * an extra trunk-height term (anti-crouch, L4 lesson): -h_w * max(0, 0.25 - h) per step;
  * CPU only, torch.set_num_threads(1); checkpoint every --ckpt iterations and resume from it
    (the env batch is re-drawn on resume, so a resumed run is not bit-identical to an uninterrupted one);
  * collection seeds 21_000_000 + seed (disjoint from every evaluation seed).
Run: python scripts/i3_ppo_c4.py --init assets/lrtma/t2c_sp_s0.pt --leg RL --g 0.0 --iters 400
        --out archive/I3_dead_leg/results/c4/c4_RL0_s0.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import torch
import torch.nn as nn

from nmc.locomotion.l9_io import load_blob, load_policy, sample_command
from nmc.locomotion.mujoco_walker import FALL_HEIGHT, FALL_UPZ, Go2Batch, Shift, TeacherPolicy
from nmc.locomotion.popsan_actor import PopSpikingActorNet

DT = 0.02


def privileged(env, obs):
    h, upz, _, _, _ = env.base_quantities()
    c = env.foot_contacts().astype(np.float64)
    vw = np.array([d.qvel[0:3] for d in env.datas])
    return np.concatenate([obs, h[:, None], upz[:, None], c, vw], 1)


def reward_terms(env, obs, a, a_prev, power, fell, h, h_w):
    v = obs[:, 0:3]; w = obs[:, 3:6]; g = obs[:, 6:9]; c = obs[:, 45:48]
    tau = np.array([d.qfrc_actuator[6:] for d in env.datas])
    qd = obs[:, 21:33]
    r = (1.0 * np.exp(-((c[:, :2] - v[:, :2]) ** 2).sum(1) / 0.25)
         + 0.5 * np.exp(-((c[:, 2] - w[:, 2]) ** 2) / 0.25)
         - 0.5 * v[:, 2] ** 2 - 0.05 * (w[:, :2] ** 2).sum(1) - 5.0 * (g[:, :2] ** 2).sum(1)
         - 0.0002 * (np.linalg.norm(tau, axis=1) + np.abs(tau).sum(1))
         - 0.01 * ((a - a_prev) ** 2).sum(1) - 0.001 * np.abs(tau * qd).sum(1)
         - 1.0 * fell - h_w * np.maximum(0.0, 0.25 - h))
    return r * DT


def sync_np(pol, net):
    sd = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    pol.W = [sd[f"fc.{k}.weight"].T.copy().astype(np.float32) for k in range(len(pol.W))]
    pol.b = [sd[f"bias.{k}"].astype(np.float32) for k in range(len(pol.b))]
    pol.mu = sd["mu"].astype(np.float32)
    pol.sigma = (np.log1p(np.exp(-np.abs(sd["_raw_sigma"]))) + np.maximum(sd["_raw_sigma"], 0) + 1e-3).astype(np.float32)
    pol.dec_w, pol.dec_b = sd["dec_w"].astype(np.float32), sd["dec_b"].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--leg", default="RL")
    ap.add_argument("--g", type=float, default=0.0)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam-gae", type=float, default=0.95)
    ap.add_argument("--log-std0", type=float, default=-1.6)
    ap.add_argument("--bc0", type=float, default=0.2)
    ap.add_argument("--bc1", type=float, default=0.0)
    ap.add_argument("--bc-scale", type=float, default=50.0)
    ap.add_argument("--h-w", type=float, default=2.0)
    ap.add_argument("--ckpt", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(1)
    dev = "cpu"
    ck_path = os.path.splitext(args.out)[0] + "_ckpt.pt"
    torch.manual_seed(args.seed)
    blob = load_blob(os.path.join(ROOT, args.init))
    T, lam_fire, enc_lam = int(blob["T"]), float(blob["meta"]["lam"]), float(blob["meta"]["enc_lam"])
    net = PopSpikingActorNet(obs_dim=48, act_dim=12, hidden=(128, 128, 128), in_pop=10, out_pop=10, T=T,
                             decoder_tanh=False, actor_lr_scale=1.0).to(dev)
    net.load_state_dict(blob["state_dict"])
    mean_t, std_t = blob["obs_mean"].to(dev), blob["obs_std"].to(dev)
    log_std = nn.Parameter(torch.full((12,), args.log_std0, device=dev))
    P_DIM = 48 + 1 + 1 + 4 + 3
    critic = nn.Sequential(nn.Linear(P_DIM, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 1)).to(dev)
    opt = torch.optim.Adam([{"params": net.parameters(), "lr": args.lr}, {"params": [log_std], "lr": args.lr},
                            {"params": critic.parameters(), "lr": 1e-3}])
    it0, log = 0, []
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["net"]); critic.load_state_dict(ck["critic"]); opt.load_state_dict(ck["opt"])
        with torch.no_grad():
            log_std.copy_(ck["log_std"])
        it0, log = ck["it"], ck["log"]
        print(f"resumed at iter {it0}", flush=True)
    if it0 >= args.iters and os.path.exists(args.out):
        print("already finished", flush=True)
        return
    rng = np.random.default_rng(21_000_000 + args.seed + 7919 * it0)
    pol = load_policy(os.path.join(ROOT, args.init))
    teacher = TeacherPolicy()
    B, H = args.envs, args.horizon
    env = Go2Batch(B, shift=Shift(weak_leg=args.leg, weak_gain=args.g))
    for i in range(B):
        env.reset_env(i, rng); env.cmd[i] = sample_command(rng)
    pol.reset(B)
    next_cmd = np.clip(rng.exponential(4.0, B), 1, 10) / DT
    ep_len = np.zeros(B, int)
    a_prev = np.zeros((B, 12))
    t0 = time.time()
    to = lambda x: torch.as_tensor(x, device=dev)
    for it in range(it0, args.iters):
        beta = args.bc0 + (args.bc1 - args.bc0) * it / max(args.iters - 1, 1)
        sync_np(pol, net)
        st0 = dict(v_enc=pol.v_enc.copy(), cur=[c.copy() for c in pol.cur], volt=[v.copy() for v in pol.volt],
                   spk=[s.copy() for s in pol.spk])
        sig = np.exp(log_std.detach().cpu().numpy())
        O = np.zeros((H, B, 48), np.float32); Aa = np.zeros((H, B, 12), np.float32); Tt = np.zeros((H, B, 12), np.float32)
        Rw = np.zeros((H, B), np.float32); Dn = np.zeros((H, B), np.float32); Fi = np.zeros((H, B), np.float32)
        Pv = np.zeros((H + 1, B, P_DIM), np.float32); Hh = np.zeros((H, B), np.float32)
        first_next = np.zeros(B, bool)
        for t in range(H):
            due = next_cmd <= 0
            for i in np.flatnonzero(due):
                env.cmd[i] = sample_command(rng); next_cmd[i] = np.clip(rng.exponential(4.0), 1, 10) / DT
            next_cmd -= 1
            obs = env.obs()
            Fi[t] = first_next
            Pv[t] = privileged(env, obs)
            mu = pol.act(obs)
            a = mu + sig * rng.standard_normal((B, 12))
            Tt[t] = teacher.act(obs)
            O[t], Aa[t] = obs, a
            power = env.step(a)
            h, upz, _, _, _ = env.base_quantities()
            fell = (upz < FALL_UPZ) | (h < FALL_HEIGHT)
            ep_len += 1
            timeout = ep_len >= 1000
            Rw[t] = reward_terms(env, obs, a, a_prev, power, fell, h, args.h_w)
            Hh[t] = h
            a_prev = a.copy()
            done = fell | timeout
            Dn[t] = fell
            first_next = done.copy()
            for i in np.flatnonzero(done):
                env.reset_env(i, rng); env.cmd[i] = sample_command(rng); ep_len[i] = 0; a_prev[i] = 0
            if done.any():
                pol.reset(B, mask=done)
        Pv[H] = privileged(env, env.obs())
        O_t, A_t, T_t, R_t, D_t, F_t, P_t = map(to, (O, Aa, Tt, Rw, Dn, Fi, Pv))
        with torch.no_grad():
            V = critic(P_t).squeeze(-1)
            adv = torch.zeros(H, B, device=dev); last = torch.zeros(B, device=dev)
            fn_t = torch.as_tensor(first_next, device=dev, dtype=torch.float32)
            for t in reversed(range(H)):
                reset = F_t[t + 1] if t + 1 < H else fn_t
                fell_t = D_t[t]
                timeout_t = reset * (1.0 - fell_t)
                v_next = (1.0 - reset) * V[t + 1] + timeout_t * V[t]
                delta = R_t[t] + args.gamma * v_next - V[t]
                last = delta + args.gamma * args.lam_gae * (1.0 - reset) * last
                adv[t] = last
            ret = adv + V[:H]
            adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)

        def replay(env_idx):
            st = {"v_enc": to(st0["v_enc"][env_idx]), "cur": [to(c[env_idx]) for c in st0["cur"]],
                  "volt": [to(v[env_idx]) for v in st0["volt"]], "spk": [to(s[env_idx]) for s in st0["spk"]]}
            mus, acts, encs = [], [], []
            for t in range(H):
                if t > 0:
                    keep = (1.0 - F_t[t, env_idx]).unsqueeze(-1)
                    st = {"v_enc": st["v_enc"] * keep, "cur": [c * keep for c in st["cur"]],
                          "volt": [v * keep for v in st["volt"]], "spk": [s * keep for s in st["spk"]]}
                x = (O_t[t, env_idx] - mean_t) / (std_t + 1e-2)
                m, st, act = net.step(x, st)
                mus.append(m); acts.append(act); encs.append(net._last_enc_activity)
            return torch.stack(mus), torch.stack(acts).mean(), torch.stack(encs).mean()

        with torch.no_grad():
            mu_old, _, _ = replay(np.arange(B))
            ls = log_std.detach()
            logp_old = (-0.5 * ((A_t - mu_old) / ls.exp()) ** 2 - ls).sum(-1)
        stats = []
        for ep in range(args.epochs):
            perm = rng.permutation(B)
            for mb in np.array_split(perm, args.minibatches):
                mu, act, enc = replay(mb)
                logp = (-0.5 * ((A_t[:, mb] - mu) / log_std.exp()) ** 2 - log_std).sum(-1)
                ratio = (logp - logp_old[:, mb]).exp()
                s1 = ratio * adv_n[:, mb]; s2 = ratio.clamp(1 - args.clip, 1 + args.clip) * adv_n[:, mb]
                pg = -torch.min(s1, s2).mean()
                vl = ((critic(P_t[:H, mb]).squeeze(-1) - ret[:, mb]) ** 2).mean()
                bc = ((mu - T_t[:, mb]) ** 2).mean()
                loss = pg + 0.5 * vl + beta * args.bc_scale * bc + lam_fire * act + enc_lam * enc
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(list(net.parameters()) + [log_std] + list(critic.parameters()), 1.0)
                opt.step()
                stats.append((float(pg), float(vl), float(bc), float(ratio.detach().mean())))
        s = np.mean(stats, 0)
        rec = dict(it=it, reward_per_step=float(Rw.mean() / DT), falls=int(Dn.sum()),
                   falls_per_1k=float(1000 * Dn.sum() / (H * B)), h_mean=float(Hh.mean()),
                   track=float(np.mean(np.linalg.norm(O[:, :, 0:2] - O[:, :, 45:47], axis=-1))), beta=beta,
                   pg=s[0], vloss=s[1], bc=s[2], std=float(np.exp(log_std.detach().numpy()).mean()),
                   seconds=time.time() - t0)
        log.append(rec)
        if it % 5 == 0 or it == args.iters - 1:
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        if (it + 1) % args.ckpt == 0 or it == args.iters - 1:
            torch.save({"net": net.state_dict(), "critic": critic.state_dict(), "opt": opt.state_dict(),
                        "log_std": log_std.detach().clone(), "it": it + 1, "log": log}, ck_path + ".tmp")
            os.replace(ck_path + ".tmp", ck_path)
            out = dict(blob)
            out["state_dict"] = {k: v.detach().cpu() for k, v in net.state_dict().items()}
            out["name"] = os.path.basename(args.out)
            out["meta"] = dict(blob["meta"], i3_ppo=vars(args), it=it + 1)
            torch.save(out, args.out + ".tmp")
            os.replace(args.out + ".tmp", args.out)
            with open(os.path.splitext(args.out)[0] + "_ppo.json", "w") as f:
                json.dump(dict(args=vars(args), log=log), f)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
