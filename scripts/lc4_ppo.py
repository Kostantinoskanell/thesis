"""L-C4 turn-tracking PPO: copy of scripts/lc3_ppo.py with ONE additive option group and nothing else changed:
  --nav-source streams --streams FILE : the navigator-command envs (first round(nav_frac * envs)) replay REAL navigator
      command streams open-loop (scripts/lc4_streams.py: 2993 full-stack episodes of L-C2 round R1, 2.1 M ticks), one
      command per 50 Hz tick, starting at a random episode; a new random episode at the stream end and at every env reset
      (generator default_rng([4343, seed])). Default --nav-source chain = the L-C3 Markov chain.
  --yaw-w W (0 = off): extra reward -W * |w_z - c_wz| * dt (gyro yaw rate vs commanded yaw rate).
With --nav-source chain and --yaw-w 0 it is the L-C3 script.

L-C3 docstring follows.
L-C3 speed-tracking PPO: copy of scripts/l9c_ppo.py with ONE additive option group and nothing else changed:
  --nav-frac F (0 = off): the first round(F * envs) envs draw their velocity commands from the NAVIGATOR command
      process instead of the Playground distribution: the 4 discrete SNN v2 actions (Go2NavEnv.ACTIONS: forward
      (0.6, 0, 0), left (0.3, 0, 1), right (0.3, 0, -1), brake (0, 0, 0)) as a first-order Markov chain at the
      navigator's 25 Hz (a new draw every 2 walker ticks), transition matrix NAV_P estimated from the L-C2 R1
      full-stack rollouts (training seeds 80000-82999, 1.05 M decision pairs); chain state re-drawn from the
      stationary occupancy NAV_PI at every reset. The other envs keep the L9 command process.
  --speed-w W (0 = off): extra reward -W * |v_x - c_x| * dt (body-frame forward speed vs forward command),
      on top of the unchanged Playground terms.
With --nav-frac 0 and --speed-w 0 it is the L9c script (same RNG stream: the navigator chain draws from its own
generator, default_rng([4242, seed])).

L9c docstring follows.
L9c experiment 2: device-in-the-loop PPO (L9b follow-ups 1 + 2 combined).

Copy of scripts/l9b_ppo.py with ONE additive option group and nothing else changed:
  --dev-levels L (0 = off), --dev-c2c, --dev-d2d : at the start of every PPO iteration (rollout
     batch) a FRESH simulated chip is drawn and the current float weights of every synaptic layer
     fc.k are programmed into it with the D-A / L9b model (per layer Wr = max|W|, nearest of L
     levels, + N(0, c2c) programming error, d2d window clip a ~ N(0, d2d), b ~ 1 + N(0, d2d),
     b >= a + 0.5; identical to scripts/l9b_qat.py fake_device). The NumPy rollout actor uses the
     programmed weights. In the torch update the chip's error pattern is kept fixed for the
     iteration: W_eff = W + delta, delta = W_dev - W_sync (constant), so at the start of the
     update the torch forward equals the rollout forward exactly (correct PPO ratio = 1), the
     forward still moves with W during the epochs (the clip works), and gradients reach the
     float shadow weights (straight-through). Decoder, biases, encoder are not programmed.
     Chip rng: default_rng([31337, seed, iteration]) -- never an evaluation chip.
With --dev-levels 0 it is the L9b script.
Second additive option (L9c, 3 Dec): --pg-mask-diverged TOL (0 = off). Diagnostics mu_parity /
mu_div_frac / mu_div_t0 / pg_masked_frac are logged in every case (they do not change training).

L9b docstring follows.
L9b follow-up 1: pre-registered L7-style PPO fine-tune of the distilled spiking walker.

Copy of scripts/l9_ppo.py (L9, exploratory) with two ADDITIVE options and nothing else changed:
  --fall-penalty F : an extra terminal reward -F (NOT multiplied by dt) at the step an env falls,
                     on top of the Playground termination term (-1 x dt, kept unchanged);
  --ckpt-every K   : also save the actor every K iterations (diagnostics only; the
                     pre-registered checkpoint is the final iterate).
With --fall-penalty 0 and --ckpt-every 0 it is the L9 script.

L9 docstring follows.
L9 phase 3 (EXPLORATORY): L7-style PPO fine-tune of a distilled spiking walker in MuJoCo.

L8 §6(a) / L-A §6 recipe at small scale, CPU rollouts + GPU updates:
  * actor  = the distilled PopSAN (carried state), Gaussian exploration with a learned log-std;
  * critic = asymmetric MLP on privileged state (obs + trunk height, up-vector z, foot contacts,
             world-frame base velocity) -- only the deployed actor is spiking;
  * loss   = PPO clip + value + beta_k * BC(mu, teacher action at visited states) + lam * firing,
             beta_k decays linearly from --bc0 to --bc1 (keeps PPO from repeating the L4
             0.036 -> 0.29 gait degradation);
  * reward = the Playground joystick terms used to train the teacher (tracking lin/ang velocity,
             lin_vel_z, ang_vel_xy, orientation, torques, action_rate, energy, termination),
             x dt, + an optional extra mechanical-power penalty (--power-w) aimed at CoT;
  * rollouts: B envs persistent across iterations (commands re-drawn as in collection, resets
    on fall / 1000 steps), NumPy actor (NpPopSAN) with the carried state exported at the start
    of each chunk so the torch update replays the chunk from the same state (truncated BPTT).
Run: .venv/bin/python scripts/l9_ppo.py --init data/l9_final/<arm>_s0.pt --iters 200 --out data/l9_ppo/<arm>_s0_ppo.pt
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
import torch.nn.functional as F

from nmc.locomotion.l9_io import load_blob, load_policy, sample_command
from nmc.locomotion.mujoco_walker import FALL_HEIGHT, FALL_UPZ, Go2Batch, TeacherPolicy
from nmc.locomotion.popsan_actor import PopSpikingActorNet

DT = 0.02
NAV_CMDS = np.array([(0.6, 0.0, 0.0), (0.3, 0.0, 1.0), (0.3, 0.0, -1.0), (0.0, 0.0, 0.0)])
NAV_P = np.array([[0.9164, 0.0373, 0.0460, 0.0003],
                  [0.2103, 0.7503, 0.0367, 0.0027],
                  [0.2327, 0.0321, 0.7328, 0.0024],
                  [0.0796, 0.1829, 0.1904, 0.5471]])
NAV_P = NAV_P / NAV_P.sum(1, keepdims=True)
NAV_PI = np.array([0.7201, 0.1316, 0.1463, 0.0020]); NAV_PI = NAV_PI / NAV_PI.sum()


class NavStreams:
    """Open-loop replay of recorded navigator command streams for envs [0, n) (same interface as NavChain)."""

    def __init__(self, n, seed, path):
        z = np.load(path)
        self.ids, self.starts, self.lens = z["ids"], z["starts"], z["lens"]
        self.n = int(n)
        self.rng = np.random.default_rng([4343, seed])
        self.ptr = np.zeros(self.n, int); self.end = np.zeros(self.n, int)
        for i in range(self.n):
            self._new(i)

    def _new(self, i):
        e = int(self.rng.integers(len(self.starts)))
        self.ptr[i] = self.starts[e]; self.end[i] = self.starts[e] + self.lens[e]

    def reset(self, i):
        if i < self.n:
            self._new(i)

    def step(self, env):
        if self.n == 0:
            return
        env.cmd[:self.n] = NAV_CMDS[self.ids[self.ptr]]
        self.ptr += 1
        for i in np.flatnonzero(self.ptr >= self.end):
            self._new(i)


class NavChain:
    """Navigator-like command process for envs [0, n): Markov chain over NAV_CMDS, one draw per 2 walker ticks."""

    def __init__(self, n, seed):
        self.n = int(n)
        self.rng = np.random.default_rng([4242, seed])
        self.state = self.rng.choice(4, size=self.n, p=NAV_PI)
        self.tick = 0

    def reset(self, i):
        if i < self.n:
            self.state[i] = self.rng.choice(4, p=NAV_PI)

    def step(self, env):
        if self.n == 0:
            return
        if self.tick % 2 == 0:
            u = self.rng.random(self.n)
            cum = np.cumsum(NAV_P[self.state], axis=1)
            self.state = np.minimum((u[:, None] > cum).sum(1), 3)
        env.cmd[:self.n] = NAV_CMDS[self.state]
        self.tick += 1


def program_chip(W, levels, c2c, d2d, rng):
    """NumPy twin of scripts/l9b_qat.py fake_device (one fresh chip)."""
    Wr = max(float(np.abs(W).max()), 1e-8)
    g = np.round((W / Wr + 1.0) / 2.0 * (levels - 1)) / (levels - 1)
    if c2c > 0:
        g = g + rng.normal(0.0, c2c, W.shape)
    if d2d > 0:
        a = rng.normal(0.0, d2d, W.shape); b = 1.0 + rng.normal(0.0, d2d, W.shape)
        b = np.maximum(b, a + 0.5)
        g = np.minimum(np.maximum(g, a), b)
    else:
        g = np.clip(g, 0.0, 1.0)
    return Wr * (2.0 * g - 1.0)


def privileged(env, obs):
    h, upz, _, _, _ = env.base_quantities()
    c = env.foot_contacts().astype(np.float64)
    vw = np.array([d.qvel[0:3] for d in env.datas])
    return np.concatenate([obs, h[:, None], upz[:, None], c, vw], 1)


def reward_terms(env, obs, a, a_prev, power, fell):
    v = obs[:, 0:3]; w = obs[:, 3:6]; g = obs[:, 6:9]; c = obs[:, 45:48]
    tau = np.array([d.qfrc_actuator[6:] for d in env.datas])
    qd = obs[:, 21:33]
    r = (1.0 * np.exp(-((c[:, :2] - v[:, :2]) ** 2).sum(1) / 0.25)
         + 0.5 * np.exp(-((c[:, 2] - w[:, 2]) ** 2) / 0.25)
         - 0.5 * v[:, 2] ** 2 - 0.05 * (w[:, :2] ** 2).sum(1) - 5.0 * (g[:, :2] ** 2).sum(1)
         - 0.0002 * (np.linalg.norm(tau, axis=1) + np.abs(tau).sum(1))
         - 0.01 * ((a - a_prev) ** 2).sum(1) - 0.001 * np.abs(tau * qd).sum(1)
         - 1.0 * fell)
    return r * DT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam-gae", type=float, default=0.95)
    ap.add_argument("--log-std0", type=float, default=-2.3)
    ap.add_argument("--bc0", type=float, default=1.0)
    ap.add_argument("--bc1", type=float, default=0.0)
    ap.add_argument("--bc-scale", type=float, default=50.0, help="BC MSE weight relative to the PPO loss")
    ap.add_argument("--power-w", type=float, default=0.0, help="extra reward penalty per W of positive joint power (x dt)")
    ap.add_argument("--fall-penalty", type=float, default=0.0, help="extra terminal reward -F at a fall (not x dt)")
    ap.add_argument("--ckpt-every", type=int, default=0)
    ap.add_argument("--dev-levels", type=int, default=0)
    ap.add_argument("--dev-c2c", type=float, default=0.02)
    ap.add_argument("--dev-d2d", type=float, default=0.05)
    ap.add_argument("--pg-mask-diverged", type=float, default=0.0,
                    help="L9c fix (0 = off = L9b behaviour): drop from the PPO policy-gradient term every (step, env) "
                         "from the first step at which the torch replay's mean action differs from the rollout's by "
                         "more than this tolerance (rare GPU-vs-NumPy spike flips; see debug-log 2026-12-03)")
    ap.add_argument("--nav-frac", type=float, default=0.0, help="L-C3: fraction of envs on the navigator command chain")
    ap.add_argument("--speed-w", type=float, default=0.0, help="L-C3: extra reward -W |v_x - c_x| dt")
    ap.add_argument("--nav-source", choices=["chain", "streams"], default="chain", help="L-C4")
    ap.add_argument("--streams", default="data/lc4_data/navcmd_streams.npz", help="L-C4")
    ap.add_argument("--yaw-w", type=float, default=0.0, help="L-C4: extra reward -W |w_z - c_wz| dt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"refusing to overwrite {args.out}")
    torch.manual_seed(args.seed); rng = np.random.default_rng(20_000_000 + args.seed)
    dev = args.device
    blob = load_blob(args.init)
    if blob["kind"] != "snn":
        raise SystemExit("PPO fine-tune implemented for kind=snn")
    T, lam_fire, enc_lam = int(blob["T"]), float(blob["meta"]["lam"]), float(blob["meta"]["enc_lam"])
    net = PopSpikingActorNet(obs_dim=48, act_dim=12, hidden=(128, 128, 128), in_pop=10, out_pop=10, T=T,
                             decoder_tanh=False, actor_lr_scale=1.0).to(dev)
    net.load_state_dict(blob["state_dict"])
    dev_delta = [None] * len(net.fc)
    if args.dev_levels:
        for k, fc in enumerate(net.fc):
            def fwd(x, fc=fc, k=k):
                return F.linear(x, fc.weight + dev_delta[k])
            fc.forward = fwd
    mean_t, std_t = blob["obs_mean"].to(dev), blob["obs_std"].to(dev)
    log_std = nn.Parameter(torch.full((12,), args.log_std0, device=dev))
    P_DIM = 48 + 1 + 1 + 4 + 3
    critic = nn.Sequential(nn.Linear(P_DIM, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 1)).to(dev)
    opt = torch.optim.Adam([{"params": net.parameters(), "lr": args.lr}, {"params": [log_std], "lr": args.lr},
                            {"params": critic.parameters(), "lr": 1e-3}])
    pol = load_policy(args.init)          # NumPy rollout actor (weights re-synced every iteration)
    teacher = TeacherPolicy()
    B, H = args.envs, args.horizon
    env = Go2Batch(B)
    for i in range(B):
        env.reset_env(i, rng); env.cmd[i] = sample_command(rng)
    pol.reset(B)
    if args.nav_source == "streams":
        nav = NavStreams(int(round(args.nav_frac * B)), args.seed, os.path.join(ROOT, args.streams))
    else:
        nav = NavChain(int(round(args.nav_frac * B)), args.seed)
    next_cmd = np.clip(rng.exponential(4.0, B), 1, 10) / DT
    ep_len = np.zeros(B, int)
    obs = env.obs()
    a_prev = np.zeros((B, 12))
    log = []
    t0 = time.time()
    p_norm = None
    for it in range(args.iters):
        beta = args.bc0 + (args.bc1 - args.bc0) * it / max(args.iters - 1, 1)
        # sync numpy actor <- torch actor
        sd = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        pol.W = [sd[f"fc.{k}.weight"].T.copy().astype(np.float32) for k in range(4)]
        if args.dev_levels:
            crng = np.random.default_rng([31337, args.seed, it])
            for k in range(4):
                Wf = sd[f"fc.{k}.weight"].astype(np.float64)          # (out, in)
                Wd = program_chip(Wf, args.dev_levels, args.dev_c2c, args.dev_d2d, crng)
                dev_delta[k] = torch.as_tensor((Wd - Wf).astype(np.float32), device=dev)
                pol.W[k] = Wd.T.copy().astype(np.float32)
        pol.b = [sd[f"bias.{k}"].astype(np.float32) for k in range(4)]
        pol.mu = sd["mu"].astype(np.float32)
        pol.sigma = (np.log1p(np.exp(-np.abs(sd["_raw_sigma"]))) + np.maximum(sd["_raw_sigma"], 0) + 1e-3).astype(np.float32)
        pol.dec_w, pol.dec_b = sd["dec_w"].astype(np.float32), sd["dec_b"].astype(np.float32)
        st0 = dict(v_enc=pol.v_enc.copy(), cur=[c.copy() for c in pol.cur], volt=[v.copy() for v in pol.volt],
                   spk=[s.copy() for s in pol.spk])
        std = float(np.exp(log_std.detach().cpu().numpy()).mean())
        sig = np.exp(log_std.detach().cpu().numpy())
        O = np.zeros((H, B, 48), np.float32); Aa = np.zeros((H, B, 12), np.float32); Tt = np.zeros((H, B, 12), np.float32)
        Rw = np.zeros((H, B), np.float32); Dn = np.zeros((H, B), np.float32); Fi = np.zeros((H, B), np.float32)
        Pv = np.zeros((H + 1, B, P_DIM), np.float32); Pw = np.zeros((H, B), np.float32)
        Mu = np.zeros((H, B, 12), np.float32)        # L9c diagnostic: rollout mean action
        first_next = np.zeros(B, bool)
        for t in range(H):
            due = next_cmd <= 0
            for i in np.flatnonzero(due):
                env.cmd[i] = sample_command(rng); next_cmd[i] = np.clip(rng.exponential(4.0), 1, 10) / DT
            next_cmd -= 1
            nav.step(env)                      # L-C3 (no-op when --nav-frac 0): overrides envs [0, n_nav)
            obs = env.obs()
            Fi[t] = first_next
            Pv[t] = privileged(env, obs)
            mu = pol.act(obs)
            Mu[t] = mu
            a = mu + sig * rng.standard_normal((B, 12))
            Tt[t] = teacher.act(obs)
            O[t], Aa[t] = obs, a
            power = env.step(a)
            h, upz, _, _, _ = env.base_quantities()
            fell = (upz < FALL_UPZ) | (h < FALL_HEIGHT)
            ep_len += 1
            timeout = ep_len >= 1000
            Rw[t] = reward_terms(env, obs, a, a_prev, power, fell) - args.power_w * power * DT - args.fall_penalty * fell
            if args.speed_w:
                Rw[t] -= args.speed_w * np.abs(obs[:, 0] - obs[:, 45]) * DT
            if args.yaw_w:
                Rw[t] -= args.yaw_w * np.abs(obs[:, 5] - obs[:, 47]) * DT
            Pw[t] = power
            a_prev = a.copy()
            done = fell | timeout
            Dn[t] = fell                      # bootstrap through time-outs
            first_next = done.copy()
            for i in np.flatnonzero(done):
                env.reset_env(i, rng); env.cmd[i] = sample_command(rng); ep_len[i] = 0; a_prev[i] = 0
                nav.reset(i)
            if done.any():
                pol.reset(B, mask=done)
        Pv[H] = privileged(env, env.obs())
        # ---------------------------------------------------------------- update (GPU)
        to = lambda x: torch.as_tensor(x, device=dev)
        O_t, A_t, T_t, R_t, D_t, F_t, P_t = map(to, (O, Aa, Tt, Rw, Dn, Fi, Pv))
        with torch.no_grad():
            V = critic(P_t).squeeze(-1)                        # (H+1, B)
            adv = torch.zeros(H, B, device=dev); last = torch.zeros(B, device=dev)
            fn_t = torch.as_tensor(first_next, device=dev, dtype=torch.float32)
            for t in reversed(range(H)):
                reset = F_t[t + 1] if t + 1 < H else fn_t          # env was reset after step t
                fell_t = D_t[t]
                timeout_t = reset * (1.0 - fell_t)
                # next value: same episode -> V[t+1]; fall -> 0; time-out -> V[t] (truncation approx.)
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
            _dmu = (mu_old - torch.as_tensor(Mu, device=dev)).abs()
            mu_parity = float(_dmu.max()); mu_parity_mean = float(_dmu.mean())
            _env_div = _dmu.amax(dim=(0, 2)) > 1e-3                     # envs whose replay diverged
            mu_div_frac = float(_env_div.float().mean())
            _first = (_dmu.amax(-1) > 1e-3).float().argmax(0)            # first diverged step per env
            mu_div_t0 = float(_first[_env_div].float().mean()) if bool(_env_div.any()) else -1.0
            if args.pg_mask_diverged > 0:
                _bad = (_dmu.amax(-1) > args.pg_mask_diverged).float()     # (H, B)
                pg_mask = (torch.cumsum(_bad, 0) == 0).float()            # valid until the first divergence
            else:
                pg_mask = torch.ones(H, B, device=dev)
            pg_masked_frac = float(1.0 - pg_mask.mean())
        stats = []
        for ep in range(args.epochs):
            perm = rng.permutation(B)
            for mb in np.array_split(perm, args.minibatches):
                mu, act, enc = replay(mb)
                logp = (-0.5 * ((A_t[:, mb] - mu) / log_std.exp()) ** 2 - log_std).sum(-1)
                ratio = (logp - logp_old[:, mb]).exp()
                s1 = ratio * adv_n[:, mb]; s2 = ratio.clamp(1 - args.clip, 1 + args.clip) * adv_n[:, mb]
                if args.pg_mask_diverged > 0:
                    m_ = pg_mask[:, mb]
                    pg = -(torch.min(s1, s2) * m_).sum() / m_.sum().clamp(min=1.0)
                    ratio = ratio[m_ > 0] if bool((m_ > 0).any()) else ratio
                else:
                    pg = -torch.min(s1, s2).mean()
                vl = ((critic(P_t[:H, mb]).squeeze(-1) - ret[:, mb]) ** 2).mean()
                bc = ((mu - T_t[:, mb]) ** 2).mean()
                loss = pg + 0.5 * vl + beta * args.bc_scale * bc + lam_fire * act + enc_lam * enc
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(list(net.parameters()) + [log_std] + list(critic.parameters()), 1.0)
                opt.step()
                stats.append((float(pg), float(vl), float(bc), float(ratio.detach().mean())))
        s = np.mean(stats, 0)
        rec = dict(it=it, reward_per_step=float(Rw.mean() / DT), falls=int(Dn.sum()), power=float(Pw.mean()),
                   track=float(np.mean(np.linalg.norm(O[:, :, 0:2] - O[:, :, 45:47], axis=-1))), beta=beta,
                   pg=s[0], vloss=s[1], bc=s[2], ratio=s[3], ratio_first=stats[0][3], ratio_last=stats[-1][3], std=std, mu_parity=mu_parity, mu_parity_mean=mu_parity_mean, mu_div_frac=mu_div_frac, mu_div_t0=mu_div_t0, pg_masked_frac=pg_masked_frac,
                   vx_err_nav=float(np.mean(np.abs(O[:, :nav.n, 0] - O[:, :nav.n, 45]))) if nav.n else -1.0,
                   vx_nav_fwd=float(O[:, :nav.n, 0][O[:, :nav.n, 45] > 0.5].mean()) if nav.n and (O[:, :nav.n, 45] > 0.5).any() else -1.0,
                   wz_nav_turn=float((O[:, :nav.n, 5] * np.sign(O[:, :nav.n, 47]))[np.abs(O[:, :nav.n, 47]) > 0.5].mean()) if nav.n and (np.abs(O[:, :nav.n, 47]) > 0.5).any() else -1.0,
                   seconds=time.time() - t0)
        log.append(rec)
        if args.ckpt_every and (it + 1) % args.ckpt_every == 0 and it + 1 < args.iters:
            ck = dict(blob); ck["state_dict"] = {k: v.detach().cpu() for k, v in net.state_dict().items()}
            ck["name"] = os.path.basename(args.out) + f"_it{it + 1}"
            ck["meta"] = dict(blob["meta"], ppo=vars(args), ppo_iter=it + 1)
            torch.save(ck, os.path.splitext(args.out)[0] + f"_it{it + 1}.pt")
        if it % 10 == 0 or it == args.iters - 1:
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out = dict(blob)
    out["state_dict"] = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    out["name"] = os.path.basename(args.out)
    out["meta"] = dict(blob["meta"], ppo=vars(args), ppo_log_std=log_std.detach().cpu().tolist())
    torch.save(out, args.out)
    torch.save({"critic": critic.state_dict()}, os.path.splitext(args.out)[0] + "_critic.pt")
    with open(os.path.splitext(args.out)[0] + "_ppo.json", "w") as f:
        json.dump(dict(args=vars(args), log=log), f, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
