"""RTMA paired closed-loop evaluator (supports screening probes and pre-registered full eval).

Runs paired episodes across arms on identical (net, seed, ep) environment instances, logging every
episode outcome (reached, collision, collision_kind, fell, steps, spikes_per_decision,
adapter_rate, mean_z_norm, e_hat_mae_post_onset) to CSV.

Supports standard Go2NavEnv shifts (100% unchanged Go2NavEnv) plus additive held-out shifts:
  - compound_sb_lat : steer_bias +0.7 AND cmd_latency 15 simultaneously at onset 3.0 s
  - compound_sb_yaw : steer_bias +0.7 AND lidar_yaw +25 deg simultaneously at onset 3.0 s
  - steer_flip      : steer_bias +0.7 at 3.0 s, flipping to -0.7 at 12.0 s
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from nmc.controllers.rtma import PRIV_SCALES
from nmc.envs.go2_nav_env import ACTIONS, Go2NavConfig, Go2NavEnv
from p2_shifts import make_env, make_env_cfg


class CompoundRTMAEnv(Go2NavEnv):
    """Additive subclass for held-out compound & non-stationary shifts (never edits Go2NavEnv)."""

    def __init__(self, mode: str, onset_s: float = 3.0):
        self.compound_mode = mode
        if mode == "compound_sb_lat":
            cfg = Go2NavConfig(shift_type="cmd_latency", cmd_latency_steps=15,
                               steer_bias_rad_s=0.7, shift_time_s=onset_s, episode_len_s=60.0)
        elif mode == "compound_sb_yaw":
            cfg = Go2NavConfig(shift_type="lidar_yaw", lidar_yaw_deg=25.0,
                               steer_bias_rad_s=0.7, shift_time_s=onset_s, episode_len_s=60.0)
        elif mode == "steer_flip":
            cfg = Go2NavConfig(shift_type="steer_bias", steer_bias_rad_s=0.7,
                               shift_time_s=onset_s, episode_len_s=60.0)
        else:
            raise ValueError(f"unknown compound mode {mode!r}")
        super().__init__(cfg)

    def reset(self, seed: int | None = None):
        if self.compound_mode == "steer_flip":
            self.cfg.steer_bias_rad_s = 0.7
        return super().reset(seed=seed)

    def step(self, action: int):
        if self.compound_mode == "steer_flip":
            self.cfg.steer_bias_rad_s = -0.7 if self.t >= 12.0 else 0.7
            return super().step(action)
        if self.compound_mode == "compound_sb_lat":
            self._act_hist.append(int(action))
            k = self.cfg.cmd_latency_steps
            self._act_hist = self._act_hist[-(k + 1):]
            a_exec = self._act_hist[0] if self._shifted else int(action)
            vx, vy, om = ACTIONS[int(a_exec)]
            if self._shifted:
                om = om + self.cfg.steer_bias_rad_s
            self.bot.set_command(vx, vy, om)
            for _ in range(self._ticks_per_step):
                self._advance_dynamic(0.02)
                self.bot.step()
            self.t += self.dt
            if (not self._shifted) and self.t >= self.cfg.shift_time_s:
                self._shifted = True
            return self._finish_step()
        if self.compound_mode == "compound_sb_yaw":
            vx, vy, om = ACTIONS[int(action)]
            if self._shifted:
                om = om + self.cfg.steer_bias_rad_s
            self.bot.set_command(vx, vy, om)
            for _ in range(self._ticks_per_step):
                self._advance_dynamic(0.02)
                self.bot.step()
            self.t += self.dt
            if (not self._shifted) and self.t >= self.cfg.shift_time_s:
                self._shifted = True
            return self._finish_step()
        return super().step(action)

    def _finish_step(self):
        obs = self._observation()
        collided = self._check_collision()
        fell = self._check_fall()
        goal_dist = self._goal_distance()
        reached = goal_dist < self.cfg.goal_radius_m
        progress = (self._prev_goal_dist - goal_dist) * self.cfg.progress_reward_scale
        self._prev_goal_dist = goal_dist
        reward = progress + (self.cfg.collision_penalty if collided else 0.0) + (self.cfg.fall_penalty if fell else 0.0)
        terminated = bool(collided or fell or reached)
        truncated = self.t >= self.cfg.episode_len_s
        info = {"collision": collided, "reached": reached, "fell": fell,
                "collision_kind": self.last_collision_kind,
                "phase": 2 if self._shifted else 1, "t": self.t}
        return obs, reward, terminated, truncated, info


def build_eval_env(cond: str):
    """Condition string -> (env, oracle_e_fn)."""
    onset = 3.0
    if cond == "none":
        env = make_env("none", make_env_cfg("none", 0.0, onset))
        return env, (lambda: np.zeros(3, dtype=np.float32))
    if cond == "steer_pos":
        env = make_env("steer_bias", make_env_cfg("steer_bias", 0.7, onset))
        return env, (lambda: np.array([0.7 / PRIV_SCALES[0], 0.0, 0.0], np.float32) if env._shifted else np.zeros(3, np.float32))
    if cond == "steer_neg":
        env = make_env("steer_bias", make_env_cfg("steer_bias", -0.7, onset))
        return env, (lambda: np.array([-0.7 / PRIV_SCALES[0], 0.0, 0.0], np.float32) if env._shifted else np.zeros(3, np.float32))
    if cond == "cmd_latency":
        env = make_env("cmd_latency", make_env_cfg("cmd_latency", 25.0, onset))
        return env, (lambda: np.array([0.0, 25.0 / PRIV_SCALES[1], 0.0], np.float32) if env._shifted else np.zeros(3, np.float32))
    if cond == "lidar_yaw_pos":
        env = make_env("lidar_yaw", make_env_cfg("lidar_yaw", 30.0, onset))
        return env, (lambda: np.array([0.0, 0.0, 30.0 / PRIV_SCALES[2]], np.float32) if env._shifted else np.zeros(3, np.float32))
    if cond == "lidar_yaw_neg":
        env = make_env("lidar_yaw", make_env_cfg("lidar_yaw", -30.0, onset))
        return env, (lambda: np.array([0.0, 0.0, -30.0 / PRIV_SCALES[2]], np.float32) if env._shifted else np.zeros(3, np.float32))
    if cond == "actuator_asym":
        env = make_env("actuator_asym", make_env_cfg("actuator_asym", 0.6, onset))
        # Held-out physical body shift has no explicit oracle entry -> oracle gets 0
        return env, (lambda: np.zeros(3, np.float32))
    if cond == "compound_sb_lat":
        env = CompoundRTMAEnv("compound_sb_lat", onset)
        return env, (lambda: np.array([0.7 / PRIV_SCALES[0], 15.0 / PRIV_SCALES[1], 0.0], np.float32) if env._shifted else np.zeros(3, np.float32))
    if cond == "compound_sb_yaw":
        env = CompoundRTMAEnv("compound_sb_yaw", onset)
        return env, (lambda: np.array([0.7 / PRIV_SCALES[0], 0.0, 25.0 / PRIV_SCALES[2]], np.float32) if env._shifted else np.zeros(3, np.float32))
    if cond == "steer_flip":
        env = CompoundRTMAEnv("steer_flip", onset)
        def _flip_e():
            if not env._shifted:
                return np.zeros(3, np.float32)
            b = -0.7 if env.t >= 12.0 else 0.7
            return np.array([b / PRIV_SCALES[0], 0.0, 0.0], np.float32)
        return env, _flip_e
    raise ValueError(f"unknown condition {cond!r}")


def build_arm_ctrl(arm_spec: dict, net_id: int, seed: int, oracle_fn):
    import torch
    torch.set_num_threads(1)
    from nmc.controllers.rtma import RTMAController
    from nmc.controllers.snn_v2 import SNNv2Controller, ThreshAdaptGatedSNNv2, snn_v2_path
    from nmc.controllers.thresh_integral import ThreshIntegralSNNv2

    kind = arm_spec["kind"]
    ckpt = snn_v2_path(net_id)
    if kind == "frozen":
        return SNNv2Controller(ckpt, seed=seed)
    if kind == "d30_gated":
        return ThreshAdaptGatedSNNv2(ckpt, seed=seed, eta=2.0 ** -10, gate_beta=0.05, gate_lo=0.25, gate_hi=0.50)
    if kind == "d34_integral":
        return ThreshIntegralSNNv2(ckpt, seed=seed, eta=2.0 ** -10, gate_beta=0.05, gate_lo=0.25, gate_hi=0.50,
                                   eta_i=2.0 ** -9, lam_i=2.0 ** -8, i_max=2.0 ** -3)
    s1 = str(arm_spec["stage1"]).format(net=net_id)
    s2 = str(arm_spec["adapter"]).format(net=net_id) if arm_spec.get("adapter") else None
    return RTMAController(
        ckpt, stage1_ckpt=ROOT / s1, adapter_ckpt=(ROOT / s2 if s2 else None),
        adapter_kind=kind, seed=seed,
        shuffle_reaff=bool(arm_spec.get("shuffle_reaff", False)),
        carry_across_episodes=bool(arm_spec.get("carry", False)),
        oracle_fn=oracle_fn,
    )


def eval_unit(task: tuple):
    arm_name, arm_spec, cond, net_id, seed, n_eps = task
    env, oracle_fn = build_eval_env(cond)
    ctrl = build_arm_ctrl(arm_spec, net_id, seed, oracle_fn)
    rows = []
    for ep in range(n_eps):
        env_seed = seed * 100 + ep
        obs, _ = env.reset(seed=env_seed)
        ctrl.reset_episode()
        steps, coll, ckind = 0, False, ""
        e_errs = []
        z_norms = []
        while True:
            a = ctrl.act(obs)
            if hasattr(ctrl, "last_z"):
                z_norms.append(float(np.linalg.norm(ctrl.last_z)))
            if hasattr(ctrl, "last_e_hat") and env._shifted and env.t >= 4.0:
                e_true = oracle_fn()
                e_errs.append(float(np.mean(np.abs(ctrl.last_e_hat - e_true))))
            obs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, obs, term or trunc)
            steps += 1
            if info.get("collision"):
                coll, ckind = True, info.get("collision_kind") or ""
            if term or trunc:
                break
        st = ctrl.spike_stats()
        rows.append({
            "arm": arm_name, "cond": cond, "net": net_id, "seed": seed, "ep": ep, "env_seed": env_seed,
            "reached": int(bool(info.get("reached"))),
            "collision": int(coll), "collision_kind": ckind,
            "fell": int(bool(info.get("fell"))),
            "timeout": int((not info.get("reached")) and (not coll) and (not info.get("fell"))),
            "steps": steps,
            "spikes_per_dec": round(float(st["spikes_per_decision"]), 2),
            "adapter_rate": round(float(ctrl.adapter_rate()), 5) if hasattr(ctrl, "adapter_rate") else 0.0,
            "z_norm": round(float(np.mean(z_norms)), 4) if z_norms else 0.0,
            "e_mae": round(float(np.mean(e_errs)), 4) if e_errs else -1.0,
        })
    env.close()
    del ctrl, env
    gc.collect()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms-json", required=True)
    ap.add_argument("--conds", required=True, help="comma-separated conditions")
    ap.add_argument("--nets", default="0,1,2")
    ap.add_argument("--seed0", type=int, default=62000)
    ap.add_argument("--n-seeds", type=int, default=40)
    ap.add_argument("--n-eps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    arms = json.loads(Path(args.arms_json).read_text())
    conds = [c.strip() for c in args.conds.split(",") if c.strip()]
    nets = [int(x) for x in args.nets.split(",")]
    seeds = list(range(args.seed0, args.seed0 + args.n_seeds))

    tasks = []
    for cond in conds:
        for arm_name, arm_spec in arms.items():
            for net_id in nets:
                for seed in seeds:
                    tasks.append((arm_name, arm_spec, cond, net_id, seed, args.n_eps))

    out_path = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(eval_unit, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            all_rows.extend(fut.result())
            done += 1
            if done % max(1, len(tasks) // 10) == 0 or done == len(tasks):
                print(f"[{done:4d}/{len(tasks)}] units ({len(all_rows)} eps) elapsed={time.time()-t0:.1f}s", flush=True)

    all_rows.sort(key=lambda r: (r["cond"], r["arm"], r["net"], r["seed"], r["ep"]))
    fields = ["arm", "cond", "net", "seed", "ep", "env_seed", "reached", "collision", "collision_kind",
              "fell", "timeout", "steps", "spikes_per_dec", "adapter_rate", "z_norm", "e_mae"]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)

    # Quick summary printout
    print("\n=== SUMMARY (success %) ===", flush=True)
    for cond in conds:
        line = [f"{cond:16s}"]
        for arm_name in arms:
            rs = [r["reached"] for r in all_rows if r["cond"] == cond and r["arm"] == arm_name]
            line.append(f"{arm_name}={100*np.mean(rs):5.1f}%")
        print(" | ".join(line), flush=True)


if __name__ == "__main__":
    main()
