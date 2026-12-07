"""RTMA v2 Heavy Paired Closed-Loop Evaluator (14-condition stress suite + dose-response sweeps).

100% additive; never modifies Go2NavEnv or v1 archive scripts.
Supports:
  - Batch A (8 symmetric in-family + extreme OOD severities):
      none, steer_pos (+0.7), steer_neg (-0.7), steer_extreme (+0.95 OOD),
      lidar_yaw_pos (+30), lidar_yaw_neg (-30), lidar_yaw_45 (+45 OOD), cmd_latency (25)
  - Batch B (6 zero-shot OOD compound & non-stationary schedules):
      compound_sb_lat, compound_sb_yaw, triple_shift (ALL 3 AT ONCE!),
      steer_flip (+0.7 -> -0.7 at 12s), yaw_flip (+30 -> -30 at 12s),
      onset_offset_onset (nom 0-8s -> steer +0.7 8-20s -> healed 20-30s -> yaw -30 30-60s)
  - Batch C (continuous dose-response extra severities):
      steer_m095, steer_m045, steer_m025, steer_p025, steer_p045,
      yaw_m45, yaw_m15, yaw_p15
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


class HeavyRTMAEnv(Go2NavEnv):
    """Additive subclass for compound, triple, flipping, and onset-offset-onset shifts."""

    def __init__(self, mode: str, onset_s: float = 3.0):
        self.heavy_mode = str(mode)
        if mode == "compound_sb_lat":
            cfg = Go2NavConfig(shift_type="cmd_latency", cmd_latency_steps=15,
                               steer_bias_rad_s=0.7, shift_time_s=onset_s, episode_len_s=60.0)
        elif mode == "compound_sb_yaw":
            cfg = Go2NavConfig(shift_type="lidar_yaw", lidar_yaw_deg=25.0,
                               steer_bias_rad_s=0.7, shift_time_s=onset_s, episode_len_s=60.0)
        elif mode == "triple_shift":
            cfg = Go2NavConfig(shift_type="lidar_yaw", lidar_yaw_deg=25.0,
                               cmd_latency_steps=15, steer_bias_rad_s=0.6,
                               shift_time_s=onset_s, episode_len_s=60.0)
        elif mode == "steer_flip":
            cfg = Go2NavConfig(shift_type="steer_bias", steer_bias_rad_s=0.7,
                               shift_time_s=onset_s, episode_len_s=60.0)
        elif mode == "yaw_flip":
            cfg = Go2NavConfig(shift_type="lidar_yaw", lidar_yaw_deg=30.0,
                               shift_time_s=onset_s, episode_len_s=60.0)
        elif mode == "onset_offset_onset":
            # Phase 1: 0-8s nominal; Phase 2: 8-20s steer +0.7; Phase 3: 20-30s healed; Phase 4: 30-60s yaw -30
            cfg = Go2NavConfig(shift_type="lidar_yaw", lidar_yaw_deg=-30.0,
                               steer_bias_rad_s=0.7, shift_time_s=30.0, episode_len_s=60.0)
        else:
            raise ValueError(f"unknown heavy mode {mode!r}")
        super().__init__(cfg)

    def reset(self, seed: int | None = None):
        if self.heavy_mode == "steer_flip":
            self.cfg.steer_bias_rad_s = 0.7
        elif self.heavy_mode == "yaw_flip":
            self.cfg.lidar_yaw_deg = 30.0
        elif self.heavy_mode == "onset_offset_onset":
            self.cfg.lidar_yaw_deg = -30.0
            self.cfg.steer_bias_rad_s = 0.7
        return super().reset(seed=seed)

    def current_e_phys(self) -> np.ndarray:
        """Exact normalized [steer/0.7, lat/25, yaw/30] active at current env time self.t."""
        m = self.heavy_mode
        if m == "onset_offset_onset":
            if 8.0 <= self.t < 20.0:
                return np.array([0.7 / PRIV_SCALES[0], 0.0, 0.0], dtype=np.float32)
            if self.t >= 30.0:
                return np.array([0.0, 0.0, -30.0 / PRIV_SCALES[2]], dtype=np.float32)
            return np.zeros(3, dtype=np.float32)
        if not self._shifted:
            return np.zeros(3, dtype=np.float32)
        if m == "compound_sb_lat":
            return np.array([0.7 / PRIV_SCALES[0], 15.0 / PRIV_SCALES[1], 0.0], dtype=np.float32)
        if m == "compound_sb_yaw":
            return np.array([0.7 / PRIV_SCALES[0], 0.0, 25.0 / PRIV_SCALES[2]], dtype=np.float32)
        if m == "triple_shift":
            return np.array([0.6 / PRIV_SCALES[0], 15.0 / PRIV_SCALES[1], 25.0 / PRIV_SCALES[2]], dtype=np.float32)
        if m == "steer_flip":
            val = -0.7 if self.t >= 12.0 else 0.7
            return np.array([val / PRIV_SCALES[0], 0.0, 0.0], dtype=np.float32)
        if m == "yaw_flip":
            val = -30.0 if self.t >= 12.0 else 30.0
            return np.array([0.0, 0.0, val / PRIV_SCALES[2]], dtype=np.float32)
        return np.zeros(3, dtype=np.float32)

    def step(self, action: int):
        m = self.heavy_mode
        if m == "steer_flip":
            self.cfg.steer_bias_rad_s = -0.7 if self.t >= 12.0 else 0.7
            return super().step(action)
        if m == "yaw_flip":
            self.cfg.lidar_yaw_deg = -30.0 if self.t >= 12.0 else 30.0
            return super().step(action)
        if m == "onset_offset_onset":
            vx, vy, om = ACTIONS[int(action)]
            if 8.0 <= self.t < 20.0:
                om = om + self.cfg.steer_bias_rad_s
            self.bot.set_command(vx, vy, om)
            for _ in range(self._ticks_per_step):
                self._advance_dynamic(0.02)
                self.bot.step()
            self.t += self.dt
            self._shifted = (self.t >= 30.0)
            return self._finish_step()
        if m in ("compound_sb_lat", "triple_shift"):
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
        if m == "compound_sb_yaw":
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


# All 14 primary conditions + 8 extra dose-response severities
COND_SPECS: dict[str, dict] = {
    # Batch A: Symmetric In-Family & Extreme OOD Severities
    "none":            {"kind": "std", "shift": "none",        "sev": 0.0},
    "steer_pos":       {"kind": "std", "shift": "steer_bias",  "sev": +0.7},
    "steer_neg":       {"kind": "std", "shift": "steer_bias",  "sev": -0.7},
    "steer_extreme":   {"kind": "std", "shift": "steer_bias",  "sev": +0.95},
    "lidar_yaw_pos":   {"kind": "std", "shift": "lidar_yaw",   "sev": +30.0},
    "lidar_yaw_neg":   {"kind": "std", "shift": "lidar_yaw",   "sev": -30.0},
    "lidar_yaw_45":    {"kind": "std", "shift": "lidar_yaw",   "sev": +45.0},
    "cmd_latency":     {"kind": "std", "shift": "cmd_latency", "sev": 25.0},
    # Batch B: Zero-Shot OOD Compound & Non-Stationary Chaos
    "compound_sb_lat":    {"kind": "heavy"},
    "compound_sb_yaw":    {"kind": "heavy"},
    "triple_shift":       {"kind": "heavy"},
    "steer_flip":         {"kind": "heavy"},
    "yaw_flip":           {"kind": "heavy"},
    "onset_offset_onset": {"kind": "heavy"},
    # Batch C: Extra Dose-Response Severities
    "steer_m095":      {"kind": "std", "shift": "steer_bias",  "sev": -0.95},
    "steer_m045":      {"kind": "std", "shift": "steer_bias",  "sev": -0.45},
    "steer_m025":      {"kind": "std", "shift": "steer_bias",  "sev": -0.25},
    "steer_p025":      {"kind": "std", "shift": "steer_bias",  "sev": +0.25},
    "steer_p045":      {"kind": "std", "shift": "steer_bias",  "sev": +0.45},
    "yaw_m45":         {"kind": "std", "shift": "lidar_yaw",   "sev": -45.0},
    "yaw_m15":         {"kind": "std", "shift": "lidar_yaw",   "sev": -15.0},
    "yaw_p15":         {"kind": "std", "shift": "lidar_yaw",   "sev": +15.0},
}


def build_env(cond: str):
    sp = COND_SPECS[cond]
    if sp["kind"] == "std":
        return make_env(sp["shift"], make_env_cfg(sp["shift"], sp["sev"], 3.0))
    return HeavyRTMAEnv(cond, onset_s=3.0)


def oracle_e_phys(cond: str, env) -> np.ndarray:
    sp = COND_SPECS[cond]
    if sp["kind"] == "heavy":
        return env.current_e_phys()
    if not env._shifted:
        return np.zeros(3, dtype=np.float32)
    sh, sev = sp["shift"], float(sp["sev"])
    if sh == "steer_bias":
        return np.array([sev / PRIV_SCALES[0], 0.0, 0.0], dtype=np.float32)
    if sh == "cmd_latency":
        return np.array([0.0, sev / PRIV_SCALES[1], 0.0], dtype=np.float32)
    if sh == "lidar_yaw":
        return np.array([0.0, 0.0, sev / PRIV_SCALES[2]], dtype=np.float32)
    return np.zeros(3, dtype=np.float32)


def build_controller(arm: str, net_id: int, seed: int, env, cond: str,
                     record_spikes: bool = False):
    import torch
    torch.set_num_threads(1)
    from nmc.controllers.rtma import RTMAController
    from nmc.controllers.snn_v2 import SNNv2Controller, snn_v2_path
    from nmc.controllers.thresh_integral import ThreshIntegralSNNv2

    ckpt = snn_v2_path(net_id)
    s1 = ROOT / f"assets/rtma/s1_jrtma_net{net_id}.pt"
    if arm == "Frozen":
        return SNNv2Controller(ckpt, seed=seed)
    if arm == "D34-Integral":
        return ThreshIntegralSNNv2(
            ckpt, seed=seed, eta=2.0 ** -10, gate_beta=0.05, gate_lo=0.25, gate_hi=0.50,
            eta_i=2.0 ** -9, lam_i=2.0 ** -8, i_max=2.0 ** -3,
        )
    if arm == "Oracle-TM":
        return RTMAController(ckpt, s1, None, adapter_kind="oracle", seed=seed,
                              e_clip=1.8, oracle_fn=lambda: oracle_e_phys(cond, env))
    if arm == "ReS-RMA-v2":
        ad = ROOT / f"assets/rtma/s2_res_rma_v2_net{net_id}.pt"
        return RTMAController(ckpt, s1, ad, adapter_kind="res_rma_v2", seed=seed,
                              e_clip=1.8, record_spikes=record_spikes)
    if arm == "ReS-RMA-v2-INT8":
        ad = ROOT / f"assets/rtma/s2_res_rma_v2_net{net_id}.pt"
        return RTMAController(ckpt, s1, ad, adapter_kind="res_rma_v2_int8", seed=seed,
                              e_clip=1.8, quantize_int8=True, record_spikes=record_spikes)
    if arm == "ReS-RMA-v2-Shuf":
        ad = ROOT / f"assets/rtma/s2_res_rma_v2_net{net_id}.pt"
        return RTMAController(ckpt, s1, ad, adapter_kind="res_rma_v2", seed=seed,
                              e_clip=1.8, shuffle_reaff=True)
    if arm == "Re-SMA-v2":
        ad = ROOT / f"assets/rtma/s2_re_sma_v2_net{net_id}.pt"
        return RTMAController(ckpt, s1, ad, adapter_kind="re_sma_v2", seed=seed,
                              e_clip=1.8, record_spikes=record_spikes)
    if arm == "CNN-RMA":
        ad = ROOT / f"assets/rtma/s2_cnn_rma_jrtma_net{net_id}.pt"
        return RTMAController(ckpt, s1, ad, adapter_kind="cnn_rma", seed=seed, e_clip=1.8)
    raise ValueError(f"unknown arm {arm!r}")


def _run_unit(task: tuple) -> list[dict]:
    arm, cond, net_id, seed, n_eps = task
    env = build_env(cond)
    ctrl = build_controller(arm, net_id, seed, env, cond)
    rows = []
    for ep in range(n_eps):
        env_seed = 100 * seed + ep
        obs, _ = env.reset(seed=env_seed)
        ctrl.reset_episode()
        sp0 = getattr(ctrl, "adapter_spikes_total", 0.0)
        sl0 = getattr(ctrl, "adapter_slots_total", 0)

        done = False
        steps = 0
        coll, ckind = False, ""
        e_errs = []
        z_norms = []
        info = {"reached": False, "collision": False, "fell": False, "collision_kind": None}
        while not done:
            a = ctrl.act(obs)
            if hasattr(ctrl, "last_e_hat"):
                e_true = oracle_e_phys(cond, env)
                if np.linalg.norm(e_true) > 1e-6:
                    e_errs.append(np.abs(ctrl.last_e_hat - e_true))
                z_norms.append(float(np.linalg.norm(ctrl.last_z)))
            obs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, obs, term or trunc)
            steps += 1
            if info.get("collision"):
                coll, ckind = True, info.get("collision_kind") or ""
            done = bool(term or trunc)

        sp_d = getattr(ctrl, "adapter_spikes_total", 0.0) - sp0
        sl_d = getattr(ctrl, "adapter_slots_total", 0) - sl0
        st = ctrl.spike_stats()
        rows.append({
            "arm": arm,
            "cond": cond,
            "net": net_id,
            "seed": seed,
            "ep": ep,
            "env_seed": env_seed,
            "reached": int(bool(info.get("reached"))),
            "collision": int(coll),
            "collision_kind": ckind,
            "fell": int(bool(info.get("fell"))),
            "steps": steps,
            "snn_spikes_per_dec": round(float(st["spikes_per_decision"]), 2),
            "adapter_rate": round(sp_d / max(sl_d, 1), 5),
            "mean_z_norm": round(float(np.mean(z_norms)) if z_norms else 0.0, 4),
            "e_mae": round(float(np.mean(e_errs)) if e_errs else 0.0, 4),
        })
    env.close()
    del ctrl, env
    gc.collect()
    return rows


FIELDNAMES = [
    "arm", "cond", "net", "seed", "ep", "env_seed", "reached", "collision",
    "collision_kind", "fell", "steps", "snn_spikes_per_dec", "adapter_rate",
    "mean_z_norm", "e_mae",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--conds", nargs="+", required=True)
    ap.add_argument("--nets", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--seed-start", type=int, default=63000)
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--n-eps", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tasks = []
    for cond in args.conds:
        for arm in args.arms:
            for n in args.nets:
                for s in range(args.seed_start, args.seed_start + args.n_seeds):
                    tasks.append((arm, cond, n, s, args.n_eps))

    t0 = time.time()
    print(f"RTMA v2 eval: {len(tasks)} units ({len(tasks)*args.n_eps} eps) "
          f"workers={args.workers} -> {out_path}", flush=True)
    all_rows = []
    done_n = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_unit, t) for t in tasks]
        for f in as_completed(futs):
            all_rows.extend(f.result())
            done_n += 1
            if done_n % 120 == 0 or done_n == len(tasks):
                dt = time.time() - t0
                print(f"  [{done_n}/{len(tasks)} units | {len(all_rows)} eps | {dt:.1f}s]", flush=True)

    all_rows.sort(key=lambda r: (r["cond"], r["arm"], r["net"], r["seed"], r["ep"]))
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(all_rows)

    print("\nSummary (success %):", flush=True)
    for cond in args.conds:
        parts = []
        for arm in args.arms:
            rs = [r["reached"] for r in all_rows if r["cond"] == cond and r["arm"] == arm]
            if rs:
                parts.append(f"{arm}={100*np.mean(rs):.1f}%")
        print(f"  {cond:18s}: " + "  ".join(parts), flush=True)


if __name__ == "__main__":
    main()
