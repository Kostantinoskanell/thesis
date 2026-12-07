"""L-RTMA Heavy Closed-Loop Evaluator:
  Mode 1 (--mode loco): 10-condition isolated 50 Hz locomotion suite (exact L9/L-B protocol)
  Mode 2 (--mode fullstack): Full-stack Go2NavEnv navigation (Frozen SNN v2 Navigator + L-RTMA Spiking Walker)
                             on E2b actuator_asym (FL+RL x 0.6) & weak RL x 0.5!
"""
from __future__ import annotations

import argparse
import csv
import gc
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from nmc.locomotion.l9_io import load_policy
from nmc.locomotion.l9_protocol import CANONICAL, NOVEL
from nmc.locomotion.lb_adapt import RSTDPPopSAN
from nmc.locomotion.lrtma import E_BODY_DIM, LRTMAWalker, shift_to_e_body
from nmc.locomotion.mujoco_walker import (
    ACT_LEGS,
    ACTION_SCALE,
    Episode,
    FALL_HEIGHT,
    FALL_UPZ,
    N_SUBSTEPS,
    SETTLE,
)
from lrtma_collect import PerEnvBodyShiftBatch

# 10 Heavy Locomotion Conditions (6 in-family / symmetric + 4 zero-shot OOD!)
LOCO_CONDS: dict[str, dict] = {
    "none":              {"gains": [1.0, 1.0, 1.0, 1.0], "mu": 0.60, "pay": 0.0, "px": 0.0},
    "weak_RL_0.6":       {"gains": [1.0, 1.0, 1.0, 0.60], "mu": 0.60, "pay": 0.0, "px": 0.0},
    "weak_FR_0.5":       {"gains": [0.50, 1.0, 1.0, 1.0], "mu": 0.60, "pay": 0.0, "px": 0.0},
    "weak_FL_0.5":       {"gains": [1.0, 0.50, 1.0, 1.0], "mu": 0.60, "pay": 0.0, "px": 0.0},
    "weak_RL_0.35":      {"gains": [1.0, 1.0, 1.0, 0.35], "mu": 0.60, "pay": 0.0, "px": 0.0},      # OOD extreme
    "weak_FL_RL_0.6":    {"gains": [1.0, 0.60, 1.0, 0.60], "mu": 0.60, "pay": 0.0, "px": 0.0},     # OOD E2b dual-leg!
    "weak_FR_RL_0.55":   {"gains": [0.55, 1.0, 1.0, 0.55], "mu": 0.60, "pay": 0.0, "px": 0.0},     # OOD diagonal dual!
    "mid_stride_injury": {"dynamic": True},                                                         # OOD 3-phase!
    "ice_0.15":          {"gains": [1.0, 1.0, 1.0, 1.0], "mu": 0.15, "pay": 0.0, "px": 0.0},
    "payload_4kg":       {"gains": [1.0, 1.0, 1.0, 1.0], "mu": 0.60, "pay": 4.0, "px": 0.12},
}


def apply_cond_to_batch(env: PerEnvBodyShiftBatch, cond: str, step_idx: int) -> np.ndarray:
    """Update env physical params at step_idx and return ground-truth e_body (6,)."""
    sp = LOCO_CONDS[cond]
    if sp.get("dynamic"):
        # Phase 1: 0-5s (0..250) healthy | Phase 2: 5-12s (250..600) RL x 0.5 | Phase 3: 12-20s (600..1000) FR x 0.5
        if step_idx < 250:
            gains = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        elif step_idx < 600:
            gains = np.array([1.0, 1.0, 1.0, 0.50], dtype=np.float32)
        else:
            gains = np.array([0.50, 1.0, 1.0, 1.0], dtype=np.float32)
        env.env_leg_gains[:] = gains
        env.env_friction[:] = 0.60
        env.env_payload_kg[:] = 0.0
        env.env_payload_x[:] = 0.0
        return shift_to_e_body(gains, 0.60, 0.0)
    gains = np.array(sp["gains"], dtype=np.float32)
    env.env_leg_gains[:] = gains
    env.env_friction[:] = float(sp["mu"])
    env.env_payload_kg[:] = float(sp["pay"])
    env.env_payload_x[:] = float(sp["px"])
    return shift_to_e_body(gains, float(sp["mu"]), float(sp["pay"]))


def build_loco_episodes(seed_start: int = 71000, n_seeds_per_cmd: int = 2) -> list[Episode]:
    all_cmds = {**CANONICAL, **NOVEL}  # 16 commands (10 canonical + 6 novel)
    eps = []
    for k, c in all_cmds.items():
        for s in range(n_seeds_per_cmd):
            eps.append(Episode(cmd=c, seed=seed_start + s, tag=k))
    return eps  # 32 episodes per walker seed -> 96 paired episodes per arm x cond


def build_walker(arm: str, walker_seed: int, n_envs: int, eval_seed: int,
                 oracle_fn=None, record_traces: bool = False):
    import torch
    torch.set_num_threads(1)
    base = ROOT / f"assets/lrtma/t2c_sp_s{walker_seed}.pt"
    s1 = ROOT / f"assets/lrtma/s1_popsan_tm_s{walker_seed}.pt"
    if arm == "Frozen":
        return load_policy(str(base))
    if arm == "L-RSTDP":
        net = load_policy(str(base))
        return RSTDPPopSAN.from_net(net, B=n_envs, eta=0.05)
    if arm == "L-Oracle-TM":
        return LRTMAWalker(base, s1, None, adapter_kind="oracle", seed=eval_seed,
                           use_manifold=False, phys_scale=0.85,
                           oracle_fn=oracle_fn, record_traces=record_traces, name=arm)
    if arm == "L-ReS-RMA":
        ad = ROOT / f"assets/lrtma/s2_res_rma_s{walker_seed}.pt"
        return LRTMAWalker(base, s1, ad, adapter_kind="res_rma", seed=eval_seed,
                           use_manifold=False, phys_scale=0.85,
                           record_traces=record_traces, name=arm)
    if arm == "L-ReS-RMA-INT8":
        ad = ROOT / f"assets/lrtma/s2_res_rma_s{walker_seed}.pt"
        return LRTMAWalker(base, s1, ad, adapter_kind="res_rma_int8", quantize_int8=True,
                           seed=eval_seed, use_manifold=False, phys_scale=0.85,
                           record_traces=record_traces, name=arm)
    if arm == "L-ReS-RMA-Shuf":
        ad = ROOT / f"assets/lrtma/s2_res_rma_s{walker_seed}.pt"
        return LRTMAWalker(base, s1, ad, adapter_kind="res_rma", shuffle_reaff=True,
                           seed=eval_seed, use_manifold=False, phys_scale=0.85,
                           record_traces=record_traces, name=arm)
    if arm == "L-Re-SMA":
        ad = ROOT / f"assets/lrtma/s2_re_sma_s{walker_seed}.pt"
        return LRTMAWalker(base, s1, ad, adapter_kind="re_sma", seed=eval_seed,
                           use_manifold=False, phys_scale=0.85,
                           record_traces=record_traces, name=arm)
    if arm == "L-CNN-RMA":
        ad = ROOT / f"assets/lrtma/s2_cnn_rma_s{walker_seed}.pt"
        return LRTMAWalker(base, s1, ad, adapter_kind="cnn_rma", seed=eval_seed,
                           use_manifold=False, phys_scale=0.85,
                           record_traces=record_traces, name=arm)
    if arm == "L-Raw-S-RMA":
        ad = ROOT / f"assets/lrtma/s2_raw_s_rma_s{walker_seed}.pt"
        return LRTMAWalker(base, s1, ad, adapter_kind="raw_s_rma", seed=eval_seed,
                           use_manifold=False, phys_scale=0.85,
                           record_traces=record_traces, name=arm)
    raise ValueError(f"unknown arm {arm!r}")


def _run_loco_job(task: tuple) -> list[dict]:
    arm, cond, wseed, seed_start, n_seeds_cmd, n_steps = task
    eps = build_loco_episodes(seed_start, n_seeds_cmd)
    B = len(eps)
    env = PerEnvBodyShiftBatch(B)
    cur_e = [np.zeros(E_BODY_DIM, dtype=np.float32)]
    pol = build_walker(arm, wseed, B, eval_seed=seed_start + 17 * wseed,
                       oracle_fn=lambda n: np.repeat(cur_e[0][None, :], n, axis=0))

    for i, ep in enumerate(eps):
        env.reset_env(i, np.random.default_rng(ep.seed), randomize=True)
        env.cmd[i] = ep.cmd
    pol.reset(B)

    alive = np.ones(B, dtype=bool)
    fall_step = np.full(B, -1, dtype=np.int32)
    VB = np.zeros((n_steps, B, 2), dtype=np.float64)
    WZ = np.zeros((n_steps, B), dtype=np.float64)
    CMD = np.zeros((n_steps, B, 3), dtype=np.float64)
    H = np.zeros((n_steps, B), dtype=np.float64)
    e_errs = np.zeros(B, dtype=np.float64)
    e_cnt = np.zeros(B, dtype=np.int32)

    for t in range(n_steps):
        cur_e[0] = apply_cond_to_batch(env, cond, t)
        obs = env.obs()
        act = pol.act(obs)
        if hasattr(pol, "last_e_hat") and t >= 50:
            err = np.mean(np.abs(pol.last_e_hat - cur_e[0][None, :]), axis=1)
            e_errs[alive] += err[alive]
            e_cnt[alive] += 1
        env.step(act, active=alive)
        h, upz, _, vb, wz = env.base_quantities()
        VB[t], WZ[t], CMD[t], H[t] = vb, wz, env.cmd, h
        fell = alive & ((upz < FALL_UPZ) | (h < FALL_HEIGHT))
        fall_step[fell] = t
        alive &= ~fell
        if hasattr(pol, "on_dead"):
            pol.on_dead(~alive)
        if not alive.any():
            break

    ad_rate = float(pol.adapter_rate()) if hasattr(pol, "adapter_rate") else 0.0
    rows = []
    for i, ep in enumerate(eps):
        L = n_steps if fall_step[i] < 0 else int(fall_step[i]) + 1
        fell_b = int(fall_step[i] >= 0)
        if L > SETTLE:
            st = slice(SETTLE, L)
            xy_err = float(np.linalg.norm(VB[st, i] - CMD[st, i, :2], axis=1).mean())
            wz_err = float(np.abs(WZ[st, i] - CMD[st, i, 2]).mean())
            wz_signed = float((WZ[st, i] - CMD[st, i, 2]).mean())
        else:
            xy_err, wz_err, wz_signed = 9.99, 9.99, 0.0
        task_fail = int(fell_b or (xy_err > 0.35))
        rows.append({
            "arm": arm, "cond": cond, "walker_seed": wseed, "cmd_tag": ep.tag,
            "ep_seed": ep.seed, "fell": fell_b, "task_fail": task_fail,
            "steps": L, "xy_err": round(xy_err, 4), "wz_err": round(wz_err, 4),
            "wz_signed": round(wz_signed, 4),
            "e_mae": round(float(e_errs[i] / max(e_cnt[i], 1)), 4),
            "adapter_rate": round(ad_rate, 5),
        })
    del pol, env
    gc.collect()
    return rows


# ------------------------------------------------------------------ Mode 2: Full-Stack Navigation Integration
def _run_fullstack_unit(task: tuple) -> list[dict]:
    """Plug our L-RTMA spiking walker directly into Go2NavEnv under Frozen SNN v2 Navigator!"""
    arm, cond, net_id, seed, n_eps = task
    import torch
    torch.set_num_threads(1)
    from nmc.controllers.snn_v2 import SNNv2Controller, snn_v2_path
    from nmc.envs.go2_nav_env import Go2NavConfig, Go2NavEnv

    if cond == "nav_actuator_asym":
        # Exact E2b actuator_asym: FL+RL x 0.6 at onset 3.0 s!
        cfg = Go2NavConfig(shift_type="actuator_asym", asym_legs=("FL", "RL"), asym_scale=0.6,
                           shift_time_s=3.0, episode_len_s=60.0)
        e_sh = shift_to_e_body(np.array([1.0, 0.6, 1.0, 0.6], np.float32), 0.6, 0.0)
    elif cond == "nav_weak_RL_0.5":
        cfg = Go2NavConfig(shift_type="actuator_asym", asym_legs=("RL",), asym_scale=0.5,
                           shift_time_s=3.0, episode_len_s=60.0)
        e_sh = shift_to_e_body(np.array([1.0, 1.0, 1.0, 0.5], np.float32), 0.6, 0.0)
    elif cond == "nav_none":
        cfg = Go2NavConfig(shift_type="actuator_asym", asym_legs=("RL",), asym_scale=1.0,
                           shift_time_s=9999.0, episode_len_s=60.0)
        e_sh = np.zeros(E_BODY_DIM, dtype=np.float32)
    else:
        raise ValueError(cond)

    env = Go2NavEnv(cfg)
    nav = SNNv2Controller(snn_v2_path(net_id), seed=seed)
    walker = build_walker(arm, net_id, n_envs=1, eval_seed=seed + 99 * net_id,
                          oracle_fn=lambda n: np.repeat((e_sh if env._shifted else np.zeros(E_BODY_DIM, np.float32))[None, :], n, axis=0))

    # Swap Go2RLWalker's policy with our spiking walker cleanly (additive, zero edits to Go2RLWalker!)
    class _WalkerAdapter:
        def __call__(self, obs_1d):
            return walker.act(np.asarray(obs_1d, dtype=np.float32)[None, :])[0]
        def act(self, obs_1d):
            return self.__call__(obs_1d)
    env.bot.policy = _WalkerAdapter()

    rows = []
    for ep in range(n_eps):
        env_seed = 100 * seed + ep
        obs, _ = env.reset(seed=env_seed)
        nav.reset_episode()
        walker.reset(1)
        steps, coll, ckind = 0, False, ""
        while True:
            a = nav.act(obs)
            obs, r, term, trunc, info = env.step(a)
            nav.observe(r, obs, term or trunc)
            steps += 1
            if info.get("collision"):
                coll, ckind = True, info.get("collision_kind") or ""
            if term or trunc:
                break
        rows.append({
            "arm": arm, "cond": cond, "net": net_id, "seed": seed, "ep": ep, "env_seed": env_seed,
            "reached": int(bool(info.get("reached"))),
            "collision": int(coll), "collision_kind": ckind,
            "fell": int(bool(info.get("fell"))),
            "steps": steps,
            "adapter_rate": round(float(walker.adapter_rate()), 5) if hasattr(walker, "adapter_rate") else 0.0,
        })
    env.close()
    del nav, walker, env
    gc.collect()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["loco", "fullstack"], required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--conds", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--seed-start", type=int, default=71000)
    ap.add_argument("--n-seeds-cmd", type=int, default=2)
    ap.add_argument("--n-nav-seeds", type=int, default=15)
    ap.add_argument("--n-eps", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_p = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.mode == "loco":
        tasks = [(a, c, ws, args.seed_start, args.n_seeds_cmd, 1000)
                 for c in args.conds for a in args.arms for ws in args.seeds]
        print(f"L-RTMA loco eval: {len(tasks)} batches ({len(tasks)*16*args.n_seeds_cmd} eps) workers={args.workers}", flush=True)
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_run_loco_job, t) for t in tasks]
            for k, f in enumerate(as_completed(futs), 1):
                rows.extend(f.result())
                if k % 30 == 0 or k == len(tasks):
                    print(f"  [{k}/{len(tasks)} batches | {len(rows)} eps | {time.time()-t0:.1f}s]", flush=True)
        rows.sort(key=lambda r: (r["cond"], r["arm"], r["walker_seed"], r["cmd_tag"], r["ep_seed"]))
        fields = ["arm", "cond", "walker_seed", "cmd_tag", "ep_seed", "fell", "task_fail",
                  "steps", "xy_err", "wz_err", "wz_signed", "e_mae", "adapter_rate"]
        with open(out_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(rows)
        print("\nLoco Summary (task_fail % / fell %):", flush=True)
        for c in args.conds:
            parts = []
            for a in args.arms:
                sub = [r for r in rows if r["cond"] == c and r["arm"] == a]
                parts.append(f"{a}={100*np.mean([r['task_fail'] for r in sub]):4.1f}/{100*np.mean([r['fell'] for r in sub]):4.1f}")
            print(f"  {c:18s}: " + "  ".join(parts), flush=True)
    else:
        tasks = [(a, c, n, s, args.n_eps)
                 for c in args.conds for a in args.arms for n in args.seeds
                 for s in range(args.seed_start, args.seed_start + args.n_nav_seeds)]
        print(f"L-RTMA full-stack nav eval: {len(tasks)} units ({len(tasks)*args.n_eps} eps) workers={args.workers}", flush=True)
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_run_fullstack_unit, t) for t in tasks]
            for k, f in enumerate(as_completed(futs), 1):
                rows.extend(f.result())
                if k % 60 == 0 or k == len(tasks):
                    print(f"  [{k}/{len(tasks)} units | {len(rows)} eps | {time.time()-t0:.1f}s]", flush=True)
        rows.sort(key=lambda r: (r["cond"], r["arm"], r["net"], r["seed"], r["ep"]))
        fields = ["arm", "cond", "net", "seed", "ep", "env_seed", "reached", "collision",
                  "collision_kind", "fell", "steps", "adapter_rate"]
        with open(out_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(rows)
        print("\nFull-Stack Navigation Summary (reached % / fell %):", flush=True)
        for c in args.conds:
            parts = []
            for a in args.arms:
                sub = [r for r in rows if r["cond"] == c and r["arm"] == a]
                parts.append(f"{a}={100*np.mean([r['reached'] for r in sub]):4.1f}/{100*np.mean([r['fell'] for r in sub]):4.1f}")
            print(f"  {c:18s}: " + "  ".join(parts), flush=True)


if __name__ == "__main__":
    main()
