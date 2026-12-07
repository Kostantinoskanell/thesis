"""RTMA data collection: multi-shift episodes labelled by ShiftAwareMPCTeacher.

Collects clean, shift-aware trajectories across:
  - clean / none (20%)
  - steer_bias  b ~ U(-0.9, +0.9) rad/s, onset ~ U(0, 8) s (27%)
  - cmd_latency k ~ U(1, 30) steps,      onset ~ U(0, 8) s (26%)
  - lidar_yaw   phi ~ U(-36, +36) deg,   onset ~ U(0, 8) s (27%)

HELD OUT from training (NEVER collected here):
  - compound simultaneous shifts (steer_bias + cmd_latency, steer_bias + lidar_yaw)
  - physical body shifts (actuator_asym)
  - mid-episode sign reversals (steer_flip)

Seeds: SEED0 + 1000 * rid + i with SEED0 = 11_000_000 (disjoint from all archived experiments,
screening 61000..61019, and evaluation 62000..62039).

Stores exact per-step privileged e_phys(t) = [0, 0, 0] while t < onset, and
[b/0.7, k/25.0, phi/30.0] once env._shifted is True, plus pre-extracted onboard reafference
(L, 24), raw ablation features (L, 14), and SNN v2 encoded input (L, 105) for fast GPU training.
"""
from __future__ import annotations

import argparse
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

DATA_DIR = ROOT / "data" / "rtma"
SEED0 = 11_000_000

KINDS = ("none", "steer_bias", "cmd_latency", "lidar_yaw")
KIND_PROBS = (0.20, 0.27, 0.26, 0.27)


def sample_condition(rng: np.random.Generator) -> dict:
    kind = str(rng.choice(KINDS, p=KIND_PROBS))
    c = {"kind": kind, "mag": 0.0, "onset_s": 0.0}
    if kind == "steer_bias":
        # Sample away from tiny near-zero values half the time so strong shifts are well covered
        mag = float(rng.uniform(0.15, 0.90) * rng.choice([-1.0, 1.0]))
        c["mag"] = mag
        c["onset_s"] = float(rng.uniform(0.0, 8.0))
    elif kind == "cmd_latency":
        c["mag"] = float(int(rng.integers(4, 31)))
        c["onset_s"] = float(rng.uniform(0.0, 8.0))
    elif kind == "lidar_yaw":
        mag = float(rng.uniform(8.0, 36.0) * rng.choice([-1.0, 1.0]))
        c["mag"] = mag
        c["onset_s"] = float(rng.uniform(0.0, 8.0))
    return c


def run_episode(ep_seed: int, dart_eps: float = 0.0, student_s1: str = "",
                student_net: int = 0, motor_only: bool = False) -> dict:
    import torch
    torch.set_num_threads(1)
    from nmc.controllers.mpc_teacher_shift import ShiftAwareMPCTeacher
    from nmc.controllers.rtma import PRIV_SCALES, RTMAController, extract_episode_reafference, unrotate_lidar
    from nmc.controllers.snn_v2 import SNNv2Controller, snn_v2_path
    from nmc.encoding.lidar_events import LidarEventEncoder
    from nmc.encoding.spike_encoding import encode_nav_obs_direct
    from p2_shifts import make_env, make_env_cfg

    rng = np.random.default_rng(ep_seed)
    c = sample_condition(rng)
    if motor_only and c["kind"] == "lidar_yaw":
        c["kind"] = str(rng.choice(["steer_bias", "cmd_latency"]))
        if c["kind"] == "steer_bias":
            c["mag"] = float(rng.uniform(0.15, 0.90) * rng.choice([-1.0, 1.0]))
        else:
            c["mag"] = float(int(rng.integers(4, 31)))
        c["onset_s"] = float(rng.uniform(0.0, 8.0))
    cfg = make_env_cfg(c["kind"], c["mag"], c["onset_s"])
    env = make_env(c["kind"], cfg)
    obs, _ = env.reset(seed=ep_seed)
    teacher = ShiftAwareMPCTeacher()
    teacher.reset(ep_seed)
    ev_enc = LidarEventEncoder("sd:theta=0.01,nmax=3,leak=1.0")

    # Privileged target vector when shifted
    e_active = np.zeros(3, dtype=np.float32)
    if c["kind"] == "steer_bias":
        e_active[0] = float(c["mag"]) / float(PRIV_SCALES[0])
    elif c["kind"] == "cmd_latency":
        e_active[1] = float(c["mag"]) / float(PRIV_SCALES[1])
    elif c["kind"] == "lidar_yaw":
        e_active[2] = float(c["mag"]) / float(PRIV_SCALES[2])

    student = None
    if student_s1 == "frozen":
        student = SNNv2Controller(snn_v2_path(student_net), seed=ep_seed)
        student.reset_episode()
    elif student_s1:
        ofn = lambda: (e_active.copy() if env._shifted else np.zeros(3, dtype=np.float32))
        student = RTMAController(snn_v2_path(student_net), stage1_ckpt=ROOT / student_s1,
                                 adapter_kind="oracle", seed=ep_seed, sensory_realign=True, oracle_fn=ofn)
        student.reset_episode()

    rows_obs, rows_snn, rows_q, rows_at, rows_ax, rows_e = [], [], [], [], [], []
    step = 0
    info = {}
    while True:
        a_t, q = teacher.plan(env)
        if student is not None:
            a_exec = int(student.act(obs))
            # Consistent MPC state update (M12g lesson!): follow the executed action!
            teacher.prev_action = a_exec
        elif dart_eps > 0.0 and rng.random() < dart_eps:
            a_exec = int(rng.integers(0, 4))
            teacher.prev_action = a_exec
        else:
            a_exec = int(a_t)

        # Dual-pathway: for Stage-1 training, snn_in uses realigned LiDAR if lidar_yaw is active
        # while raw obs is kept for ReafferenceExtractor (no feedback cancellation!)
        obs_snn = unrotate_lidar(obs, float(c["mag"])) if (c["kind"] == "lidar_yaw" and env._shifted) else obs
        r_dir = encode_nav_obs_direct(obs_snn, 1)[0]          # (41,)
        r_ev = ev_enc.step(obs_snn)                           # (64,)
        snn_feat = np.concatenate([r_dir, r_ev], axis=0).astype(np.float32)

        rows_obs.append(np.asarray(obs, dtype=np.float32))
        rows_snn.append(snn_feat)
        rows_q.append(np.asarray(q, dtype=np.float32))
        rows_at.append(int(a_t))
        rows_ax.append(int(a_exec))
        rows_e.append(e_active.copy() if env._shifted else np.zeros(3, dtype=np.float32))

        obs, r, term, trunc, info = env.step(a_exec)
        step += 1
        if term or trunc:
            break
    env.close()

    obs_arr = np.asarray(rows_obs, dtype=np.float32)
    ax_arr = np.asarray(rows_ax, dtype=np.int8)
    reaff, raw = extract_episode_reafference(obs_arr, ax_arr)
    del env, teacher
    gc.collect()
    return {
        "obs": obs_arr,
        "snn_in": np.asarray(rows_snn, dtype=np.float32),
        "reaff": reaff,
        "raw": raw,
        "q": np.asarray(rows_q, dtype=np.float32),
        "a_teacher": np.asarray(rows_at, dtype=np.int8),
        "a_exec": ax_arr,
        "e_phys": np.asarray(rows_e, dtype=np.float32),
        "kind": c["kind"],
        "mag": float(c["mag"]),
        "onset_s": float(c["onset_s"]),
        "seed": int(ep_seed),
        "reached": bool(info.get("reached")),
        "collision": bool(info.get("collision")),
        "steps": int(step),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rid", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dart-eps", type=float, default=0.05,
                    help="DART-style action noise for state coverage while keeping MPC state consistent")
    ap.add_argument("--student-s1", default="", help="'frozen' or Stage-1 ckpt path for student-driven DAgger")
    ap.add_argument("--student-net", type=int, default=0)
    ap.add_argument("--motor-only", action="store_true", help="collect only none/steer_bias/cmd_latency")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    out = Path(args.out) if args.out else DATA_DIR / f"train_r{args.rid}.npz"
    if out.exists():
        raise SystemExit(f"{out} already exists; refusing to overwrite")
    out.parent.mkdir(parents=True, exist_ok=True)

    seeds = [SEED0 + 1000 * args.rid + i for i in range(args.episodes)]
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_episode, s, args.dart_eps, args.student_s1, args.student_net, args.motor_only): s for s in seeds}
        done_n = 0
        for fut in as_completed(futs):
            results.append(fut.result())
            done_n += 1
            if done_n % 40 == 0 or done_n == len(seeds):
                reach = sum(r["reached"] for r in results) / len(results)
                print(f"[{done_n:4d}/{len(seeds)}] reached={reach:.3f} elapsed={time.time()-t0:.1f}s", flush=True)

    results.sort(key=lambda d: d["seed"])
    # Pack flat arrays + episode offsets for fast sequence/batch slicing
    lengths = np.array([r["steps"] for r in results], dtype=np.int32)
    offsets = np.zeros(len(results) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    snn_in = np.concatenate([r["snn_in"] for r in results], axis=0)
    reaff = np.concatenate([r["reaff"] for r in results], axis=0)
    raw = np.concatenate([r["raw"] for r in results], axis=0)
    q = np.concatenate([r["q"] for r in results], axis=0)
    a_teacher = np.concatenate([r["a_teacher"] for r in results], axis=0)
    a_exec = np.concatenate([r["a_exec"] for r in results], axis=0)
    e_phys = np.concatenate([r["e_phys"] for r in results], axis=0)
    kinds = np.array([KINDS.index(r["kind"]) for r in results], dtype=np.int8)
    mags = np.array([r["mag"] for r in results], dtype=np.float32)
    onsets = np.array([r["onset_s"] for r in results], dtype=np.float32)
    ep_seeds = np.array([r["seed"] for r in results], dtype=np.int64)
    reached = np.array([r["reached"] for r in results], dtype=np.bool_)

    np.savez_compressed(
        out,
        offsets=offsets, lengths=lengths,
        snn_in=snn_in, reaff=reaff, raw=raw, q=q,
        a_teacher=a_teacher, a_exec=a_exec, e_phys=e_phys,
        kinds=kinds, mags=mags, onsets=onsets, ep_seeds=ep_seeds, reached=reached,
    )
    meta = {
        "out": str(out), "episodes": len(results), "total_steps": int(offsets[-1]),
        "dart_eps": args.dart_eps, "elapsed_s": round(time.time() - t0, 1),
        "by_kind": {
            k: {
                "n": int(np.sum(kinds == i)),
                "reached": float(np.mean(reached[kinds == i])) if np.any(kinds == i) else 0.0,
            } for i, k in enumerate(KINDS)
        },
    }
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
