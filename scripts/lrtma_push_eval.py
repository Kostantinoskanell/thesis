"""Push-Recovery & External Impulse Stress Benchmark for Go2 Spiking Walkers & L-RTMA.

Evaluates 7 arms (MLP-Teacher, Frozen, L-RSTDP, L-Re-SMA, L-CNN-RMA, L-ReS-RMA, L-ReS-RMA-INT8)
across:
  - 4 scenarios x 5 impulse magnitudes dV in {0.5, 1.0, 1.5, 2.0, 2.5} m/s (duration 0.10 s = 5 steps):
      1. stand_healthy   (cmd=[0, 0, 0], healthy body)
      2. walk_healthy    (cmd=[0.6, 0, 0], healthy body)
      3. walk_weak_RL06  (cmd=[0.6, 0, 0], RL x 0.6)
      4. walk_weak_FR05  (cmd=[0.6, 0, 0], FR x 0.5)
  - 2 repeated 4-kick gauntlets (dV = 1.2 m/s every 2.2 s from 4 orthogonal directions):
      5. stand_4kick_1.2
      6. walk_4kick_1.2

Each cell runs 3 walker seeds x 8 kick azimuths (0..315 deg) x 3 fresh reset seeds (73000..73002)
= 72 paired episodes per arm x condition (11,088 episodes total).

Metrics:
  - survived (upright through entire post-kick window)
  - pre_fell (fell before kick onset)
  - recovery_time_s (time after kick end until ||v_xy - cmd_xy|| < 0.20 m/s & tilt < 12 deg for 0.30 s)
  - peak_tilt_deg, min_height_m, peak_disp_m, max_e_leg (false-trigger monitor on healthy kicks)
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from nmc.locomotion.lrtma import E_BODY_DIM
from nmc.locomotion.mujoco_walker import FALL_HEIGHT, FALL_UPZ, TeacherPolicy

ARMS = [
    "MLP-Teacher",
    "Frozen",
    "L-RSTDP",
    "L-Re-SMA",
    "L-CNN-RMA",
    "L-ReS-RMA",
    "L-ReS-RMA-INT8",
    "Frozen+VSR",
    "L-ReS-RMA+VSR",
    "L-ReS-RMA+VSR-INT8",
]

DVS = [0.5, 1.0, 1.5, 2.0, 2.5]
ANGLES_DEG = [0, 45, 90, 135, 180, 225, 270, 315]
PUSH_DUR_STEPS = 5        # 0.10 s at 50 Hz
PUSH_ONSET_STEP = 125     # t = 2.50 s
SINGLE_TOTAL_STEPS = 400  # 8.00 s (5.5 s post-kick)
MULTI_TOTAL_STEPS = 600   # 12.0 s (kicks at 2.0, 4.4, 6.8, 9.2 s)
MULTI_KICK_STEPS = [100, 220, 340, 460]


def build_conditions() -> list[dict]:
    conds = []
    for base, cmd, legs in [
        ("stand_healthy",  (0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0)),
        ("walk_healthy",   (0.6, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0)),
        ("walk_weak_RL06", (0.6, 0.0, 0.0), (1.0, 1.0, 1.0, 0.6)),
        ("walk_weak_FR05", (0.6, 0.0, 0.0), (0.5, 1.0, 1.0, 1.0)),
    ]:
        for dv in DVS:
            conds.append({
                "cond": f"{base}_dv{dv:.1f}",
                "scenario": base,
                "dv": dv,
                "multi": False,
                "cmd": cmd,
                "legs": legs,
            })
    for base, cmd in [
        ("stand_4kick", (0.0, 0.0, 0.0)),
        ("walk_4kick",  (0.6, 0.0, 0.0)),
    ]:
        conds.append({
            "cond": f"{base}_dv1.2",
            "scenario": base,
            "dv": 1.2,
            "multi": True,
            "cmd": cmd,
            "legs": (1.0, 1.0, 1.0, 1.0),
        })
    return conds


class _TeacherWrap:
    def __init__(self):
        self.t = TeacherPolicy()

    def reset(self, n_envs: int):
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.t.act(obs)


def _run_arm_seed_worker(task: tuple) -> list[dict]:
    """Run ALL 22 push conditions for one (arm, wseed), reusing one MuJoCo batch and one loaded model."""
    arm, wseed, conds, seed_start, n_seeds = task
    import torch
    torch.set_num_threads(1)
    from lrtma_collect import PerEnvBodyShiftBatch
    from lrtma_eval import build_walker

    angles = ANGLES_DEG
    seeds = [seed_start + k for k in range(n_seeds)]
    specs = [(s, ang) for s in seeds for ang in angles]
    B = len(specs)

    env = PerEnvBodyShiftBatch(B)
    mass = float(env.model.body_subtreemass[env.base_id])
    if arm == "MLP-Teacher":
        pol = _TeacherWrap()
    elif arm == "Frozen+VSR":
        from nmc.locomotion.lrtma import LRTMAWithVSR
        base = build_walker("Frozen", wseed, B, eval_seed=seed_start + 31 * wseed)
        pol = LRTMAWithVSR(base, ROOT / f"assets/lrtma/vsr_s{wseed}.pt", quantize_int8=False)
    elif arm == "L-ReS-RMA+VSR":
        from nmc.locomotion.lrtma import LRTMAWithVSR
        base = build_walker("L-ReS-RMA", wseed, B, eval_seed=seed_start + 31 * wseed)
        pol = LRTMAWithVSR(base, ROOT / f"assets/lrtma/vsr_s{wseed}.pt", quantize_int8=False)
    elif arm == "L-ReS-RMA+VSR-INT8":
        from nmc.locomotion.lrtma import LRTMAWithVSR
        base = build_walker("L-ReS-RMA-INT8", wseed, B, eval_seed=seed_start + 31 * wseed)
        pol = LRTMAWithVSR(base, ROOT / f"assets/lrtma/vsr_s{wseed}.pt", quantize_int8=True)
    else:
        pol = build_walker(arm, wseed, B, eval_seed=seed_start + 31 * wseed)

    base_ang_rad = np.array([math.radians(ang) for _, ang in specs], dtype=np.float64)
    all_rows = []

    for cdict in conds:
        cmd = np.array(cdict["cmd"], dtype=np.float64)
        legs = np.array(cdict["legs"], dtype=np.float32)
        dv = float(cdict["dv"])
        multi = bool(cdict["multi"])
        n_steps = MULTI_TOTAL_STEPS if multi else SINGLE_TOTAL_STEPS

        for i, (ep_seed, _) in enumerate(specs):
            env.reset_env(i, np.random.default_rng(ep_seed), randomize=True)
            env.cmd[i] = cmd
            env.env_leg_gains[i] = legs
            env.env_friction[i] = 0.6
            env.env_payload_kg[i] = 0.0
        pol.reset(B)

        alive = np.ones(B, dtype=bool)
        fall_step = np.full(B, -1, dtype=np.int32)
        f_mag = mass * dv / (PUSH_DUR_STEPS * 0.02)

        peak_tilt = np.zeros(B, dtype=np.float64)
        min_h = np.full(B, 1.0, dtype=np.float64)
        xy_at_kick = np.zeros((B, 2), dtype=np.float64)
        peak_disp = np.zeros(B, dtype=np.float64)
        max_e_leg = np.zeros(B, dtype=np.float64)
        max_e_ice = np.zeros(B, dtype=np.float64)

        consec_ok = np.zeros(B, dtype=np.int32)
        recov_step = np.full(B, -1, dtype=np.int32)
        kicks_survived = np.zeros(B, dtype=np.int32)

        first_kick = MULTI_KICK_STEPS[0] if multi else PUSH_ONSET_STEP
        kick_end_single = PUSH_ONSET_STEP + PUSH_DUR_STEPS

        for t in range(n_steps):
            env.push_force[:] = 0.0
            if not multi:
                if PUSH_ONSET_STEP <= t < kick_end_single:
                    env.push_force[:, 0] = f_mag * np.cos(base_ang_rad)
                    env.push_force[:, 1] = f_mag * np.sin(base_ang_rad)
            else:
                for k_idx, ks in enumerate(MULTI_KICK_STEPS):
                    if ks <= t < ks + PUSH_DUR_STEPS:
                        ang = base_ang_rad + k_idx * (math.pi / 2.0)
                        env.push_force[:, 0] = f_mag * np.cos(ang)
                        env.push_force[:, 1] = f_mag * np.sin(ang)
                        break

            if t == first_kick:
                _, _, xy0, _, _ = env.base_quantities()
                xy_at_kick[:] = xy0

            obs = env.obs()
            act = pol.act(obs)
            if hasattr(pol, "last_e_hat") and t >= first_kick:
                el = np.max(pol.last_e_hat[:, :4], axis=1)
                ei = pol.last_e_hat[:, 4]
                max_e_leg[alive] = np.maximum(max_e_leg[alive], el[alive])
                max_e_ice[alive] = np.maximum(max_e_ice[alive], ei[alive])

            env.step(act, active=alive)
            h, upz, xy, vb, wz = env.base_quantities()

            fell = alive & ((upz < FALL_UPZ) | (h < FALL_HEIGHT))
            fall_step[fell] = t
            alive &= ~fell
            if hasattr(pol, "on_dead"):
                pol.on_dead(~alive)

            if t >= first_kick:
                tilt_deg = np.degrees(np.arccos(np.clip(upz, -1.0, 1.0)))
                peak_tilt[alive] = np.maximum(peak_tilt[alive], tilt_deg[alive])
                min_h[alive] = np.minimum(min_h[alive], h[alive])
                disp = np.linalg.norm(xy - xy_at_kick, axis=1)
                peak_disp[alive] = np.maximum(peak_disp[alive], disp[alive])

                if not multi and t >= kick_end_single:
                    v_err = np.linalg.norm(vb - cmd[None, :2], axis=1)
                    is_ok = alive & (v_err < 0.20) & (tilt_deg < 12.0)
                    consec_ok = np.where(is_ok, consec_ok + 1, 0)
                    just_rec = (recov_step < 0) & (consec_ok >= 15)
                    recov_step[just_rec] = t - 14

            if multi:
                for k_idx, ks in enumerate(MULTI_KICK_STEPS):
                    if t == ks + 80:
                        kicks_survived[alive] = k_idx + 1

            if not alive.any():
                break

        for i, (ep_seed, ang) in enumerate(specs):
            fs = int(fall_step[i])
            pre_fell = int(0 <= fs < first_kick)
            survived = int(fs < 0)
            if not multi and survived and recov_step[i] >= 0:
                rec_s = round((int(recov_step[i]) - kick_end_single) * 0.02, 3)
            else:
                rec_s = -1.0
            row = {
                "arm": arm,
                "cond": cdict["cond"],
                "scenario": cdict["scenario"],
                "dv": dv,
                "force_n": round(f_mag, 1),
                "walker_seed": wseed,
                "ep_seed": ep_seed,
                "angle_deg": ang,
                "pre_fell": pre_fell,
                "survived": survived,
                "fall_step": fs,
                "recovery_time_s": rec_s,
                "peak_tilt_deg": round(float(peak_tilt[i]), 2),
                "min_height_m": round(float(min_h[i]), 3),
                "peak_disp_m": round(float(peak_disp[i]), 3),
                "max_e_leg": round(float(max_e_leg[i]), 3),
                "max_e_ice": round(float(max_e_ice[i]), 3),
                "kicks_survived": int(kicks_survived[i]) if multi else survived,
            }
            all_rows.append(row)
            if arm == "MLP-Teacher":
                for dup_ws in (1, 2):
                    r2 = dict(row); r2["walker_seed"] = dup_ws
                    all_rows.append(r2)

    del pol, env
    gc.collect()
    return all_rows


def paired_boot_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 4000, seed: int = 123) -> dict:
    diff = a - b
    mean_d = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    bs = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # Two-sided paired sign-flip permutation p-value
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(diff)))
    perm = np.mean(signs * diff[None, :], axis=1)
    p = float((np.sum(np.abs(perm) >= abs(mean_d) - 1e-12) + 1) / (n_boot + 1))
    return {"mean_a": round(float(np.mean(a)), 2), "mean_b": round(float(np.mean(b)), 2),
            "delta": round(mean_d, 2), "ci95": [round(float(lo), 2), round(float(hi), 2)], "p": round(p, 4)}


def summarize(rows: list[dict], out_json: Path):
    conds = sorted({r["cond"] for r in rows})
    arms = [a for a in ARMS if any(r["arm"] == a for r in rows)]
    by = {}
    for r in rows:
        k = (int(r["walker_seed"]), int(r["ep_seed"]), int(r["angle_deg"]))
        by.setdefault(r["cond"], {}).setdefault(r["arm"], {})[k] = r

    summary = {"n_rows": len(rows), "arms": arms, "conds": conds, "per_cond": {}, "scenario_means": {}}
    for c in conds:
        summary["per_cond"][c] = {}
        keys = sorted(by[c]["Frozen"].keys())
        f_surv = np.array([100.0 * int(by[c]["Frozen"][k]["survived"]) for k in keys])
        for a in arms:
            a_rows = [by[c][a][k] for k in keys]
            a_surv = np.array([100.0 * int(r["survived"]) for r in a_rows])
            rec_vals = [float(r["recovery_time_s"]) for r in a_rows if float(r["recovery_time_s"]) >= 0]
            surv_rows = [r for r in a_rows if int(r["survived"]) == 1]
            st = paired_boot_diff(a_surv, f_surv) if a != "Frozen" else {
                "mean_a": round(float(np.mean(f_surv)), 2), "mean_b": round(float(np.mean(f_surv)), 2),
                "delta": 0.0, "ci95": [0.0, 0.0], "p": 1.0,
            }
            st.update({
                "pre_fell_pct": round(100.0 * float(np.mean([int(r["pre_fell"]) for r in a_rows])), 2),
                "recov_time_s": round(float(np.median(rec_vals)), 3) if rec_vals else -1.0,
                "peak_tilt_deg": round(float(np.mean([float(r["peak_tilt_deg"]) for r in surv_rows])), 1) if surv_rows else -1.0,
                "min_h_m": round(float(np.mean([float(r["min_height_m"]) for r in surv_rows])), 3) if surv_rows else -1.0,
                "peak_disp_m": round(float(np.mean([float(r["peak_disp_m"]) for r in surv_rows])), 2) if surv_rows else -1.0,
                "max_e_leg": round(float(np.mean([float(r["max_e_leg"]) for r in a_rows])), 3),
                "max_e_ice": round(float(np.mean([float(r["max_e_ice"]) for r in a_rows])), 3),
                "kicks_mean": round(float(np.mean([int(r["kicks_survived"]) for r in a_rows])), 2),
            })
            summary["per_cond"][c][a] = st

    # Scenario means across the 5 dVs
    for sc in ("stand_healthy", "walk_healthy", "walk_weak_RL06", "walk_weak_FR05"):
        sc_conds = [f"{sc}_dv{dv:.1f}" for dv in DVS]
        summary["scenario_means"][sc] = {}
        for a in arms:
            ms = [summary["per_cond"][c][a]["mean_a"] for c in sc_conds]
            ds = [summary["per_cond"][c][a]["delta"] for c in sc_conds]
            summary["scenario_means"][sc][a] = {
                "mean_surv_pct": round(float(np.mean(ms)), 2),
                "mean_delta_vs_frozen": round(float(np.mean(ds)), 2),
            }

    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Pretty console table
    print("\n" + "=" * 112)
    print("PUSH-RECOVERY SURVIVAL RATE (%) BY SCENARIO & IMPULSE dV (m/s)")
    print("=" * 112)
    hdr = f"{'Condition':24s} | " + " | ".join(f"{a[:11]:>11s}" for a in arms)
    print(hdr)
    print("-" * len(hdr))
    for c in conds:
        vals = " | ".join(f"{summary['per_cond'][c][a]['mean_a']:10.1f}%" for a in arms)
        print(f"{c:24s} | {vals}")
    print("-" * len(hdr))
    for sc in ("stand_healthy", "walk_healthy", "walk_weak_RL06", "walk_weak_FR05"):
        vals = " | ".join(f"{summary['scenario_means'][sc][a]['mean_surv_pct']:10.1f}%" for a in arms)
        print(f"MEAN {sc:19s} | {vals}")

    print("\n--- HEALTHY FALSE-TRIGGER CHECK (mean max_e_leg / max_e_ice on stand/walk_healthy) ---")
    for sc in ("stand_healthy", "walk_healthy"):
        for dv in (1.0, 2.0):
            c = f"{sc}_dv{dv:.1f}"
            info = " | ".join(
                f"{a}: leg={summary['per_cond'][c][a]['max_e_leg']:.2f}, ice={summary['per_cond'][c][a]['max_e_ice']:.2f}"
                for a in ("L-Re-SMA", "L-ReS-RMA", "L-ReS-RMA-INT8")
            )
            print(f"  {c:22s}: {info}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="archive/LRTMA_locomotion/push_recovery")
    ap.add_argument("--seed-start", type=int, default=73000)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--append-arms", nargs="+", default=None,
                    help="Run only these arms on the exact same seeds and merge into existing eval_push.csv")
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "eval_push.csv"

    conds = build_conditions()
    run_arms = args.append_arms if args.append_arms else ARMS[:7]

    existing_rows = []
    if args.append_arms and csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            existing_rows = [r for r in csv.DictReader(f) if r["arm"] not in set(run_arms)]
        print(f"Loaded {len(existing_rows)} existing rows; appending arms={run_arms}", flush=True)

    # Chunk conditions (size 3 for slow L-RSTDP, size 6 for fast arms) and schedule L-RSTDP first
    tasks = []
    ordered_arms = (["L-RSTDP"] if "L-RSTDP" in run_arms else []) + [a for a in run_arms if a != "L-RSTDP"]
    for arm in ordered_arms:
        csize = 3 if arm == "L-RSTDP" else 6
        wseeds = [0] if arm == "MLP-Teacher" else [0, 1, 2]
        for ws in wseeds:
            for k in range(0, len(conds), csize):
                tasks.append((arm, ws, conds[k:k + csize], args.seed_start, args.n_seeds))
    print(f"Push-Recovery Benchmark: {len(tasks)} chunked tasks ({args.workers} workers)...", flush=True)

    t0 = time.time()
    new_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_arm_seed_worker, t): (t[0], t[1]) for t in tasks}
        done = 0
        for f in as_completed(futs):
            arm_d, ws_d = futs[f]
            new_rows.extend(f.result())
            done += 1
            print(f"  done {done:2d}/{len(tasks)} [{arm_d:18s} s{ws_d}] ({time.time()-t0:.1f}s)", flush=True)

    all_rows = existing_rows + new_rows
    fields = list(new_rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)
    print(f"Wrote {len(all_rows)} total rows -> {csv_path} in {time.time()-t0:.1f}s", flush=True)
    summarize(all_rows, out_dir / "stats_push.json")


if __name__ == "__main__":
    main()
