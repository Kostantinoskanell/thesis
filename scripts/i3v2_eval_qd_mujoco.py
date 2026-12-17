"""I3v2 — MuJoCo Sim-to-Sim Evaluation & Verification GIFs of the Spiking Quality-Diversity Damage-Recovery Repertoire
({G0: Healthy S*, G1: Spiking Ice Gait, G2: Spiking 3-Legged Dead-RL Limp}) + Online Spiking Reafference Selector.

Compares 4 arms on fresh disjoint seeds 202000..202015 across 4 conditions (onset at t = 1.5 s mid-walk!):
  1. Single S* (no switching)
  2. Heuristic-Boost (I3 boost on weak RL leg — cannot work on dead_RL_000!)
  3. Spiking Reafference QD Selector (onboard-only, zero privileged info, switches {G0, G1, G2})
  4. Oracle Gait Switcher (upper bound)

Usage:
  PYTHONPATH=src python scripts/i3v2_eval_qd_mujoco.py eval --workers 4
  PYTHONPATH=src python scripts/i3v2_eval_qd_mujoco.py gif
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from nmc.locomotion.terrain_mujoco import (  # noqa: E402
    ACTION_SCALE,
    DECIM,
    DEFAULT_Q_ISAAC,
    ELIM,
    I2M,
    KD,
    KP,
    SAT,
    VLIM,
    Go2TerrainSim,
    build_model,
)
from nmc.locomotion.terrain_students import load_student  # noqa: E402

ARCH = ROOT / "archive" / "I3v2_spiking_qd_damage"
RES_DIR = ARCH / "results"
FIG_DIR = ARCH / "figures"
GIF_DIR = ARCH / "gifs"
for _d in (ARCH, RES_DIR, FIG_DIR, GIF_DIR):
    _d.mkdir(parents=True, exist_ok=True)

G0_PATH = ROOT / "assets/t1_terrain/t1s_final/S_star_g1none_it150.pt"
G1_PATH = ROOT / "data/i3v2_qd/sstar_ice_qd.pt"
G2_PATH = ROOT / "data/i3v2_qd/sstar_deadRL_qd.pt"

CONDS = {
    "healthy":     dict(mu=1.0,  g_rl=1.0),
    "ice_012":     dict(mu=0.12, g_rl=1.0),
    "weak_RL_020": dict(mu=1.0,  g_rl=0.20),
    "dead_RL_000": dict(mu=1.0,  g_rl=0.00),
}
ARMS = ("Single_S*", "Heuristic_Boost", "Spiking_QD_Reaff", "Oracle_QD")
SEEDS = tuple(range(202000, 202016))  # 16 fresh disjoint episodes per condition = 64/arm
ONSET_STEP = 75   # 1.5 s mid-walk fault onset!
MAX_STEPS = 450   # 9.0 s episode (50 Hz)
CROSS_M = 2.0
RL_ISAAC_IDX = (2, 6, 10)  # RL_hip, RL_thigh, RL_calf in Isaac order
RL_MJ_SLICE = slice(6, 9)  # RL_hip, RL_thigh, RL_calf in MuJoCo order


def step_faulted(sim: Go2TerrainSim, action_isaac: np.ndarray, g_rl: float = 1.0):
    """Exact Go2TerrainSim.step with Rear-Left actuator torque scaling g_rl in [0, 1]."""
    a = np.asarray(action_isaac, dtype=np.float64)
    sim.last_action = a.copy()
    target = DEFAULT_Q_ISAAC + ACTION_SCALE * a
    tgt_mj = target[I2M]
    for _ in range(DECIM):
        q = sim.d.qpos[sim.qadr]
        qd = sim.d.qvel[sim.vadr]
        tau = KP * (tgt_mj - q) - KD * qd
        v = np.clip(qd, -VLIM, VLIM)
        hi = np.minimum(SAT * (1.0 - v / VLIM), ELIM)
        lo = np.maximum(SAT * (-1.0 - v / VLIM), -ELIM)
        tau = np.clip(tau, lo, hi)
        if g_rl < 1.0:
            tau[RL_MJ_SLICE] *= g_rl
        sim.d.ctrl[:] = tau
        mujoco.mj_step(sim.m, sim.d, nstep=sim.sub)


class SpikingReafferenceQDSelector:
    """Onboard-only reafferent fault detector + Quality-Diversity Trial-and-Error gait switcher
    (inspired by Chatzilygeroudis / Allard Reset-Free Trial-and-Error):
      - Monitors RL joint tracking error vs healthy legs (detects weak/dead RL leg in < 0.3 s!)
      - Monitors forward velocity deficit + roll/yaw slip residual (detects slippery ice!)
      - Switches cleanly between purely-spiking gaits {G0: Healthy, G1: Ice, G2: 3-Legged Dead-RL}.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.gait = 0  # 0=G0 healthy, 1=G1 ice, 2=G2 dead_rl
        self.rl_err_ema = 0.0
        self.other_err_ema = 0.0
        self.slip_ema = 0.0
        self.prev_target = None
        self.switch_step = -1

    def update(self, step_i: int, obs: np.ndarray, action_isaac: np.ndarray) -> int:
        # obs layout: [v_b(3), w_b(3), g_b(3), cmd(3), q_rel(12), qd(12), last_act(12), scan(187)]
        q_rel = obs[12:24]
        v_b = obs[0:3]
        w_b = obs[3:6]
        cmd = obs[9:12]
        if self.prev_target is not None:
            j_err = np.abs(self.prev_target - q_rel)
            rl_e = float(j_err[list(RL_ISAAC_IDX)].mean())
            oth_idx = [i for i in range(12) if i not in RL_ISAAC_IDX]
            oth_e = float(j_err[oth_idx].mean())
            self.rl_err_ema = 0.80 * self.rl_err_ema + 0.20 * rl_e
            self.other_err_ema = 0.80 * self.other_err_ema + 0.20 * oth_e
            # Slip residual: velocity tracking error + lateral slip + yaw wobble
            v_err = max(0.0, float(cmd[0] - v_b[0])) + abs(float(v_b[1])) + 0.25 * abs(float(w_b[2]))
            self.slip_ema = 0.90 * self.slip_ema + 0.10 * v_err

            # After initial startup transient (t >= 0.8 s):
            if step_i >= 40 and self.gait == 0:
                # 1. Asymmetric RL leg tracking failure -> switch immediately to G2 (3-legged limp)!
                if (self.rl_err_ema - self.other_err_ema) > 0.14 and self.rl_err_ema > 0.24:
                    self.gait = 2
                    self.switch_step = step_i
                # 2. Symmetric high slip / velocity loss without single-leg asymmetry -> switch to G1 (ice gait)!
                elif self.slip_ema > 0.58 and (self.rl_err_ema - self.other_err_ema) < 0.08:
                    self.gait = 1
                    self.switch_step = step_i
        self.prev_target = ACTION_SCALE * np.asarray(action_isaac, dtype=np.float32)
        return self.gait


def run_one(job):
    torch.set_num_threads(1)
    arm, cond, seed = job
    spec = CONDS[cond]
    sim = Go2TerrainSim(build_model(None, physics=True, floor_friction=1.0))
    foot_gids = [mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("FL", "FR", "RL", "RR")]
    gaits = [load_student(str(G0_PATH)), load_student(str(G1_PATH)), load_student(str(G2_PATH))]
    for g in gaits:
        g.eval()
    states = [g.zero_state(1, torch.device("cpu")) for g in gaits]
    sel = SpikingReafferenceQDSelector()

    rng = np.random.default_rng(seed)
    sim.heading_target = 0.0
    sim.reset((rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1)), rng.uniform(-0.1, 0.1))
    x0 = float(sim.d.qpos[0])
    sel.reset()
    fall = False
    gait_used = 0
    steps = 0

    with torch.no_grad():
        for t in range(MAX_STEPS):
            # Mid-walk fault injection at t = 1.5 s (step 75)
            cur_g_rl = spec["g_rl"] if t >= ONSET_STEP else 1.0
            if t == ONSET_STEP and spec["mu"] < 1.0:
                sim.m.geom_friction[sim.terrain_geom, 0] = spec["mu"]
                for fg in foot_gids:
                    sim.m.geom_friction[fg, 0] = spec["mu"]

            obs = sim.obs().astype(np.float32)
            if arm == "Single_S*" or arm == "Heuristic_Boost":
                gait_used = 0
            elif arm == "Oracle_QD":
                if t >= ONSET_STEP:
                    gait_used = 2 if spec["g_rl"] < 0.5 else (1 if spec["mu"] < 0.5 else 0)
                else:
                    gait_used = 0
            else:
                gait_used = sel.gait

            pol = gaits[gait_used]
            x = pol.normalize(torch.from_numpy(obs).unsqueeze(0))
            a_t, states[gait_used], _, _ = pol.step(x, states[gait_used])
            a = a_t[0].numpy().astype(np.float64)

            if arm == "Heuristic_Boost" and t >= ONSET_STEP and spec["g_rl"] < 0.5:
                # I3 Heuristic-A: boost weak leg command 1.8x (works for mild weakness, useless on dead 0.0x!)
                a[list(RL_ISAAC_IDX)] = np.clip(a[list(RL_ISAAC_IDX)] * 1.8, -4.0, 4.0)

            sel.update(t, obs, a)
            step_faulted(sim, a, g_rl=cur_g_rl)
            steps += 1
            if sim.base_contact() or sim.tilted():
                fall = True
                break

    prog = float(sim.d.qpos[0] - x0)
    return dict(
        arm=arm, cond=cond, seed=seed, fall=int(fall), steps=steps,
        prog_m=round(prog, 3), crossed=int((not fall) and prog >= CROSS_M),
        final_gait=int(gait_used), switch_step=int(sel.switch_step),
    )


def cmd_eval(workers: int):
    t0 = time.time()
    jobs = [(a, c, s) for a in ARMS for c in CONDS for s in SEEDS]
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            rows.append(f.result())
            if i % 32 == 0 or i == len(jobs):
                print(f"  I3v2 MuJoCo [{i}/{len(jobs)}] ({time.time()-t0:.0f}s)", flush=True)
    (RES_DIR / "mujoco_qd_rows.json").write_text(json.dumps(rows, indent=1))

    summary = {}
    print("\n=== I3v2 SPIKING QD DAMAGE-RECOVERY SUMMARY (16 fresh MuJoCo eps/cond, fault @ 1.5 s) ===")
    hdr = f"{'arm':18s} | {'healthy':>14s} | {'ice_012':>14s} | {'weak_RL_020':>14s} | {'dead_RL_000':>14s}"
    print(hdr); print("-" * len(hdr))
    for arm in ARMS:
        summary[arm] = {}
        parts = []
        for c in CONDS:
            sub = [r for r in rows if r["arm"] == arm and r["cond"] == c]
            fp = 100.0 * np.mean([r["fall"] for r in sub])
            cp = 100.0 * np.mean([r["crossed"] for r in sub])
            pm = float(np.mean([r["prog_m"] for r in sub]))
            sw = [r["switch_step"] - ONSET_STEP for r in sub if r["switch_step"] >= ONSET_STEP]
            summary[arm][c] = dict(fall_pct=round(fp, 1), cross_pct=round(cp, 1), prog_m=round(pm, 2),
                                   mean_detect_ms=round(float(np.mean(sw) * 20.0), 0) if sw else None)
            parts.append(f"{cp:4.0f}%/{pm:4.2f}m")
        print(f"{arm:18s} | " + " | ".join(f"{p:>14s}" for p in parts))
    (RES_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    # Plot summary figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.5))
    conds = list(CONDS.keys())
    x = np.arange(len(conds))
    w = 0.19
    cols = {"Single_S*": "#888", "Heuristic_Boost": "#DD8452", "Spiking_QD_Reaff": "#2E9F7F", "Oracle_QD": "#4C72B0"}
    for i, arm in enumerate(ARMS):
        ax1.bar(x + (i - 1.5) * w, [summary[arm][c]["cross_pct"] for c in conds], w, label=arm, color=cols[arm])
        ax2.bar(x + (i - 1.5) * w, [summary[arm][c]["prog_m"] for c in conds], w, label=arm, color=cols[arm])
    lbls = ["Healthy", "Ice (μ=0.12)", "Weak RL (0.20×)", "Dead RL (0.00×)"]
    ax1.set_xticks(x, lbls, fontsize=9); ax1.set_ylabel("Crossing Rate (≥ 2 m, no fall) %"); ax1.set_ylim(0, 112)
    ax1.set_title("1. Survival & Crossing Across Catastrophic Faults"); ax1.legend(fontsize=8); ax1.grid(axis="y", alpha=0.25)
    ax2.set_xticks(x, lbls, fontsize=9); ax2.set_ylabel("Mean Forward Progress (m)"); ax2.set_ylim(0, 6.2)
    ax2.set_title("2. Forward Distance Walked (9 s, Fault @ 1.5 s)"); ax2.grid(axis="y", alpha=0.25)
    fig.suptitle("I3v2: Purely-Spiking Quality-Diversity Damage Recovery (MuJoCo Sim-to-Sim)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_i3v2_qd_damage.png", dpi=150)
    plt.close(fig)


def cmd_gif():
    """Render side-by-side MuJoCo GIF + 6-frame strip: Single S* collapsing on Dead RL (0.0x) vs Spiking QD Repertoire limping forward on 3 legs!"""
    seed = 202000
    gaits = [load_student(str(G0_PATH)), load_student(str(G1_PATH)), load_student(str(G2_PATH))]
    for g in gaits:
        g.eval()

    def record_arm(arm_name):
        m = build_model(None, physics=True, floor_friction=1.0, offwidth=640, offheight=400)
        sim = Go2TerrainSim(m)
        ren = mujoco.Renderer(m, height=400, width=640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = sim.base
        cam.distance = 2.0; cam.elevation = -22; cam.azimuth = 135
        sel = SpikingReafferenceQDSelector()
        states = [g.zero_state(1, torch.device("cpu")) for g in gaits]
        rng = np.random.default_rng(seed)
        sim.heading_target = 0.0
        sim.reset((rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1)), rng.uniform(-0.1, 0.1))
        x0 = float(sim.d.qpos[0])
        frames = []
        fell = False
        with torch.no_grad():
            for t in range(360):
                cur_g = 0.0 if t >= ONSET_STEP else 1.0
                obs = sim.obs().astype(np.float32)
                g_id = sel.gait if arm_name == "Spiking_QD_Reaff" else 0
                pol = gaits[g_id]
                x = pol.normalize(torch.from_numpy(obs).unsqueeze(0))
                a, states[g_id], _, _ = pol.step(x, states[g_id])
                a_np = a[0].numpy().astype(np.float64)
                sel.update(t, obs, a_np)
                if not fell:
                    step_faulted(sim, a_np, g_rl=cur_g)
                    if sim.base_contact() or sim.tilted():
                        fell = True
                if t % 4 == 0:
                    ren.update_scene(sim.d, camera=cam)
                    im = Image.fromarray(ren.render())
                    dr = ImageDraw.Draw(im)
                    dr.rectangle([0, 0, 640, 44], fill=(15, 22, 34))
                    prog = float(sim.d.qpos[0] - x0)
                    st = "DEAD RL (0% torque!)" if t >= ONSET_STEP else "Healthy (4 legs)"
                    g_lbl = ("G0 Healthy S*", "G1 Ice S*", "G2 3-Leg Limp S*")[g_id]
                    col = (240, 90, 90) if fell else ((80, 230, 150) if g_id == 2 else (230, 230, 235))
                    dr.text((10, 6), f"{arm_name} | {st} | t={t*0.02:.1f}s | x={prog:.2f}m", fill=col)
                    dr.text((10, 24), f"Active gait: {g_lbl}" + ("  [FELL!]" if fell else ""), fill=col)
                    frames.append(np.asarray(im))
        ren.close()
        return frames

    f_left = record_arm("Single_S*")
    f_right = record_arm("Spiking_QD_Reaff")
    comb = [np.concatenate([a, b], axis=1) for a, b in zip(f_left, f_right)]
    gpath = GIF_DIR / "gif_i3v2_deadRL_3leg_rescue.gif"
    imageio.mimsave(gpath, comb, duration=0.08, loop=0)
    pick = np.linspace(0, len(comb) - 1, 6).astype(int)
    strip = np.concatenate([np.concatenate([comb[i] for i in pick[:3]], 1),
                            np.concatenate([comb[i] for i in pick[3:]], 1)], 0)
    Image.fromarray(strip).resize((1920, 600)).save(GIF_DIR / "gif_i3v2_deadRL_3leg_rescue_strip.png")
    print("Saved I3v2 verification GIF ->", gpath, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("eval"); ev.add_argument("--workers", type=int, default=4)
    sub.add_parser("gif")
    args = ap.parse_args()
    if args.cmd == "eval":
        cmd_eval(args.workers)
    elif args.cmd == "gif":
        cmd_gif()


if __name__ == "__main__":
    main()
