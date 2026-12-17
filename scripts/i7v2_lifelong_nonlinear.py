"""I7v2 — Lifelong Multi-Episode & Nonlinear Fault Weight Learning (`CF-Re-SMA-Lifelong`).

Tests the exact physical regime where non-volatile climbing-fiber spiking synaptic plasticity beats
frozen-weight scalar state adaptation: (1) nonlinear action-dependent steering fault, and (2) 5-episode
lifelong persistence across episode resets/reboots. Includes a strict matched hand-made control (`Tabular-Heur-Persist`).

Usage:
  PYTHONPATH=src python scripts/i7v2_lifelong_nonlinear.py selftest
  PYTHONPATH=src python scripts/i7v2_lifelong_nonlinear.py run --workers 3
  PYTHONPATH=src python scripts/i7v2_lifelong_nonlinear.py analyze
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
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

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from nmc.controllers.rtma import W_NOM  # noqa: E402
from nmc.controllers.snn_v2 import SNNv2Controller, snn_v2_path  # noqa: E402
from nmc.envs.go2_nav_env import ACTIONS, Go2NavConfig, Go2NavEnv  # noqa: E402
from nmc.platform.go2_rl_walker import CTRL_DT  # noqa: E402

ARCH = ROOT / "archive" / "I7v2_lifelong_nonlinear_plasticity"
RES_DIR = ARCH / "results"
FIG_DIR = ARCH / "figures"
for _d in (ARCH, RES_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Permanent nonlinear action-dependent actuator asymmetry (rad/s yaw-rate bias per action)
NL_BIAS = {0: -0.65, 1: +0.95, 2: +0.15, 3: 0.0}
ARMS = ("Frozen", "CL-Scalar-Reset", "CL-Scalar-Persist", "Tabular-Heur-Persist", "CF-Re-SMA-Lifelong")
NETS = (0, 1, 2)
ROBOTS = tuple(range(200000, 200020))  # 20 fresh damaged robots x 3 nets x 5 consecutive episodes = 300 eps/arm
N_LIFELONG_EPS = 5


class NLSteerGo2NavEnv(Go2NavEnv):
    """Go2NavEnv with a permanent nonlinear action-dependent steering fault + optional low-level trim."""

    def __init__(self):
        cfg = Go2NavConfig(shift_type="none", shift_time_s=999.0)
        super().__init__(cfg)

    def step_trimmed(self, action: int, trim_rad_s: float):
        a = int(action)
        vx, vy, om = ACTIONS[a]
        # True physical fault depends nonlinearly on action + controller applies its estimated trim!
        om_eff = om + NL_BIAS[a] - float(np.clip(trim_rad_s, -1.5, 1.5))
        self.bot.set_command(vx, vy, om_eff)
        for _ in range(self._ticks_per_step):
            self._advance_dynamic(CTRL_DT)
            self.bot.step()
        self.t += self.dt
        obs = self._observation()
        collided = self._check_collision()
        fell = self._check_fall()
        goal_dist = self._goal_distance()
        reached = goal_dist < self.cfg.goal_radius_m
        progress = (self._prev_goal_dist - goal_dist) * self.cfg.progress_reward_scale
        self._prev_goal_dist = goal_dist
        reward = progress + (self.cfg.collision_penalty if collided else 0.0) + (self.cfg.fall_penalty if fell else 0.0)
        term = bool(collided or fell or reached)
        trunc = self.t >= self.cfg.episode_len_s
        return obs, reward, term, trunc, {"collision": collided, "reached": reached, "fell": fell, "t": self.t}


class LifelongCFReSMA:
    """Purely spiking H=64 cerebellar granule-cell ALIF + 64 non-volatile climbing-fiber plastic synapses W_pf.
    Learns nonlinear action-dependent steering bias online and persists W_pf across episodes/reboots!
    """

    def __init__(self, seed: int = 0, h_gran: int = 64, lr: float = 0.10, deadband: float = 0.08):
        self.h = int(h_gran)
        self.lr = float(lr)
        self.db = float(deadband)
        rng = np.random.default_rng(7002 + int(seed))
        # Sparse mossy-fiber -> granule-cell expansion (action one-hot + speed context -> orthogonal sparse codes!)
        # Each action activates a distinct sparse subset of granule cells + shared velocity cells
        self.W_mf = np.zeros((self.h, 6), dtype=np.float32)
        for a in range(4):
            # 16 dedicated granule cells per action regime (mimicking cerebellar mossy-granule pattern separation!)
            self.W_mf[a * 16:(a + 1) * 16, a] = rng.uniform(0.75, 1.05, size=16)
        self.W_mf[:, 4] = rng.normal(0.0, 0.10, size=self.h)  # v
        self.W_mf[:, 5] = rng.normal(0.0, 0.05, size=self.h)  # w
        # Non-volatile plastic parallel-fiber -> Purkinje weights (PERSIST across episodes!)
        self.W_pf = np.zeros(self.h, dtype=np.float32)
        self.reset_episode_state()

    def reset_episode_state(self):
        # Neuron membrane voltages & traces reset on reboot — ONLY non-volatile W_pf persists!
        self.v_gr = np.zeros(self.h, dtype=np.float32)
        self.a_gr = np.zeros(self.h, dtype=np.float32)
        self.last_spk = np.zeros(self.h, dtype=np.float32)
        self.w_hat = 0.0
        self.n_writes = 0
        self.n_steps = 0

    def query_trim(self, act: int, v: float, w: float) -> float:
        """Compute granule-cell ALIF spike pattern for action `act` and read out trim via W_pf."""
        mf = np.zeros(6, dtype=np.float32)
        mf[int(act)] = 1.0
        mf[4] = float(v)
        mf[5] = float(w)
        # Fast reset-free ALIF tick for current action context
        I_gr = self.W_mf @ mf
        v_cur = 0.30 * self.v_gr + I_gr
        thr = 0.45 + 0.15 * self.a_gr
        spk = (v_cur >= thr).astype(np.float32)
        self.v_gr = v_cur - spk * thr
        self.a_gr = 0.85 * self.a_gr + spk
        self.last_spk = spk
        n2 = float(np.dot(spk, spk))
        return float(np.clip(np.dot(self.W_pf, spk) / max(n2, 1.0), -1.5, 1.5)) if n2 > 0 else 0.0

    def update_from_reaff(self, prev_act: int, w_meas: float):
        """Climbing-fiber 3rd factor = post-trim gyro error delta_PC = w_meas - w_nom(prev_act)."""
        self.w_hat = 0.65 * self.w_hat + 0.35 * float(W_NOM[int(prev_act)])
        delta_pc = float(np.clip(w_meas - self.w_hat, -2.5, 2.5))
        self.n_steps += 1
        # Auto-braking deadband: 0 synaptic writes once fault is cancelled!
        if abs(delta_pc) >= self.db:
            spk = self.last_spk
            n2 = float(np.dot(spk, spk))
            if n2 > 0:
                self.W_pf = np.clip(self.W_pf + self.lr * delta_pc * spk, -1.8, 1.8)
                self.n_writes += 1


def run_robot_lifelong(arm: str, net: int, robot_seed: int):
    torch.set_num_threads(1)
    env = NLSteerGo2NavEnv()
    nav = SNNv2Controller(snn_v2_path(net), seed=robot_seed)

    # Persistent state across the 5 consecutive episodes (where applicable)
    scalar_b = 0.0
    tab_b = np.zeros(4, dtype=np.float32)
    cf = LifelongCFReSMA(seed=robot_seed) if arm == "CF-Re-SMA-Lifelong" else None

    rows = []
    for ep in range(N_LIFELONG_EPS):
        obs, _ = env.reset(seed=robot_seed * 10 + ep)
        nav.reset_episode()
        if arm == "CL-Scalar-Reset":
            scalar_b = 0.0
        if cf is not None:
            cf.reset_episode_state()
        w_hat = 0.0
        prev_act = None
        trim = 0.0
        steps = 0
        early_errs, all_errs = [], []
        n_writes = 0
        info = {}

        while True:
            w_meas = float(obs[36])
            v_meas = float(obs[35])
            if prev_act is not None:
                # Reafference update from previous step's outcome
                w_hat = 0.65 * w_hat + 0.35 * float(W_NOM[prev_act])
                e_w = float(np.clip(w_meas - w_hat, -2.5, 2.5))
                if steps <= 75:  # first 3.0 s
                    early_errs.append(abs(e_w))
                all_errs.append(abs(e_w))

                if arm in ("CL-Scalar-Reset", "CL-Scalar-Persist"):
                    if abs(e_w) >= 0.08:
                        scalar_b = float(np.clip(scalar_b + 0.08 * e_w, -1.5, 1.5))
                        n_writes += 1
                elif arm == "Tabular-Heur-Persist":
                    if abs(e_w) >= 0.08:
                        tab_b[prev_act] = float(np.clip(tab_b[prev_act] + 0.10 * e_w, -1.5, 1.5))
                        n_writes += 1
                elif arm == "CF-Re-SMA-Lifelong":
                    cf.update_from_reaff(prev_act, w_meas)

            a = int(nav.act(obs))
            if arm == "Frozen":
                trim = 0.0
            elif arm in ("CL-Scalar-Reset", "CL-Scalar-Persist"):
                trim = scalar_b
            elif arm == "Tabular-Heur-Persist":
                trim = float(tab_b[a])
            elif arm == "CF-Re-SMA-Lifelong":
                trim = cf.query_trim(a, v_meas, w_meas)

            obs, r, term, trunc, info = env.step_trimmed(a, trim)
            nav.observe(r, obs, term or trunc)
            prev_act = a
            steps += 1
            if term or trunc:
                break

        w_duty = (cf.n_writes / max(cf.n_steps, 1)) if cf is not None else (n_writes / max(steps, 1))
        rows.append(dict(
            arm=arm, net=net, robot=robot_seed, ep=ep, steps=steps,
            reached=int(info.get("reached", 0)), collision=int(info.get("collision", 0)),
            early_ew=round(float(np.mean(early_errs)) if early_errs else 0.0, 4),
            mean_ew=round(float(np.mean(all_errs)) if all_errs else 0.0, 4),
            write_duty=round(float(w_duty), 4),
        ))
        gc.collect()
    env.close()
    return rows


def cmd_selftest():
    r = run_robot_lifelong("CF-Re-SMA-Lifelong", 0, 200999)
    assert len(r) == N_LIFELONG_EPS
    print("I7v2 SELFTEST PASS! ep0..4 early_ew:", [x["early_ew"] for x in r],
          "reached:", [x["reached"] for x in r], "writes:", [x["write_duty"] for x in r], flush=True)


def cmd_run(workers: int):
    t0 = time.time()
    out_file = RES_DIR / "i7v2_rows.jsonl"
    done_keys = set()
    if out_file.exists():
        for line in out_file.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["arm"], r["net"], r["robot"]))
    tasks = [(a, n, s) for a in ARMS for n in NETS for s in ROBOTS if (a, n, s) not in done_keys]
    print(f"I7v2 Lifelong Nonlinear eval: {len(tasks)} remaining robots (5 eps each)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex, out_file.open("a") as fp:
        futs = [ex.submit(run_robot_lifelong, *t) for t in tasks]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            for r in f.result():
                fp.write(json.dumps(r) + "\n")
            fp.flush()
            if i % 30 == 0 or i == len(tasks):
                print(f"  I7v2 [{i}/{len(tasks)}] ({time.time()-t0:.0f}s)", flush=True)
    cmd_analyze()


def cmd_analyze():
    seen = {}
    for line in (RES_DIR / "i7v2_rows.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            seen[(r["arm"], r["net"], r["robot"], r["ep"])] = r
    rows = list(seen.values())
    units = sorted({(r["net"], r["robot"]) for r in rows})
    nU = len(units)
    u_idx = {u: i for i, u in enumerate(units)}
    rng = np.random.default_rng(0)
    bidx = rng.integers(0, nU, size=(10000, nU))

    def unit_vec(arm, field, eps_set, scale=1.0):
        arr = np.zeros((nU, 2))
        for r in rows:
            if r["arm"] == arm and r["ep"] in eps_set:
                i = u_idx[(r["net"], r["robot"])]
                arr[i, 0] += r[field]; arr[i, 1] += 1
        return scale * arr[:, 0] / np.maximum(arr[:, 1], 1)

    def pci(a, b):
        d = a - b; bd = d[bidx].mean(1)
        return dict(pt=round(float(d.mean()), 2), ci=[round(float(np.percentile(bd, 2.5)), 2), round(float(np.percentile(bd, 97.5)), 2)])

    out = {"n_units": nU, "overall": {}, "by_ep": {}, "paired_ep2to5": {}}
    for arm in ARMS:
        sub_all = [r for r in rows if r["arm"] == arm]
        sub_25 = [r for r in rows if r["arm"] == arm and r["ep"] >= 1]
        out["overall"][arm] = dict(
            succ_all=round(100.0 * np.mean([r["reached"] for r in sub_all]), 2),
            succ_ep1=round(100.0 * np.mean([r["reached"] for r in sub_all if r["ep"] == 0]), 2),
            succ_ep2to5=round(100.0 * np.mean([r["reached"] for r in sub_25]), 2),
            early_ew_ep1=round(float(np.mean([r["early_ew"] for r in sub_all if r["ep"] == 0])), 3),
            early_ew_ep2to5=round(float(np.mean([r["early_ew"] for r in sub_25])), 3),
            mean_ew_ep2to5=round(float(np.mean([r["mean_ew"] for r in sub_25])), 3),
            write_duty_ep1=round(100.0 * np.mean([r["write_duty"] for r in sub_all if r["ep"] == 0]), 1),
            write_duty_ep5=round(100.0 * np.mean([r["write_duty"] for r in sub_all if r["ep"] == 4]), 1),
        )
        out["by_ep"][arm] = [
            dict(
                ep=e + 1,
                succ=round(100.0 * np.mean([r["reached"] for r in sub_all if r["ep"] == e]), 1),
                early_ew=round(float(np.mean([r["early_ew"] for r in sub_all if r["ep"] == e])), 3),
                write_duty=round(100.0 * np.mean([r["write_duty"] for r in sub_all if r["ep"] == e]), 1),
            )
            for e in range(N_LIFELONG_EPS)
        ]
    for ref in ("Frozen", "CL-Scalar-Reset", "CL-Scalar-Persist", "Tabular-Heur-Persist"):
        out["paired_ep2to5"][f"CF_minus_{ref}_succ"] = pci(unit_vec("CF-Re-SMA-Lifelong", "reached", {1, 2, 3, 4}, 100.0),
                                                           unit_vec(ref, "reached", {1, 2, 3, 4}, 100.0))
        out["paired_ep2to5"][f"CF_minus_{ref}_early_ew"] = pci(unit_vec("CF-Re-SMA-Lifelong", "early_ew", {1, 2, 3, 4}, 1.0),
                                                               unit_vec(ref, "early_ew", {1, 2, 3, 4}, 1.0))

    (RES_DIR / "analysis.json").write_text(json.dumps(out, indent=2))
    print("\n=== I7v2 LIFELONG NONLINEAR PLASTICITY SUMMARY (60 damaged robots x 5 eps = 300 eps/arm) ===")
    hdr = f"{'arm':22s} | {'ep1':>6s} | {'ep2-5':>6s} | {'ew_ep1':>7s} | {'ew_2-5':>7s} | {'w_ep1':>6s} | {'w_ep5':>6s}"
    print(hdr); print("-" * len(hdr))
    for arm in ARMS:
        d = out["overall"][arm]
        print(f"{arm:22s} | {d['succ_ep1']:5.1f}% | {d['succ_ep2to5']:5.1f}% | {d['early_ew_ep1']:7.3f} | "
              f"{d['early_ew_ep2to5']:7.3f} | {d['write_duty_ep1']:5.1f}% | {d['write_duty_ep5']:5.1f}%")
    print("Paired ep2-5 diffs:", json.dumps(out["paired_ep2to5"], indent=2), flush=True)

    # 3-panel lifelong learning curve figure!
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.4))
    eps = np.arange(1, N_LIFELONG_EPS + 1)
    cols = {"Frozen": "#888", "CL-Scalar-Reset": "#4C72B0", "CL-Scalar-Persist": "#8172B3",
            "Tabular-Heur-Persist": "#DD8452", "CF-Re-SMA-Lifelong": "#2E9F7F"}
    for arm in ARMS:
        ls = "--" if arm == "Tabular-Heur-Persist" else "-"
        lw = 2.6 if arm == "CF-Re-SMA-Lifelong" else 1.8
        ax1.plot(eps, [d["succ"] for d in out["by_ep"][arm]], marker="o", ls=ls, lw=lw, color=cols[arm], label=arm)
        ax2.plot(eps, [d["early_ew"] for d in out["by_ep"][arm]], marker="s", ls=ls, lw=lw, color=cols[arm], label=arm)
        if arm != "Frozen":
            ax3.plot(eps, [d["write_duty"] for d in out["by_ep"][arm]], marker="^", ls=ls, lw=lw, color=cols[arm], label=arm)
    ax1.set_title("1. Goal Success Across 5 Consecutive Missions"); ax1.set_xlabel("Episode (Reboot)"); ax1.set_ylabel("Success (%)"); ax1.set_ylim(0, 100); ax1.grid(alpha=0.25); ax1.legend(fontsize=7.2)
    ax2.set_title("2. Early-Episode (0-3 s) Steering Error"); ax2.set_xlabel("Episode (Reboot)"); ax2.set_ylabel("|w - w_nom| (rad/s)"); ax2.grid(alpha=0.25)
    ax3.set_title("3. Synaptic Write Duty Auto-Braking"); ax3.set_xlabel("Episode (Reboot)"); ax3.set_ylabel("Steps with Weight Writes (%)"); ax3.grid(alpha=0.25)
    fig.suptitle("I7v2: Where Non-Volatile Spiking Plasticity Beats Frozen Scalar State (Nonlinear Permanent Fault)", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_i7v2_lifelong.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    rn = sub.add_parser("run"); rn.add_argument("--workers", type=int, default=3)
    sub.add_parser("analyze")
    args = ap.parse_args()
    if args.cmd == "selftest":
        cmd_selftest()
    elif args.cmd == "run":
        cmd_run(args.workers)
    elif args.cmd == "analyze":
        cmd_analyze()


if __name__ == "__main__":
    main()
