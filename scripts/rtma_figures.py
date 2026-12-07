"""RTMA publication-grade figures:
  1. fig_rtma_success.png       : Grouped success-rate comparison across all shifts + held-out OOD shifts
  2. fig_rtma_deltas.png        : Forest / bar plot of paired deltas vs Frozen (with 95% CIs & +/-5 TOST band)
  3. fig_rtma_online_id.png     : Real-time online shift identification traces e_hat(t) vs true e(t)
                                  (steer_pos, steer_flip +0.7->-0.7, cmd_latency, lidar_yaw)
  4. fig_rtma_energy_pareto.png : Adaptation gain vs 45 nm energy & FPGA BRAM overhead
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rtma_eval import build_arm_ctrl, build_eval_env

ARM_COLORS = {
    "Frozen": "#4c72b0",
    "D30-Gated": "#8c8c8c",
    "D34-Integral": "#dd8452",
    "CNN-RMA": "#8172b3",
    "Raw-S-RMA": "#937860",
    "Re-SMA": "#c44e52",
    "ReS-RMA": "#55a868",
    "ReS-RMA-Shuf": "#ccb974",
    "Re-SMA-Shuf": "#da8bc3",
    "Oracle-TM": "#222222",
}

COND_LABELS = {
    "none": "No shift\n(safety)",
    "steer_pos": "Steer\n+0.7",
    "steer_neg": "Steer\n-0.7",
    "cmd_latency": "Latency\n1.0 s",
    "lidar_yaw_pos": "LiDAR yaw\n+30°",
    "lidar_yaw_neg": "LiDAR yaw\n-30°",
    "compound_sb_lat": "Compound\nSteer+Lat*",
    "compound_sb_yaw": "Compound\nSteer+Yaw*",
    "steer_flip": "Dynamic\nFlip*",
    "actuator_asym": "Weak legs\n(Body OOD)*",
}


def plot_success(stats: dict, out_dir: Path, arm_order: list[str], cond_order: list[str]):
    conds = [c for c in cond_order if c in stats["splits"]]
    arms = [a for a in arm_order if a in stats["arms"]]
    x = np.arange(len(conds))
    w = 0.82 / len(arms)

    fig, ax = plt.subplots(figsize=(max(11, 1.35 * len(conds)), 4.8), dpi=180)
    for i, a in enumerate(arms):
        ys = [stats["splits"][c][a]["reached"] for c in conds]
        ax.bar(x + (i - (len(arms) - 1) / 2.0) * w, ys, width=w * 0.92,
               label=a, color=ARM_COLORS.get(a, "#666666"), edgecolor="white", linewidth=0.5)

    # Vertical divider between in-family shifts and held-out OOD shifts
    ood_start = next((i for i, c in enumerate(conds) if c in ("compound_sb_lat", "compound_sb_yaw", "steer_flip", "actuator_asym")), None)
    if ood_start is not None:
        ax.axvline(ood_start - 0.5, color="#333333", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.text(ood_start - 0.42, 96, "Held-out OOD / Compound*", fontsize=8.5, fontweight="bold", color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels([COND_LABELS.get(c, c) for c in conds], fontsize=8.5)
    ax.set_ylabel("Navigation success (%)")
    ax.set_ylim(0, 102)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=min(5, len(arms)), fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False)
    ax.set_title("RTMA Closed-Loop Success Across In-Family & Held-Out Shifts (* never seen in training)", pad=42, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_rtma_success.png", bbox_inches="tight")
    plt.close(fig)


def plot_deltas(stats: dict, out_dir: Path, arm_order: list[str], cond_order: list[str]):
    conds = [c for c in cond_order if c in stats["vs_ref"]]
    arms = [a for a in arm_order if a != "Frozen" and a in stats["arms"]]
    fig, axes = plt.subplots(1, len(conds), figsize=(max(12, 1.75 * len(conds)), 4.2), dpi=180, sharey=True)
    if len(conds) == 1:
        axes = [axes]
    y = np.arange(len(arms))[::-1]
    for ax, c in zip(axes, conds):
        by_arm = {st["arm"]: st for st in stats["vs_ref"][c]}
        ax.axvline(0.0, color="#222222", linewidth=0.9)
        ax.axvspan(-5.0, 5.0, color="#eeeeee", alpha=0.8, zorder=0)
        for yi, a in zip(y, arms):
            st = by_arm[a]
            d = st["delta_pts"]
            lo, hi = st["ci95"]
            ax.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt="o",
                        color=ARM_COLORS.get(a, "#333333"), capsize=3, markersize=5, linewidth=1.4)
        ax.set_title(COND_LABELS.get(c, c), fontsize=8.5)
        ax.grid(axis="x", alpha=0.25)
        ax.tick_params(axis="x", labelsize=7.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(arms, fontsize=8.5)
    fig.suptitle("Paired Δ Success vs Frozen SNN v2 (pts, 95% bootstrap CI; grey band = ±5 pt TOST)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_rtma_deltas.png", bbox_inches="tight")
    plt.close(fig)


def plot_online_id(arms_json: Path, out_dir: Path, seed: int = 62000):
    arms = json.loads(arms_json.read_text())
    cases = [
        ("steer_pos", 0, "Steer bias (+0.7 rad/s at t=3 s)", "e_steer (norm)", 62005, 1),
        ("steer_flip", 0, "Dynamic reversal (+0.7 -> -0.7 at t=12 s)*", "e_steer (norm)", 62000, 2),
        ("cmd_latency", 1, "Command latency (1.0 s at t=3 s)", "e_latency (norm)", 62001, 0),
        ("lidar_yaw_pos", 2, "LiDAR mount yaw (+30° at t=3 s)", "e_lidar_yaw (norm)", 62003, 3),
    ]
    plot_arms = [a for a in ("ReS-RMA", "Re-SMA", "CNN-RMA") if a in arms]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), dpi=180)
    for ax, (cond, dim, title, ylabel, sd, ep_idx) in zip(axes.flat, cases):
        ts_true, e_true = [], []
        for a_name in plot_arms:
            env, ofn = build_eval_env(cond)
            ctrl = build_arm_ctrl(arms[a_name], 0, sd, ofn)
            obs, _ = env.reset(seed=sd * 100 + ep_idx)
            ctrl.reset_episode()
            ts, eh, et = [], [], []
            for _ in range(600):
                a = ctrl.act(obs)
                ts.append(env.t)
                eh.append(float(ctrl.last_e_hat[dim]))
                et.append(float(ofn()[dim]))
                obs, r, term, trunc, info = env.step(a)
                ctrl.observe(r, obs, term or trunc)
                if term or trunc:
                    break
            env.close()
            if len(ts) > len(ts_true):
                ts_true, e_true = ts, et
            ax.plot(ts, eh, label=a_name, color=ARM_COLORS.get(a_name, "#333"), linewidth=1.6, alpha=0.9)
        ax.plot(ts_true, e_true, label="True e_phys", color="#111111", linestyle="--", linewidth=1.4)
        ax.axvline(3.0, color="#999999", linestyle=":", linewidth=1.0)
        if cond == "steer_flip":
            ax.axvline(12.0, color="#cc3333", linestyle=":", linewidth=1.0)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Time (s)", fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_ylim(-1.4, 1.4)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8, loc="upper left", frameon=False)
    fig.suptitle("Online Shift Identification from Onboard Reafference Only (Zero Privileged Info)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_rtma_online_id.png", bbox_inches="tight")
    plt.close(fig)


def plot_energy_pareto(stats: dict, energy: dict, out_dir: Path):
    shift_conds = [c for c in stats["vs_ref"] if c != "none"]
    methods = ["ReS-RMA", "Re-SMA", "CNN-RMA"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=180)
    for m in methods:
        if m not in stats["arms"]:
            continue
        ds = []
        for c in shift_conds:
            for st in stats["vs_ref"][c]:
                if st["arm"] == m:
                    ds.append(st["delta_pts"])
        mean_gain = float(np.mean(ds)) if ds else 0.0
        em = energy["methods"][m]
        ax1.scatter(em["total_overhead_shift_nj"], mean_gain, s=110, color=ARM_COLORS[m], label=m, zorder=5)
        ax1.annotate(f"{m}\n({em['total_overhead_shift_nj']:.1f} nJ, +{em['pct_of_snn_v2']:.1f}%)",
                     (em["total_overhead_shift_nj"], mean_gain), textcoords="offset points", xytext=(6, 4), fontsize=8)
        ax2.scatter(em["extra_bram36"], mean_gain, s=110, color=ARM_COLORS[m], label=m, zorder=5)
        ax2.annotate(f"{m}\n(+{em['extra_bram36']} BRAM, {em['plastic_synapses']} plast. syn)",
                     (em["extra_bram36"], mean_gain), textcoords="offset points", xytext=(6, 4), fontsize=8)
    # Reference F2 e-prop point (0 gain, 33 extra BRAM)
    ax2.scatter(33, 0.0, s=110, marker="x", color="#444444", linewidth=2.0, zorder=5)
    ax2.annotate("F2 e-prop (Ch.5/9)\n(+33 BRAM, 55.8k plast. syn, ~0 gain)", (33, 0.0),
                 textcoords="offset points", xytext=(-130, 8), fontsize=7.5, color="#444444")

    ax1.set_xlabel("Adapter + Manifold Energy Overhead (nJ / decision, 45 nm int8)")
    ax1.set_ylabel("Mean Δ Success Across All 8 Shifts (pts)")
    ax1.set_title("Energy Overhead vs Adaptation Gain")
    ax1.set_xlim(22, 205)
    ax1.set_ylim(-0.5, 10.5)
    ax1.grid(alpha=0.25)

    ax2.set_xlabel("Extra Zynq-7020 BRAM36 Blocks (on top of Frozen SNN v2)")
    ax2.set_title("FPGA BRAM Overhead vs Adaptation Gain")
    ax2.set_xlim(4, 36)
    ax2.set_ylim(-0.5, 10.5)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_rtma_energy_pareto.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--arms-json", required=True)
    ap.add_argument("--energy-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--trace-seed", type=int, default=62000)
    args = ap.parse_args()

    stats = json.loads(Path(args.stats).read_text())
    energy = json.loads(Path(args.energy_json).read_text())
    out_dir = ROOT / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    arm_order = ["Frozen", "D30-Gated", "D34-Integral", "Raw-S-RMA", "CNN-RMA",
                 "Re-SMA", "ReS-RMA", "ReS-RMA-Shuf", "Re-SMA-Shuf", "Oracle-TM"]
    cond_order = ["none", "steer_pos", "steer_neg", "cmd_latency", "lidar_yaw_pos", "lidar_yaw_neg",
                  "compound_sb_lat", "compound_sb_yaw", "steer_flip", "actuator_asym"]
    plot_success(stats, out_dir, arm_order, cond_order)
    plot_deltas(stats, out_dir, arm_order, cond_order)
    plot_online_id(Path(args.arms_json), out_dir, seed=args.trace_seed)
    plot_energy_pareto(stats, energy, out_dir)
    print(f"All 4 figures saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
