"""Publication-grade figure suite for RTMA v2 Heavy Stress-Test (5 figures)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch  # Must precede matplotlib on Windows conda to avoid shm.dll load-order conflict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ARM_COLORS = {
    "Frozen": "#64748b",
    "D34-Integral": "#d97706",
    "ReS-RMA-v2-Shuf": "#94a3b8",
    "Re-SMA-v2": "#9333ea",
    "ReS-RMA-v2": "#0284c7",
    "ReS-RMA-v2-INT8": "#0d9488",
    "CNN-RMA": "#e11d48",
    "Oracle-TM": "#16a34a",
}

COND_LABELS = {
    "none": "None\n(safety)",
    "steer_pos": "Steer\n+0.7",
    "steer_neg": "Steer\n-0.7",
    "steer_extreme": "Steer*\n+0.95",
    "lidar_yaw_pos": "Yaw\n+30°",
    "lidar_yaw_neg": "Yaw\n-30°",
    "lidar_yaw_45": "Yaw*\n+45°",
    "cmd_latency": "Latency\n1.0 s",
    "compound_sb_lat": "Steer+\nLat*",
    "compound_sb_yaw": "Steer+\nYaw*",
    "triple_shift": "TRIPLE\nShift*",
    "steer_flip": "Steer\nFlip*",
    "yaw_flip": "Yaw\nFlip*",
    "onset_offset_onset": "On-Off-\nSwitch*",
}


def fig1_success_14conds(st: dict, out_dir: Path):
    arms = ["Frozen", "D34-Integral", "ReS-RMA-v2-Shuf", "Re-SMA-v2",
            "ReS-RMA-v2", "ReS-RMA-v2-INT8", "CNN-RMA", "Oracle-TM"]
    groups = [
        ("A. Symmetric In-Family & Extreme OOD Severities (* = beyond training range)",
         ["none", "steer_pos", "steer_neg", "steer_extreme",
          "lidar_yaw_pos", "lidar_yaw_neg", "lidar_yaw_45", "cmd_latency"]),
        ("B. Zero-Shot OOD Compound, Triple & Non-Stationary Schedules (* = never seen in training)",
         ["compound_sb_lat", "compound_sb_yaw", "triple_shift",
          "steer_flip", "yaw_flip", "onset_offset_onset"]),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.6), sharey=True)
    w = 0.102
    for ax, (title, conds) in zip(axes, groups):
        xs = np.arange(len(conds))
        for i, arm in enumerate(arms):
            vals = []
            for c in conds:
                if arm == "Frozen":
                    v = next(iter(st["vs_frozen"][c].values()))["mean_b"]
                else:
                    v = st["vs_frozen"][c][arm]["mean_a"]
                vals.append(v)
            off = (i - (len(arms) - 1) / 2.0) * w
            hatch = "//" if arm == "ReS-RMA-v2-INT8" else None
            ax.bar(xs + off, vals, width=w * 0.92, label=arm,
                   color=ARM_COLORS[arm], hatch=hatch, edgecolor="white" if hatch else "none",
                   linewidth=0.4, alpha=0.93)
        ax.set_xticks(xs)
        ax.set_xticklabels([COND_LABELS[c] for c in conds])
        ax.set_ylabel("Success rate (%)")
        ax.set_ylim(0, 96)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.set_title(title, loc="left", fontweight="bold", pad=8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=8, frameon=False,
               bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("RTMA v2 Heavy Stress Suite — Success Rate Across 14 Conditions (60 paired units / 240 eps per cell)",
                 fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_dir / "fig_v2_success_14conds.png", bbox_inches="tight")
    plt.close(fig)


def fig2_forest_deltas(st: dict, out_dir: Path):
    conds = [c for c in st["conds"] if c in COND_LABELS]
    focus = ["D34-Integral", "Re-SMA-v2", "ReS-RMA-v2", "ReS-RMA-v2-INT8", "CNN-RMA"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 6.8), gridspec_kw={"width_ratios": [2.4, 1.0]}, sharey=True)

    ys = np.arange(len(conds))[::-1]
    ax1.axvline(0, color="#334155", lw=1.0, ls="--")
    ax1.axvspan(-5, 5, color="#e2e8f0", alpha=0.35, label="±5 pt TOST zone")

    offsets = np.linspace(-0.28, 0.28, len(focus))
    for off, arm in zip(offsets, focus):
        ds, lo, hi = [], [], []
        for c in conds:
            r = st["vs_frozen"][c][arm]
            ds.append(r["delta"])
            lo.append(r["delta"] - r["ci95"][0])
            hi.append(r["ci95"][1] - r["delta"])
        marker = "D" if arm == "ReS-RMA-v2-INT8" else "o"
        ax1.errorbar(ds, ys + off, xerr=[lo, hi], fmt=marker, ms=4.5, elinewidth=1.4,
                     capsize=2.2, color=ARM_COLORS[arm], label=arm)

    ax1.set_yticks(ys)
    ax1.set_yticklabels([COND_LABELS[c].replace("\n", " ") for c in conds])
    ax1.set_ylim(-1.1, len(conds) - 0.3)
    ax1.set_xlabel("Paired Δ vs. Frozen SNN v2 (percentage points, 95% bootstrap CI)")
    ax1.set_title("A. Paired Adaptation Gain vs. Frozen (14 Conditions)", loc="left", fontweight="bold", pad=24)
    ax1.grid(axis="x", alpha=0.25, ls=":")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), frameon=False, ncol=3, fontsize=8.3)

    # Panel B: FPGA INT8 vs Float Parity!
    ax2.axvline(0, color="#334155", lw=1.0, ls="--")
    ax2.axvspan(-5, 5, color="#ccfbf1", alpha=0.55, label="±5 pt TOST parity")
    p_int8 = st["contrasts"]["INT8_vs_Float"]
    ds2, lo2, hi2 = [], [], []
    for c in conds:
        r = p_int8[c]
        ds2.append(r["delta"])
        lo2.append(r["delta"] - r["ci95"][0])
        hi2.append(r["ci95"][1] - r["delta"])
    ax2.errorbar(ds2, ys, xerr=[lo2, hi2], fmt="s", ms=5, elinewidth=1.6, capsize=2.5,
                 color="#0d9488", label="INT8 − Float")
    pi = st["pooled_int8_vs_float"]
    ax2.set_xlabel("INT8 − Float Δ (pts, 95% CI)")
    ax2.set_title(f"B. FPGA INT8 Parity\nPooled: {pi['delta']:+.2f} [{pi['ci95'][0]:+.2f}, {pi['ci95'][1]:+.2f}]",
                  loc="left", fontweight="bold")
    ax2.set_xlim(-12, 12)
    ax2.grid(axis="x", alpha=0.25, ls=":")
    ax2.legend(loc="lower right", frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(out_dir / "fig_v2_forest_deltas.png", bbox_inches="tight")
    plt.close(fig)


def fig3_dose_response(eval_csvs: list[Path], out_dir: Path):
    rows = []
    for p in eval_csvs:
        with open(p, "r", encoding="utf-8") as f:
            rows.extend(list(csv.DictReader(f)))

    steer_map = [
        (-0.95, "steer_m095"), (-0.70, "steer_neg"), (-0.45, "steer_m045"),
        (-0.25, "steer_m025"), (0.00, "none"), (+0.25, "steer_p025"),
        (+0.45, "steer_p045"), (+0.70, "steer_pos"), (+0.95, "steer_extreme"),
    ]
    yaw_map = [
        (-45.0, "yaw_m45"), (-30.0, "lidar_yaw_neg"), (-15.0, "yaw_m15"),
        (0.0, "none"), (+15.0, "yaw_p15"), (+30.0, "lidar_yaw_pos"), (+45.0, "lidar_yaw_45"),
    ]
    arms = ["Frozen", "D34-Integral", "Re-SMA-v2", "ReS-RMA-v2", "CNN-RMA", "Oracle-TM"]

    def get_curve(cmap, arm):
        xs, ms, ses = [], [], []
        for sev, cond in cmap:
            sub = [float(r["reached"]) * 100.0 for r in rows if r["cond"] == cond and r["arm"] == arm]
            if not sub:
                continue
            xs.append(sev)
            ms.append(float(np.mean(sub)))
            # Unit-level SE
            by_u = {}
            for r in rows:
                if r["cond"] == cond and r["arm"] == arm:
                    by_u.setdefault((r["net"], r["seed"]), []).append(float(r["reached"]) * 100.0)
            umeans = [np.mean(v) for v in by_u.values()]
            ses.append(float(np.std(umeans, ddof=1) / np.sqrt(max(len(umeans), 1))))
        return np.array(xs), np.array(ms), np.array(ses)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), sharey=True)
    # OOD shaded zones
    ax1.axvspan(-1.05, -0.80, color="#fef3c7", alpha=0.55, label="OOD severity (>±0.8)")
    ax1.axvspan(0.80, 1.05, color="#fef3c7", alpha=0.55)
    ax2.axvspan(-50, -35, color="#fef3c7", alpha=0.55, label="OOD angle (>±35°)")
    ax2.axvspan(35, 50, color="#fef3c7", alpha=0.55)

    styles = {"Frozen": "--", "D34-Integral": "-.", "Oracle-TM": ":",
              "Re-SMA-v2": "-", "ReS-RMA-v2": "-", "CNN-RMA": "-"}
    for arm in arms:
        lw = 2.4 if arm in ("ReS-RMA-v2", "Re-SMA-v2") else 1.7
        for ax, cmap in ((ax1, steer_map), (ax2, yaw_map)):
            xs, ms, ses = get_curve(cmap, arm)
            ax.plot(xs, ms, styles[arm], marker="o", ms=4.5, lw=lw, color=ARM_COLORS[arm], label=arm)
            ax.fill_between(xs, ms - 1.96 * ses, ms + 1.96 * ses, color=ARM_COLORS[arm], alpha=0.10)

    ax1.set_title("A. Symmetric Steering Bias Dose-Response", fontweight="bold")
    ax1.set_xlabel("Steering bias severity (rad/s)")
    ax1.set_ylabel("Success rate (% ± 95% SE)")
    ax1.set_xlim(-1.02, 1.02)
    ax1.set_ylim(15, 92)
    ax1.grid(alpha=0.25, ls=":")

    ax2.set_title("B. Symmetric LiDAR Mount Rotation Dose-Response", fontweight="bold")
    ax2.set_xlabel("LiDAR yaw misalignment (degrees)")
    ax2.set_xlim(-49, 49)
    ax2.grid(alpha=0.25, ls=":")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig_v2_dose_response.png", bbox_inches="tight")
    plt.close(fig)


def fig4_wake_and_switch(out_dir: Path, gifs_json: Path):
    """Run exact live telemetry for onset_offset_onset, triple_shift, and yaw_flip to plot crisp traces + raster."""
    from rtma_v2_eval import build_controller, build_env, oracle_e_phys

    ginfo = json.loads(gifs_json.read_text(encoding="utf-8"))
    by_name = {g["name"]: g for g in ginfo["gifs"]}

    def trace_ep(cond, net, seed, ep, arm="ReS-RMA-v2"):
        env = build_env(cond)
        ctrl = build_controller(arm, net, seed, env, cond, record_spikes=True)
        for e in range(ep + 1):
            obs, _ = env.reset(seed=seed * 100 + e)
            ctrl.reset_episode()
            ts, et, eh, spks = [], [], [], []
            while True:
                a = ctrl.act(obs)
                if e == ep:
                    ts.append(float(env.t))
                    et.append(oracle_e_phys(cond, env).copy())
                    eh.append(ctrl.last_e_hat.copy())
                    spks.append(ctrl.spk_trace[-1].copy())
                obs, r, term, trunc, info = env.step(a)
                ctrl.observe(r, obs, term or trunc)
                if term or trunc:
                    break
        env.close()
        return np.array(ts), np.array(et), np.array(eh), np.array(spks)

    g_ooo = by_name["gif_07_onset_offset_onset"]
    t1, et1, eh1, sp1 = trace_ep("onset_offset_onset", g_ooo["net"], g_ooo["seed"], g_ooo["ep"])

    g_tri = by_name["gif_04_triple_shift_chaos"]
    t2, et2, eh2, _ = trace_ep("triple_shift", g_tri["net"], g_tri["seed"], g_tri["ep"])

    g_yf = by_name["gif_06_yaw_flip_live"]
    t3, et3, eh3, _ = trace_ep("yaw_flip", g_yf["net"], g_yf["seed"], g_yf["ep"])

    fig = plt.figure(figsize=(13.2, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0], sharex=ax_a)
    ax_c = fig.add_subplot(gs[0, 1])
    ax_d = fig.add_subplot(gs[1, 1])

    # Panel A: onset-offset-onset tracking
    ax_a.axvspan(8, 20, color="#dbeafe", alpha=0.5, label="Steer +0.7")
    ax_a.axvspan(20, 30, color="#dcfce7", alpha=0.5, label="Healed (0)")
    ax_a.axvspan(30, t1[-1], color="#fef3c7", alpha=0.5, label="Yaw -30°")
    ax_a.plot(t1, et1[:, 0], "k--", lw=1.2, alpha=0.7)
    ax_a.plot(t1, eh1[:, 0], color="#0284c7", lw=2.0, label="est steer")
    ax_a.plot(t1, et1[:, 2], "k:", lw=1.2, alpha=0.7)
    ax_a.plot(t1, eh1[:, 2], color="#d97706", lw=2.0, label="est yaw")
    ax_a.plot(t1, eh1[:, 1], color="#e11d48", lw=1.2, alpha=0.7, label="est lat")
    ax_a.set_ylabel("Normalized shift e")
    ax_a.set_ylim(-1.45, 1.45)
    ax_a.set_title("A. 4-Phase Onset → Offset → Cross-Axis Switch (Zero Forgetting)", loc="left", fontweight="bold")
    ax_a.legend(loc="lower left", ncol=3, fontsize=7.6, framealpha=0.9)
    ax_a.grid(alpha=0.25, ls=":")

    # Panel B: 96-neuron bipolar spike raster for onset-offset-onset!
    nz_t, nz_n = np.nonzero(sp1)
    pos = sp1[nz_t, nz_n] > 0
    ax_b.scatter(t1[nz_t[pos]], nz_n[pos], s=2.2, c="#0284c7", alpha=0.7, marker="|", label="+1 ON spike")
    ax_b.scatter(t1[nz_t[~pos]], nz_n[~pos], s=2.2, c="#e11d48", alpha=0.7, marker="|", label="-1 OFF spike")
    ax_b.axhline(32, color="#334155", lw=0.9, ls="--")
    for xmark in (8, 20, 30):
        ax_b.axvline(xmark, color="#475569", lw=0.9, ls=":")
    # Compute phase firing rates safely
    def _prate(mask):
        return 100.0 * float(np.mean(np.abs(sp1[mask]))) if np.any(mask) else 0.0
    r_nom = _prate(t1 < 8)
    r_st = _prate((t1 >= 8) & (t1 < 20))
    r_hl = _prate((t1 >= 20) & (t1 < 30))
    r_yw = _prate(t1 >= 30)
    ax_b.set_title(f"B. 96-ALIF Raster (nom {r_nom:.1f}% → steer {r_st:.1f}% → heal {r_hl:.1f}% → yaw {r_yw:.1f}%)",
                   loc="left", fontweight="bold", fontsize=9.3)
    ax_b.set_xlabel("Episode time (s)")
    ax_b.set_ylabel("Neuron index (0–31 Fast, 32–95 Slow)")
    ax_b.set_ylim(-2, 98)
    ax_b.legend(loc="upper left", ncol=2, fontsize=7.6, markerscale=2.5, framealpha=0.9)

    # Panel C: Triple shift simultaneous tracking
    ax_c.axvline(3.0, color="#475569", lw=0.9, ls=":")
    for ch, col, nm in ((0, "#0284c7", "steer (+0.6)"), (2, "#d97706", "yaw (+25°)"), (1, "#e11d48", "lat (15)")):
        ax_c.plot(t2, et2[:, ch], "--", color=col, lw=1.2, alpha=0.55)
        ax_c.plot(t2, eh2[:, ch], color=col, lw=2.0, label=nm)
    ax_c.set_title("C. Unseen TRIPLE Shift (All 3 Axes Identified Simultaneously)", loc="left", fontweight="bold")
    ax_c.set_ylabel("Normalized shift e")
    ax_c.set_ylim(-0.4, 1.45)
    ax_c.legend(loc="lower right", ncol=3, fontsize=8)
    ax_c.grid(alpha=0.25, ls=":")

    # Panel D: Mid-episode yaw_flip (+30 -> -30)
    ax_d.axvline(3.0, color="#475569", lw=0.9, ls=":")
    ax_d.axvline(12.0, color="#b91c1c", lw=1.1, ls="--", label="LiDAR knock (+30° → -30°)")
    ax_d.plot(t3, et3[:, 2], "k--", lw=1.3, alpha=0.7, label="true yaw")
    ax_d.plot(t3, eh3[:, 2], color="#d97706", lw=2.2, label="ReS-RMA-v2 yaw")
    ax_d.plot(t3, eh3[:, 0], color="#0284c7", lw=1.3, alpha=0.75, label="steer (0 crosstalk)")
    ax_d.set_title("D. Unseen Mid-Episode LiDAR Knock (+30° → -30° at t=12 s)", loc="left", fontweight="bold")
    ax_d.set_xlabel("Episode time (s)")
    ax_d.set_ylabel("Normalized shift e")
    ax_d.set_ylim(-1.45, 1.45)
    ax_d.legend(loc="lower left", ncol=2, fontsize=7.8)
    ax_d.grid(alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(out_dir / "fig_v2_wake_and_switch.png", bbox_inches="tight")
    plt.close(fig)


def fig5_pareto_fpga(st: dict, energy: dict, out_dir: Path):
    sh_conds = [c for c in st["conds"] if c != "none" and c in COND_LABELS]

    def mean_delta(arm):
        return float(np.mean([st["vs_frozen"][c][arm]["delta"] for c in sh_conds]))

    pts = [
        ("ReS-RMA-v2\n(0 writes, Float)", mean_delta("ReS-RMA-v2"),
         energy["methods"]["ReS-RMA-v2"]["adapter_nj_shift"],
         energy["methods"]["ReS-RMA-v2"]["extra_bram36"], "#0284c7", "o", 150),
        ("ReS-RMA-v2-INT8\n(FPGA-Exact)", mean_delta("ReS-RMA-v2-INT8"),
         energy["methods"]["ReS-RMA-v2"]["adapter_nj_shift"],
         energy["methods"]["ReS-RMA-v2"]["extra_bram36"], "#0d9488", "D", 130),
        ("Re-SMA-v2\n(704 plastic syn.)", mean_delta("Re-SMA-v2"),
         energy["methods"]["Re-SMA-v2"]["adapter_nj_shift"],
         energy["methods"]["Re-SMA-v2"]["extra_bram36"], "#9333ea", "s", 130),
        ("CNN-RMA\n(1D-CNN, win=25)", mean_delta("CNN-RMA"),
         energy["methods"]["CNN-RMA"]["adapter_nj_shift"],
         energy["methods"]["CNN-RMA"]["extra_bram36"], "#e11d48", "^", 140),
        ("D34-Integral\n(prior thesis best)", mean_delta("D34-Integral"),
         1.2, 2, "#d97706", "v", 110),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    # Panel A: Accuracy vs Adapter Energy (log scale)
    for nm, mg, nj, br, col, mk, sz in pts:
        ax1.scatter(nj, mg, s=sz, c=col, marker=mk, edgecolors="black", lw=0.8, zorder=5)
    # Manual clean annotations with leader arrows (zero overlap!)
    offs_a = [
        (-118, 12),   # ReS-RMA-v2 (Float): upper-left
        (16, 4),      # ReS-RMA-v2-INT8: right-upper
        (-118, -28),  # Re-SMA-v2: cleanly left-lower of purple square
        (-52, 18),    # CNN-RMA: cleanly above red triangle
        (12, 8),      # D34-Integral: upper-right
    ]
    for (nm, mg, nj, br, col, _, _), (dx, dy) in zip(pts, offs_a):
        ax1.annotate(f"{nm}\n({mg:+.1f} pts, {nj:.1f} nJ)", (nj, mg),
                     xytext=(dx, dy), textcoords="offset points", fontsize=8.0,
                     color=col, fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.65))
    ax1.axhline(mean_delta("Oracle-TM"), color="#16a34a", ls="--", lw=1.4,
                label=f"Oracle-TM frozen ceiling ({mean_delta('Oracle-TM'):+.1f} pts)")
    ax1.set_xscale("log")
    ax1.set_xlim(0.8, 280)
    ax1.set_ylim(-2, max(mean_delta("Oracle-TM") + 5, 23))
    ax1.set_xlabel("Adapter Compute + Memory Energy (nJ / decision, 45 nm int8, log scale)")
    ax1.set_ylabel("Mean Δ vs. Frozen across all 13 shifts (pts)")
    ax1.set_title("A. Accuracy–Energy Pareto Frontier", loc="left", fontweight="bold")
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(alpha=0.25, which="both", ls=":")

    # Panel B: Zynq-7020 FPGA BRAM36 + DSP48 Footprint vs F2 e-prop
    names_b = ["SNN v2\nBase (F1)", "+ReS-RMA-v2\n(0 writes)", "+Re-SMA-v2\n(704 plast.)",
               "+CNN-RMA\n(1D-CNN)", "+F2 e-prop\n(55.8k plast.)"]
    brams = [84, 84 + energy["methods"]["ReS-RMA-v2"]["extra_bram36"],
             84 + energy["methods"]["Re-SMA-v2"]["extra_bram36"],
             84 + energy["methods"]["CNN-RMA"]["extra_bram36"], 117]
    dsps = [32, 32 + energy["methods"]["ReS-RMA-v2"]["extra_dsp48"],
            32 + energy["methods"]["Re-SMA-v2"]["extra_dsp48"],
            32 + energy["methods"]["CNN-RMA"]["extra_dsp48"], 126]
    xb = np.arange(len(names_b))
    ax2.bar(xb - 0.18, [100 * b / 140 for b in brams], width=0.35, color="#0284c7", label="BRAM36 (% of 140)")
    ax2.bar(xb + 0.18, [100 * d / 220 for d in dsps], width=0.35, color="#f59e0b", label="DSP48 (% of 220)")
    ax2.axhline(100, color="#dc2626", ls="--", lw=1.2, label="Zynq-7020 limit (100%)")
    for i, (b, d) in enumerate(zip(brams, dsps)):
        ax2.text(i - 0.18, 100 * b / 140 + 2, f"{b}", ha="center", fontsize=8, fontweight="bold", color="#0369a1")
        ax2.text(i + 0.18, 100 * d / 220 + 2, f"{d}", ha="center", fontsize=8, fontweight="bold", color="#b45309")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(names_b, fontsize=8.0)
    ax2.set_ylabel("Zynq-7020 Utilization (%)")
    ax2.set_ylim(0, 112)
    ax2.set_title("B. Zynq-7020 FPGA Resource Footprint", loc="left", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(axis="y", alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(out_dir / "fig_v2_pareto_fpga.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--energy", required=True)
    ap.add_argument("--csvs", nargs="+", required=True)
    ap.add_argument("--gifs-json", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    st = json.loads((ROOT / args.stats).read_text(encoding="utf-8"))
    en = json.loads((ROOT / args.energy).read_text(encoding="utf-8"))
    csvs = [ROOT / p for p in args.csvs]

    fig1_success_14conds(st, out_dir)
    fig2_forest_deltas(st, out_dir)
    fig3_dose_response(csvs, out_dir)
    fig4_wake_and_switch(out_dir, ROOT / args.gifs_json)
    fig5_pareto_fpga(st, en, out_dir)
    print(f"Generated 5 publication figures in {out_dir}")


if __name__ == "__main__":
    main()
