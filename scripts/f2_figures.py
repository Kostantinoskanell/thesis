"""F2 figures: datapath diagram, cycle budget, closed-loop plasticity trace.
Run (repo root, after f2_export_vectors.py + f2_resource_estimate.py): python scripts/f2_figures.py"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "F2_plasticity_engine"
TV = ROOT / "fpga" / "hls" / "tv_f2"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})


def box(ax, x, y, w, h, title, lines=(), color=BLUE, fill="#ffffff"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc=fill, ec=color, lw=1.6))
    ax.text(x + w / 2, y + h - 0.025, title, ha="center", va="top", fontsize=9, weight="bold", color=TXT)
    for i, l in enumerate(lines):
        ax.text(x + 0.01, y + h - 0.065 - i * 0.034, l, ha="left", va="top", fontsize=7.2, color=TXT)


def arrow(ax, a, b, text="", color=TXT2, off=(0, 0.012)):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3))
    if text:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha="center", fontsize=7, color=TXT2)


def fig_datapath():
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.01, 0.50, 0.2, 0.45, "PS (ARM, Linux)", ["UDP <-> MuJoCo host", "obs -> uint8 / uint16 frame",
                                                        "TD critic (float): delta", "Lout = delta(onehot - pi)  Q.16",
                                                        "AXI-DMA + AXI-Lite driver"], color=TXT2)
    box(ax, 0.27, 0.62, 0.25, 0.33, "forward core  snn_core  (F1)", ["sigma-delta encoder (64 ch)",
                                                                   "I0 = W0.x  16 MAC lanes",
                                                                   "ALIF 512 + 512, T = 5, event-driven L1",
                                                                   "leaky readout -> S[4], argmax",
                                                                   "records v = M - THR, z1, x",
                                                                   "~14k cycles / decision"], color=BLUE)
    box(ax, 0.27, 0.05, 0.25, 0.47, "shared true-dual-port BRAM", ["port A: forward   port B: engine",
                                                                  "W0  512x105 int8   (rw)",
                                                                  "W1T 512x512 int8   (r)",
                                                                  "W2T 512x4 int8     (rw)",
                                                                  "REC_V 2xTx512 (22 b used)",
                                                                  "REC_Z1 Tx512, REC_X 105",
                                                                  "DTH 2x512 threshold offsets",
                                                                  "", "117 BRAM36 total (SR variant)"],
        color=TXT2, fill="#f7f7f7")
    box(ax, 0.58, 0.05, 0.41, 0.90, "plasticity engine  plast_engine  (F2)", [], color=ORANGE)
    box(ax, 0.60, 0.73, 0.18, 0.16, "1  spike counts", ["c_j = #{t: v_tj > 0}", "1024 cycles"], color=ORANGE)
    box(ax, 0.80, 0.73, 0.17, 0.16, "2  ThreshAdapt", ["rbar uint20, D int24", "DTH = rsr(D TH0, 24)",
                                                     "1024 cycles"], color=ORANGE)
    box(ax, 0.60, 0.40, 0.37, 0.30, "3  rank-1 e-prop signals", ["L1 = s2 W2.Lout", "per tick: q = psi1 L1 s1",
                                                               "   L0 = W1T.q   16 MAC lanes (87k cycles)",
                                                               "   P, h (input-layer trace), zbar, ebar",
                                                               "psi LUT 1024 x 16 b; no eligibility memory",
                                                               "post0_j = P_j K0_j,  post2_k = Lout_k K2"],
        color=ORANGE)
    box(ax, 0.60, 0.08, 0.37, 0.28, "4  SR write-back, 16 lanes", ["t = (w<<16) + post x pre",
                                                                  "t' = t + rsr(((a<<16) - t) ANC, 16)",
                                                                  "w' = w + floor((t' - (w<<16) + u) / 2^16)",
                                                                  "u = xorshift32 lane RNG >> 16",
                                                                  "anchor copies W0_anc / W2_anc (int8)",
                                                                  "no shadow register  (D29, Zynq-7020)"],
        color=ORANGE)
    arrow(ax, (0.21, 0.83), (0.27, 0.83), "STEP: frame", off=(0, 0.02))
    arrow(ax, (0.27, 0.72), (0.21, 0.72), "S[4], action", off=(0, -0.035))
    arrow(ax, (0.21, 0.57), (0.58, 0.57), "", color=ORANGE)
    ax.text(0.25, 0.578, "LEARN: Lout[4]", fontsize=7, color=ORANGE, ha="left")
    arrow(ax, (0.395, 0.62), (0.395, 0.52), "", color=BLUE)
    arrow(ax, (0.52, 0.30), (0.58, 0.30), "", color=ORANGE)
    arrow(ax, (0.58, 0.22), (0.52, 0.22), "", color=ORANGE)
    ax.text(0.55, 0.32, "rec., W", fontsize=7, color=TXT2, ha="center")
    ax.text(0.55, 0.18, "W', DTH", fontsize=7, color=TXT2, ha="center")
    ax.set_title("F2 system: forward core + plasticity engine sharing BRAM (C-simulated bit-exact; not synthesised)",
                 fontsize=10, color=TXT, loc="left")
    fig.savefig(OUT / "fig_datapath.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_cycles():
    cb = pd.read_csv(OUT / "cycle_budget.csv")
    est = json.loads((OUT / "resource_estimate.json").read_text())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.35, 1]})
    cb = cb.iloc[::-1]
    cols = [BLUE if p.startswith("forward") else ORANGE for p in cb.phase]
    y = np.arange(len(cb))
    a1.barh(y, cb.cycles, color=cols, height=0.62, edgecolor="white", linewidth=2)
    a1.set_yticks(y, cb["item"], fontsize=7.5)
    a1.set_xscale("log"); a1.set_xlim(50, 3e5)
    for yi, c in zip(y, cb.cycles):
        a1.text(c * 1.12, yi, f"{c:,.0f}", va="center", fontsize=7, color=TXT)
    a1.set_xlabel("cycles per decision (median closed-loop decision, log scale)")
    a1.grid(axis="x", color=GRID, lw=0.6); a1.set_axisbelow(True)
    a1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
              labels=["forward STEP", "plasticity PE_LEARN"], loc="lower right", frameon=False, fontsize=8)
    a1.set_title("Cycle budget by loop (analytic model, II = 1, 16 lanes)", loc="left", fontsize=9.5, color=TXT)
    names = ["forward (max)", "learn, ThreshAdapt only", "learn, 64-lane backprop", "learn, 16 lanes", "forward max\n+ learn 16 lanes"]
    ta_only = 1040 + 1036
    vals = np.array([est["forward_cycles_max"], ta_only, est["learn_cycles_64lane"], est["learn_cycles"],
                     est["forward_cycles_max"] + est["learn_cycles"]]) / 100e6 * 1e3
    yy = np.arange(len(names))
    a2.barh(yy, vals, color=[BLUE, ORANGE, ORANGE, ORANGE, VIOLET], height=0.6, edgecolor="white", linewidth=2)
    a2.axvline(40, color=TXT, lw=1.2, ls="--")
    a2.text(36, 0.45, "40 ms decision\nperiod (25 Hz)", ha="right", fontsize=7.5, color=TXT)
    a2.axvline(5, color=TXT2, lw=1, ls=":")
    a2.text(4.5, 1.45, "H3d budget\n5 ms", ha="right", fontsize=7, color=TXT2)
    for yi, v in zip(yy, vals):
        a2.text(v * 1.12, yi, f"{v:.3f} ms", va="center", fontsize=7, color=TXT)
    a2.set_xscale("log"); a2.set_xlim(5e-3, 200)
    a2.set_yticks(yy, names, fontsize=7.5)
    a2.set_xlabel("latency at 100 MHz (ms, log scale)")
    a2.grid(axis="x", color=GRID, lw=0.6); a2.set_axisbelow(True)
    a2.set_title("Per-decision latency vs period (estimate)", loc="left", fontsize=9.5, color=TXT)
    fig.tight_layout()
    fig.savefig(OUT / "fig_cycle_budget.png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def fig_trace():
    tr = np.load(TV / "cl" / "trace.npz")
    meta = json.loads((TV / "cl" / "meta.txt").read_text())
    fr = np.fromfile(TV / "cl" / "frames.bin", "<i4")[1:].reshape(-1, 74)
    starts = np.flatnonzero(fr[:, 0])
    n = np.arange(len(tr["n_changed_W0"]))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
    a1.plot(n, np.cumsum(tr["n_changed_W0"]), color=BLUE, lw=2, label="input layer W0 (53,760 int8)")
    a1.plot(n, np.cumsum(tr["n_changed_W2"]), color=ORANGE, lw=2, label="readout W2 (2,048 int8)")
    a1.set_ylabel("cumulative int8 weight\nchanges (SR write-back)")
    a1.legend(frameon=False, fontsize=8, loc="lower right")
    a2.plot(n, tr["dth_absmean"], color=AQUA, lw=2)
    a2.set_ylabel("mean |threshold offset|\n(v_th units)")
    a2.set_xlabel("decision (6 closed-loop episodes, net 0, sensor dropout 0.20, screening seed 9952)")
    for ax in (a1, a2):
        for s in starts[1:]:
            ax.axvline(s, color=GRID, lw=1)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s, e in zip(starts, list(starts[1:]) + [len(n)]):
        ep = meta["episodes"][list(starts).index(s)]
        a1.text((s + e) / 2, a1.get_ylim()[1] * 0.97, "goal" if ep["reached"] else "collision", ha="center",
                va="top", fontsize=7, color=TXT2)
    a1.set_title(f"Closed loop driven by the golden model, replayed by the C++ system: {len(n)} decisions, "
                 "0 mismatching words", loc="left", fontsize=9.5, color=TXT)
    fig.tight_layout()
    fig.savefig(OUT / "fig_closed_loop_trace.png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_datapath()
    fig_cycles()
    fig_trace()
    print("figures ->", OUT)
