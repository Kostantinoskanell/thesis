"""AV figures: (1) moving-collision % per arm and condition (seed/unit means, 95% CI), (2) geometric
unavoidability vs lead time. Palette: reference categorical order (blue, orange, aqua, yellow, magenta).
  .venv/bin/python scripts/av_figures.py -> archive/AV_avoidability/figures/*.png"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import av_analysis as A  # noqa: E402
import av_runner as R  # noqa: E402
import e4_runner as E4  # noqa: E402

FIG = R.OUT / "figures"
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
TXT, TXT2 = "#191919", "#666666"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(TXT2); ax.spines["bottom"].set_color(TXT2)
    ax.tick_params(colors=TXT2)
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)


def fig_moving():
    d = A.load()
    t1 = d[((d.controller == R.MX) & (d["shift"] != "pursuer")) | ((d.controller == R.MT) & (d["shift"] == "pursuer"))].copy()
    t1["controller"] = A.T1
    import pandas as pd
    d = pd.concat([d, t1], ignore_index=True)
    arms = [(E4.F, "Frozen SNN v2"), (R.LOOM, "Frozen + looming reflex"), (R.MP, "MPC, positions only"),
            (R.MX, "MPC, positions + velocities"), (A.T1, "T1 teacher (MPC, CV movers)"), (R.AS, "A* teacher")]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"wspace": 0.18})
    for ax, col, title in ((axs[0], "moving", "Moving-obstacle collisions (% of episodes)"),
                           (axs[1], "success", "Success (% of episodes)")):
        w = 0.13
        for i, (a, lab) in enumerate(arms):
            m, lo, hi = [], [], []
            for c in R.CONDS:
                s = (A.unit_table(d, a, c, col) if a in (E4.F, R.LOOM) else A.seed_table(d, a, c, col))
                mu, se = s.mean(), s.std(ddof=1) / np.sqrt(len(s))
                m.append(mu); lo.append(1.96 * se); hi.append(1.96 * se)
            x = np.arange(4) + (i - 2.5) * w
            ax.bar(x, m, w * 0.88, color=COL[i], label=lab, yerr=[lo, hi], error_kw={"elinewidth": 1, "ecolor": TXT2, "capsize": 0})
        ax.set_xticks(np.arange(4)); ax.set_xticklabels(["no shift", "fast ×5", "pursuer 0.45", "crowd +9"], color=TXT)
        ax.set_title(title, color=TXT, fontsize=11, loc="left")
        ax.set_ylim(0, 100)
        style(ax)
    axs[0].legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    fig.text(0.01, 0.005, "Bars: means over 40 seeds (privileged arms, 30 eps each) or 120 net×seed units (SNN arms); "
             "whiskers: 95% CI. E4 evaluation env seeds, paired.", fontsize=7.5, color=TXT2)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_av_outcomes.png", dpi=150, bbox_inches="tight")


def fig_geometry():
    g = json.loads((R.OUT / "analysis/geometry.json").read_text())["summary"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    labs = {"none": "no shift", "fast_movers": "fast ×5", "pursuer": "pursuer 0.45", "crowd": "crowd +9"}
    for ax, key, title in ((axs[0], "unicycle", "Unicycle, 4 discrete actions (realistic)"),
                           (axs[1], "holo", "Holonomic disc, |u| ≤ 0.51 m/s (optimistic)")):
        for i, c in enumerate(R.CONDS):
            L = [0.5, 1.0, 1.5, 2.0]
            y = [g[c][f"L{l}"][f"unavoidable_{key}_pct"] for l in L]
            ci = np.array([g[c][f"L{l}"][f"ci_{key}"] for l in L])
            ax.plot(L, y, "-o", color=COL[i], lw=2, ms=6, label=f"{labs[c]} (n={g[c]['n_collisions']})")
            ax.fill_between(L, ci[:, 0], ci[:, 1], color=COL[i], alpha=0.12, lw=0)
        ax.set_title(title, color=TXT, fontsize=11, loc="left")
        ax.set_xlabel("lead time before the logged impact (s)", color=TXT2)
        ax.set_xticks([0.5, 1.0, 1.5, 2.0])
        style(ax)
    axs[0].set_ylabel("geometrically unavoidable (%)", color=TXT2)
    axs[0].set_ylim(0, 100)
    axs[0].legend(frameon=False, fontsize=8.5)
    fig.savefig(FIG / "fig_av_geometry.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    which = sys.argv[1:] or ["moving", "geometry"]
    if "moving" in which:
        fig_moving()
    if "geometry" in which:
        fig_geometry()
