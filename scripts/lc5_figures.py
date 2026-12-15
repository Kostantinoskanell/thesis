"""L-C5 figures from results/analysis.json (run scripts/lc5_analysis.py first).

  fig_outcomes.png    success / collision / fall per nominal arm, mean with 95 % CI over units
  fig_energy.png      compute energy per metre (navigator + walker split), headline accounting
  fig_robustness.png  success and fall: (b) L9 vs (c) S_star under nominal, ice 0.15, weak RL x0.6
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "archive", "LC5_terrain_walker_stack")
TEXT, TEXT2, GRID = "#191919", "#666666", "#dddddd"
COL = {"a_kin": "#257de0", "b_l9": "#f47230", "c_sstar": "#00b894", "c2_sstar_fl": "#00b894", "t_teacher": "#999999"}
HATCH = {"c2_sstar_fl": "///"}
LAB = {"a_kin": "(a) kinematic", "b_l9": "(b) L9 t2c_sp\n(lrtma)", "c_sstar": "(c) S_star", "c2_sstar_fl": "(c2) S_star\nfloor-only scan",
       "t_teacher": "(t) MLP teacher\n(anchor)"}
NOM = ["a_kin", "b_l9", "c_sstar", "c2_sstar_fl", "t_teacher"]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#aaaaaa")
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def bars(ax, arms, A, metric, title, ylab):
    x = np.arange(len(arms))
    m = [A[a][metric]["mean"] for a in arms]
    lo = [A[a][metric]["mean"] - A[a][metric]["ci95"][0] for a in arms]
    hi = [A[a][metric]["ci95"][1] - A[a][metric]["mean"] for a in arms]
    ax.bar(x, m, width=0.62, color=[COL[a] for a in arms], hatch=[HATCH.get(a, "") for a in arms],
           edgecolor="white", linewidth=2)
    ax.errorbar(x, m, yerr=[lo, hi], fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
    for xi, v in zip(x, m):
        ax.text(xi, v + max(hi) + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(x, [LAB[a] for a in arms], fontsize=7.5, color=TEXT)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.set_ylabel(ylab, fontsize=8, color=TEXT2)
    style(ax)


def main():
    R = json.load(open(os.path.join(D, "results", "analysis.json")))
    A = R["arms"]
    arms = [a for a in NOM if a in A]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    bars(axs[0], arms, A, "success", "Success (reached goal)", "% of episodes")
    bars(axs[1], arms, A, "collision", "Collision", "% of episodes")
    bars(axs[2], arms, A, "fall", "Fall", "% of episodes")
    fig.suptitle(f"L-C5 full stack, SNN v2 navigator, {A['c_sstar']['n_episodes']} paired episodes per arm (mean, 95 % CI over 25-seed units)",
                 fontsize=10, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(D, "figures", "fig_outcomes.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(arms))
    nav = [A[a]["uJ_per_m_nav"]["mean"] for a in arms]
    wk = [A[a]["uJ_per_m_walk"]["mean"] for a in arms]
    ax.bar(x, nav, width=0.6, color="#cfcfcf", edgecolor="white", linewidth=2, label="navigator (SNN v2)")
    ax.bar(x, wk, width=0.6, bottom=nav, color=[COL[a] for a in arms], hatch=[HATCH.get(a, "") for a in arms],
           edgecolor="white", linewidth=2, label="walker")
    for xi, n_, w_ in zip(x, nav, wk):
        ax.text(xi, n_ + w_ + 2, f"{n_ + w_:.0f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [LAB[a] for a in arms], fontsize=7.5, color=TEXT)
    ax.set_ylabel("compute energy, µJ per metre (E1-v2 int8)", fontsize=8, color=TEXT2)
    ax.set_title("Energy per metre: navigator (grey) + walker (colour)", fontsize=10, color=TEXT, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(D, "figures", "fig_energy.png"), dpi=150)
    plt.close(fig)

    conds = [("nominal", "b_l9", "c_sstar"), ("ice μ 0.15", "b_l9_ice", "c_sstar_ice"), ("weak RL ×0.6", "b_l9_weak", "c_sstar_weak")]
    conds = [c for c in conds if c[1] in A and c[2] in A]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in zip(axs, ("success", "fall"), ("Success", "Fall")):
        for j, (name, b, c) in enumerate(conds):
            for k, (arm, col) in enumerate(((b, COL["b_l9"]), (c, COL["c_sstar"]))):
                e = A[arm][metric]
                xx = j + (k - 0.5) * 0.34
                ax.bar(xx, e["mean"], width=0.32, color=col, edgecolor="white", linewidth=2,
                       label=("(b) L9 t2c_sp (lrtma)" if k == 0 else "(c) S_star") if j == 0 else None)
                ax.errorbar(xx, e["mean"], yerr=[[e["mean"] - e["ci95"][0]], [e["ci95"][1] - e["mean"]]], fmt="none",
                            ecolor=TEXT, elinewidth=1, capsize=3)
                ax.text(xx, e["ci95"][1] + 1, f"{e['mean']:.1f}", ha="center", fontsize=8, color=TEXT)
        ax.set_xticks(range(len(conds)), [f"{c[0]}\n(n = {A[c[2]]['n_episodes']})" for c in conds], fontsize=8, color=TEXT)
        ax.set_ylabel("% of episodes", fontsize=8, color=TEXT2)
        ax.set_title(title + " (robustness rows are descriptive)", fontsize=10, color=TEXT, loc="left")
        style(ax)
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(D, "figures", "fig_robustness.png"), dpi=150)
    plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
