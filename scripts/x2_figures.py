"""X2 figures from results/analysis.json (+ screen.jsonl, choice.json). Presentation only."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from x2_launch import ARCH  # noqa: E402
from x2_pathwayA import SHIFTS  # noqa: E402

COL = {"Frozen-native": "#9c9c9c", "Frozen-TM": "#555555", "Heuristic-A": "#257de0", "Constant-A": "#f47230",
       "Oracle-A": "#00b894"}
ARMS = list(COL)
CONDS = ["none"] + SHIFTS
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})


def main():
    A = json.load(open(ARCH / "results/analysis.json"))
    F = ARCH / "figures"; F.mkdir(exist_ok=True)
    R = A["rates"]

    # 1. task failure and falls per condition
    fig, axs = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    x = np.arange(len(CONDS) + 1); w = 0.16
    for ax, m, lab in zip(axs, ("task_fail", "fell"), ("task failure %", "falls %")):
        for j, a in enumerate(ARMS):
            v = [R[m][a][c] for c in CONDS] + [R[m][a]["mean9"]]
            ax.bar(x + (j - 2) * w, v, w * 0.9, color=COL[a], label=a)
        ax.set_ylabel(lab); ax.set_ylim(0, 100)
    axs[0].legend(ncol=5, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.18))
    axs[1].set_xticks(x); axs[1].set_xticklabels(CONDS + ["mean of 9 shifts"], rotation=25, ha="right")
    axs[0].set_title("X2: archived t2c_sp walkers, 3 seeds x 40 blocks x 16 commands = 1,920 episodes per bar", loc="left",
                     pad=26)
    fig.tight_layout(); fig.savefig(F / "fig_rates.png", dpi=150); plt.close(fig)

    # 2. forest: paired deltas vs Frozen-TM (and H - C), hierarchical 95 % CI
    T = A["contrasts"]["task_fail"]
    fig, ax = plt.subplots(figsize=(8, 6.4))
    rows = SHIFTS + ["mean9"]
    for j, (name, col, lab) in enumerate([("H-F", COL["Heuristic-A"], "Heuristic-A - Frozen-TM"),
                                          ("C-F", COL["Constant-A"], "Constant-A - Frozen-TM"),
                                          ("O-F", COL["Oracle-A"], "Oracle-A - Frozen-TM"),
                                          ("H-C", "#6a4ce2", "Heuristic-A - Constant-A")]):
        for i, c in enumerate(rows):
            v = T[name][c]; y = i + (j - 1.5) * 0.18
            ax.plot(v["ci95"], [y, y], color=col, lw=2)
            ax.plot(v["delta"], y, "o", color=col, ms=5, label=lab if i == 0 else None)
    ax.axvline(0, color="#191919", lw=0.8)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows); ax.invert_yaxis()
    ax.set_xlabel("paired Δ task failure (pts), 95 % hierarchical CI (walkers, then blocks)")
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    fig.tight_layout(); fig.savefig(F / "fig_forest.png", dpi=150); plt.close(fig)

    # 3. headroom shares
    H = A["headroom"]["task_fail"]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    cs = [c for c in SHIFTS if H["Heuristic-A"]["per_cond"][c]["share"] is not None]
    xx = np.arange(len(cs) + 1)
    for j, a in enumerate(("Heuristic-A", "Constant-A")):
        v = [H[a]["per_cond"][c]["share"] * 100 for c in cs] + [H[a]["share"] * 100]
        lo = [H[a]["per_cond"][c]["ci95"][0] * 100 for c in cs] + [H[a]["ci95"][0] * 100]
        hi = [H[a]["per_cond"][c]["ci95"][1] * 100 for c in cs] + [H[a]["ci95"][1] * 100]
        xs = xx + (j - 0.5) * 0.3
        ax.bar(xs, v, 0.27, color=COL[a], label=a)
        ax.vlines(xs, lo, hi, color="#191919", lw=1)
    ax.axhline(100 * A["headroom"]["d43_LReSRMA_share"], color="#6a4ce2", ls="--", lw=1.2,
               label="D43 L-ReS-RMA share 65.5 % (indirect: other walkers/PC)")
    ax.axhline(0, color="#191919", lw=0.8)
    ax.set_xticks(xx); ax.set_xticklabels([f"{c}\n(hr {H['Heuristic-A']['per_cond'][c]['headroom']:.0f})" for c in cs]
                                          + [f"mean of 9\n(hr {H['Heuristic-A']['oracle_headroom_pts']:.1f})"], fontsize=7.5, rotation=20, ha="right")
    ax.set_ylabel("share of Oracle-A headroom (%)\n(CIs clipped at axis)"); ax.set_ylim(-60, 160)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Headroom share = (Frozen-TM - arm)/(Frozen-TM - Oracle-A); shifts with oracle headroom > 5 pts",
                 loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(F / "fig_headroom.png", dpi=150); plt.close(fig)

    # 4. estimator diagnostics (exploratory)
    D = A["estimator_diag_exploratory"]["Heuristic-A"]; O = A["estimator_diag_exploratory"]["Oracle-A"]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    names = ["FR", "FL", "RR", "RL", "ice"]
    for i, c in enumerate(CONDS):
        for k in range(5):
            xk = i + (k - 2) * 0.15
            ax.bar(xk, D[c]["e_mean"][k], 0.13, color=COL["Heuristic-A"] if k < 4 else "#00b894")
            ax.plot([xk - 0.07, xk + 0.07], [O[c]["e_mean"][k]] * 2, color="#191919", lw=1.5)
    ax.set_xticks(range(len(CONDS))); ax.set_xticklabels(CONDS, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("time-mean e (alive, t ≥ 1 s)")
    ax.set_title("Heuristic-A estimate per leg FR FL RR RL + ice (bars; ice in aqua) vs truth (black ticks) - exploratory",
                 loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(F / "fig_estimator.png", dpi=150); plt.close(fig)

    # 5. screening grid
    ch = json.load(open(ARCH / "choice.json"))
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for a, v in ch["table"].items():
        col = COL["Heuristic-A"] if a.startswith("H_") else (COL["Constant-A"] if a.startswith("C_") else "#555555")
        ax.plot(v["N0"], v["S9"], "o", color=col, ms=6)
        if a in (ch["heuristic"]["config"], ch["constant"]["config"], "Frozen-TM"):
            ax.annotate(a, (v["N0"], v["S9"]), xytext=(5, 3), textcoords="offset points", fontsize=8)
    ax.axvline(ch["frozen_tm_screen"]["N0"] + 2.0, color="#191919", ls=":", lw=1)
    ax.set_xlabel("screening task failure on none (%)"); ax.set_ylabel("screening mean task failure, 9 shifts (%)")
    ax.set_title("Screening (seeds 74000-74007): blue = Heuristic grid, orange = Constant grid", loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(F / "fig_screen.png", dpi=150); plt.close(fig)
    print("figures written to", F)


if __name__ == "__main__":
    main()
