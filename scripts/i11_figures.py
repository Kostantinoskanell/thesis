"""I11 figures from analysis/eval_test.json: RMSE vs horizon per method (all rays / mover rays, with bootstrap CIs),
mover-ray RMSE at 1 s per condition.

  PYTHONPATH=src python scripts/i11_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "archive" / "I11_spiking_range_forecaster"
ORDER = ["persistence", "cv", "kalman", "blob", "mlp", "snn"]
LABEL = {"persistence": "(a) persistence", "cv": "(b) ego-comp. const. velocity", "kalman": "(c) per-ray Kalman",
         "blob": "(d) blob tracker + disc", "mlp": "MLP 198-256-256-96", "snn": "SNN (DirectSNN, T=2)"}
COLOR = {"persistence": "#9e9e9e", "cv": "#fdae61", "kalman": "#d73027", "blob": "#7b3294", "mlp": "#2c7bb6",
         "snn": "#1a9850"}
HX = [0.48, 1.0, 2.0]


def main():
    E = json.loads((ARCH / "analysis" / "eval_test.json").read_text())
    ci = E.get("boot", {}).get("rmse_ci", {})
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), dpi=130)
    for si, (sub, ttl) in enumerate(((0, "all valid rays"), (1, "mover-bearing rays (primary at 1 s)"))):
        ax = axs[si]
        for k in ORDER:
            if k not in E["rmse"]:
                continue
            y = np.array(E["rmse"][k])[:, sub]
            ax.plot(HX, y, "-o", color=COLOR[k], label=LABEL[k], lw=2 if k in ("snn", "mlp") else 1.3, ms=4)
            if k in ci:
                lo = np.array(ci[k]["lo"])[:, sub]; hi = np.array(ci[k]["hi"])[:, sub]
                ax.fill_between(HX, lo, hi, color=COLOR[k], alpha=0.15, lw=0)
        ax.set_xlabel("forecast horizon (s)")
        ax.set_ylabel("RMSE (m)")
        ax.set_title(ttl, fontsize=10)
        ax.set_xticks(HX)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    fig.suptitle("I11 test split (2,400 episodes, 200 maps): world-forecast range error, 95 % cluster-bootstrap bands",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(ARCH / "figures" / "fig_i11_rmse_vs_horizon.png")
    plt.close(fig)

    pc = E["mover_rmse_per_condition"]
    conds = list(pc)
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=130)
    w = 0.13
    for j, k in enumerate(ORDER):
        vals = []
        for c in conds:
            if k in ("snn", "mlp"):
                v = np.mean([pc[c][f"{k}_s{s}"][1] for s in range(3) if f"{k}_s{s}" in pc[c]])
            else:
                v = pc[c].get(k, [np.nan] * 3)[1]
            vals.append(v)
        ax.bar(np.arange(len(conds)) + (j - 2.5) * w, vals, w, color=COLOR[k], label=LABEL[k])
    ax.set_xticks(np.arange(len(conds)))
    ax.set_xticklabels(["no shift", "fast movers x5", "pursuer 0.45", "crowd +9"])
    ax.set_ylabel("mover-ray RMSE at 1 s (m)")
    ax.legend(fontsize=6, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ARCH / "figures" / "fig_i11_mover_rmse_by_condition.png")
    plt.close(fig)

    # relative reduction vs best heuristic, per horizon and subset (SNN, MLP)
    B = E.get("boot", {}).get("rho_vs_best_heuristic", {})
    if B:
        fig, ax = plt.subplots(figsize=(7, 3.4), dpi=130)
        subs = E["subsets"]
        for j, g in enumerate(("snn", "mlp")):
            if g not in B:
                continue
            p = np.array(B[g]["point"]); lo = np.array(B[g]["lo"]); hi = np.array(B[g]["hi"])
            for hi_ in range(3):
                x = hi_ * 2.6 + np.arange(len(subs)) * 0.45 + j * 0.18
                ax.errorbar(x, 100 * p[hi_], yerr=[100 * (p[hi_] - lo[hi_]), 100 * (hi[hi_] - p[hi_])], fmt="o",
                            color=COLOR[g], ms=3, lw=1, label=LABEL[g] if hi_ == 0 else None)
        ax.axhline(15, color="k", ls="--", lw=0.8)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks([hi_ * 2.6 + k * 0.45 + 0.09 for hi_ in range(3) for k in range(len(subs))])
        ax.set_xticklabels([f"{s}\n{h}" for h in ("0.5s", "1s", "2s") for s in subs], fontsize=5, rotation=90)
        ax.set_ylabel("RMSE reduction vs best heuristic (%)")
        ax.legend(fontsize=7)
        ax.set_title("dashed = pre-set bar (15 %), primary = mover @ 1s", fontsize=8)
        fig.tight_layout()
        fig.savefig(ARCH / "figures" / "fig_i11_reduction_forest.png")
        plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
