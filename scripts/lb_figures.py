"""L-B figures: adaptation curves, forest plot, learned-parameter trajectories, screening table plot.
Run: .venv/bin/python scripts/lb_figures.py archive/LB_weak_leg/results/eval_*.jsonl
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lb_stats import curve, load_rows

FIG = os.path.join(ROOT, "archive/LB_weak_leg/figures")
COL = dict(frozen="#444444", rm="#d62728", rm_noise="#ff9896", rstdp="#9467bd", ta="#8c564b", dr="#1f77b4",
           nomft="#aec7e8", cpg_frozen="#2ca02c", cpg_rm="#ff7f0e", cpg_noise="#ffbb78")
ORDER = ["frozen", "rm", "rm_noise", "rstdp", "ta", "dr", "nomft", "cpg_frozen", "cpg_rm", "cpg_noise"]
LEGS = ["FR", "FL", "RR", "RL"]


def curves_fig(rows, shift, out):
    arms = [a for a in ORDER if any(r["arm"] == a and r["shift"] == shift for r in rows)]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (m, lab) in zip(axs, [("taskfail", "task failure (all episodes)"), ("fell", "falls"),
                                  ("drift", "heading drift |w_z - c_wz| (rad/s)")]):
        for a in arms:
            mu, lo, hi = curve(rows, a, shift, m)
            x = np.arange(1, 21)
            ls = "--" if a in ("rm_noise", "cpg_noise", "nomft") else "-"
            ax.plot(x, mu, ls, color=COL[a], label=a, lw=1.8 if ls == "-" else 1.2)
            ax.fill_between(x, lo, hi, color=COL[a], alpha=0.08)
        ax.axvspan(10.5, 20.5, color="k", alpha=0.04)
        ax.set_xlabel("episode in block (20 s each; shaded = late window)")
        ax.set_title(lab)
        ax.set_xlim(1, 20)
    axs[0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"L-B adaptation curves, {shift} (mean over 120 units; 95 % bootstrap band over units)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def forest(analysis, out):
    items = []
    for cid, d in analysis["primary"].items():
        items.append((f"{cid} {d['A']} − {d['B']} (RL0.6)", d, "k"))
    for sh, dd in analysis.get("secondary_shift", {}).items():
        for cid, d in dd["family"].items():
            items.append((f"{cid} {d['A']} − {d['B']} ({sh}, sec.)", d, "#888888"))
    ta = analysis["secondary"]["weakRL0.6"].get("X_ta_taskfail")
    if ta:
        items.append(("X ta − frozen (RL0.6, expl.)", ta, "#8c564b"))
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(items) + 1.2))
    for i, (lab, d, c) in enumerate(items[::-1]):
        ax.plot([100 * d["ci95"][0], 100 * d["ci95"][1]], [i, i], color=c, lw=2)
        ax.plot(100 * d["est"], i, "o", color=c)
        ph = d.get("p_holm")
        ax.text(101, i, f"{100*d['est']:+.1f}" + (f"  Holm p {ph:.3g}" if ph is not None else ""), va="center", fontsize=7,
                transform=ax.get_yaxis_transform() if False else ax.transData)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([x[0] for x in items[::-1]], fontsize=7)
    ax.axvline(0, color="k", lw=0.8); ax.axvspan(-5, 5, color="g", alpha=0.07)
    ax.set_xlabel("Δ late-window task failure (pts; 95 % hierarchical bootstrap CI; green = TOST ±5)")
    xs = [100 * d["ci95"][j] for _, d, _ in items for j in (0, 1)]
    ax.set_xlim(min(xs + [-10]) - 3, max(xs + [10]) + 18)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def theta_fig(rows, shift, out):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    for ax, arm, kinds in [(axs[0], "rm", ["amp", "phase", "off"]), (axs[1], "cpg_rm", ["d_alpha", "d_phi"])]:
        sel = [r for r in rows if r["arm"] == arm and r["shift"] == shift and "theta" in r]
        if not sel:
            continue
        K = len(kinds)
        T = np.full((20, len(sel) // 20 + 1, 4 * K), np.nan)
        cnt = np.zeros(20, int)
        for r in sel:
            T[r["ep"], cnt[r["ep"]]] = r["theta"]; cnt[r["ep"]] += 1
        m = np.nanmean(T, 1)
        for li, leg in enumerate(LEGS):
            for ki, kd in enumerate(kinds):
                ax.plot(np.arange(1, 21), m[:, li * K + ki], ["-", "--", ":"][ki], color=f"C{li}",
                        label=f"{leg} {kd}", lw=2.2 if leg == shift[4:6] else 1)
        ax.set_title(f"{arm}: mean learned θ at episode end ({shift}); thick = weak leg")
        ax.set_xlabel("episode in block"); ax.axhline(0, color="k", lw=0.5)
        ax.legend(fontsize=6, ncol=4)
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def main():
    rows = load_rows(sys.argv[1:])
    os.makedirs(FIG, exist_ok=True)
    for sh in sorted({r["shift"] for r in rows}):
        curves_fig(rows, sh, os.path.join(FIG, f"fig_curves_{sh}.png"))
        if sh != "none":
            theta_fig(rows, sh, os.path.join(FIG, f"fig_theta_{sh}.png"))
    an = os.path.join(ROOT, "archive/LB_weak_leg/results/analysis.json")
    if os.path.exists(an):
        forest(json.load(open(an)), os.path.join(FIG, "fig_forest.png"))
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
