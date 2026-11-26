"""R4 E1: draw trap layouts (all candidates, or a given id list) -> archive/R4_shifts/<out>.png.

  python scripts/r4_fig_layouts.py                      # all candidates
  python scripts/r4_fig_layouts.py --ids e1 --out fig_e1_layouts   # the selected E1 set
Optional --csv screen_trap.csv annotates each panel with SNN v2 / MPC success.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from nmc.envs.trap_layouts import CANDIDATES, E1_LAYOUTS


def draw(ax, L, title=""):
    ax.add_patch(plt.Rectangle((-5, -5), 10, 10, fill=False, lw=2, ec="0.4"))
    for x, y in L.wall_discs():
        ax.add_patch(plt.Circle((x, y), L.wall_r, color="0.35"))
    for (a, b, v) in L.movers:
        ax.plot([a[0], b[0]], [a[1], b[1]], color="tab:orange", lw=6, alpha=0.5)
    ax.add_patch(plt.Rectangle((L.start[0] - L.start_jitter_m, L.start[1] - L.start_jitter_m),
                               2 * L.start_jitter_m, 2 * L.start_jitter_m, color="tab:blue", alpha=0.3))
    ax.arrow(L.start[0], L.start[1], 0.8 * np.cos(L.start_yaw), 0.8 * np.sin(L.start_yaw),
             width=0.08, color="tab:blue")
    ax.add_patch(plt.Circle(L.goal, 0.6, color="tab:green", alpha=0.5))
    ax.set_xlim(-5.2, 5.2); ax.set_ylim(-5.2, 5.2); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="all")
    ap.add_argument("--csv", default="")
    ap.add_argument("--out", default="fig_trap_candidates")
    args = ap.parse_args()
    ids = (list(range(len(CANDIDATES))) if args.ids == "all" else
           E1_LAYOUTS if args.ids == "e1" else [int(x) for x in args.ids.split(",")])
    succ = defaultdict(list)
    if args.csv:
        for r in csv.DictReader(open(ROOT / "archive" / "R4_shifts" / args.csv)):
            who = "MPC" if r["student"] == "MPC" else ("SNN" if r["student"].startswith("SNN") else "MLP")
            succ[(int(float(r["severity"])), who)].append(int(r["reached"]))
    n = len(ids); cols = min(8, n); rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(2.1 * cols, 2.3 * rows), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, i in zip(axs.flat, ids):
        ax.axis("on")
        L = CANDIDATES[i]
        t = f"#{i} {L.name.split('(')[0]} {L.name.split('|')[1]}"
        if args.csv:
            s = " ".join(f"{w} {100 * np.mean(succ[(i, w)]):.0f}" for w in ("SNN", "MLP", "MPC") if succ[(i, w)])
            t += "\n" + s
        draw(ax, L, t)
    fig.tight_layout()
    out = ROOT / "archive" / "R4_shifts" / f"{args.out}.png"
    fig.savefig(out, dpi=90)
    print(out)


if __name__ == "__main__":
    main()
