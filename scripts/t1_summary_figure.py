"""T1 summary: outcome composition of the A* vs MPC teachers on 100 paired base episodes.

Reads archive/T1_teacher_v2/teacher_eval_base.csv; writes fig_teacher_outcomes.png and
teacher_outcomes.gif (bars grow episode by episode) with Wilson 95% CIs on success,
exact McNemar p on the paired discordant episodes, and time-to-goal of successes.
"""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "archive" / "T1_teacher_v2"
rows = list(csv.DictReader(open(D / "teacher_eval_base.csv")))
by = {(r["teacher"], int(r["seed"])): r for r in rows}
seeds = sorted({s for t, s in by if ("astar", s) in by and ("mpc", s) in by})
TEACH = [("astar", "A* teacher (v1)"), ("mpc", "MPC teacher (v2)")]
CATS = [("reached", "reached", "#4c9a5e"), ("dyn", "collision: moving", "#d1603d"),
        ("stat", "collision: static", "#8c5a3c"), ("fell", "fell", "#7a6fb0"),
        ("timeout", "timeout", "#b0b0b0")]


def cat(r):
    if r["reached"] == "1":
        return "reached"
    if r["collision"] == "1":
        return "dyn" if r["collision_kind"] == "dynamic" else "stat"
    if r["fell"] == "1":
        return "fell"
    return "timeout"


def wilson(k, n, z=1.96):
    if n == 0:
        return 0, 0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def mcnemar(ss):
    b = sum(by[("astar", s)]["reached"] == "1" and by[("mpc", s)]["reached"] == "0" for s in ss)
    c = sum(by[("astar", s)]["reached"] == "0" and by[("mpc", s)]["reached"] == "1" for s in ss)
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
    return b, c, p


fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=85,
                              gridspec_kw={"width_ratios": [1.3, 1]})


def draw(n):
    ss = seeds[:n]
    ax.clear(); ax2.clear()
    for i, (t, lab) in enumerate(TEACH):
        cs = [cat(by[(t, s)]) for s in ss]
        left = 0
        for key, clab, col in CATS:
            k = cs.count(key)
            ax.barh(i, k, left=left, color=col, label=clab if i == 0 else None, height=0.55)
            if k >= 3:
                ax.text(left + k / 2, i, str(k), ha="center", va="center", fontsize=8, color="w")
            left += k
        k = cs.count("reached")
        lo, hi = wilson(k, len(ss))
        ax.errorbar(k, i + 0.38, xerr=[[max(0.0, k - lo * len(ss))], [max(0.0, hi * len(ss) - k)]], fmt="v", color="k",
                    ms=4, capsize=3)
        ax.text(len(ss) + 1, i, f"{100 * k / max(1, len(ss)):.0f}%\n[{100 * lo:.0f}, {100 * hi:.0f}]",
                va="center", fontsize=8)
    ax.set_yticks([0, 1]); ax.set_yticklabels([l for _, l in TEACH], fontsize=8)
    ax.set_xlim(0, 118); ax.set_ylim(-0.5, 1.75)
    ax.set_xlabel(f"episodes (paired, seeds 1000-{1000 + max(n, 1) - 1})", fontsize=8)
    b, c, p = mcnemar(ss)
    ax.set_title(f"Outcomes, n={len(ss)} paired | discordant {b} vs {c}, exact McNemar p={p:.1e}",
                 fontsize=8)
    ax.legend(fontsize=7, loc="upper left", ncol=3, frameon=False)
    data = [[float(by[(t, s)]["t"]) for s in ss if by[(t, s)]["reached"] == "1"] for t, _ in TEACH]
    if all(len(d) > 1 for d in data):
        ax2.boxplot(data, widths=0.5)
        for j, d in enumerate(data):
            ax2.scatter(np.full(len(d), j + 1) + np.random.default_rng(j).uniform(-0.12, 0.12, len(d)),
                        d, s=6, alpha=0.5)
            ax2.text(j + 1.28, np.mean(d), f"mean {np.mean(d):.1f} s", fontsize=7)
    ax2.set_xticks([1, 2]); ax2.set_xticklabels(["A*", "MPC"], fontsize=8)
    ax2.set_ylabel("time to goal (s), successes only", fontsize=8)
    ax2.set_title("Speed of successful episodes", fontsize=8)
    fig.tight_layout()


draw(len(seeds))
fig.savefig(D / "fig_teacher_outcomes.png")
frames = list(range(5, len(seeds) + 1, 5)) + [len(seeds)] * 5
anim = FuncAnimation(fig, draw, frames=frames)
anim.save(D / "teacher_outcomes.gif", writer=PillowWriter(fps=4))
print(len(seeds), mcnemar(seeds))
