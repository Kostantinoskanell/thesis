"""L9c figures.  usage: l9c_figures.py wv|ppo|onchip   (reads archive/L9c_device_walker/results/heldout_c/*.json)"""
from __future__ import annotations

import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from l9c_analysis import LAB, add_taskfail, group, items, load

A = os.path.join(ROOT, "archive", "L9c_device_walker")
R = os.path.join(A, "results", "heldout_c")
FIG = os.path.join(A, "figures")
C = {"base": "#7f7f7f", "dq16": "#1f77b4", "dq32": "#ff7f0e", "dq16r2": "#2ca02c",
     "dppo16": "#d62728", "cppo16": "#9467bd"}


def unit_rates(rs, key="fell"):
    return np.array([np.mean([e[key] for e in r["episodes"]]) for r in rs])


def ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    b = [x[rng.integers(0, x.size, x.size)].mean() for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def wv():
    G = {a: group(add_taskfail(load(os.path.join(R, f"wv_{a}_heldout_c.json")))) for a in ("base", "dq16", "dq32", "dq16r2")}
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, cfg, clean in ((axs[0], "L16 s2 d5", "L16"), (axs[1], "L32 s2 d5", "L32")):
        for j, a in enumerate(G):
            ks = [0, 1, 3]
            m, lo, hi = [], [], []
            for k in ks:
                x = 100 * unit_rates(items(G[a], cfg, k)); c = ci(x)
                m.append(x.mean()); lo.append(x.mean() - c[0]); hi.append(c[1] - x.mean())
            xs = np.array(ks) + (j - 1.5) * 0.08
            ax.errorbar(xs, m, yerr=[lo, hi], marker="o", color=C[a], label=LAB[a], capsize=3)
            nf = 100 * unit_rates(items(G[a], clean, 0)).mean()
            ax.axhline(nf, color=C[a], ls=":", lw=1)
        fl = 100 * unit_rates(items(G["base"], "float", 0)).mean()
        ax.axhline(fl, color="k", ls="--", lw=0.8)
        ax.set_xticks([0, 1, 3]); ax.set_xlabel("write-verify retries k")
        ax.set_title(f"{cfg} (5 chips × 3 seeds × 140 eps)\ndotted: same policy, noise-free {clean}; dashed: float base")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("falls, % of heldout_c episodes (95 % CI over seed×chip)")
    axs[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_wv_falls.png"), dpi=110)
    print("fig_wv_falls.png")


def ppo():
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for arm in ("dppo16", "cppo16"):
        for f in sorted(glob.glob(os.path.join(ROOT, "data", "l9c_ppo", f"t2c_sp_s*_{arm}_ppo.json"))):
            L = json.load(open(f))["log"]
            it = np.array([r["it"] for r in L])
            sm = lambda v: np.convolve(v, np.ones(20) / 20, mode="valid")
            for ax, key in zip(axs, ("reward_per_step", "falls", "track")):
                v = np.array([r[key] for r in L], float)
                ax.plot(it[19:], sm(v), color=C[arm], alpha=0.8, lw=1,
                        label=LAB[arm] if "s0" in f else None)
    for ax, t in zip(axs, ("reward / step (20-it mean)", "falls per iteration (256 envs × 48 steps)", "training tracking error m/s")):
        ax.set_title(t, fontsize=9); ax.set_xlabel("PPO iteration"); ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_ppo_training.png"), dpi=110)
    rs = add_taskfail(load(os.path.join(R, "ppo_heldout_c.json")))
    by = {}
    for r in rs:
        by.setdefault(r["name"].split("_")[-1], []).append(r)
    G = {a: group(v) for a, v in by.items()}
    cells = [("float", 0, "float"), ("L16", 0, "L16"), ("L16 s2 d5", 0, "L16 s2 d5"), ("L16 s2 d5", 3, "L16 s2 d5\nk3"),
             ("L32 s2 d5", 0, "L32 s2 d5")]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for j, a in enumerate(("dq16", "cppo16", "dppo16")):
        for i, (cfg, k, _) in enumerate(cells):
            x = 100 * unit_rates(items(G[a], cfg, k)); c = ci(x)
            ax.bar(i + (j - 1) * 0.27, x.mean(), 0.25, color=C[a], label=LAB[a] if i == 0 else None,
                   yerr=[[x.mean() - c[0]], [c[1] - x.mean()]], capsize=2)
    ax.set_xticks(range(len(cells))); ax.set_xticklabels([c[2] for c in cells])
    ax.set_ylabel("falls, % (95 % CI over seed×chip)"); ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8)
    ax.set_title("heldout_c: device-in-the-loop PPO vs its start (dq16) and PPO without devices", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_ppo_falls.png"), dpi=110)
    print("fig_ppo_training.png fig_ppo_falls.png")


if __name__ == "__main__":
    {"wv": wv, "ppo": ppo}[sys.argv[1]]()
