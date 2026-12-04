"""Track HR figures (reads archive/HR_headroom/*.csv|json written by hr_headroom.py / hr_trainability.py).

Usage: .venv/bin/python scripts/hr_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "HR_headroom"
RNG = np.random.default_rng(7)

COND_COLORS = {
    "P1 dropout0.2": "#1f77b4", "P1 bias3": "#17becf", "P1 none": "#393b79",
    "P2 dropout0.2": "#8c564b",
    "P3 e1": "#d62728", "P3 steer_bias": "#ff7f0e", "P3 cmd_latency": "#2ca02c", "P3 lidar_yaw": "#9467bd",
    "P3 none": "#7f7f7f",
    "P4 e1": "#d62728", "P4 steer_bias": "#ff7f0e", "P4 cmd_latency": "#2ca02c", "P4 lidar_yaw": "#9467bd",
    "P4 none": "#7f7f7f", "P4 e1 (DR nets)": "#e377c2", "P4 cmd_latency (DR nets)": "#bcbd22",
    "P1 dropout0.2 (PC-2 re-run)": "#1f77b4",
}
PANELS = [("PC-1", "e-prop"), ("PC-1", "R-STDP"), ("PC-1", "ThreshAdapt"), ("PC-2", "ThreshAdapt")]


def seed_boot_mean(x, seeds, B=2000):
    x = np.asarray(x); seeds = np.asarray(seeds)
    cl = [np.flatnonzero(seeds == s) for s in np.unique(seeds)]
    bs = [x[np.concatenate([cl[j] for j in RNG.integers(0, len(cl), len(cl))])].mean() for _ in range(B)]
    return np.percentile(bs, [2.5, 97.5])


def fig_headroom(u, cells, pooled):
    fig, axes = plt.subplots(2, 4, figsize=(19, 10.5), gridspec_kw={"height_ratios": [1.25, 1]})
    for j, (plat, rule) in enumerate(PANELS):
        d = u[(u.platform == plat) & (u.rule == rule)]
        c = cells[(cells.platform == plat) & (cells.rule == rule)]
        ax = axes[0, j]
        handles = []
        for cond, dc in d.groupby("cond", sort=False):
            col = COND_COLORS.get(cond, "k")
            x = dc.F_odd.values + RNG.uniform(-0.012, 0.012, len(dc))
            y = dc.D_even.values + RNG.uniform(-0.012, 0.012, len(dc))
            h = ax.scatter(x, y, s=9, alpha=0.35, color=col, edgecolors="none", label=f"{cond} (n={len(dc)})")
            handles.append(h)
            r = c[c.cond == cond].iloc[0]
            xm, ym = dc.F_odd.mean(), dc.D_even.mean()
            xs = np.linspace(max(0, xm - 0.25), min(1, xm + 0.25), 30)
            ax.plot(xs, ym + r.split * (xs - xm), color=col, lw=2)
            lo = ym + np.minimum(r.split_lo * (xs - xm), r.split_hi * (xs - xm))
            hi = ym + np.maximum(r.split_lo * (xs - xm), r.split_hi * (xs - xm))
            ax.fill_between(xs, lo, hi, color=col, alpha=0.15, lw=0)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.7, 1.0)
        ax.set_xlabel("frozen success, odd episodes (unit)")
        ax.set_ylabel("Δ plastic − frozen, even episodes (unit)")
        ax.set_title(f"{rule} ({plat})\nunits + within-condition split-half slopes", fontsize=10)
        ax.legend(handles=handles, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2,
                  frameon=False, markerscale=2)
        # bottom: condition means with CI + between-condition fit
        ax = axes[1, j]
        key = f"{plat}|{rule}"
        pm = pooled.get(key)
        xs_all = []
        for ci_, (cond, dc) in enumerate(d.groupby("cond", sort=False)):
            col = COND_COLORS.get(cond, "k")
            dm = dc.D.mean(); lo, hi = seed_boot_mean(dc.D.values, dc.seed.values)
            fm = dc.F.mean(); flo, fhi = seed_boot_mean(dc.F.values, dc.seed.values)
            ax.errorbar(fm, dm, yerr=[[dm - lo], [hi - dm]], xerr=[[fm - flo], [fhi - fm]], fmt="o", color=col,
                        ms=8, capsize=3, mec="k", mew=0.6)
            ax.annotate(cond.replace(" (PC-2 re-run)", "*"), (fm, dm), textcoords="offset points", xytext=(6, [5, -11, 12, -18][ci_ % 4]),
                        fontsize=7, color=col)
            xs_all.append(fm)
        if pm and "condition_OLS:F" in pm:
            b, blo, bhi = pm["condition_OLS:F"]
            cm = d.groupby("cond").agg(F=("F", "mean"), D=("D", "mean"))
            x0, y0 = cm.F.mean(), cm.D.mean()
            xs = np.linspace(0.1, 0.9, 50)
            ax.plot(xs, y0 + b * (xs - x0), "k--", lw=1.3,
                    label=f"between-condition OLS slope {b:+.2f} [{blo:+.2f}, {bhi:+.2f}]")
            ax.fill_between(xs, y0 + np.minimum(blo * (xs - x0), bhi * (xs - x0)),
                            y0 + np.maximum(blo * (xs - x0), bhi * (xs - x0)), color="k", alpha=0.08, lw=0)
            if "levels:Fc" in pm:
                fc = pm["levels:Fc"]
                ax.plot([], [], " ", label=f"mixed model Fc {fc[0]:+.2f} [{fc[1]:+.2f}, {fc[2]:+.2f}]")
        if rule == "e-prop" and plat == "PC-1":
            ax.plot([0.175, 0.737], [0.101, -0.004], ":", color="#8c564b", lw=1.5,
                    label="P1 → P2 dropout (implied slope −0.19)")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlim(0.05, 0.95)
        ax.set_xlabel("frozen success (condition mean, all episodes)")
        ax.set_ylabel("Δ plastic − frozen (condition mean)")
        ax.set_title(f"{rule} ({plat})\ncondition means, 95% seed-cluster CIs", fontsize=10)
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    fig.suptitle("D25 headroom regression — split-half (RTM-free) within-condition slopes (top) and between-condition fit (bottom). "
                 "Points jittered ±0.012 for display only.", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_hr_headroom.png", dpi=130)
    plt.close(fig)


def fig_forest(cells):
    c = cells.copy()
    c["label"] = c.rule + " | " + c.cond + " (" + c.platform + ")"
    order = ["e-prop", "R-STDP", "ThreshAdapt", "ctrl: e-prop shufTD", "ctrl: ThreshAdapt shufneuron"]
    c["o"] = c.rule.map({r: i for i, r in enumerate(order)})
    c = c.sort_values(["o", "platform", "cond"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 0.36 * len(c) + 1.8))
    y = np.arange(len(c))[::-1]
    for k, (col, off, lab) in enumerate([("naive", 0.25, "naive Δ~F (RTM-biased)"),
                                         ("split", 0.0, "split-half (primary)"),
                                         ("xplat", -0.25, "cross-platform frozen replicate")]):
        m = c[col].values; lo = c[col + "_lo"].values; hi = c[col + "_hi"].values
        ok = np.isfinite(m)
        ax.errorbar(m[ok], y[ok] + off, xerr=[m[ok] - lo[ok], hi[ok] - m[ok]], fmt=["s", "o", "^"][k],
                    color=["#999999", "#1f77b4", "#d62728"][k], ms=4, capsize=2, lw=1, label=lab)
    ax.axvline(0, color="k", lw=0.7)
    ax.axvline(-0.187, color="#8c564b", ls=":", lw=1.2, label="P1→P2 implied headroom slope (−0.19)")
    ax.set_yticks(y); ax.set_yticklabels(c.label, fontsize=7)
    ax.set_xlabel("slope of Δ(plastic − frozen) on frozen success (within net), 95% seed-cluster bootstrap CI")
    ax.set_xlim(-1.3, 0.8)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.06 - 1.2 / (0.36 * len(c) + 1.8)),
              ncol=2, frameon=False)
    ax.set_title("Per-cell headroom slopes: naive vs RTM-corrected")
    fig.tight_layout()
    fig.savefig(OUT / "fig_hr_cell_slopes.png", dpi=130)
    plt.close(fig)


def fig_ceiling(cf, oh):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    ax = axes[0]
    arms = ["ThreshAdapt (PC-2, paired)", "DR-frozen (PC-2, paired)", "e-prop (PC-1 P3 / PC-2 ceiling)",
            "R-STDP (PC-1 P3 / PC-2 ceiling)"]
    cols = ["#2ca02c", "#7f7f7f", "#1f77b4", "#ff7f0e"]
    shifts = ["e1", "cmd_latency", "lidar_yaw", "steer_bias"]
    for i, s in enumerate(shifts):
        for k, a in enumerate(arms):
            r = cf[(cf["shift"] == s) & (cf.arm == a)].iloc[0]
            yy = -(i * (len(arms) + 1.5) + k)
            ax.errorbar(100 * r.frac, yy, xerr=[[100 * (r.frac - r.frac_lo)], [100 * (r.frac_hi - r.frac)]],
                        fmt="o", color=cols[k], capsize=3, label=a if i == 0 else None)
        gap = cf[(cf["shift"] == s) & (cf.arm.str.startswith("ceiling"))].iloc[0]
        ax.text(-128, -(i * (len(arms) + 1.5)) + 0.6, f"{s}: ceiling − Frozen = {gap.delta:+.1f} "
                f"[{gap.delta_lo:+.1f}, {gap.delta_hi:+.1f}] pts", fontsize=8, weight="bold")
    ax.axvline(0, color="k", lw=0.7); ax.axvline(100, color="k", lw=0.7, ls="--")
    ax.set_xlim(-130, 110); ax.set_yticks([])
    ax.set_xlabel("% of the offline-retrain headroom captured: (arm − Frozen) / (ceiling − Frozen)")
    ax.set_title("Reachability: share of the P4 offline headroom each arm captures")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    ax = axes[1]
    labs = oh.arm.unique().tolist()
    for i, s in enumerate(shifts):
        for k, a in enumerate(labs):
            r = oh[(oh["shift"] == s) & (oh.arm == a)].iloc[0]
            yy = -(i * (len(labs) + 1.5) + k)
            ax.errorbar(r.slope, yy, xerr=[[r.slope - r.lo], [r.hi - r.slope]], fmt="o",
                        color=["#2ca02c", "#1f77b4", "#ff7f0e", "#98df8a"][k], capsize=3,
                        label=a if i == 0 else None)
        ax.text(-0.48, -(i * (len(labs) + 1.5)) + 0.6, s, fontsize=8, weight="bold")
    ax.axvline(0, color="k", lw=0.7)
    ax.set_xlim(-0.5, 0.6); ax.set_yticks([])
    ax.set_xlabel("slope of unit Δ(arm − Frozen) on unit offline headroom (ceiling − Frozen), within net")
    ax.set_title("Exploratory: does a unit's offline headroom predict its plastic gain?")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_hr_ceiling.png", dpi=130)
    plt.close(fig)


def fig_trainability():
    res = {f: json.loads((OUT / "trainability" / f"trainability_{f}.json").read_text()) for f in ["p1", "v2"]}
    edges = np.array(res["p1"]["psi_edges"])
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    names = {"p1": "P1 nets (T = 20, rate-coded input, vote readout)", "v2": "SNN v2 (T = 5, direct + events, membrane readout)"}
    ls = {0: "-", 1: "--"}
    cols = {"p1": "#1f77b4", "v2": "#d62728"}
    for f, r in res.items():
        for l in range(2):
            h = np.sum([np.array(v["layers"][l]["psi_hist"]) for v in r["nets"].values()], axis=0)
            h = h / h.sum()
            cdf = np.cumsum(h)
            axes[0].step(edges[1:], 1 - cdf + h, where="post", color=cols[f], ls=ls[l],
                         label=f"{names[f].split(' (')[0]}, hidden layer {l + 1}")
            rates = np.concatenate([np.array(v["layers"][l]["per_neuron_rate"]) for v in r["nets"].values()])
            rs = np.sort(rates)
            axes[1].step(np.maximum(rs, 1e-6), np.arange(1, len(rs) + 1) / len(rs), where="post", color=cols[f],
                         ls=ls[l], label=f"{names[f].split(' (')[0]}, layer {l + 1}")
            mp = np.concatenate([np.array(v["layers"][l]["per_neuron_mean_psi"]) for v in r["nets"].values()])
            ms = np.sort(mp)
            axes[2].step(np.maximum(ms, 1e-7), np.arange(1, len(ms) + 1) / len(ms), where="post", color=cols[f],
                         ls=ls[l], label=f"{names[f].split(' (')[0]}, layer {l + 1}")
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("surrogate derivative ψ = 1/(25|u − θ| + 1)²  (per neuron-tick)")
    axes[0].set_ylabel("fraction of neuron-ticks with ψ ≥ x")
    axes[0].set_title("ψ tail distribution, clean episodes")
    axes[1].set_xscale("log"); axes[1].set_xlabel("firing rate per neuron-tick (0 plotted at 1e-6)")
    axes[1].set_ylabel("cumulative fraction of neurons"); axes[1].set_title("per-neuron rate CDF (silent units at the left wall)")
    axes[2].set_xscale("log"); axes[2].set_xlabel("per-neuron mean ψ per tick")
    axes[2].set_ylabel("cumulative fraction of neurons"); axes[2].set_title("per-neuron mean surrogate derivative CDF")
    for ax in axes:
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    fig.suptitle("D25 trainability (descriptive): 3 nets × 20 clean episodes per family, same env seeds 8,880,000–019", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_hr_trainability.png", dpi=130)
    plt.close(fig)


def main():
    u = pd.read_csv(OUT / "units.csv")
    cells = pd.read_csv(OUT / "cell_slopes.csv")
    pooled = json.loads((OUT / "pooled_models.json").read_text())
    fig_headroom(u, cells, pooled)
    fig_forest(cells)
    fig_ceiling(pd.read_csv(OUT / "ceiling_fraction.csv"), pd.read_csv(OUT / "offline_headroom_regression.csv"))
    fig_trainability()


if __name__ == "__main__":
    main()
