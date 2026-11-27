"""F1 figures: closed-loop success vs bit width, open-loop agreement vs bit width, logit-error
histograms, ThreshAdapt state-width check. Reads archive/F1_fixed_point/*.csv / *.npz.

Run: python scripts/f1_figures.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "F1_fixed_point"
# reference categorical palette (dataviz skill), fixed order
C = {"float": "#257de0", "int8": "#f47230", "int6": "#00b894", "int4": "#f2a600", "grey": "#8c8c8c"}
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
RNG = np.random.default_rng(0)


def boot(x, n=10000):
    x = np.asarray(x)
    m = x[RNG.integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def fig_success():
    f = OUT / "episodes_sensor_0.2_quant_all.csv"          # merged 7000-7039 if present
    if not f.exists():
        f = OUT / "episodes_sensor_0.2_quant.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    df["unit"] = df.net.astype(str) + "_" + df.seed.astype(str)
    u = df.groupby(["unit", "controller"]).reached.mean().unstack()
    u = u.dropna()
    arms = [("Frozen SNNv2", "float32", "float"), ("FxP int8 SNNv2", "int8", "int8"),
            ("FxP int6 SNNv2", "int6", "int6"), ("FxP int4 SNNv2", "int4", "int4")]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for k, (a, lab, c) in enumerate(arms):
        m = u[a].mean() * 100
        lo, hi = boot(u[a]) * 100
        ax[0].errorbar(k, m, yerr=[[m - lo], [hi - m]], fmt="o", color=C[c], ms=8, capsize=4, lw=2)
        ax[0].annotate(f"{m:.1f}", (k, hi), textcoords="offset points", xytext=(0, 5), ha="center", color=TXT)
        if a != "Frozen SNNv2":
            d = (u[a] - u["Frozen SNNv2"]) * 100
            lo, hi = boot(d)
            ax[1].errorbar(k, d.mean(), yerr=[[d.mean() - lo], [hi - d.mean()]], fmt="o", color=C[c], ms=8,
                           capsize=4, lw=2)
            ax[1].annotate(f"{d.mean():+.1f}", (k, hi), textcoords="offset points", xytext=(0, 5), ha="center",
                           color=TXT)
    ax[0].margins(y=0.15)
    ax[0].set_xticks(range(4), [a[1] for a in arms])
    ax[0].set_ylabel("success, % (unit mean, 95% bootstrap CI)")
    ax[0].set_title(f"Closed loop, sensor dropout 0.20, {len(u)} units", color=TXT, fontsize=10)
    ax[1].axhspan(-5, 5, color="#eeeeee", zorder=0, label="TOST margin ±5 pts")
    ax[1].axhline(0, color=TXT2, lw=0.8)
    ax[1].set_xticks(range(1, 4), [a[1] for a in arms[1:]])
    ax[1].set_xlim(0.5, 3.5)
    ax[1].set_ylabel("paired Δ vs float, pts")
    ax[1].set_title("Integer golden model minus float (paired)", color=TXT, fontsize=10)
    ax[1].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_success_vs_bits.png", dpi=150)
    plt.close(fig)


def fig_agreement():
    df = pd.read_csv(OUT / "golden_sweep.csv")
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for pc, lab, c, mk in ((False, "per-tensor scale", "int8", "o"), (True, "per-channel scale", "float", "s")):
        rows = []
        for b in (2, 3, 4, 6, 8):
            name = f"int{b}" + (" per-channel" if pc else "")
            r = df[df.config == name]
            if len(r):
                rows.append((b, float(r.action_agree.iloc[0]) * 100))
        if rows:
            x, y = zip(*rows)
            ax.plot(x, y, marker=mk, color=C[c], lw=2, ms=8, label=lab)
    s = df[df.config == "int16 (sanity)"]
    if len(s):
        ax.axhline(float(s.action_agree.iloc[0]) * 100, color=C["grey"], lw=1, ls="--",
                   label=f"int16 sanity ({float(s.action_agree.iloc[0]) * 100:.2f}%)")
    ax.set_xlabel("weight bits")
    ax.set_ylabel("per-decision action agreement with float, %")
    ax.set_title("Open loop, 8,901 recorded decisions (3 nets)", color=TXT, fontsize=10)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_agreement_vs_bits.png", dpi=150)
    plt.close(fig)


def fig_logit_hist():
    raw = np.load(OUT / "golden_raw.npz")
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    bins = np.logspace(-6, 0.5, 60)
    for name, c in (("int8", "int8"), ("int6", "int6"), ("int4", "int4"), ("int16 (sanity)", "grey")):
        e = raw[f"{name}|abserr"]
        ax.hist(np.maximum(e, 1e-6), bins=bins, histtype="step", lw=2, color=C[c],
                label=f"{name}: median {np.median(e):.3f}")
    ax.set_xscale("log")
    ax.set_xlabel("max |logit_int − logit_float| per decision")
    ax.set_ylabel("decisions")
    ax.set_title("Logit error of the integer model (open loop)", color=TXT, fontsize=10)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_logit_error_hist.png", dpi=150)
    plt.close(fig)


def fig_ta():
    f = OUT / "thresh_adapt_datapath_check.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    states = list(dict.fromkeys(df.state))
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]   # fixed order
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    w = 0.8 / (len(states) + 1)
    for k, eta in enumerate(sorted(df.eta.unique())):
        d = df[df.eta == eta]
        ax.bar(k - 0.4 + w / 2, d.final_absmean_float.mean(), w * 0.9, color=C["grey"],
               label="float rule" if k == 0 else None)
        for j, s in enumerate(states):
            v = d[d.state == s].final_absmean_int.mean()
            x = k - 0.4 + w * (j + 1.5)
            ax.bar(x, v, w * 0.9, color=cols[j], label=s if k == 0 else None)
            if v < 1e-4:
                ax.annotate("0", (x, 0), textcoords="offset points", xytext=(0, 3), ha="center", color=TXT, fontsize=8)
    ax.set_xticks(range(len(df.eta.unique())), [f"η = {e}" for e in sorted(df.eta.unique())])
    ax.set_ylabel("mean |Δθ| after the recorded sequence")
    ax.set_title("ThreshAdapt: integer state width vs float rule (same spikes)", color=TXT, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_threshadapt_state_width.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    for fn in (fig_success, fig_agreement, fig_logit_hist, fig_ta):
        try:
            fn()
            print("ok", fn.__name__)
        except FileNotFoundError as e:
            print("skip", fn.__name__, e)
