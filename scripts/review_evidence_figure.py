"""R1 -- evidence figure for the thesis review: every plasticity-vs-frozen effect measured
so far, with its 95% CI and the minimum detectable effect (MDE) of the design used.

Historical rows are rebuilt from the published per-seed mean +/- SD tables (n=10 per arm,
Welch CI), so the figure shows exactly what those experiments could and could not detect.
If the P1 powered re-test CSVs exist, their paired estimates are appended as the last rows.

Outputs -> archive/R1_thesis_review/: fig_evidence_forest.png, evidence_forest.gif
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import TTestIndPower, TTestPower
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "R1_thesis_review"

# (label, plastic mean, plastic SD, frozen mean, frozen SD, source)   n = 10 vs 10, % points
HIST = [
    ("R-STDP, dropout 0.30 (M5)", 8.7, 3.7, 11.0, 2.6, "D16"),
    ("R-STDP, dropout 0.20 (M5)", 19.3, 5.3, 21.3, 7.2, "D16"),
    ("R-STDP, sand mu=1.20", 40.3, 11.1, 42.7, 8.7, "D18"),
    ("R-STDP, ice mu=0.28", 34.0, 13.3, 29.0, 10.8, "D18"),
    ("R-STDP, sensor bias 3.0", 21.3, 5.8, 17.7, 5.2, "D20"),
    ("R-STDP, sensor range 2.0", 25.0, 8.6, 32.3, 10.5, "D20"),
    ("R-STDP, goal drift 0.9", 38.3, 11.0, 37.0, 10.4, "D20"),
]
N = 10


def welch_ci(m1, s1, m2, s2, n=N):
    se = np.sqrt(s1 ** 2 / n + s2 ** 2 / n)
    df = se ** 4 / ((s1 ** 2 / n) ** 2 / (n - 1) + (s2 ** 2 / n) ** 2 / (n - 1))
    h = stats.t.ppf(0.975, df) * se
    return m1 - m2, h


def mde_unpaired(s1, s2, n=N, alpha=0.05):
    sd = np.sqrt((s1 ** 2 + s2 ** 2) / 2)
    return TTestIndPower().solve_power(nobs1=n, alpha=alpha, power=0.8) * sd


def rows():
    out = []
    for lab, m1, s1, m2, s2, src in HIST:
        d, h = welch_ci(m1, s1, m2, s2)
        out.append(dict(label=lab, d=d, h=h, mde=mde_unpaired(s1, s2), kind="hist", src=src))
    # e-prop rows from the D19 raw per-seed CSV (paired seeds -> paired CI)
    raw = ROOT / "archive" / "D1_eprop" / "raw_success_rates.csv"
    if raw.exists():
        df = pd.read_csv(raw)
        for dr in (0.3, 0.2):
            sub = df[df.dropout == dr].pivot(index="seed", columns="controller",
                                             values="success_rate") * 100
            diff = sub["e-prop SNN"] - sub["Frozen SNN"]
            h = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
            mde = TTestPower().solve_power(nobs=len(diff), alpha=0.05, power=0.8) * diff.std(ddof=1)
            out.append(dict(label=f"e-prop, dropout {dr:.2f} (D19, paired)", d=diff.mean(), h=h,
                            mde=mde, kind="hist", src="D19"))
    out.append(dict(label="frozen ALIF vs frozen LIF (M4b-7)", d=10.0,
                    h=stats.t.ppf(0.975, 18) * 10.0 / stats.t.ppf(1 - 0.051 / 2, 18),
                    mde=np.nan, kind="neuron", src="D17"))
    # P1 powered re-test rows, if available
    for csv in sorted((ROOT / "archive" / "P1_powered_retest").glob("episodes_*.csv")):
        df = pd.read_csv(csv)
        n_eps = df.ep.max() + 1
        df["unit"] = df.net.astype(str) + "_" + df.seed.astype(str)
        cnt = df.groupby(["unit", "controller"]).size().unstack()
        ctrls = [c for c in ("Frozen SNN", "R-STDP SNN", "e-prop SNN") if c in cnt.columns]
        if "Frozen SNN" not in ctrls or len(ctrls) < 2:
            continue
        full = cnt[(cnt[ctrls] >= n_eps).all(axis=1)].index
        if len(full) < 10:
            continue
        u = df[df.unit.isin(full)].groupby(["unit", "controller"]).reached.mean().unstack() * 100
        tag = csv.stem.replace("episodes_", "")
        for c in ctrls[1:]:
            diff = u[c] - u["Frozen SNN"]
            h = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
            mde = TTestPower().solve_power(nobs=len(diff), alpha=0.05, power=0.8) * diff.std(ddof=1)
            out.append(dict(label=f"P1 {c.split()[0]}, {tag} (n={len(diff)} paired)",
                            d=diff.mean(), h=h, mde=mde, kind="p1", src="P1"))
    return out


def draw(ax, rs, k=None):
    k = len(rs) if k is None else k
    ys = np.arange(len(rs))[::-1]
    for i, r in enumerate(rs[:k]):
        y = ys[i]
        if np.isfinite(r["mde"]):
            ax.plot([-r["mde"], r["mde"]], [y, y], color="#E8C9A0", lw=9, solid_capstyle="butt",
                    zorder=1)
        col = {"hist": "#333333", "neuron": "#2A7F62", "p1": "#C0392B"}[r["kind"]]
        ax.errorbar(r["d"], y, xerr=r["h"], fmt="o", color=col, capsize=3, zorder=3)
    ax.axvline(0, color="0.5", lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["label"] for r in rs], fontsize=8)
    ax.set_xlim(-30, 30)
    ax.set_xlabel("success-rate difference vs frozen network (points), 95% CI")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rs = rows()
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(rs) + 1.6))
    draw(ax, rs)
    ax.set_title("Every adaptation effect measured so far (dots, 95% CI) vs what each design could\n"
                 "detect (tan bar = +/- minimum detectable effect at 80% power). Green = neuron model.",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_evidence_forest.png", dpi=150)
    plt.close(fig)
    try:
        import imageio.v2 as imageio
        frames = []
        for k in range(1, len(rs) + 1):
            fig, ax = plt.subplots(figsize=(7, 0.32 * len(rs) + 1.4), dpi=80)
            draw(ax, rs, k)
            ax.set_title("Adaptation effects vs detectable effect", fontsize=9)
            fig.tight_layout()
            fig.canvas.draw()
            img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
            frames += [img] * 3
            plt.close(fig)
        frames += [frames[-1]] * 10
        imageio.mimsave(OUT / "evidence_forest.gif", frames, duration=0.3, loop=0)
    except Exception as e:  # pragma: no cover
        print("gif skipped:", e)
    for r in rs:
        print(f"{r['label']:55s} d={r['d']:+6.1f}  CI+/-{r['h']:5.1f}  MDE={r['mde']:5.1f}")


if __name__ == "__main__":
    main()
