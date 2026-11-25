"""P1 analysis -- paired, powered statistics on the per-episode CSV written by
scripts/powered_retest.py.

Statistical design (see archive/R1_thesis_review/README.md, "methodology audit"):
  * Unit of analysis = (trained network, evaluation seed). Every controller sees the
    same 30 episode layouts for a given unit, so comparisons are PAIRED.
  * Primary test: paired t-test on unit-level success rates, plastic vs frozen,
    Holm-corrected across the comparisons in this file; Wilcoxon signed-rank as a
    distribution-free check; cluster-bootstrap 95% CI on the mean difference.
  * Equivalence (TOST) at +/-5 points: lets a null result be stated positively
    ("the effect is smaller than 5 points") instead of "not significant".
  * Learning test: does success RISE over the 30 adaptation episodes faster than the
    frozen controller's? Difference-in-differences of (late 10 eps - early 10 eps),
    paired over units -- the frozen controller absorbs map difficulty. Plus a GEE
    logistic model reached ~ controller * episode with exchangeable correlation
    within a unit.

Run: python scripts/powered_analysis.py --csv archive/P1_powered_retest/episodes_sensor_0.2.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FROZEN = "Frozen SNN"
COLORS = {"SNN T10": "#937860", "SNN T5": "#DA8BC3", "e-prop shufTD SNN": "#8C8C8C",
          "e-prop epreset SNN": "#CCB974",
          "Frozen SNN": "#4C72B0", "R-STDP SNN": "#DD8452", "e-prop SNN": "#55A868",
          "DR SNN": "#8172B3", "Meta SNN": "#C44E52",
          # M14 arms (archive/M14_new_arms/); only used when present in the CSV. Note they
          # enlarge the Holm family -- analyse the primary arms' CSV on its own for the
          # pre-registered P1 comparisons.
          "ThreshAdapt SNN": "#937860", "e-prop readout SNN": "#DA8BC3",
          "Meta SNN eta0": "#8C8C8C", "Meta SNN shufmod": "#CCB974"}
ORDER = ["Frozen SNN", "R-STDP SNN", "e-prop SNN", "DR SNN", "Meta SNN",
         "ThreshAdapt SNN", "e-prop readout SNN", "Meta SNN eta0", "Meta SNN shufmod",
         "SNN T10", "SNN T5", "e-prop shufTD SNN", "e-prop epreset SNN"]
MARGIN = 0.05
RNG = np.random.default_rng(0)


def boot_ci(x, n=10000):
    x = np.asarray(x)
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(1)
    return np.percentile(m, [2.5, 97.5])


def tost_paired(d, margin):
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    t_lo = (d.mean() + margin) / se
    t_hi = (d.mean() - margin) / se
    p_lo = 1 - stats.t.cdf(t_lo, n - 1)
    p_hi = stats.t.cdf(t_hi, n - 1)
    return max(p_lo, p_hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    args = ap.parse_args()
    csv = Path(args.csv)
    out_dir = csv.parent
    stem = csv.stem.replace("episodes_", "")
    df = pd.read_csv(csv)
    n_eps = df.ep.max() + 1
    df["unit"] = df.net.astype(str) + "_" + df.seed.astype(str)

    # keep only units complete for every controller (resume safety)
    ctrls = [c for c in ORDER if c in df.controller.unique()]
    cnt = df.groupby(["unit", "controller"]).size().unstack()
    full = cnt[(cnt[ctrls] >= n_eps).all(axis=1)].index
    df = df[df.unit.isin(full)]

    unit = df.groupby(["unit", "controller"]).reached.mean().unstack()[ctrls]
    net_of = df.groupby("unit").net.first()
    lines = [f"# P1 powered paired re-test: `{stem}`\n",
             f"{len(unit)} units (trained network x evaluation seed), {n_eps} episodes each, "
             f"{len(df)} episodes total. Networks: {sorted(df.net.unique())}.\n",
             "## Success rate (unit means)\n",
             "| controller | mean | SD across units | 95% CI (bootstrap) |", "|---|---|---|---|"]
    for c in ctrls:
        lo, hi = boot_ci(unit[c])
        lines.append(f"| {c} | {unit[c].mean():.1%} | {unit[c].std():.1%} | [{lo:.1%}, {hi:.1%}] |")

    # paired comparisons vs frozen
    comps = [(c, FROZEN) for c in ctrls if c != FROZEN]
    if "R-STDP SNN" in ctrls and "e-prop SNN" in ctrls:
        comps.append(("e-prop SNN", "R-STDP SNN"))
    if "Meta SNN" in ctrls:
        comps += [("Meta SNN", c) for c in ("DR SNN", "R-STDP SNN", "e-prop SNN") if c in ctrls]
    res = []
    for a, b in comps:
        d = (unit[a] - unit[b]).values
        res.append(dict(a=a, b=b, delta=d.mean(), ci=boot_ci(d), sd=d.std(ddof=1),
                        p_t=stats.ttest_rel(unit[a], unit[b]).pvalue,
                        p_w=stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0,
                        p_welch=stats.ttest_ind(unit[a], unit[b], equal_var=False).pvalue,
                        p_tost=tost_paired(d, MARGIN)))
    holm = multipletests([r["p_t"] for r in res], method="holm")[1]
    for r, h in zip(res, holm):
        r["p_holm"] = h
    lines += ["\n## Paired comparisons (Holm across the rows of this table)\n",
              "| comparison | delta | 95% CI | paired-t p | Holm p | Wilcoxon p | unpaired Welch p (old method) | TOST +/-5 pts p |",
              "|---|---|---|---|---|---|---|---|"]
    for r in res:
        sig = " *" if r["p_holm"] < 0.05 else ""
        eq = " (equivalent)" if r["p_tost"] < 0.05 else ""
        lines.append(f"| {r['a']} vs {r['b']} | {r['delta'] * 100:+.1f} pts | "
                     f"[{r['ci'][0] * 100:+.1f}, {r['ci'][1] * 100:+.1f}] | {r['p_t']:.4f} | "
                     f"{r['p_holm']:.4f}{sig} | {r['p_w']:.4f} | {r['p_welch']:.4f} | "
                     f"{r['p_tost']:.4f}{eq} |")

    # per-network breakdown
    lines += ["\n## Per trained network\n", "| net | " + " | ".join(ctrls) + " |",
              "|---" * (len(ctrls) + 1) + "|"]
    for n in sorted(df.net.unique()):
        u = unit[net_of.loc[unit.index] == n]
        lines.append(f"| {n} | " + " | ".join(f"{u[c].mean():.1%}" for c in ctrls) + " |")

    # learning: early vs late, difference-in-differences vs frozen
    early = df[df.ep < 10].groupby(["unit", "controller"]).reached.mean().unstack()[ctrls]
    late = df[df.ep >= n_eps - 10].groupby(["unit", "controller"]).reached.mean().unstack()[ctrls]
    gain = late - early
    lines += ["\n## Learning over the adaptation block\n",
              "Gain = success(last 10 eps) - success(first 10 eps). The frozen controller "
              "cannot learn, so its gain measures map difficulty; the plastic controllers' "
              "learning is their gain MINUS the frozen gain (difference-in-differences, paired).\n",
              "| controller | early | late | gain | DiD vs frozen | 95% CI | paired p |",
              "|---|---|---|---|---|---|---|"]
    for c in ctrls:
        if c == FROZEN:
            lines.append(f"| {c} | {early[c].mean():.1%} | {late[c].mean():.1%} | "
                         f"{gain[c].mean() * 100:+.1f} pts | - | - | - |")
            continue
        did = (gain[c] - gain[FROZEN]).values
        lo, hi = boot_ci(did)
        p = stats.ttest_1samp(did, 0).pvalue
        lines.append(f"| {c} | {early[c].mean():.1%} | {late[c].mean():.1%} | "
                     f"{gain[c].mean() * 100:+.1f} pts | {did.mean() * 100:+.1f} pts | "
                     f"[{lo * 100:+.1f}, {hi * 100:+.1f}] | {p:.4f} |")

    # GEE logistic: reached ~ controller * episode
    try:
        d2 = df.copy()
        d2["epz"] = d2.ep / (n_eps - 1)
        d2["controller"] = pd.Categorical(d2.controller, categories=ctrls)
        gee = smf.gee("reached ~ C(controller) * epz", groups="unit", data=d2,
                      family=sm.families.Binomial(),
                      cov_struct=sm.cov_struct.Exchangeable()).fit()
        lines += ["\n## GEE logistic model: reached ~ controller x episode (exchangeable within unit)\n",
                  "Interaction terms = change in the log-odds slope over the block relative "
                  "to the frozen SNN (positive = learns).\n",
                  "| term | coef | 95% CI | p |", "|---|---|---|---|"]
        ci = gee.conf_int()
        for term in gee.params.index:
            lines.append(f"| `{term}` | {gee.params[term]:+.3f} | "
                         f"[{ci.loc[term, 0]:+.3f}, {ci.loc[term, 1]:+.3f}] | {gee.pvalues[term]:.4f} |")
    except Exception as e:  # pragma: no cover
        lines.append(f"\nGEE failed: {e}")

    # failure composition
    lines += ["\n## Failure composition (share of all episodes)\n",
              "| controller | reached | static collision | dynamic collision | fell | timeout |",
              "|---|---|---|---|---|---|"]
    for c in ctrls:
        s = df[df.controller == c]
        st = ((s.collision == 1) & (s.collision_kind == "static")).mean()
        dy = ((s.collision == 1) & (s.collision_kind == "dynamic")).mean()
        fe = ((s.fell == 1) & (s.collision == 0)).mean()
        to = 1 - s.reached.mean() - st - dy - fe
        lines.append(f"| {c} | {s.reached.mean():.1%} | {st:.1%} | {dy:.1%} | {fe:.1%} | {to:.1%} |")

    # power actually achieved
    from statsmodels.stats.power import TTestPower
    sd_d = np.mean([r["sd"] for r in res])
    mde = TTestPower().solve_power(nobs=len(unit), alpha=0.05 / len(res), power=0.8) * sd_d
    lines.append(f"\n**Minimum detectable paired effect at 80% power (alpha={0.05 / len(res):.4f}): "
                 f"{mde * 100:.1f} pts** (SD of paired differences {sd_d * 100:.1f} pts, "
                 f"n={len(unit)} units). The old design (10 seeds, unpaired) could detect ~13-20 pts.")

    (out_dir / f"analysis_{stem}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    # ---- figures -------------------------------------------------------------------
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(figsize=(7.5, 0.9 + 0.8 * len(res)))
    for i, r in enumerate(res[::-1]):
        ax.errorbar(r["delta"] * 100, i, xerr=[[r["delta"] * 100 - r["ci"][0] * 100],
                                               [r["ci"][1] * 100 - r["delta"] * 100]],
                    fmt="o", color="k", capsize=4)
    ax.axvspan(-MARGIN * 100, MARGIN * 100, color="0.85", label="+/-5 pt equivalence band")
    ax.axvline(0, color="0.4", lw=1)
    ax.set_yticks(range(len(res)))
    ax.set_yticklabels([f"{r['a']} - {r['b']}" for r in res[::-1]])
    ax.set_xlabel("paired difference in success rate (points), 95% bootstrap CI")
    ax.set_title(f"P1 powered re-test ({stem}, n={len(unit)} units)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / f"fig_forest_{stem}.png", dpi=150)
    plt.close(fig)

    curves = {}
    for c in ctrls:
        m = df[df.controller == c].pivot_table(index="unit", columns="ep", values="reached")
        curves[c] = m
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for c in ctrls:
        m = curves[c]
        k = 5  # rolling window over episode index
        roll = m.T.rolling(k, min_periods=1).mean().T
        mu = roll.mean(0)
        boots = np.array([roll.values[RNG.integers(0, len(roll), len(roll))].mean(0)
                          for _ in range(500)])
        lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
        ax.plot(mu.index, mu.values * 100, color=COLORS[c], label=c, lw=2)
        ax.fill_between(mu.index, lo * 100, hi * 100, color=COLORS[c], alpha=0.2)
    ax.set_xlabel("adaptation episode (weights persist across episodes)")
    ax.set_ylabel("success rate, 5-ep rolling (%)")
    ax.set_title(f"Does success rise while the plastic SNN adapts? ({stem})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"fig_learning_curves_{stem}.png", dpi=150)
    plt.close(fig)

    # small GIF: learning curves drawn episode by episode
    try:
        import imageio.v2 as imageio
        frames = []
        means = {c: curves[c].T.rolling(5, min_periods=1).mean().T.mean(0) * 100 for c in ctrls}
        ymax = max(v.max() for v in means.values()) * 1.15
        for e in range(1, n_eps + 1, 1):
            fig, ax = plt.subplots(figsize=(5, 3), dpi=90)
            for c in ctrls:
                ax.plot(means[c].index[:e], means[c].values[:e], color=COLORS[c], lw=2, label=c)
            ax.set_xlim(0, n_eps - 1)
            ax.set_ylim(0, ymax)
            ax.set_xlabel("adaptation episode")
            ax.set_ylabel("success %")
            ax.set_title(stem, fontsize=10)
            ax.legend(fontsize=7, loc="upper left")
            fig.tight_layout()
            fig.canvas.draw()
            frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3])
            plt.close(fig)
        frames += [frames[-1]] * 10
        imageio.mimsave(out_dir / f"learning_curves_{stem}.gif", frames, duration=0.12, loop=0)
    except Exception as e:  # pragma: no cover
        print("gif skipped:", e)


if __name__ == "__main__":
    main()
