"""P3 analysis: the pre-registered R4 criteria (archive/R4_experiment_design/README.md §5) on a
p3_runner experiment, on top of the standard P1 statistics (scripts/p2_analysis.py).

  python scripts/p3_analysis.py --exp e1            (or steer_bias, cmd_latency, lidar_yaw)
  python scripts/p3_analysis.py --exp mech_e1       (controls merged with the main arms' rows)
  python scripts/p3_analysis.py --exp none --shift steer_bias   (no-shift pair + fault-minus-no-fault)

Writes, in archive/P3_adaptation/:
  analysis_<exp>.md (+ figures) via p2_analysis on the (merged) CSV,
  criteria_<exp>.md and summary_<exp>.json: per plastic arm vs Frozen
    * delta (paired t on unit means, Holm across this experiment's plastic arms, Wilcoxon,
      bootstrap CI, TOST +/-5),
    * DiD = (last 10 - first 10)_arm - (last 10 - first 10)_Frozen, paired t, Holm across arms,
    * GEE logistic reached ~ controller * episode on {Frozen, arm} (exchangeable within unit),
      interaction = slope difference,
    * the verdict against the pre-registered criterion,
    * per-net deltas; E1 also per-layout success and DiD.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "P3_adaptation"
PY = sys.executable
FROZEN = "Frozen SNNv2"
MARGIN = 0.05
RNG = np.random.default_rng(0)
MAIN_ARMS = ["e-prop SNNv2", "R-STDP SNNv2", "ThreshAdapt SNNv2"]


def boot(d, n=10000):
    d = np.asarray(d, float)
    m = d[RNG.integers(0, len(d), (n, len(d)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def tost(d, margin=MARGIN):
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0 if abs(d.mean()) < margin else 1.0
    return max(1 - stats.t.cdf((d.mean() + margin) / se, n - 1), stats.t.cdf((d.mean() - margin) / se, n - 1))


def load(exp):
    df = pd.read_csv(OUT / f"episodes_{exp}.csv")
    return df


def complete(df, n_eps=30):
    df = df.copy()
    df["unit"] = df.net.astype(str) + "_" + df.seed.astype(str)
    arms = list(df.controller.unique())
    cnt = df.groupby(["unit", "controller"]).size().unstack().reindex(columns=arms)
    full = cnt[(cnt >= n_eps).all(axis=1)].index
    return df[df.unit.isin(full)]


def full_of(c):
    """mechanism control -> the full arm it ablates"""
    for k in (" shufTD", " epreset", " shufneuron"):
        c = c.replace(k, "")
    return c


def gee_pair(df, arm):
    d = df[df.controller.isin([FROZEN, arm])].copy()
    d["epz"] = d.ep / (d.ep.max())
    d["is_arm"] = (d.controller == arm).astype(float)
    m = smf.gee("reached ~ is_arm * epz", groups="unit", data=d, family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci = m.conf_int()
    t = "is_arm:epz"
    return {"coef": float(m.params[t]), "ci": [float(ci.loc[t, 0]), float(ci.loc[t, 1])],
            "p": float(m.pvalues[t]),
            "frozen_slope": float(m.params["epz"]), "frozen_slope_p": float(m.pvalues["epz"])}


def analyse(df, arms, kind):
    unit = df.groupby(["unit", "controller"]).reached.mean().unstack()
    n_eps = int(df.ep.max()) + 1
    early = df[df.ep < 10].groupby(["unit", "controller"]).reached.mean().unstack()
    late = df[df.ep >= n_eps - 10].groupby(["unit", "controller"]).reached.mean().unstack()
    gain = late - early
    res = []
    for a in arms:
        d = (unit[a] - unit[FROZEN]).values
        did = (gain[a] - gain[FROZEN]).values
        r = {"arm": a, "n_units": int(len(d)), "success": float(unit[a].mean()),
             "success_ci": boot(unit[a]).tolist(), "frozen": float(unit[FROZEN].mean()),
             "delta": float(d.mean()), "delta_ci": boot(d).tolist(),
             "p_t": float(stats.ttest_rel(unit[a], unit[FROZEN]).pvalue) if np.any(d != 0) else 1.0,
             "p_w": float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0,
             "p_tost": float(tost(d)), "sd_d": float(d.std(ddof=1)),
             "early": float(early[a].mean()), "late": float(late[a].mean()),
             "frozen_early": float(early[FROZEN].mean()), "frozen_late": float(late[FROZEN].mean()),
             "did": float(did.mean()), "did_ci": boot(did).tolist(),
             "p_did": float(stats.ttest_1samp(did, 0).pvalue) if np.any(did != 0) else 1.0}
        try:
            r["gee"] = gee_pair(df, a)
        except Exception as e:  # pragma: no cover
            r["gee"] = {"coef": float("nan"), "ci": [float("nan")] * 2, "p": float("nan"), "err": str(e)}
        res.append(r)
    if res:
        for key, out in (("p_t", "p_holm"), ("p_did", "p_did_holm")):
            h = multipletests([r[key] for r in res], method="holm")[1]
            for r, x in zip(res, h):
                r[out] = float(x)
    for r in res:
        if kind == "e1":
            r["criterion"] = "learns" if (r["did"] > 0 and r["p_did_holm"] < 0.05 and r["gee"]["coef"] > 0) \
                else "does not learn"
        else:
            if r["delta"] > 0 and r["p_holm"] < 0.05:
                r["criterion"] = "beats frozen (Δ vs DR-frozen pending)"
            elif r["p_tost"] < 0.05:
                r["criterion"] = "equivalent to frozen (TOST ±5)"
            elif r["delta"] < 0 and r["p_holm"] < 0.05:
                r["criterion"] = "worse than frozen"
            else:
                r["criterion"] = "inconclusive"
    # MDE at 80% power, Holm-worst alpha
    from statsmodels.stats.power import TTestPower
    if res:
        sd = np.mean([r["sd_d"] for r in res])
        mde = TTestPower().solve_power(nobs=len(unit), alpha=0.05 / len(res), power=0.8) * sd
    else:
        mde = float("nan")
    return res, unit, mde


def fmt_ci(x, ci):
    return f"{x * 100:+.1f} [{ci[0] * 100:+.1f}, {ci[1] * 100:+.1f}]"


def per_net(df, arms):
    rows = []
    for n in sorted(df.net.unique()):
        u = df[df.net == n].groupby(["unit", "controller"]).reached.mean().unstack()
        rows.append(f"| {n} | {u[FROZEN].mean():.1%} | " +
                    " | ".join(f"{u[a].mean():.1%} ({(u[a] - u[FROZEN]).mean() * 100:+.1f})" for a in arms) + " |")
    return ["| net | Frozen | " + " | ".join(arms) + " |", "|---" * (len(arms) + 2) + "|"] + rows


def per_layout(df, arms):
    lay = df.groupby("seed").severity.first().astype(int)
    lines = ["| layout | Frozen (first 10 → last 10) | " + " | ".join(f"{a} (DiD)" for a in arms) + " |",
             "|---" * (len(arms) + 2) + "|"]
    rows = []
    for s, L in lay.items():
        d = df[df.seed == s]
        def el(c):
            x = d[d.controller == c]
            return x.reached.mean(), x[x.ep < 10].reached.mean(), x[x.ep >= 20].reached.mean()
        f = el(FROZEN)
        cells = []
        for a in arms:
            m = el(a)
            cells.append(f"{m[0]:.0%} ({((m[2] - m[1]) - (f[2] - f[1])) * 100:+.0f})")
        rows.append((L, f"| {L} | {f[0]:.0%} ({f[1]:.0%} → {f[2]:.0%}) | " + " | ".join(cells) + " |"))
    return lines + [r for _, r in rows]


def write(exp, df, res, unit, mde, kind, extra_lines=()):
    arms = [r["arm"] for r in res]
    L = [f"# P3 criteria: `{exp}`\n",
         f"{len(unit)} units, {int(df.ep.max()) + 1} episodes each, {len(df)} episodes. "
         f"Generated by `scripts/p3_analysis.py`. Holm across the {len(res)} plastic arms of this file.\n",
         "| arm | success [95% CI] | Δ vs Frozen [95% CI] | Holm p | Wilcoxon p | TOST ±5 p | "
         "first 10 → last 10 | DiD vs Frozen [95% CI] | DiD Holm p | GEE slope interaction [95% CI], p | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|",
         f"| {FROZEN} | {unit[FROZEN].mean():.1%} [{boot(unit[FROZEN])[0]:.1%}, {boot(unit[FROZEN])[1]:.1%}] | — | — | — | — | "
         f"{res[0]['frozen_early']:.1%} → {res[0]['frozen_late']:.1%} | — | — | "
         f"(Frozen slope {res[0]['gee']['frozen_slope']:+.2f}, p {res[0]['gee']['frozen_slope_p']:.3f}) | — |"]
    for r in res:
        g = r["gee"]
        L.append(f"| {r['arm']} | {r['success']:.1%} [{r['success_ci'][0]:.1%}, {r['success_ci'][1]:.1%}] | "
                 f"{fmt_ci(r['delta'], r['delta_ci'])} | {r['p_holm']:.4f} | {r['p_w']:.4f} | {r['p_tost']:.4f} | "
                 f"{r['early']:.1%} → {r['late']:.1%} | {fmt_ci(r['did'], r['did_ci'])} | {r['p_did_holm']:.4f} | "
                 f"{g['coef']:+.3f} [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}], p {g['p']:.3f} | **{r['criterion']}** |")
    crit = ("E1 pre-registered criterion: a plastic arm *learns* iff DiD vs Frozen > 0 with Holm p < 0.05 "
            "**and** the GEE slope interaction > 0." if kind == "e1" else
            "E2/E3 pre-registered criterion: an arm *adapts* iff Δ vs Frozen > 0 (Holm p < 0.05) **and** "
            "Δ vs DR-frozen ≥ 0. The DR-frozen and offline-retrain-ceiling arms are not trained yet, so "
            "only the first half can be evaluated here; '% of ceiling recovered' is pending.")
    L += ["", crit, "", f"Minimum detectable paired effect (80% power, α = 0.05/{len(res)}): "
          f"**{mde * 100:.1f} pts**.", "", "## Per net (Δ vs Frozen in brackets)\n"] + per_net(df, arms)
    if kind == "e1":
        L += ["\n## Per layout (3 nets pooled, 90 episodes per arm; DiD = (last 10 − first 10) − Frozen's, pts)\n"] \
             + per_layout(df, arms)
    L += list(extra_lines)
    (OUT / f"criteria_{exp}.md").write_text("\n".join(L), encoding="utf-8")
    (OUT / f"summary_{exp}.json").write_text(json.dumps({"exp": exp, "kind": kind, "mde": mde,
                                                         "n_units": len(unit), "arms": res}, indent=1))
    print("\n".join(L))


def run_p2_analysis(csv):
    subprocess.run([PY, str(ROOT / "scripts" / "p2_analysis.py"), "--csv", str(csv)], check=True,
                   stdout=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--shift", default="", help="for --exp none: the shift experiment to contrast")
    ap.add_argument("--no-p2", action="store_true", help="skip the standard p2_analysis outputs")
    a = ap.parse_args()
    exp = a.exp
    extra = []
    if exp.startswith("mech_"):
        base = exp[5:]
        m = load(exp)
        b = load(base)
        mech_arms = list(m.controller.unique())
        full = sorted({full_of(c) for c in mech_arms})
        df = pd.concat([b[b.controller.isin([FROZEN] + full)], m])
        csv = OUT / f"episodes_{exp}_merged.csv"
        df.to_csv(csv, index=False)
        df = complete(df)
        arms = full + mech_arms
        kind = "e1" if base == "e1" else "e23"
        res, unit, mde = analyse(df, arms, kind)
        # control vs full arm (the mechanism contrast)
        extra = ["\n## Control − full arm (paired over units)\n",
                 "| contrast | Δ success [95% CI] | paired p | DiD diff [95% CI] |", "|---|---|---|---|"]
        n_eps = int(df.ep.max()) + 1
        early = df[df.ep < 10].groupby(["unit", "controller"]).reached.mean().unstack()
        late = df[df.ep >= n_eps - 10].groupby(["unit", "controller"]).reached.mean().unstack()
        for c in mech_arms:
            f = full_of(c)
            d = (unit[c] - unit[f]).values
            dd = ((late[c] - early[c]) - (late[f] - early[f])).values
            extra.append(f"| {c} − {f} | {fmt_ci(d.mean(), boot(d))} | "
                         f"{stats.ttest_rel(unit[c], unit[f]).pvalue:.4f} | {fmt_ci(dd.mean(), boot(dd))} |")
    elif exp == "none":
        df = complete(load("none"))
        arms = [c for c in df.controller.unique() if c != FROZEN]
        csv = OUT / "episodes_none.csv"
        res, unit, mde = analyse(df, arms, "e23")
        if a.shift:
            s = complete(load(a.shift))
            s = s[s.seed.isin(df.seed.unique())]
            us = s.groupby(["unit", "controller"]).reached.mean().unstack()
            extra = [f"\n## Shift-specificity: ({a.shift} − no shift) on the same {len(unit)} units\n",
                     "| arm | Δ vs Frozen, shift | Δ vs Frozen, no shift | difference [95% CI] | paired p |",
                     "|---|---|---|---|---|"]
            for arm in arms:
                ds = (us[arm] - us[FROZEN]).reindex(unit.index)
                dn = unit[arm] - unit[FROZEN]
                dd = (ds - dn).values
                extra.append(f"| {arm} | {ds.mean() * 100:+.1f} | {dn.mean() * 100:+.1f} | "
                             f"{fmt_ci(dd.mean(), boot(dd))} | {stats.ttest_1samp(dd, 0).pvalue:.4f} |")
    else:
        df = complete(load(exp))
        csv = OUT / f"episodes_{exp}.csv"
        arms = [c for c in MAIN_ARMS if c in df.controller.unique()]
        kind = "e1" if exp == "e1" else "e23"
        res, unit, mde = analyse(df, arms, kind)
    if not a.no_p2:
        run_p2_analysis(csv)
    write(exp, df, res, unit, mde, "e1" if exp in ("e1", "mech_e1") else "e23", extra)


if __name__ == "__main__":
    main()
