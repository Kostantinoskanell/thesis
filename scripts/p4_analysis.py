"""P4 analysis (archive/P4_dr_ceiling): close the pre-registered R4 §5 criteria on the phase-1 units.

Inputs (all produced on PC 2; archived P3 rows are NEVER paired with these):
  ref_pc2/<exp>/episodes_<exp>.csv        Frozen SNNv2, ThreshAdapt SNNv2 (re-run, eta_choice.json)
  new/p4_<exp>/episodes_p4_<exp>.csv      Frozen SNNv2@DR, Frozen SNNv2@ceil, ThreshAdapt SNNv2@DR
For every experiment (e1, steer_bias, cmd_latency, lidar_yaw, none):
  * merged CSV analysis/<exp>/episodes_<exp>_merged.csv (+ the standard P1 statistics of
    scripts/p2_analysis.py next to it: analysis_*.md, forest / learning-curve figures);
  * Δ vs Frozen for ThreshAdapt, DR-frozen, ceiling (paired t on unit means, Holm across these 3,
    Wilcoxon, bootstrap 95% CI, TOST ±5, DiD, GEE slope interaction: scripts/p3_analysis.analyse);
  * Δ vs DR-frozen for ThreshAdapt (and the ceiling), same statistics with DR as reference;
  * % of ceiling recovered = (arm − Frozen) / (ceiling − Frozen), bootstrap over units (ratio of
    means, paired resampling), for ThreshAdapt and DR-frozen;
  * the "adapts" verdict (R4 §5): Δ vs Frozen > 0 with Holm p < 0.05 AND Δ vs DR-frozen ≥ 0;
  * exploratory: ThreshAdapt on top of DR-frozen (vs DR-frozen), E1 and cmd_latency.
Replication check (PC 2 re-run vs archived PC 1 P3 rows, distributional only): per arm and
experiment the success and the ThreshAdapt − Frozen Δ with CIs, the PC2 − PC1 difference of unit
means (paired by unit: same units, different machine) and the fraction of episodes with identical
outcome and length.
  python scripts/p4_analysis.py [--exp e1,...] [--no-p2]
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p3_analysis as p3a  # noqa: E402

P4 = ROOT / "archive" / "P4_dr_ceiling"
P3 = ROOT / "archive" / "P3_adaptation"
FROZEN, TA = "Frozen SNNv2", "ThreshAdapt SNNv2"
DR, CEIL, TADR = "Frozen SNNv2@DR", "Frozen SNNv2@ceil", "ThreshAdapt SNNv2@DR"
RNG = np.random.default_rng(1)
EXPS = ["e1", "steer_bias", "cmd_latency", "lidar_yaw", "none"]


def load(exp):
    parts = []
    f = P4 / "ref_pc2" / exp / f"episodes_{exp}.csv"
    if f.exists():
        parts.append(pd.read_csv(f))
    g = P4 / "new" / f"p4_{exp}" / f"episodes_p4_{exp}.csv"
    if g.exists():
        parts.append(pd.read_csv(g))
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    return p3a.complete(df)


def boot_ratio(num, den, n=10000):
    """bootstrap CI of mean(num)/mean(den) over paired units"""
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = RNG.integers(0, len(num), (n, len(num)))
    r = num[idx].mean(1) / den[idx].mean(1)
    return np.percentile(r, [2.5, 97.5]).tolist()


def versus(df, ref, arms):
    """p3a.analyse with another reference arm (Holm across `arms`)."""
    old = p3a.FROZEN
    p3a.FROZEN = ref
    try:
        res, unit, mde = p3a.analyse(df[df.controller.isin([ref] + arms)], arms, "e23")
    finally:
        p3a.FROZEN = old
    return res, mde


def fmt(r):
    return f"{r['delta'] * 100:+.1f} [{r['delta_ci'][0] * 100:+.1f}, {r['delta_ci'][1] * 100:+.1f}]"


def analyse_exp(exp, run_p2=True):
    df = load(exp)
    if df is None:
        return None
    out = P4 / "analysis" / exp
    out.mkdir(parents=True, exist_ok=True)
    csv = out / f"episodes_{exp}_merged.csv"
    df.drop(columns=["unit"]).to_csv(csv, index=False)
    present = list(df.controller.unique())
    prim = [a for a in (TA, DR, CEIL) if a in present]
    kind = "e1" if exp == "e1" else "e23"
    res, unit, mde = p3a.analyse(df, prim, kind)
    R = {"exp": exp, "n_units": int(len(unit)), "n_eps": int(df.ep.max()) + 1, "mde_vs_frozen": mde,
         "arms_present": present, "vs_frozen": res}
    for a in present:
        R.setdefault("success", {})[a] = [float(unit[a].mean()), p3a.boot(unit[a]).tolist()]
    if DR in present:
        vs = [a for a in (TA, CEIL) if a in present]
        if vs:
            R["vs_dr"], R["mde_vs_dr"] = versus(df, DR, vs)
        if TADR in present:
            R["tadr_vs_dr"], _ = versus(df, DR, [TADR])
            R["tadr_vs_ta"], _ = versus(df, TA, [TADR]) if TA in present else (None, None)
    if CEIL in present:
        gap = (unit[CEIL] - unit[FROZEN]).values
        R["ceiling_gap"] = [float(gap.mean()), p3a.boot(gap).tolist()]
        for a in (TA, DR, TADR):
            if a in present:
                num = (unit[a] - unit[FROZEN]).values
                R.setdefault("pct_ceiling", {})[a] = {
                    "pct": float(num.mean() / gap.mean()) if gap.mean() != 0 else float("nan"),
                    "ci": boot_ratio(num, gap)}
    # pre-registered verdict for ThreshAdapt (and any arm) in E2/E3
    if TA in present and kind == "e23" and exp != "none":
        r = [x for x in res if x["arm"] == TA][0]
        half1 = r["delta"] > 0 and r["p_holm"] < 0.05
        v = {"delta_vs_frozen": r["delta"], "p_holm": r["p_holm"], "half1": bool(half1)}
        if "vs_dr" in R:
            rd = [x for x in R["vs_dr"] if x["arm"] == TA][0]
            v.update({"delta_vs_dr": rd["delta"], "delta_vs_dr_ci": rd["delta_ci"],
                      "p_vs_dr": rd["p_t"], "p_tost_vs_dr": rd["p_tost"], "half2": bool(rd["delta"] >= 0)})
            v["adapts"] = bool(half1 and rd["delta"] >= 0)
        R["verdict_TA"] = v
    if run_p2:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "p2_analysis.py"), "--csv", str(csv)],
                       check=True, stdout=subprocess.DEVNULL)
    (out / f"summary_{exp}.json").write_text(json.dumps(R, indent=1, default=float))
    return R, df, unit


def replication(exp):
    f2 = P4 / "ref_pc2" / exp / f"episodes_{exp}.csv"
    f1 = P3 / f"episodes_{exp}.csv"
    if not (f1.exists() and f2.exists()):
        return None
    a = pd.read_csv(f1)
    b = pd.read_csv(f2)
    a = a[a.controller.isin([FROZEN, TA])]
    rows = []
    m = a.merge(b, on=["controller", "net", "seed", "ep"], suffixes=("_pc1", "_pc2"))
    for arm in (FROZEN, TA):
        x = m[m.controller == arm]
        if not len(x):
            continue
        u1 = x.groupby(["net", "seed"]).reached_pc1.mean()
        u2 = x.groupby(["net", "seed"]).reached_pc2.mean()
        d = (u2 - u1).values
        same = ((x.reached_pc1 == x.reached_pc2) & (x.steps_pc1 == x.steps_pc2)).mean()
        rows.append({"arm": arm, "n_units": int(len(u1)), "pc1": float(u1.mean()), "pc1_ci": p3a.boot(u1).tolist(),
                     "pc2": float(u2.mean()), "pc2_ci": p3a.boot(u2).tolist(),
                     "pc2_minus_pc1": float(d.mean()), "ci": p3a.boot(d).tolist(),
                     "p_paired": float(stats.ttest_rel(u2, u1).pvalue) if np.any(d != 0) else 1.0,
                     "p_tost5": float(p3a.tost(d)),
                     "identical_episodes": float(same),
                     "unit_corr": float(np.corrcoef(u1, u2)[0, 1]) if u1.std() > 0 and u2.std() > 0 else float("nan")})
    out = {"exp": exp, "arms": rows}
    full = m.groupby(["net", "seed"]).size()
    if len(rows) == 2:
        def dlt(col):
            u = m.groupby(["net", "seed", "controller"])[col].mean().unstack()
            return (u[TA] - u[FROZEN]).values
        d1, d2 = dlt("reached_pc1"), dlt("reached_pc2")
        out["ta_delta_pc1"] = [float(d1.mean()), p3a.boot(d1).tolist()]
        out["ta_delta_pc2"] = [float(d2.mean()), p3a.boot(d2).tolist()]
        dd = d2 - d1
        out["ta_delta_diff"] = [float(dd.mean()), p3a.boot(dd).tolist()]
    return out


def failure_lines():
    """failure composition per arm and experiment (% of episodes) + E1 per layout"""
    L = ["\n## Outcome composition (% of all episodes)\n",
         "| exp | arm | success | static coll. | dynamic coll. | timeout | fell |", "|---|---|---|---|---|---|---|"]
    e1 = None
    for exp in EXPS:
        df = load(exp)
        if df is None:
            continue
        if exp == "e1":
            e1 = df
        for a in [x for x in (FROZEN, TA, DR, CEIL, TADR) if x in df.controller.unique()]:
            d = df[df.controller == a]
            to = ((d.reached == 0) & (d.collision == 0) & (d.fell == 0)).mean()
            L.append(f"| {exp} | {a} | {d.reached.mean():.1%} | {(d.collision_kind == 'static').mean():.1%} | "
                     f"{(d.collision_kind == 'dynamic').mean():.1%} | {to:.1%} | {d.fell.mean():.1%} |")
    if e1 is not None:
        arms = [x for x in (TA, DR, CEIL, TADR) if x in e1.controller.unique()]
        L += ["\n## E1 per layout (3 nets pooled, 90 episodes per arm; in brackets DiD vs Frozen, pts)\n"] + \
            p3a.per_layout(e1, arms)
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=",".join(EXPS))
    ap.add_argument("--no-p2", action="store_true")
    a = ap.parse_args()
    allr, rep = {}, {}
    for exp in a.exp.split(","):
        r = analyse_exp(exp, not a.no_p2)
        if r is not None:
            allr[exp] = r[0]
        rr = replication(exp)
        if rr is not None:
            rep[exp] = rr
    (P4 / "analysis").mkdir(exist_ok=True)
    (P4 / "analysis" / "summary_all.json").write_text(json.dumps(allr, indent=1, default=float))
    (P4 / "analysis" / "replication.json").write_text(json.dumps(rep, indent=1, default=float))
    write_md(allr, rep)


def write_md(allr, rep):
    L = ["# P4 criteria tables (generated by `scripts/p4_analysis.py`)\n"]
    L += ["## Success per arm [95% bootstrap CI over units]\n",
          "| exp | units | " + " | ".join([FROZEN, TA, DR, CEIL, TADR]) + " |", "|---" * 7 + "|"]
    for e, R in allr.items():
        s = R["success"]
        L.append(f"| {e} | {R['n_units']} | " + " | ".join(
            f"{s[a][0]:.1%} [{s[a][1][0]:.1%}, {s[a][1][1]:.1%}]" if a in s else "—" for a in [FROZEN, TA, DR, CEIL, TADR]) + " |")
    L += ["\n## Δ vs Frozen (pts; Holm across ThreshAdapt / DR / ceiling within the experiment)\n",
          "| exp | arm | Δ [95% CI] | Holm p | Wilcoxon p | TOST ±5 p | DiD [95% CI] | GEE slope int., p |",
          "|---|---|---|---|---|---|---|---|"]
    for e, R in allr.items():
        for r in R["vs_frozen"]:
            g = r["gee"]
            L.append(f"| {e} | {r['arm']} | {fmt(r)} | {r['p_holm']:.4f} | {r['p_w']:.4f} | {r['p_tost']:.4f} | "
                     f"{r['did'] * 100:+.1f} [{r['did_ci'][0] * 100:+.1f}, {r['did_ci'][1] * 100:+.1f}] | "
                     f"{g['coef']:+.2f}, p {g['p']:.3f} |")
    L += ["\n## Δ vs DR-frozen (pts)\n", "| exp | arm | Δ [95% CI] | paired t p | Holm p | TOST ±5 p |", "|---|---|---|---|---|---|"]
    for e, R in allr.items():
        for key in ("vs_dr", "tadr_vs_dr"):
            for r in R.get(key) or []:
                L.append(f"| {e} | {r['arm']}{' (exploratory)' if key == 'tadr_vs_dr' else ''} | {fmt(r)} | "
                         f"{r['p_t']:.4f} | {r['p_holm']:.4f} | {r['p_tost']:.4f} |")
    L += ["\n## % of the ceiling recovered = (arm − Frozen) / (ceiling − Frozen)\n",
          "| exp | ceiling − Frozen [95% CI] | ThreshAdapt % [95% CI] | DR-frozen % [95% CI] | ThreshAdapt@DR % (exploratory) |",
          "|---|---|---|---|---|"]
    for e, R in allr.items():
        if "ceiling_gap" not in R:
            continue
        g = R["ceiling_gap"]
        pc = R.get("pct_ceiling", {})
        cell = lambda a: (f"{pc[a]['pct'] * 100:+.0f}% [{pc[a]['ci'][0] * 100:+.0f}, {pc[a]['ci'][1] * 100:+.0f}]" if a in pc else "—")
        L.append(f"| {e} | {g[0] * 100:+.1f} [{g[1][0] * 100:+.1f}, {g[1][1] * 100:+.1f}] | {cell(TA)} | {cell(DR)} | {cell(TADR)} |")
    L += ["\n## Pre-registered 'adapts' verdict, ThreshAdapt (E2/E3)\n",
          "| exp | Δ vs Frozen, Holm p | Δ vs DR-frozen [95% CI] | half 1 | half 2 (Δ vs DR ≥ 0) | adapts |", "|---|---|---|---|---|---|"]
    for e, R in allr.items():
        v = R.get("verdict_TA")
        if v and "half2" in v:
            L.append(f"| {e} | {v['delta_vs_frozen'] * 100:+.1f}, {v['p_holm']:.4f} | {v['delta_vs_dr'] * 100:+.1f} "
                     f"[{v['delta_vs_dr_ci'][0] * 100:+.1f}, {v['delta_vs_dr_ci'][1] * 100:+.1f}] | {v['half1']} | {v['half2']} | **{v['adapts']}** |")
    L += ["\n## Replication check: PC 2 re-run vs archived PC 1 (P3) rows — same units, distributional\n",
          "| exp | arm | units | PC 1 | PC 2 | PC2 − PC1 [95% CI] | TOST ±5 p | identical episodes | unit-mean corr. |",
          "|---|---|---|---|---|---|---|---|---|"]
    for e, R in rep.items():
        for r in R["arms"]:
            L.append(f"| {e} | {r['arm']} | {r['n_units']} | {r['pc1']:.1%} | {r['pc2']:.1%} | "
                     f"{r['pc2_minus_pc1'] * 100:+.1f} [{r['ci'][0] * 100:+.1f}, {r['ci'][1] * 100:+.1f}] | {r['p_tost5']:.4f} | "
                     f"{r['identical_episodes']:.1%} | {r['unit_corr']:.2f} |")
    L += ["\n| exp | ThreshAdapt − Frozen, PC 1 | PC 2 | difference [95% CI] |", "|---|---|---|---|"]
    for e, R in rep.items():
        if "ta_delta_pc1" in R:
            a, b, c = R["ta_delta_pc1"], R["ta_delta_pc2"], R["ta_delta_diff"]
            L.append(f"| {e} | {a[0] * 100:+.1f} [{a[1][0] * 100:+.1f}, {a[1][1] * 100:+.1f}] | "
                     f"{b[0] * 100:+.1f} [{b[1][0] * 100:+.1f}, {b[1][1] * 100:+.1f}] | {c[0] * 100:+.1f} [{c[1][0] * 100:+.1f}, {c[1][1] * 100:+.1f}] |")
    L += failure_lines()
    (P4 / "analysis" / "criteria_p4.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
