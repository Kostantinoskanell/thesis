"""X1 analysis (plan: archive/X1_d34_rebaseline/preregistration.json -> "statistics").

  python scripts/x1_analysis.py            -> results.json, results.md, figures/*.png, units_primary.csv

Unit = (net, seed); unit success = mean of its 4 episodes; all contrasts paired on units.
Primary test = paired t (two-sided), Holm over the 14 conditions within a contrast family.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from x1_runner import COND14, OUT  # noqa: E402

D42 = ROOT / "archive/RTMA_v2_heavy/eval_v2_primary.csv"
D42_STATS = ROOT / "archive/RTMA_v2_heavy/stats_v2.json"
SHIFTS13 = [c for c in COND14 if c != "none"]
RNG = np.random.default_rng(20261208)
MARGIN = 5.0

FAMILIES = {
    "F1": ("D34-locked", "Frozen"), "F2": ("D34-locked", "D34-RTMAvar"),
    "F3": ("D34-RTMAvar", "Frozen"), "F4": ("D30-locked", "Frozen"), "F5": ("D30-RTMAvar", "Frozen"),
    "F6": ("D30-locked", "D30-RTMAvar"), "F7": ("D34-locked", "D30-locked"),
}


def boot_ci(d, n=10000, q=(2.5, 97.5)):
    d = np.asarray(d, float)
    idx = RNG.integers(0, len(d), size=(n, len(d)))
    return np.percentile(d[idx].mean(1), q).tolist()


def perm_p(d, n=20000):
    d = np.asarray(d, float)
    if np.all(np.abs(d) < 1e-12):
        return 1.0
    s = RNG.choice([-1.0, 1.0], size=(n, len(d)))
    return float((np.sum(np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12) + 1) / (n + 1))


def paired(a, b):
    """a, b: unit success in [0,1] (aligned). Returns stats in pts."""
    a, b = np.asarray(a, float) * 100, np.asarray(b, float) * 100
    d = a - b
    n = len(d)
    sd = float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    nz = np.any(d != 0)
    r = {"n_units": n, "mean_a": float(a.mean()), "mean_b": float(b.mean()), "delta": float(d.mean()),
         "sd_d": sd, "ci95_boot": boot_ci(d), "ci90_boot": boot_ci(d, q=(5, 95)),
         "ci95_t": [float(d.mean() - stats.t.ppf(.975, n - 1) * se), float(d.mean() + stats.t.ppf(.975, n - 1) * se)],
         "p_t": float(stats.ttest_rel(a, b).pvalue) if nz else 1.0,
         "p_wilcoxon": float(stats.wilcoxon(d).pvalue) if nz else 1.0,
         "p_perm": perm_p(d)}
    if se > 0:
        r["p_tost"] = float(max(1 - stats.t.cdf((d.mean() + MARGIN) / se, n - 1),
                                stats.t.cdf((d.mean() - MARGIN) / se, n - 1)))
        r["p_noninf_m5"] = float(1 - stats.t.cdf((d.mean() + MARGIN) / se, n - 1))   # H0: delta <= -5
    else:
        r["p_tost"] = 0.0 if abs(d.mean()) < MARGIN else 1.0
        r["p_noninf_m5"] = 0.0 if d.mean() > -MARGIN else 1.0
    return r


def verdict(r):
    if r["delta"] > 0 and r["p_holm"] < 0.05:
        return "beats" if r.get("_vs") == "Frozen" else "higher"
    if r["delta"] < 0 and r["p_holm"] < 0.05:
        return "worse" if r.get("_vs") == "Frozen" else "lower"
    if r["p_tost"] < 0.05:
        return "equivalent (TOST +-5)"
    return "inconclusive"


def holm(rows, key="p_t"):
    h = multipletests([r[key] for r in rows], method="holm")[1]
    for r, x in zip(rows, h):
        r["p_holm"] = float(x)
        r["verdict"] = verdict(r)


def units_of(df):
    return df.groupby(["cond", "arm", "net", "seed"]).reached.mean().unstack("arm")


def outcome_units(df):
    df = df.copy()
    df["static"] = ((df.collision == 1) & (df.collision_kind == "static")).astype(int)
    df["moving"] = ((df.collision == 1) & (df.collision_kind != "static")).astype(int)
    return df.groupby(["cond", "arm", "net", "seed"])[["reached", "timeout", "static", "moving", "fell"]].mean()


def load_x1():
    p = pd.read_csv(OUT / "runs/primary/episodes_primary.csv", keep_default_na=False)
    f = pd.read_csv(OUT / "runs/focus_ext/episodes_focus_ext.csv", keep_default_na=False)
    for df, nunit in ((p, 60), (f, 180)):
        df["collision_kind"] = df["collision_kind"].astype(str)
        dup = df.duplicated(["arm", "cond", "net", "seed", "ep"]).sum()
        assert dup == 0, f"{dup} duplicate episode rows"
        cnt = df.groupby(["arm", "cond"]).apply(lambda g: g.groupby(["net", "seed"]).size())
        g = df.groupby(["arm", "cond", "net", "seed"]).size()
        assert (g == 4).all(), "incomplete units"
        assert (df.groupby(["arm", "cond"]).size() == 4 * nunit).all(), "unit count mismatch"
        del cnt
    return p, f


def main():
    P, F = load_x1()
    d42 = pd.read_csv(D42, keep_default_na=False)
    d42s = json.loads(D42_STATS.read_text())["vs_frozen"]
    UP, UF = units_of(P), units_of(F)
    UP.reset_index().to_csv(OUT / "units_primary.csv", index=False)
    res = {"n_episodes": {"primary": int(len(P)), "focus_ext": int(len(F))},
           "success_pct": {c: {a: float(UP.loc[c][a].mean() * 100) for a in UP.columns} for c in COND14}}

    # ---- primary families (Holm over 14)
    fam = {}
    for k, (a, b) in FAMILIES.items():
        rows = []
        for c in COND14:
            u = UP.loc[c]
            r = {"cond": c, "contrast": f"{a} - {b}", "_vs": b, **paired(u[a], u[b])}
            rows.append(r)
        holm(rows)
        for r in rows:
            r.pop("_vs")
        fam[k] = rows
    res["families"] = fam
    res["mean_delta_13_shifts"] = {k: float(np.mean([r["delta"] for r in v if r["cond"] != "none"]))
                                   for k, v in fam.items()}

    # ---- focus family: primary 60 + ext 180 units (240), Holm over 6
    foc = []
    for c in ("cmd_latency", "none"):
        u = pd.concat([UP.loc[c][["Frozen", "D34-locked", "D34-RTMAvar"]], UF.loc[c]])
        assert len(u) == 240
        for a, b in (("D34-locked", "Frozen"), ("D34-locked", "D34-RTMAvar"), ("D34-RTMAvar", "Frozen")):
            foc.append({"cond": c, "contrast": f"{a} - {b}", "_vs": b, **paired(u[a], u[b])})
        # ext-only (fresh seeds) as a split-half replication of the primary block
        for a, b in (("D34-locked", "Frozen"), ("D34-RTMAvar", "Frozen")):
            res.setdefault("focus_ext_only", []).append(
                {"cond": c, "contrast": f"{a} - {b}", **paired(UF.loc[c][a], UF.loc[c][b])})
    holm(foc)
    for r in foc:
        r.pop("_vs")
    res["focus"] = foc
    res["focus_success_pct_240"] = {c: {a: float(pd.concat([UP.loc[c][a], UF.loc[c][a]]).mean() * 100)
                                        for a in ("Frozen", "D34-locked", "D34-RTMAvar")}
                                    for c in ("cmd_latency", "none")}
    lat = [r for r in foc if r["cond"] == "cmd_latency" and r["contrast"] == "D34-locked - Frozen"][0]
    res["H2"] = {"delta": lat["delta"], "ci95_t": lat["ci95_t"], "p_noninf_m5": lat["p_noninf_m5"],
                 "ci_excludes_minus10.8": bool(lat["ci95_t"][0] > -10.8)}

    # ---- outcome split, focus conditions, 240 units
    OP = outcome_units(P)
    OF = outcome_units(F)
    split = {}
    for c in ("cmd_latency", "none"):
        o = pd.concat([OP.loc[c], OF.loc[c]])
        for a, b in (("D34-locked", "Frozen"), ("D34-RTMAvar", "Frozen"), ("D34-locked", "D34-RTMAvar")):
            ua = o.xs(a, level="arm")
            ub = o.xs(b, level="arm").loc[ua.index]
            split[f"{c} | {a} - {b}"] = {m: {"delta": float((ua[m] - ub[m]).mean() * 100),
                                            "ci95": (np.array(boot_ci((ua[m] - ub[m]).values * 100))).tolist()}
                                        for m in ["reached", "timeout", "static", "moving", "fell"]}
    res["outcome_split_focus240"] = split
    res["outcome_rates_primary"] = {
        c: {a: {m: float(OP.loc[c].xs(a, level="arm")[m].mean() * 100) for m in ["reached", "timeout", "static", "moving", "fell"]}
            for a in UP.columns} for c in COND14}

    # ---- Q3 platform reproducibility (unit-matched, PC2 vs PC1)
    U42 = units_of(d42)
    q3 = []
    dd_by_unit = []
    for c in COND14:
        pc2 = (UP.loc[c]["D34-RTMAvar"] - UP.loc[c]["Frozen"])
        pc1 = (U42.loc[c]["D34-Integral"] - U42.loc[c]["Frozen"]).loc[pc2.index]
        dd = (pc2 - pc1) * 100
        dd_by_unit.append(dd.rename(c))
        r42 = d42s[c]["D34-Integral"]
        ci2 = boot_ci(pc2.values * 100)
        q3.append({"cond": c, "pc1_delta": float(pc1.mean() * 100), "pc1_p_holm_d42": r42["p_holm"],
                   "pc2_delta": float(pc2.mean() * 100), "pc2_ci95": ci2,
                   "dd": float(dd.mean()), "dd_ci95": boot_ci(dd.values),
                   "pc1_sig": bool(r42["p_holm"] < 0.05),
                   "sign_and_ci_reproduced": (bool(np.sign(pc2.mean()) == np.sign(pc1.mean()) and ci2[0] <= pc1.mean() * 100 <= ci2[1])
                                              if r42["p_holm"] < 0.05 else None)})
    DD = pd.concat(dd_by_unit, axis=1)
    pooled = DD.mean(1).values
    se = pooled.std(ddof=1) / np.sqrt(len(pooled))
    n = len(pooled)
    p_tost = float(max(1 - stats.t.cdf((pooled.mean() + MARGIN) / se, n - 1), stats.t.cdf((pooled.mean() - MARGIN) / se, n - 1)))
    sig = [r for r in q3 if r["pc1_sig"]]
    res["Q3"] = {"per_cond": q3, "pooled_dd": float(pooled.mean()), "pooled_dd_ci95_cluster_boot": boot_ci(pooled),
                 "pooled_dd_ci90": boot_ci(pooled, q=(5, 95)), "pooled_p_tost5": p_tost,
                 "n_pc1_sig": len(sig), "n_reproduced_of_sig": int(sum(r["sign_and_ci_reproduced"] for r in sig)),
                 "reproduced": bool(p_tost < 0.05 and all(r["sign_and_ci_reproduced"] for r in sig))}
    # Frozen cross-platform: episode agreement + success difference
    fz2 = P[P.arm == "Frozen"].set_index(["cond", "net", "seed", "ep"]).reached
    fz1 = d42[d42.arm == "Frozen"].set_index(["cond", "net", "seed", "ep"]).reached.loc[fz2.index]
    st2 = P[P.arm == "Frozen"].set_index(["cond", "net", "seed", "ep"]).steps
    st1 = d42[d42.arm == "Frozen"].set_index(["cond", "net", "seed", "ep"]).steps.loc[st2.index]
    res["frozen_cross_platform"] = {
        "episode_outcome_agreement_pct": float((fz2.values == fz1.values).mean() * 100),
        "episode_identical_steps_pct": float((st2.values == st1.values).mean() * 100),
        "per_cond": {c: {"pc2": float(fz2.loc[c].mean() * 100), "pc1": float(fz1.loc[c].mean() * 100),
                         "agree_pct": float((fz2.loc[c].values == fz1.loc[c].values).mean() * 100),
                         "identical_steps_pct": float((st2.loc[c].values == st1.loc[c].values).mean() * 100)}
                     for c in COND14}}
    # first-episode-only agreement (no carried state for any arm in ep 0)
    e0 = fz2.index.get_level_values("ep") == 0
    res["frozen_cross_platform"]["ep0_identical_steps_pct"] = float((st2.values[e0] == st1.values[e0]).mean() * 100)

    # ---- Q4 indirect, cross-platform
    q4 = []
    for c in COND14:
        res1 = (U42.loc[c]["ReS-RMA-v2"] - U42.loc[c]["Frozen"])
        loc2 = (UP.loc[c]["D34-locked"] - UP.loc[c]["Frozen"]).loc[res1.index]
        var2 = (UP.loc[c]["D34-RTMAvar"] - UP.loc[c]["Frozen"]).loc[res1.index]
        direct = (U42.loc[c]["ReS-RMA-v2"] - U42.loc[c]["D34-Integral"])
        ind = (res1 - loc2) * 100
        indv = (res1 - var2) * 100
        q4.append({"cond": c, "res_pc1_delta": float(res1.mean() * 100), "d34locked_pc2_delta": float(loc2.mean() * 100),
                   "indirect_res_minus_d34locked": float(ind.mean()), "indirect_ci95": boot_ci(ind.values),
                   "indirect_res_minus_d34var_pc2": float(indv.mean()), "indirect_var_ci95": boot_ci(indv.values),
                   "direct_d42_res_minus_d34var_pc1": float(direct.mean() * 100),
                   "direct_d42_ci95": boot_ci(direct.values * 100)})
    res["Q4_indirect"] = {"per_cond": q4,
                          "mean_13_shifts": {k: float(np.mean([r[k] for r in q4 if r["cond"] != "none"]))
                                             for k in ("indirect_res_minus_d34locked", "indirect_res_minus_d34var_pc2",
                                                       "direct_d42_res_minus_d34var_pc1")},
                          "n_ci_excl_0_positive": int(sum(r["indirect_ci95"][0] > 0 for r in q4)),
                          "n_ci_excl_0_negative": int(sum(r["indirect_ci95"][1] < 0 for r in q4))}

    # ---- exploratory mechanism columns
    mech = {}
    for c in COND14:
        g = P[P.cond == c]
        mech[c] = {}
        for a in ("D34-locked", "D34-RTMAvar", "D30-locked", "D30-RTMAvar"):
            h = g[g.arm == a]
            row = {}
            for col in ("gate_closed_frac", "gate_m_mean", "I_frac_sat_L0", "I_frac_sat_L1", "i_drive_mean",
                        "I_kproj_L0", "dth_absmean_L0"):
                v = pd.to_numeric(h[col], errors="coerce")
                if v.notna().any():
                    row[col] = float(v.mean()) if col != "I_kproj_L0" else float(v.abs().mean())
            mech[c][a] = row
    res["mechanism_exploratory"] = mech
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    write_md(res)
    figures(res)
    print((OUT / "results.md").read_text())


def f1(x):
    return f"{x:+.1f}"


def ci(c):
    return f"[{c[0]:+.1f}, {c[1]:+.1f}]"


def star(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < .05 else ""


def write_md(res):
    L = ["# X1 results (auto-generated by scripts/x1_analysis.py)", ""]
    L += ["## Success % (primary block, 60 units x 4 eps per cell; PC 2, MuJoCo 3.17.0)", "",
          "| condition | Frozen | D34-locked | D34-RTMAvar | D30-locked | D30-RTMAvar |", "|---|---:|---:|---:|---:|---:|"]
    for c in COND14:
        s = res["success_pct"][c]
        L.append(f"| {c} | " + " | ".join(f"{s[a]:.1f}" for a in ["Frozen", "D34-locked", "D34-RTMAvar", "D30-locked", "D30-RTMAvar"]) + " |")
    names = {"F1": "F1 D34-locked - Frozen (PRIMARY)", "F2": "F2 D34-locked - D34-RTMAvar (PRIMARY)",
             "F3": "F3 D34-RTMAvar - Frozen", "F4": "F4 D30-locked - Frozen", "F5": "F5 D30-RTMAvar - Frozen",
             "F6": "F6 D30-locked - D30-RTMAvar", "F7": "F7 D34-locked - D30-locked"}
    for k, rows in res["families"].items():
        L += ["", f"## {names[k]} (pts; paired t, Holm over 14; 95 % bootstrap CI)", "",
              "| condition | Delta | 95 % CI | p_t | p_holm | p_perm | p_TOST5 | verdict |", "|---|---:|---|---:|---:|---:|---:|---|"]
        for r in rows:
            L.append(f"| {r['cond']} | {f1(r['delta'])} | {ci(r['ci95_boot'])} | {r['p_t']:.3g} | {r['p_holm']:.3g}{star(r['p_holm'])} | "
                     f"{r['p_perm']:.3g} | {r['p_tost']:.3g} | {r['verdict']} |")
        L.append(f"\nmean Delta over 13 shifts: {res['mean_delta_13_shifts'][k]:+.2f}")
    L += ["", "## Focus family: cmd_latency & none, 240 units (60 primary + 180 fresh), Holm over 6", "",
          "| condition | contrast | Delta | 95 % CI (t) | p_holm | p_TOST5 | p_noninf(-5) | verdict |", "|---|---|---:|---|---:|---:|---:|---|"]
    for r in res["focus"]:
        L.append(f"| {r['cond']} | {r['contrast']} | {f1(r['delta'])} | {ci(r['ci95_t'])} | {r['p_holm']:.3g}{star(r['p_holm'])} | "
                 f"{r['p_tost']:.3g} | {r['p_noninf_m5']:.3g} | {r['verdict']} |")
    L += ["", "Success % over the 240 units: " + "; ".join(
        f"{c}: " + ", ".join(f"{a} {v:.1f}" for a, v in d.items()) for c, d in res["focus_success_pct_240"].items())]
    h2 = res["H2"]
    L += ["", f"H2 (cmd_latency, D34-locked - Frozen, 240 units): {h2['delta']:+.2f} {ci(h2['ci95_t'])}; non-inferiority "
              f"at -5: p = {h2['p_noninf_m5']:.3g}; CI excludes -10.8: {h2['ci_excludes_minus10.8']}"]
    L += ["", "Fresh-seed half only (180 units, replication check of the primary block):", ""]
    for r in res["focus_ext_only"]:
        L.append(f"* {r['cond']} {r['contrast']}: {f1(r['delta'])} {ci(r['ci95_boot'])}")
    L += ["", "## Outcome split, focus conditions, 240 units (unit-mean Delta, pts, 95 % bootstrap CI)", "",
          "| contrast | success | timeout | static coll. | moving coll. | fall |", "|---|---|---|---|---|---|"]
    for k, v in res["outcome_split_focus240"].items():
        L.append(f"| {k} | " + " | ".join(f"{f1(v[m]['delta'])} {ci(v[m]['ci95'])}" for m in ["reached", "timeout", "static", "moving", "fell"]) + " |")
    q3 = res["Q3"]
    L += ["", "## Q3 platform reproducibility: D34-RTMAvar - Frozen, PC 2 (here) vs PC 1 (D42 CSV), unit-matched", "",
          "| condition | PC 1 Delta (D42) | D42 p_holm | PC 2 Delta | PC 2 95 % CI | PC2 - PC1 | 95 % CI | reproduced (D42-sig only) |",
          "|---|---:|---:|---:|---|---:|---|---|"]
    for r in q3["per_cond"]:
        rep = "" if r["sign_and_ci_reproduced"] is None else ("yes" if r["sign_and_ci_reproduced"] else "NO")
        L.append(f"| {r['cond']} | {f1(r['pc1_delta'])} | {r['pc1_p_holm_d42']:.3g} | {f1(r['pc2_delta'])} | {ci(r['pc2_ci95'])} | "
                 f"{f1(r['dd'])} | {ci(r['dd_ci95'])} | {rep} |")
    L += ["", f"Pooled PC2 - PC1 over 14 conditions: {q3['pooled_dd']:+.2f} {ci(q3['pooled_dd_ci95_cluster_boot'])} (unit cluster "
              f"bootstrap), TOST +-5 p = {q3['pooled_p_tost5']:.3g}; D42-significant effects reproduced: "
              f"{q3['n_reproduced_of_sig']}/{q3['n_pc1_sig']}; pre-registered 'reproduced' = {q3['reproduced']}"]
    fz = res["frozen_cross_platform"]
    L += ["", f"Frozen PC 2 vs PC 1, same seeds: episode outcome agreement {fz['episode_outcome_agreement_pct']:.1f} %, "
              f"identical step count {fz['episode_identical_steps_pct']:.1f} % (episode 0 only: {fz['ep0_identical_steps_pct']:.1f} %)", "",
          "| condition | Frozen PC 2 | Frozen PC 1 | outcome agree % | identical steps % |", "|---|---:|---:|---:|---:|"]
    for c, v in fz["per_cond"].items():
        L.append(f"| {c} | {v['pc2']:.1f} | {v['pc1']:.1f} | {v['agree_pct']:.1f} | {v['identical_steps_pct']:.1f} |")
    q4 = res["Q4_indirect"]
    L += ["", "## Q4 INDIRECT, CROSS-PLATFORM: ReS-RMA-v2 (PC 1, Delta vs PC-1 Frozen) - D34 (PC 2, Delta vs PC-2 Frozen)", "",
          "| condition | ReS-RMA-v2 Delta PC1 | D34-locked Delta PC2 | indirect ReS - D34-locked | 95 % CI | indirect ReS - D34-RTMAvar(PC2) | D42 direct ReS - D34-RTMAvar (PC1) |",
          "|---|---:|---:|---:|---|---:|---:|"]
    for r in q4["per_cond"]:
        L.append(f"| {r['cond']} | {f1(r['res_pc1_delta'])} | {f1(r['d34locked_pc2_delta'])} | {f1(r['indirect_res_minus_d34locked'])} | "
                 f"{ci(r['indirect_ci95'])} | {f1(r['indirect_res_minus_d34var_pc2'])} {ci(r['indirect_var_ci95'])} | "
                 f"{f1(r['direct_d42_res_minus_d34var_pc1'])} {ci(r['direct_d42_ci95'])} |")
    m = q4["mean_13_shifts"]
    L += ["", f"Mean over 13 shifts: indirect ReS - D34-locked {m['indirect_res_minus_d34locked']:+.2f}; indirect ReS - D34-RTMAvar(PC2) "
              f"{m['indirect_res_minus_d34var_pc2']:+.2f}; D42 direct {m['direct_d42_res_minus_d34var_pc1']:+.2f}. CIs excluding 0: "
              f"{q4['n_ci_excl_0_positive']} positive, {q4['n_ci_excl_0_negative']} negative (of 14; no multiplicity correction; descriptive)."]
    L += ["", "## Exploratory mechanism columns (episode means, primary block)", "",
          "| condition | arm | gate closed frac | I sat L0 | I sat L1 | integral drive | abs I_kproj L0 | dth absmean L0 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for c in ("cmd_latency", "none", "steer_pos", "steer_extreme", "lidar_yaw_45"):
        for a, row in res["mechanism_exploratory"][c].items():
            g = lambda k: f"{row[k]:.4f}" if k in row else "-"
            L.append(f"| {c} | {a} | {g('gate_closed_frac')} | {g('I_frac_sat_L0')} | {g('I_frac_sat_L1')} | {g('i_drive_mean')} | "
                     f"{g('I_kproj_L0')} | {g('dth_absmean_L0')} |")
    (OUT / "results.md").write_text("\n".join(L) + "\n")


def figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = OUT / "figures"
    fd.mkdir(exist_ok=True)
    # reference categorical palette, fixed order (dataviz skill references/palette.md), plus marker shapes
    col = {"D34-locked": "#257de0", "D34-RTMAvar": "#f47230", "D30-locked": "#00b894", "D30-RTMAvar": "#f2a600",
           "D42 PC1 D34-Integral": "#6a4ce2"}
    mk = {"D34-locked": "o", "D34-RTMAvar": "s", "D30-locked": "^", "D30-RTMAvar": "v", "D42 PC1 D34-Integral": "D"}
    fam_of = {"D34-locked": "F1", "D34-RTMAvar": "F3", "D30-locked": "F4", "D30-RTMAvar": "F5"}
    # Figure 1: forest of Delta vs Frozen, PC 2 arms + D42's PC-1 point for the same variant
    fig, ax = plt.subplots(figsize=(8.4, 7.2))
    y0 = np.arange(len(COND14))[::-1]
    offs = {"D34-locked": -0.3, "D34-RTMAvar": -0.15, "D42 PC1 D34-Integral": 0.0, "D30-locked": 0.15, "D30-RTMAvar": 0.3}
    for a, o in offs.items():
        if a in fam_of:
            rows = res["families"][fam_of[a]]
            x = [r["delta"] for r in rows]
            lo = [r["delta"] - r["ci95_boot"][0] for r in rows]
            hi = [r["ci95_boot"][1] - r["delta"] for r in rows]
            ax.errorbar(x, y0 + o, xerr=[lo, hi], fmt=mk[a], color=col[a], ms=5, lw=1.2, capsize=0, label=f"{a} (PC 2)")
        else:
            x = [r["pc1_delta"] for r in res["Q3"]["per_cond"]]
            ax.plot(x, y0 + o, mk[a], color=col[a], ms=5, mfc="none", mew=1.4, label="D42 'D34-Integral' = RTMAvar (PC 1, point)")
    ax.axvline(0, color="#666666", lw=0.8)
    ax.axvspan(-5, 5, color="#e8e8e8", zorder=0)
    ax.set_yticks(y0)
    ax.set_yticklabels(COND14)
    ax.set_xlabel("Δ success vs Frozen of the same platform (pts), 95 % bootstrap CI, 60 units")
    ax.set_title("X1: locked vs RTMA-variant D34/D30 on the D42 suite (grey band ±5)", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower right", frameon=False)
    ax.grid(axis="x", color="#eeeeee", lw=0.6)
    fig.tight_layout()
    fig.savefig(fd / "fig_forest_delta_vs_frozen.png", dpi=110)
    plt.close(fig)
    # Figure 2: focus conditions, 240 units
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    labels, xs, los, his, cs, ms = [], [], [], [], [], []
    for r in res["focus"]:
        labels.append(f"{r['cond']}: {r['contrast']}")
        xs.append(r["delta"]); los.append(r["delta"] - r["ci95_t"][0]); his.append(r["ci95_t"][1] - r["delta"])
        a = r["contrast"].split(" - ")[0] if r["contrast"].endswith("Frozen") else "D34-locked"
        cs.append(col["D34-RTMAvar"] if r["contrast"].startswith("D34-RTMAvar") else col["D34-locked"])
        ms.append("s" if r["contrast"].startswith("D34-RTMAvar") else ("o" if r["contrast"].endswith("Frozen") else "P"))
    yy = np.arange(len(labels))[::-1]
    for i in range(len(labels)):
        ax.errorbar(xs[i], yy[i], xerr=[[los[i]], [his[i]]], fmt=ms[i], color=cs[i], ms=5, lw=1.2)
    ax.axvline(0, color="#666666", lw=0.8)
    ax.axvline(-10.8, color="#ec4647", lw=0.8, ls="--")
    ax.text(-10.6, yy[-1] - 0.35, "D42 claim −10.8", fontsize=7, color="#191919")
    ax.axvspan(-5, 5, color="#e8e8e8", zorder=0)
    ax.set_yticks(yy); ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("Δ (pts), 95 % t-CI, 240 units (60 D42-matched + 180 fresh)")
    ax.set_title("Focus family (Holm over 6)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fd / "fig_focus_240.png", dpi=110)
    plt.close(fig)
    # Figure 3: Q3 platform scatter PC1 vs PC2 Delta for the variant
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    q3 = res["Q3"]["per_cond"]
    x = np.array([r["pc1_delta"] for r in q3]); y = np.array([r["pc2_delta"] for r in q3])
    ax.errorbar(x, y, yerr=[y - np.array([r["pc2_ci95"][0] for r in q3]), np.array([r["pc2_ci95"][1] for r in q3]) - y],
                fmt="s", color=col["D34-RTMAvar"], ms=5, lw=1)
    for r in q3:
        if abs(r["pc1_delta"]) > 9 or r["cond"] in ("none", "cmd_latency"):
            ax.annotate(r["cond"], (r["pc1_delta"], r["pc2_delta"]), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
    lim = [-20, 25]
    ax.plot(lim, lim, color="#666666", lw=0.8, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("PC 1 (D42 CSV) Δ vs Frozen, pts")
    ax.set_ylabel("PC 2 (X1) Δ vs Frozen, pts (95 % CI)")
    ax.set_title("D34-RTMAvar: platform reproducibility", fontsize=9)
    ax.grid(color="#eeeeee", lw=0.6)
    fig.tight_layout()
    fig.savefig(fd / "fig_platform_q3.png", dpi=110)
    plt.close(fig)
    # Figure 4: indirect comparison
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    q4 = res["Q4_indirect"]["per_cond"]
    for k, o, c_, m_, lab in (("direct_d42_res_minus_d34var_pc1", -0.2, col["D42 PC1 D34-Integral"], "D", "D42 direct: ReS − D34-RTMAvar (PC 1)"),
                              ("indirect_res_minus_d34var_pc2", 0.0, col["D34-RTMAvar"], "s", "indirect: ReS(PC 1) − D34-RTMAvar(PC 2)"),
                              ("indirect_res_minus_d34locked", 0.2, col["D34-locked"], "o", "indirect: ReS(PC 1) − D34-locked(PC 2)")):
        cik = {"direct_d42_res_minus_d34var_pc1": "direct_d42_ci95", "indirect_res_minus_d34var_pc2": "indirect_var_ci95",
               "indirect_res_minus_d34locked": "indirect_ci95"}[k]
        xx = np.array([r[k] for r in q4])
        ax.errorbar(xx, y0 + o, xerr=[xx - np.array([r[cik][0] for r in q4]), np.array([r[cik][1] for r in q4]) - xx],
                    fmt=m_, color=c_, ms=5, lw=1.1, label=lab)
    ax.axvline(0, color="#666666", lw=0.8)
    ax.set_yticks(y0); ax.set_yticklabels(COND14)
    ax.set_xlabel("Δ of Δs (pts), 95 % bootstrap CI over 60 matched units")
    ax.set_title("INDIRECT, CROSS-PLATFORM comparison (descriptive)", fontsize=10, pad=34)
    ax.legend(fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    ax.grid(axis="x", color="#eeeeee", lw=0.6)
    fig.tight_layout()
    fig.savefig(fd / "fig_indirect_q4.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
