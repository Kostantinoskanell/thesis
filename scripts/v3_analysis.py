"""V3 analysis (plan: archive/V3_closed_loop_rma/preregistration.json -> "statistics", "hypotheses").

  python scripts/v3_analysis.py   -> results/results.json, results/results.md, results/units.csv, figures/*.png

Unit = (net, seed), 60 per cell (3 nets x seeds 63000-63019); unit success = mean of its 4 episodes (pts); all
contrasts paired on units. 95 % / 90 % CIs: hierarchical bootstrap (resample nets, then seeds within each resampled
net; 10,000 reps; one set of resamples shared by every contrast). p: two-sided sign-flip permutation on the 60 unit
differences (20,000 flips). Holm within each family.
  H1  CL-Heur - OL-Heur (Heuristic-Paths), mean of the 6 out-of-range yaw conditions (oor6)   } Family H (Holm 2)
  H2  CL-SNN  - OL-SNN  (ReS-RMA-v2),      oor6                                               }
      supported = Holm p < 0.05 AND 95 % CI lower bound > 0
  H3  CL-SNN - CL-Heur, oor6: equivalent if the 90 % CI is inside +-5 (TOST); a difference is reported if p < 0.05
      and the 95 % CI excludes 0
  H4a CL - OL, mean of the 13 D42 shifts (mean13), both CL arms: non-inferior if the 90 % CI lower bound > -3
      (one-sided alpha 0.05)
  H4b `none`: CL - Frozen, both CL arms: TOST +-5 (90 % CI inside +-5)
  Secondary (each Holm over its conditions): CL - OL per condition (D42 14 + oor 6), CL - Frozen per oor condition,
  share of the Oracle-Paths - OL headroom closed on oor6. Exploratory: dose-response, diagnostics (yaw error,
  time-to-compensate, oscillation, gating duty, post-adapter firing).
Rows: D42 Frozen / ReS-RMA-v2 from archive/RTMA_v2_heavy/eval_v2_primary.csv and X3 Heuristic-Paths / Oracle-Paths
from archive/X3_nav_heuristic_control/results/eval_*.csv on the 14 D42 conditions (reused only if
bitcheck/bitcheck_result.txt says ALL OK: True); V3 rows from results/eval_{d42,oor,dose}.csv. Duplicates on
(arm, cond, net, seed, ep) are dropped (first kept).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from v3_runner import COND14, D42_CSV, D42_YAW4, DOSE, NETS, OOR6, OUT, SHIFTS13, X3_CSVS  # noqa: E402

RES = Path(os.environ.get("V3_RES_DIR", str(OUT / "results")))
FIG = Path(os.environ.get("V3_FIG_DIR", str(OUT / "figures")))
SEEDS = list(range(63000, 63020))
MARGIN_EQ = 5.0
MARGIN_NI = 3.0
B_BOOT = 10000
N_PERM = 20000
KEY = ["arm", "cond", "net", "seed", "ep"]
F, OS, OH, CH, CS, OP = "Frozen", "ReS-RMA-v2", "Heuristic-Paths", "CL-Heur", "CL-SNN", "Oracle-Paths"
ARMS = [F, OS, OH, CH, CS, OP]
LABEL = {F: "Frozen", OS: "OL-SNN (ReS-RMA-v2)", OH: "OL-Heur (Heuristic-Paths)", CH: "CL-Heur", CS: "CL-SNN",
         OP: "Oracle-Paths"}
COLORS = {F: "#666666", OS: "#257de0", OH: "#f2a600", CH: "#f47230", CS: "#6a4ce2", OP: "#ee7fac"}
DOSE_POS = [("none", 0), ("yaw_p15", 15), ("lidar_yaw_pos", 30), ("lidar_yaw_45", 45), ("yaw_p60", 60),
            ("yaw_p75", 75)]
DOSE_NEG = [("none", 0), ("lidar_yaw_neg", -30), ("yaw_m45", -45), ("yaw_m60", -60)]


def load_rows() -> pd.DataFrame:
    bc = (OUT / "bitcheck" / "bitcheck_result.txt").read_text()
    if "ALL OK: True" not in bc:
        raise SystemExit("bit-check failed: D42 / X3 rows may not be reused")
    d42 = pd.read_csv(D42_CSV, keep_default_na=False)
    d42 = d42[d42.arm.isin([F, OS]) & d42.seed.isin(SEEDS) & d42.cond.isin(COND14)]
    x3 = pd.concat([pd.read_csv(p, keep_default_na=False) for p in X3_CSVS], ignore_index=True)
    x3 = x3[x3.arm.isin([OH, OP]) & x3.seed.isin(SEEDS) & x3.cond.isin(COND14)]
    parts = [d42, x3]
    for name in ("eval_d42.csv", "eval_oor.csv", "eval_dose.csv"):
        p = RES / name
        if p.exists():
            parts.append(pd.read_csv(p, keep_default_na=False))
    df = pd.concat(parts, ignore_index=True)
    n0 = len(df)
    df = df.drop_duplicates(KEY, keep="first")
    df.attrs["n_dupes_dropped"] = n0 - len(df)
    df.attrs["source"] = {"d42_rows": int(len(d42)), "x3_rows": int(len(x3))}
    return df


def unit_matrix(df: pd.DataFrame) -> dict:
    U = {}
    g = df.groupby(["arm", "cond", "net", "seed"]).reached.agg(["mean", "size"]).reset_index()
    idx = [(n, sd) for n in NETS for sd in SEEDS]
    for (arm, cond), s in g.groupby(["arm", "cond"]):
        s = s.set_index(["net", "seed"])
        if not all(i in s.index for i in idx) or (s.loc[idx, "size"] < 4).any():
            continue
        U.setdefault(arm, {})[cond] = 100.0 * s.loc[idx, "mean"].to_numpy(float)
    for arm, d in U.items():
        if all(c in d for c in SHIFTS13):
            d["mean13"] = np.mean([d[c] for c in SHIFTS13], axis=0)
        if all(c in d for c in OOR6):
            d["oor6"] = np.mean([d[c] for c in OOR6], axis=0)
        if all(c in d for c in D42_YAW4):
            d["d42yaw4"] = np.mean([d[c] for c in D42_YAW4], axis=0)
    return U


def boot_index(rng) -> np.ndarray:
    nn, ns = len(NETS), len(SEEDS)
    nets = rng.integers(0, nn, size=(B_BOOT, nn))
    seeds = rng.integers(0, ns, size=(B_BOOT, nn, ns))
    return (nets[:, :, None] * ns + seeds).reshape(B_BOOT, nn * ns)


def perm_p(d: np.ndarray, rng) -> float:
    if np.all(np.abs(d) < 1e-12):
        return 1.0
    s = rng.choice([-1.0, 1.0], size=(N_PERM, len(d)))
    return float((np.sum(np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12) + 1) / (N_PERM + 1))


def contrast(a: np.ndarray, b: np.ndarray, BI: np.ndarray, rng, n_family: int = 1) -> dict:
    d = a - b
    bm = d[BI].mean(1)
    sd = float(d.std(ddof=1))
    n = len(d)
    z80 = stats.norm.ppf(0.8)
    return {"delta": float(d.mean()), "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "ci95": np.percentile(bm, [2.5, 97.5]).tolist(), "ci90": np.percentile(bm, [5, 95]).tolist(),
            "p_perm": perm_p(d, rng), "sd_d": sd, "n_units": n,
            "per_net": [float(d[i * len(SEEDS):(i + 1) * len(SEEDS)].mean()) for i in range(len(NETS))],
            "mde80": float((stats.norm.ppf(1 - 0.05 / 2) + z80) * sd / np.sqrt(n)),
            "mde80_holm": float((stats.norm.ppf(1 - 0.05 / (2 * n_family)) + z80) * sd / np.sqrt(n))}


def verdict(c: dict) -> str:
    lo, hi = c["ci95"]
    if c.get("p_holm", c["p_perm"]) < 0.05 and (lo > 0 or hi < 0):
        return "improves" if c["delta"] > 0 else "harms"
    l9, h9 = c["ci90"]
    if l9 > -MARGIN_EQ and h9 < MARGIN_EQ:
        return "equivalent"
    return "n.s."


def family(U, a, b, conds, BI, rng) -> dict:
    out = {}
    for c in conds:
        if c in U.get(a, {}) and c in U.get(b, {}):
            out[c] = contrast(U[a][c], U[b][c], BI, rng, n_family=len(conds))
    if out:
        ph = multipletests([out[c]["p_perm"] for c in out], method="holm")[1]
        for c, p in zip(out, ph):
            out[c]["p_holm"] = float(p)
            out[c]["verdict"] = verdict(out[c])
    return out


def has(U, *pairs) -> bool:
    return all(a in U and c in U[a] for a, c in pairs)


def main():
    rng = np.random.default_rng(20261212)
    df = load_rows()
    U = unit_matrix(df)
    BI = boot_index(rng)
    res = {"n_rows": int(len(df)), "n_dupes_dropped": int(df.attrs["n_dupes_dropped"]),
           "reused_rows": df.attrs["source"], "arms_complete": {a: sorted(U[a]) for a in U}}
    res["rates"] = {a: {c: float(U[a][c].mean()) for c in U[a]} for a in U}
    # ---- Family H: H1, H2 (Holm 2)
    fam = {}
    if has(U, (CH, "oor6"), (OH, "oor6")):
        fam["H1_CLHeur_minus_OLHeur_oor6"] = contrast(U[CH]["oor6"], U[OH]["oor6"], BI, rng, 2)
    if has(U, (CS, "oor6"), (OS, "oor6")):
        fam["H2_CLSNN_minus_OLSNN_oor6"] = contrast(U[CS]["oor6"], U[OS]["oor6"], BI, rng, 2)
    if fam:
        ph = multipletests([v["p_perm"] for v in fam.values()], method="holm")[1]
        for (k, v), p in zip(fam.items(), ph):
            v["p_holm"] = float(p)
            v["supported"] = bool(p < 0.05 and v["ci95"][0] > 0)
            v["verdict"] = verdict(v)
    res["family_H"] = fam
    # ---- H3 equivalence
    if has(U, (CS, "oor6"), (CH, "oor6")):
        h3 = contrast(U[CS]["oor6"], U[CH]["oor6"], BI, rng)
        h3["tost5"] = bool(h3["ci90"][0] > -MARGIN_EQ and h3["ci90"][1] < MARGIN_EQ)
        h3["different"] = bool(h3["p_perm"] < 0.05 and (h3["ci95"][0] > 0 or h3["ci95"][1] < 0))
        res["H3_CLSNN_minus_CLHeur_oor6"] = h3
    # ---- H4a non-inferiority on mean13, H4b none TOST vs Frozen
    h4 = {}
    for cl, ol in ((CH, OH), (CS, OS)):
        if has(U, (cl, "mean13"), (ol, "mean13")):
            c = contrast(U[cl]["mean13"], U[ol]["mean13"], BI, rng)
            c["noninferior_m3"] = bool(c["ci90"][0] > -MARGIN_NI)
            h4[f"H4a_{cl}_minus_{ol}_mean13"] = c
        if has(U, (cl, "none"), (F, "none")):
            c = contrast(U[cl]["none"], U[F]["none"], BI, rng)
            c["tost5"] = bool(c["ci90"][0] > -MARGIN_EQ and c["ci90"][1] < MARGIN_EQ)
            h4[f"H4b_{cl}_minus_Frozen_none"] = c
    res["H4"] = h4
    # ---- secondary per-condition families
    sec = {}
    allc = COND14 + OOR6
    for cl, ol in ((CH, OH), (CS, OS)):
        sec[f"{cl} - {ol}"] = family(U, cl, ol, allc, BI, rng)
        for agg in ("mean13", "oor6", "d42yaw4"):
            if has(U, (cl, agg), (ol, agg)):
                m = contrast(U[cl][agg], U[ol][agg], BI, rng)
                m["verdict"] = verdict(m)
                sec[f"{cl} - {ol}"][agg] = m
    for a in (CH, CS, OH, OS, OP):
        sec[f"{a} - Frozen"] = family(U, a, F, OOR6 + SHIFTS13, BI, rng)
        for agg in ("oor6", "mean13"):
            if has(U, (a, agg), (F, agg)):
                m = contrast(U[a][agg], U[F][agg], BI, rng)
                m["verdict"] = verdict(m)
                sec[f"{a} - Frozen"][agg] = m
    if has(U, (CS, "oor6"), (CH, "oor6")):
        sec[f"{CS} - {CH}"] = family(U, CS, CH, allc, BI, rng)
    for a in (CH, CS):
        if has(U, (a, "oor6"), (OP, "oor6")):
            m = contrast(U[a]["oor6"], U[OP]["oor6"], BI, rng)
            m["verdict"] = verdict(m)
            sec[f"{a} - Oracle-Paths oor6"] = m
    res["secondary"] = sec
    # ---- share of the open-loop -> oracle headroom closed by the loop (oor6)
    shares = {}
    for cl, ol in ((CH, OH), (CS, OS)):
        if has(U, (cl, "oor6"), (ol, "oor6"), (OP, "oor6")):
            num = U[cl]["oor6"] - U[ol]["oor6"]
            den = U[OP]["oor6"] - U[ol]["oor6"]
            bs = num[BI].mean(1) / den[BI].mean(1)
            shares[f"{cl} vs {ol}"] = {"share": float(num.mean() / den.mean()),
                                      "ci95": np.percentile(bs, [2.5, 97.5]).tolist(),
                                      "oracle_headroom_pts": float(den.mean())}
    res["headroom_share_oor6"] = shares
    # ---- diagnostics (exploratory)
    diag_cols = ["yaw_abs_err_post", "phi_mean_post", "phi_final", "t_comp", "osc_sign_per_s", "osc_rev_per_s",
                 "gate_duty", "gate_duty_post", "post_rate", "adapter_rate", "dpc_mean", "dpc_max", "sat_frac",
                 "pA_frac", "pB_frac", "e_mae"]
    diag = {}
    v3rows = df[df.arm.isin([CH, CS]) | df.cond.isin(OOR6 + DOSE)]
    for (arm, cond), s in v3rows.groupby(["arm", "cond"]):
        d = {}
        for k in diag_cols:
            if k in s.columns:
                x = pd.to_numeric(s[k], errors="coerce")
                if k == "t_comp":
                    ok = x >= 0
                    d["t_comp_frac_reached"] = float(ok.mean())
                    d["t_comp_median_s"] = float(x[ok].median()) if ok.any() else None
                else:
                    d[k] = float(x.mean()) if x.notna().any() else None
        diag.setdefault(arm, {})[cond] = d
    res["diagnostics"] = diag
    (RES / "results.json").write_text(json.dumps(res, indent=1))
    rows = []
    for a in U:
        for c in U[a]:
            if c in ("mean13", "oor6", "d42yaw4"):
                continue
            for i, (n, s) in enumerate([(n, s) for n in NETS for s in SEEDS]):
                rows.append({"arm": a, "cond": c, "net": n, "seed": s, "unit_success_pts": U[a][c][i]})
    pd.DataFrame(rows).to_csv(RES / "units.csv", index=False)
    write_md(res, U)
    figures(res, U)
    print((RES / "results.md").read_text(encoding="utf-8"))


def fmt(c):
    s = f"{c['delta']:+.1f} [{c['ci95'][0]:+.1f}, {c['ci95'][1]:+.1f}]"
    if "p_holm" in c:
        s += f", Holm p {c['p_holm']:.3g}"
    else:
        s += f", p {c['p_perm']:.3g}"
    if "verdict" in c:
        s += f" ({c['verdict']})"
    return s


def write_md(res, U):
    L = ["# V3 results (auto-generated by scripts/v3_analysis.py)", "",
         f"rows {res['n_rows']}, duplicates dropped {res['n_dupes_dropped']}, reused {res['reused_rows']}"]
    arms = [a for a in ARMS if a in U]
    L.append("\n## Success % (60 units x 4 eps = 240 eps per cell)\n")
    L.append("| condition | " + " | ".join(LABEL[a] for a in arms) + " |")
    L.append("|---|" + "---:|" * len(arms))
    for c in COND14 + ["mean13"] + OOR6 + ["oor6"] + DOSE:
        if not any(c in U[a] for a in arms):
            continue
        name = {"mean13": "**mean of 13 D42 shifts**", "oor6": "**mean of 6 out-of-range yaw**"}.get(c, c)
        L.append(f"| {name} | " + " | ".join(f"{U[a][c].mean():.1f}" if c in U[a] else "" for a in arms) + " |")
    L.append("\n## Family H (primary, Holm 2): closing the loop on the out-of-range yaw set\n")
    for k, v in res["family_H"].items():
        L.append(f"* {k}: {fmt(v)}; supported {v['supported']}; 90% CI [{v['ci90'][0]:+.1f}, {v['ci90'][1]:+.1f}]; "
                 f"per net {', '.join(f'{x:+.1f}' for x in v['per_net'])}; MDE80 {v['mde80']:.1f}")
    if "H3_CLSNN_minus_CLHeur_oor6" in res:
        v = res["H3_CLSNN_minus_CLHeur_oor6"]
        L.append(f"\n## H3: CL-SNN - CL-Heur on oor6\n\n* {fmt(v)}; 90% CI [{v['ci90'][0]:+.1f}, {v['ci90'][1]:+.1f}]"
                 f" -> TOST+-5 {v['tost5']}, different {v['different']}; per net "
                 f"{', '.join(f'{x:+.1f}' for x in v['per_net'])}")
    L.append("\n## H4: no harm\n")
    for k, v in res["H4"].items():
        tag = (f"non-inferior (-3) {v['noninferior_m3']}" if "noninferior_m3" in v else f"TOST+-5 {v['tost5']}")
        L.append(f"* {k}: {fmt(v)}; 90% CI [{v['ci90'][0]:+.1f}, {v['ci90'][1]:+.1f}] -> {tag}")
    L.append("\n## Headroom share (oor6): (CL - OL) / (Oracle-Paths - OL)\n")
    for k, v in res["headroom_share_oor6"].items():
        L.append(f"* {k}: {100 * v['share']:.0f} % [{100 * v['ci95'][0]:.0f}, {100 * v['ci95'][1]:.0f}] "
                 f"(oracle headroom {v['oracle_headroom_pts']:+.1f} pts)")
    L.append("\n## Secondary per-condition contrasts (Holm within each family)\n")
    for k, fam in res["secondary"].items():
        if "delta" in fam:
            L.append(f"* {k}: {fmt(fam)}")
            continue
        L.append(f"### {k}")
        L.append("| cond | delta [95% CI] | Holm p | verdict |")
        L.append("|---|---|---|---|")
        for c, v in fam.items():
            L.append(f"| {c} | {v['delta']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}] | "
                     f"{v.get('p_holm', v['p_perm']):.3g} | {v['verdict']} |")
    L.append("\n## Diagnostics (exploratory; episode means)\n")
    L.append("| arm | cond | |phi-true| post (deg) | t_comp reached / median s | osc sign /s | dir rev /s | "
             "gate duty post | post rate | adapter rate | dpc mean |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for arm, dd in res["diagnostics"].items():
        for c, d in dd.items():
            def g(k, f="{:.2f}"):
                return f.format(d[k]) if d.get(k) is not None else ""
            L.append(f"| {arm} | {c} | {g('yaw_abs_err_post', '{:.1f}')} | {g('t_comp_frac_reached')} / "
                     f"{g('t_comp_median_s', '{:.1f}')} | {g('osc_sign_per_s', '{:.3f}')} | "
                     f"{g('osc_rev_per_s', '{:.3f}')} | {g('gate_duty_post')} | {g('post_rate', '{:.4f}')} | "
                     f"{g('adapter_rate', '{:.4f}')} | {g('dpc_mean')} |")
    (RES / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def figures(res, U):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    BI = boot_index(np.random.default_rng(7))
    # 1. forest: primary contrasts + per-condition CL - OL
    items = []
    for k, v in res["family_H"].items():
        items.append((k.split("_")[0] + ": " + ("CL-Heur - OL-Heur" if "Heur" in k.split("_")[1] else
                                                 "CL-SNN - OL-SNN") + ", oor6", v, "#191919"))
    if "H3_CLSNN_minus_CLHeur_oor6" in res:
        items.append(("H3: CL-SNN - CL-Heur, oor6", res["H3_CLSNN_minus_CLHeur_oor6"], "#191919"))
    for k, v in res["H4"].items():
        nm = ("H4a: " if "H4a" in k else "H4b: ") + k.split("_", 1)[1].replace("_minus_", " - ").replace("_", ", ")
        items.append((nm, v, "#191919"))
    for cl, ol in ((CH, OH), (CS, OS)):
        fam = res["secondary"].get(f"{cl} - {ol}", {})
        for c in OOR6 + COND14:
            if c in fam:
                items.append((f"{cl} - OL: {c}", fam[c], COLORS[cl]))
    if items:
        fig, ax = plt.subplots(figsize=(7.4, 0.24 * len(items) + 1.2))
        for i, (nm, v, col) in enumerate(items):
            ax.plot(v["ci95"], [i, i], color=col, lw=1.4)
            ax.plot(v["ci90"], [i, i], color=col, lw=3.0, alpha=0.45)
            ax.plot(v["delta"], i, "o", color=col, ms=4.5, mec="white", mew=0.7)
        ax.axvline(0, color="#999999", lw=0.8)
        ax.axvspan(-MARGIN_EQ, MARGIN_EQ, color="#f0f0f0", zorder=0)
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([x[0] for x in items], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("difference in success (pts); thin 95 %, thick 90 % hierarchical CI; grey = +-5")
        ax.set_title("V3: closing the LiDAR-yaw loop (60 paired units per contrast)", fontsize=10)
        fig.tight_layout()
        fig.savefig(FIG / "fig_forest.png", dpi=150)
        plt.close(fig)
    # 2. dose-response
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw={"width_ratios": [6, 4]})
    for ax, grid, title in ((axs[0], DOSE_POS, "positive mount yaw"), (axs[1], DOSE_NEG, "negative mount yaw")):
        for a in ARMS:
            xs, ys, lo, hi = [], [], [], []
            for c, deg in grid:
                if a in U and c in U[a]:
                    m = U[a][c][BI].mean(1)
                    xs.append(deg)
                    ys.append(U[a][c].mean())
                    lo.append(np.percentile(m, 2.5))
                    hi.append(np.percentile(m, 97.5))
            if xs:
                o = np.argsort(xs)
                xs, ys, lo, hi = (np.asarray(v)[o] for v in (xs, ys, lo, hi))
                ax.fill_between(xs, lo, hi, color=COLORS[a], alpha=0.12, lw=0)
                ax.plot(xs, ys, "o-", color=COLORS[a], ms=4, lw=1.5, label=LABEL[a])
        ax.axvspan(-36, 36, color="#f4f4f4", zorder=0)
        ax.set_xlabel("LiDAR mount yaw (deg); shaded = within v2's trained range (+-36)")
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 100)
    axs[0].set_ylabel("success % (95 % CI)")
    axs[1].invert_xaxis()
    axs[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("V3 dose-response: success vs LiDAR mount yaw (seeds 63000-63019, 240 eps per point)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig_dose_response.png", dpi=150)
    plt.close(fig)
    # 3. diagnostics bars (yaw error / gating / firing) on the oor + D42 yaw conditions
    dg = res["diagnostics"]
    conds = [c for c in ["none", "steer_pos", "lidar_yaw_pos", "lidar_yaw_45"] + OOR6
             if any(c in dg.get(a, {}) for a in (OS, CS))]
    if conds:
        fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
        y = np.arange(len(conds))
        for j, (key, ttl) in enumerate((("yaw_abs_err_post", "|applied yaw - true yaw| after onset (deg)"),
                                        ("gate_duty_post", "integrator active, fraction of decisions"),
                                        ("rate", "spiking-estimator firing rate (spikes / neuron / step)"))):
            ax = axs[j]
            arms = [OH, CH, OS, CS] if key != "rate" else [OS, CS]
            off = np.linspace(-0.3, 0.3, len(arms) + (1 if key == "rate" else 0))
            for i, a in enumerate(arms):
                if key == "rate":
                    vals = [dg.get(a, {}).get(c, {}).get("adapter_rate") or 0.0 for c in conds]
                    ax.barh(y + off[i], vals, height=0.18, color=COLORS[a],
                            label=("OL adapter (raw scan)" if a == OS else "CL-SNN raw adapter (steer/lat/z)"))
                else:
                    vals = [dg.get(a, {}).get(c, {}).get(key) or 0.0 for c in conds]
                    ax.barh(y + off[i], vals, height=0.18, color=COLORS[a], label=LABEL[a])
            if key == "rate":
                vals = [dg.get(CS, {}).get(c, {}).get("post_rate") or 0.0 for c in conds]
                ax.barh(y + off[-1], vals, height=0.18, color="#b9a8f0", label="CL-SNN post-correction adapter")
            ax.set_title(ttl, fontsize=8)
            ax.legend(fontsize=6, frameon=False)
        axs[0].set_yticks(y)
        axs[0].set_yticklabels(conds, fontsize=7)
        axs[0].invert_yaxis()
        fig.suptitle("V3 diagnostics (exploratory; episode means)", fontsize=10)
        fig.tight_layout()
        fig.savefig(FIG / "fig_diagnostics.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
