"""V3.1 analysis (plan: archive/V3_1_gated_closed_loop/preregistration.json -> "statistics", "hypotheses").

  python scripts/v31_analysis.py   -> results/results.json, results/results.md, results/units.csv,
                                      figures/fig_forest.png, figures/fig_ablation.png, figures/fig_diagnostics.png

Unit = (net, seed), 60 per cell (3 nets x seeds 66100-66119, all rows fresh); unit success = mean of its 4 episodes
(pts); contrasts paired on units. 95 / 90 % CIs: hierarchical bootstrap (nets, then seeds within each resampled net;
10,000 reps, rng 20261213; one set of resamples shared by every contrast). p: two-sided sign-flip permutation on the 60
unit differences (20,000 flips). Arms: OL-SNN = ReS-RMA-v2, OL-Heur = Heuristic-Paths, V3 CL arms = CL-Heur / CL-SNN
(V3 locked choice), G arms = CL-Heur-G / CL-SNN-G (V3.1 choice.json).
  H1  CL-SNN-G - OL-SNN on oor6 > 0: supported = p < 0.05 AND 95 % CI lower bound > 0 (single primary test).
      Reported with the share of the V3 gain retained: (CL-SNN-G - OL-SNN) / (CL-SNN - OL-SNN), both on the fresh
      seeds (bootstrap ratio CI), and relative to V3's archived +19.2.
  H2  non-inferiority on the D42 mean of 13 shifts: G - OL parent, 90 % CI lower bound > -3, for BOTH G arms
      (H2 holds only if both pass; intersection-union, no multiplicity adjustment).
  H3  none: G - Frozen, TOST +-3 (90 % CI inside +-3), both G arms; MDE80 and the smallest symmetric margin the 90 % CI
      supports are reported (pre-registered as expected to be underpowered).
  H4  CL-SNN-G - CL-Heur-G on oor6: TOST +-5.
  Secondary (Holm within each family over the 20 conditions): G - OL parent, G - V3 CL arm, G - Frozen; H1b CL-Heur-G -
  OL-Heur on oor6; G - V3 CL on oor6 / mean13 / none; ablation (CL-SNN, CL-SNN-G-leak, CL-SNN-G-dc, CL-SNN-G vs
  OL-SNN and vs CL-SNN on oor6, mean13, none, steer2). Exploratory diagnostics: Pathway-A duty on none, applied yaw on
  steer conditions, overshoot, clip rate, time-to-compensate, adapter firing after compensation, gate duty.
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
from v31_runner import COND14, EVAL_SEEDS, NETS, OOR6, OUT, SHIFTS13  # noqa: E402

RES = Path(os.environ.get("V31_RES_DIR", str(OUT / "results")))
FIG = Path(os.environ.get("V31_FIG_DIR", str(OUT / "figures")))
SEEDS = list(range(EVAL_SEEDS[0], EVAL_SEEDS[1] + 1))
V3_H2_GAIN = 19.2          # V3 archived CL-SNN - OL-SNN on oor6 (seeds 63000-63019)
EQ_NONE, EQ_H4, NI = 3.0, 5.0, 3.0
B_BOOT, N_PERM = 10000, 20000
KEY = ["arm", "cond", "net", "seed", "ep"]
F, OS, OH, CH, CS, OP = "Frozen", "ReS-RMA-v2", "Heuristic-Paths", "CL-Heur", "CL-SNN", "Oracle-Paths"
GH, GS, AL, AD = "CL-Heur-G", "CL-SNN-G", "CL-SNN-G-leak", "CL-SNN-G-dc"
ARMS = [F, OS, OH, CH, CS, GH, GS, AL, AD, OP]
LABEL = {F: "Frozen", OS: "OL-SNN", OH: "OL-Heur", CH: "CL-Heur (V3)", CS: "CL-SNN (V3)", GH: "CL-Heur-G",
         GS: "CL-SNN-G", AL: "CL-SNN +leak", AD: "CL-SNN +deconf", OP: "Oracle-Paths"}
COLORS = {F: "#666666", OS: "#257de0", OH: "#f2a600", CH: "#f47230", CS: "#6a4ce2", GH: "#b8420f", GS: "#2a1a7a",
          AL: "#9b8bea", AD: "#c3b8f5", OP: "#ee7fac"}
STEER2 = ["steer_pos", "steer_neg"]
AGG = {"mean13": SHIFTS13, "oor6": OOR6, "steer2": STEER2}


def load_rows() -> pd.DataFrame:
    parts = [pd.read_csv(RES / n, keep_default_na=False) for n in ("eval_d42.csv", "eval_oor.csv") if (RES / n).exists()]
    df = pd.concat(parts, ignore_index=True)
    df = df[df.seed.isin(SEEDS)]
    n0 = len(df)
    df = df.drop_duplicates(KEY, keep="first")
    df.attrs["n_dupes_dropped"] = n0 - len(df)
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
        for k, cs in AGG.items():
            if all(c in d for c in cs):
                d[k] = np.mean([d[c] for c in cs], axis=0)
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


def contrast(a, b, BI, rng, n_family: int = 1) -> dict:
    d = a - b
    bm = d[BI].mean(1)
    sd = float(d.std(ddof=1))
    n = len(d)
    z80 = stats.norm.ppf(0.8)
    lo90, hi90 = np.percentile(bm, [5, 95]).tolist()
    return {"delta": float(d.mean()), "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "ci95": np.percentile(bm, [2.5, 97.5]).tolist(), "ci90": [lo90, hi90], "p_perm": perm_p(d, rng),
            "sd_d": sd, "n_units": n, "per_net": [float(d[i * len(SEEDS):(i + 1) * len(SEEDS)].mean()) for i in range(len(NETS))],
            "mde80": float((stats.norm.ppf(0.975) + z80) * sd / np.sqrt(n)),
            "mde80_holm": float((stats.norm.ppf(1 - 0.05 / (2 * n_family)) + z80) * sd / np.sqrt(n)),
            "eq_margin_supported": float(max(abs(lo90), abs(hi90)))}


def verdict(c: dict, eq: float = 5.0) -> str:
    lo, hi = c["ci95"]
    if c.get("p_holm", c["p_perm"]) < 0.05 and (lo > 0 or hi < 0):
        return "improves" if c["delta"] > 0 else "harms"
    l9, h9 = c["ci90"]
    if l9 > -eq and h9 < eq:
        return f"equivalent+-{eq:g}"
    return "n.s."


def family(U, a, b, conds, BI, rng) -> dict:
    out = {c: contrast(U[a][c], U[b][c], BI, rng, len(conds)) for c in conds if c in U.get(a, {}) and c in U.get(b, {})}
    if out:
        ph = multipletests([out[c]["p_perm"] for c in out], method="holm")[1]
        for c, p in zip(out, ph):
            out[c]["p_holm"] = float(p)
            out[c]["verdict"] = verdict(out[c])
    for k in AGG:
        if k in U.get(a, {}) and k in U.get(b, {}):
            m = contrast(U[a][k], U[b][k], BI, rng)
            m["verdict"] = verdict(m)
            out[k] = m
    return out


def has(U, *pairs) -> bool:
    return all(a in U and c in U[a] for a, c in pairs)


def ratio_ci(num, den, BI):
    bs = num[BI].mean(1) / den[BI].mean(1)
    return float(num.mean() / den.mean()), np.percentile(bs, [2.5, 97.5]).tolist()


def diagnostics(df: pd.DataFrame) -> dict:
    num = ["pA_frac", "phi_abs_mean", "phi_abs_mean_post", "phi_absmax", "phi_final", "overshoot", "clip_any",
           "sat_frac", "t_comp", "gate_duty", "gate_duty_post", "ev_blocked_frac", "post_rate", "adapter_rate",
           "post_rate_comp", "ad_rate_comp", "yaw_abs_err_post", "osc_rev_per_s"]
    out = {}
    for (arm, cond), s in df.groupby(["arm", "cond"]):
        d = {"n": int(len(s))}
        for k in num:
            if k not in s.columns:
                continue
            x = pd.to_numeric(s[k], errors="coerce")
            if k == "t_comp":
                ok = x >= 0
                d["t_comp_frac_reached"] = float(ok.mean())
                d["t_comp_median_s"] = float(x[ok].median()) if ok.any() else None
            elif k == "phi_final":
                d["phi_final_abs_gt10"] = float((x.abs() > 10).mean())
            elif k == "overshoot":
                d["overshoot_mean"] = float(x.mean()) if x.notna().any() else None
                d["overshoot_gt10"] = float((x > 10).mean()) if x.notna().any() else None
            else:
                d[k] = float(x.mean()) if x.notna().any() else None
        out.setdefault(arm, {})[cond] = d
    return out


def main():
    rng = np.random.default_rng(20261213)
    df = load_rows()
    U = unit_matrix(df)
    BI = boot_index(rng)
    res = {"n_rows": int(len(df)), "n_dupes_dropped": int(df.attrs["n_dupes_dropped"]),
           "arms_complete": {a: sorted(U[a]) for a in U}, "rates": {a: {c: float(U[a][c].mean()) for c in U[a]} for a in U}}
    H = {}
    if has(U, (GS, "oor6"), (OS, "oor6")):
        h1 = contrast(U[GS]["oor6"], U[OS]["oor6"], BI, rng)
        h1["supported"] = bool(h1["p_perm"] < 0.05 and h1["ci95"][0] > 0)
        if has(U, (CS, "oor6")):
            s, ci = ratio_ci(U[GS]["oor6"] - U[OS]["oor6"], U[CS]["oor6"] - U[OS]["oor6"], BI)
            h1["share_of_v3_gain_fresh"] = {"share": s, "ci95": ci,
                                           "v3_gain_fresh": float((U[CS]["oor6"] - U[OS]["oor6"]).mean())}
        h1["share_of_v3_archived_gain"] = {"share": h1["delta"] / V3_H2_GAIN,
                                          "ci95": [h1["ci95"][0] / V3_H2_GAIN, h1["ci95"][1] / V3_H2_GAIN]}
        H["H1_CLSNNG_minus_OLSNN_oor6"] = h1
    for g, o in ((GH, OH), (GS, OS)):
        if has(U, (g, "mean13"), (o, "mean13")):
            c = contrast(U[g]["mean13"], U[o]["mean13"], BI, rng)
            c["noninferior_m3"] = bool(c["ci90"][0] > -NI)
            H[f"H2_{g}_minus_{o}_mean13"] = c
    H["H2_both_noninferior"] = bool(all(H.get(f"H2_{g}_minus_{o}_mean13", {}).get("noninferior_m3", False)
                                        for g, o in ((GH, OH), (GS, OS))))
    for g in (GH, GS):
        if has(U, (g, "none"), (F, "none")):
            c = contrast(U[g]["none"], U[F]["none"], BI, rng)
            c["tost3"] = bool(c["ci90"][0] > -EQ_NONE and c["ci90"][1] < EQ_NONE)
            c["underpowered_for_tost3"] = bool(c["mde80"] > EQ_NONE)
            H[f"H3_{g}_minus_Frozen_none"] = c
    if has(U, (GS, "oor6"), (GH, "oor6")):
        c = contrast(U[GS]["oor6"], U[GH]["oor6"], BI, rng)
        c["tost5"] = bool(c["ci90"][0] > -EQ_H4 and c["ci90"][1] < EQ_H4)
        c["different"] = bool(c["p_perm"] < 0.05 and (c["ci95"][0] > 0 or c["ci95"][1] < 0))
        H["H4_CLSNNG_minus_CLHeurG_oor6"] = c
    if has(U, (GH, "oor6"), (OH, "oor6")):
        c = contrast(U[GH]["oor6"], U[OH]["oor6"], BI, rng)
        c["supported"] = bool(c["p_perm"] < 0.05 and c["ci95"][0] > 0)
        if has(U, (CH, "oor6")):
            s, ci = ratio_ci(U[GH]["oor6"] - U[OH]["oor6"], U[CH]["oor6"] - U[OH]["oor6"], BI)
            c["share_of_v3_gain_fresh"] = {"share": s, "ci95": ci}
        H["H1b_CLHeurG_minus_OLHeur_oor6"] = c
    res["hypotheses"] = H
    # replication of V3 on fresh seeds (secondary)
    rep = {}
    for cl, ol in ((CH, OH), (CS, OS)):
        for k in ("oor6", "mean13"):
            if has(U, (cl, k), (ol, k)):
                rep[f"{cl} - {ol} {k}"] = contrast(U[cl][k], U[ol][k], BI, rng)
        if has(U, (cl, "none"), (F, "none")):
            rep[f"{cl} - Frozen none"] = contrast(U[cl]["none"], U[F]["none"], BI, rng)
    res["v3_replication_fresh_seeds"] = rep
    allc = COND14 + OOR6
    sec = {}
    for g, o in ((GH, OH), (GS, OS), (GH, CH), (GS, CS), (GH, F), (GS, F), (CH, OH), (CS, OS)):
        if g in U and o in U:
            sec[f"{g} - {o}"] = family(U, g, o, allc, BI, rng)
    res["secondary"] = sec
    abl = {}
    for a in (CS, AL, AD, GS):
        for ref in (OS, CS):
            if a == ref or a not in U or ref not in U:
                continue
            for k in ("oor6", "mean13", "none", "steer2"):
                if has(U, (a, k), (ref, k)):
                    c = contrast(U[a][k], U[ref][k], BI, rng)
                    c["verdict"] = verdict(c)
                    abl[f"{a} - {ref} {k}"] = c
    res["ablation"] = abl
    shares = {}
    for g, o in ((GH, OH), (GS, OS), (CH, OH), (CS, OS)):
        if has(U, (g, "oor6"), (o, "oor6"), (OP, "oor6")):
            s, ci = ratio_ci(U[g]["oor6"] - U[o]["oor6"], U[OP]["oor6"] - U[o]["oor6"], BI)
            shares[f"{g} vs {o}"] = {"share": s, "ci95": ci, "oracle_headroom_pts": float((U[OP]["oor6"] - U[o]["oor6"]).mean())}
    res["headroom_share_oor6"] = shares
    res["diagnostics"] = diagnostics(df)
    (RES / "results.json").write_text(json.dumps(res, indent=1))
    rows = [{"arm": a, "cond": c, "net": n, "seed": s, "unit_success_pts": U[a][c][i]}
            for a in U for c in U[a] if c not in AGG for i, (n, s) in enumerate([(n, s) for n in NETS for s in SEEDS])]
    pd.DataFrame(rows).to_csv(RES / "units.csv", index=False)
    write_md(res, U)
    figures(res, U)
    print((RES / "results.md").read_text(encoding="utf-8"))


def f1(c):
    return f"{c['delta']:+.1f} [{c['ci95'][0]:+.1f}, {c['ci95'][1]:+.1f}]"


def f9(c):
    return f"[{c['ci90'][0]:+.1f}, {c['ci90'][1]:+.1f}]"


def write_md(res, U):
    L = ["# V3.1 results (auto-generated by scripts/v31_analysis.py)", "",
         f"rows {res['n_rows']} (all fresh, seeds {SEEDS[0]}-{SEEDS[-1]}), duplicates dropped {res['n_dupes_dropped']}"]
    arms = [a for a in ARMS if a in U]
    L.append("\n## Success % (60 units x 4 eps = 240 eps per cell)\n")
    L.append("| condition | " + " | ".join(LABEL[a] for a in arms) + " |")
    L.append("|---|" + "---:|" * len(arms))
    for c in COND14 + ["mean13", "steer2"] + OOR6 + ["oor6"]:
        if not any(c in U[a] for a in arms):
            continue
        nm = {"mean13": "**mean of 13 D42 shifts**", "oor6": "**oor6 mean**", "steer2": "*steer_pos/neg mean*"}.get(c, c)
        L.append(f"| {nm} | " + " | ".join(f"{U[a][c].mean():.1f}" if c in U[a] else "" for a in arms) + " |")
    H = res["hypotheses"]
    L.append("\n## Pre-registered hypotheses\n")
    L.append("| | contrast | delta | 95 % CI | 90 % CI | p | verdict |")
    L.append("|---|---|---|---|---|---|---|")
    for k, v in H.items():
        if not isinstance(v, dict):
            continue
        if k.startswith("H1"):
            vd = "supported" if v["supported"] else "not supported"
        elif k.startswith("H2"):
            vd = "non-inferior (-3)" if v["noninferior_m3"] else "NOT non-inferior (-3)"
        elif k.startswith("H3"):
            vd = ("equivalent +-3" if v["tost3"] else "not shown equivalent +-3") + \
                 f"; MDE80 {v['mde80']:.1f}; CI supports +-{v['eq_margin_supported']:.1f}"
        else:
            vd = ("equivalent +-5" if v["tost5"] else "not shown equivalent +-5") + ("; different" if v["different"] else "")
        L.append(f"| {k.split('_')[0]} | {k.split('_', 1)[1]} | {v['delta']:+.1f} | [{v['ci95'][0]:+.1f}, "
                 f"{v['ci95'][1]:+.1f}] | {f9(v)} | {v['p_perm']:.3g} | {vd} |")
    L.append(f"\nH2 (both G arms non-inferior): **{H.get('H2_both_noninferior')}**")
    h1 = H.get("H1_CLSNNG_minus_OLSNN_oor6")
    if h1:
        s = h1.get("share_of_v3_gain_fresh")
        if s:
            L.append(f"\nH1 share of the V3 CL-SNN gain retained (fresh seeds; V3 gain here {s['v3_gain_fresh']:+.1f}): "
                     f"{100 * s['share']:.0f} % [{100 * s['ci95'][0]:.0f}, {100 * s['ci95'][1]:.0f}]")
        a = h1["share_of_v3_archived_gain"]
        L.append(f"H1 relative to V3's archived +19.2: {100 * a['share']:.0f} % [{100 * a['ci95'][0]:.0f}, {100 * a['ci95'][1]:.0f}]")
    L.append("\n## V3 replication on the fresh seeds (secondary)\n")
    for k, v in res["v3_replication_fresh_seeds"].items():
        L.append(f"* {k}: {f1(v)}, 90 % {f9(v)}, p {v['p_perm']:.3g}")
    L.append("\n## Gate ablation (CL-SNN family; 'vs OL-SNN' and 'vs CL-SNN (V3)')\n")
    L.append("| arm | ref | oor6 | mean13 | none | steer2 |")
    L.append("|---|---|---|---|---|---|")
    for a in (CS, AL, AD, GS):
        for ref in (OS, CS):
            cells = [res["ablation"].get(f"{a} - {ref} {k}") for k in ("oor6", "mean13", "none", "steer2")]
            if any(cells):
                L.append(f"| {LABEL[a]} | {LABEL[ref]} | " + " | ".join(f1(c) if c else "" for c in cells) + " |")
    L.append("\n## Headroom share (oor6): (arm - OL) / (Oracle-Paths - OL)\n")
    for k, v in res["headroom_share_oor6"].items():
        L.append(f"* {k}: {100 * v['share']:.0f} % [{100 * v['ci95'][0]:.0f}, {100 * v['ci95'][1]:.0f}]")
    L.append("\n## Secondary per-condition contrasts (Holm within each family of 20)\n")
    for k, fam in res["secondary"].items():
        L.append(f"### {k}")
        L.append("| cond | delta [95% CI] | Holm p | verdict |")
        L.append("|---|---|---|---|")
        for c, v in fam.items():
            L.append(f"| {c} | {f1(v)} | {v.get('p_holm', v['p_perm']):.3g} | {v['verdict']} |")
    dg = res["diagnostics"]
    L.append("\n## Diagnostics (exploratory; episode means)\n")
    L.append("| arm | cond | pA duty | mean abs(phi) post | abs(phi_final)>10 | overshoot mean / >10 | clip rate | "
             "t_comp reached / median s | gate duty post | ev blocked | post rate (after comp) | OL adapter rate (after comp) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        for c in ["none", "steer_pos", "steer_neg"] + OOR6:
            d = dg.get(arm, {}).get(c)
            if not d:
                continue

            def g(k, f="{:.2f}"):
                return f.format(d[k]) if d.get(k) is not None else ""
            L.append(f"| {arm} | {c} | {g('pA_frac')} | {g('phi_abs_mean_post', '{:.1f}')} | {g('phi_final_abs_gt10')} | "
                     f"{g('overshoot_mean', '{:.1f}')} / {g('overshoot_gt10')} | {g('clip_any')} | "
                     f"{g('t_comp_frac_reached')} / {g('t_comp_median_s', '{:.1f}')} | {g('gate_duty_post')} | "
                     f"{g('ev_blocked_frac')} | {g('post_rate', '{:.3f}')} ({g('post_rate_comp', '{:.3f}')}) | "
                     f"{g('adapter_rate', '{:.3f}')} ({g('ad_rate_comp', '{:.3f}')}) |")
    (RES / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def figures(res, U):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    # 1. forest: hypotheses + per-condition G - OL
    items = []
    names = {"H1": "H1: CL-SNN-G - OL-SNN, oor6", "H1b": "H1b: CL-Heur-G - OL-Heur, oor6",
             "H4": "H4: CL-SNN-G - CL-Heur-G, oor6"}
    for k, v in res["hypotheses"].items():
        if not isinstance(v, dict):
            continue
        tag = k.split("_")[0]
        nm = names.get(tag, tag + ": " + k.split("_", 1)[1].replace("_minus_", " - ").replace("_", ", "))
        items.append((nm, v, "#191919"))
    for g, o in ((GH, OH), (GS, OS)):
        fam = res["secondary"].get(f"{g} - {o}", {})
        for c in OOR6 + COND14:
            if c in fam:
                items.append((f"{LABEL[g]} - {LABEL[o]}: {c}", fam[c], COLORS[g]))
    if items:
        fig, ax = plt.subplots(figsize=(7.6, 0.23 * len(items) + 1.3))
        for i, (nm, v, col) in enumerate(items):
            ax.plot(v["ci95"], [i, i], color=col, lw=1.4)
            ax.plot(v["ci90"], [i, i], color=col, lw=3.0, alpha=0.45)
            ax.plot(v["delta"], i, "o", color=col, ms=4.5, mec="white", mew=0.7)
        ax.axvline(0, color="#999999", lw=0.8)
        ax.axvline(-NI, color="#cc3333", lw=0.7, ls=":")
        ax.axvspan(-EQ_NONE, EQ_NONE, color="#f0f0f0", zorder=0)
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([x[0] for x in items], fontsize=6.5)
        ax.invert_yaxis()
        ax.set_xlabel("difference in success (pts); thin 95 %, thick 90 % hierarchical CI; grey +-3; red dotted = NI margin -3")
        ax.set_title("V3.1: gated closed loop (60 paired units per contrast, fresh seeds)", fontsize=10)
        fig.tight_layout()
        fig.savefig(FIG / "fig_forest.png", dpi=150)
        plt.close(fig)
    # 2. gate ablation bars
    arms = [a for a in (OS, CS, AL, AD, GS, OH, CH, GH) if a in U]
    ks = [("oor6", "oor6 (out-of-range yaw)"), ("mean13", "D42 mean of 13 shifts"), ("none", "none"),
          ("steer2", "steer_pos / steer_neg")]
    BIb = boot_index(np.random.default_rng(7))[:2000]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (k, ttl) in zip(axs, ks):
        x = np.arange(len(arms))
        m = [U[a][k].mean() if k in U[a] else np.nan for a in arms]
        lo = [np.percentile(U[a][k][BIb].mean(1), 2.5) if k in U[a] else np.nan for a in arms]
        hi = [np.percentile(U[a][k][BIb].mean(1), 97.5) if k in U[a] else np.nan for a in arms]
        ax.bar(x, m, color=[COLORS[a] for a in arms], width=0.75)
        ax.errorbar(x, m, yerr=[np.array(m) - np.array(lo), np.array(hi) - np.array(m)], fmt="none", ecolor="#191919",
                    lw=0.8, capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL[a] for a in arms], rotation=60, ha="right", fontsize=7)
        lo_y = np.nanmin(lo) - 8
        ax.set_ylim(max(0, lo_y), min(100, np.nanmax(hi) + 4))
        ax.set_title(ttl, fontsize=9)
    axs[0].set_ylabel("success % (95 % CI)")
    fig.suptitle("V3.1 gate ablation (CL-SNN family left, heuristic family right; 240 eps per bar, 960-3120 per mean)",
                 fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ablation.png", dpi=150)
    plt.close(fig)
    # 3. diagnostics: applied yaw on none/steer, Pathway-A duty, overshoot / clip on oor6
    dg = res["diagnostics"]
    arms = [a for a in (OH, CH, GH, OS, CS, AL, AD, GS) if a in dg]
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
    specs = [("pA_frac", ["none"], "Pathway-A duty on none (fraction of decisions)"),
             ("phi_final_abs_gt10", ["none", "steer_pos", "steer_neg"], "episodes with |final applied yaw| > 10 deg\n(none + steer)"),
             ("overshoot_gt10", OOR6[:4] + ["yaw_flip_45"], "overshoot > 10 deg (oor step conditions)"),
             ("clip_any", OOR6, "episodes reaching the psi_max clip (oor6)")]
    for ax, (k, conds, ttl) in zip(axs, specs):
        vals = [np.nanmean([dg[a].get(c, {}).get(k) if dg[a].get(c, {}).get(k) is not None else np.nan for c in conds])
                for a in arms]
        ax.bar(range(len(arms)), vals, color=[COLORS[a] for a in arms])
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([LABEL[a] for a in arms], rotation=60, ha="right", fontsize=7)
        ax.set_title(ttl, fontsize=8)
    fig.suptitle("V3.1 diagnostics (exploratory; episode means)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig_diagnostics.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
