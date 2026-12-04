"""L-C3 pre-registered analysis (archive/LC3_speed_tracking/preregistration.json).

  fullstack : results/episodes.jsonl (5 arms x 3 nets x 1000 env seeds 93000+1000k+i) -> analysis_fullstack.{json,md}
              units = (net, block of 25 consecutive seeds) = 120 per arm, paired by env seed (L-C / L-C2 protocol)
  walk      : results/walk/walk_heldout_b.json (l9b_walktest) -> analysis_walk.{json,md} (descriptive)
Run: .venv/bin/python scripts/lc3_analysis.py fullstack|walk [episodes.jsonl]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "src"))
from lc_analysis import noninf_p, tost_p  # noqa: E402,F401  (L-C helpers, read-only)
from lc3_core import ARM3_LABEL, ARMS3, D3  # noqa: E402

BASE, NPER, BLOCK = 93000, 1000, 25
NB = 10000
SUCCESS_MARGIN = 5.0          # pts, as L-C H1 / L-C2 P1
SPEED_MARGIN = 0.02           # m/s, speed TOST (manipulation checks)
OUTCOMES5 = ("reached", "coll_dynamic", "coll_static", "fall_only", "timeout")


def rng():
    return np.random.default_rng(0)


def boot_ci(x, R=None):
    R = R or rng()
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    idx = R.integers(0, len(x), size=(NB, len(x)))
    return [float(v) for v in np.percentile(x[idx].mean(1), [2.5, 97.5])]


def boot_ratio_ci(a, b, R=None):
    R = R or rng()
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = R.integers(0, len(a), size=(NB, len(a)))
    return [float(v) for v in np.percentile(a[idx].mean(1) / b[idx].mean(1), [2.5, 97.5])]


def outcome5(r) -> str:
    """Mutually exclusive 5-way split (a collision on the same tick as a fall counts as the collision)."""
    if r["reached"]:
        return "reached"
    if r["collision"]:
        return "coll_dynamic" if r["kind"] == "dynamic" else "coll_static"
    if r["fell"]:
        return "fall_only"
    return "timeout"


def load_rows(path=None, base=BASE):
    rows = [json.loads(l) for l in open(path or os.path.join(D3, "results", "episodes.jsonl"))]
    for r in rows:
        r["unit"] = (r["net"], (r["seed"] - base - 1000 * r["net"]) // BLOCK)
    return rows


def unit_table(rows, arms=ARMS3):
    out = {a: {} for a in arms}
    by = {}
    for r in rows:
        by.setdefault((r["arm"], r["unit"]), []).append(r)
    for (a, u), R in by.items():
        if a not in out:
            continue
        f = lambda k: np.array([x[k] for x in R], float)
        path, tt = f("path_m").sum(), f("t").sum()
        nav = (f("nav_nj_sram") * f("decisions")).sum() / 1e3
        walk = (f("walk_nj_regs") * f("ticks")).sum() / 1e3
        o5 = [outcome5(x) for x in R]
        m = {"n": len(R), "success": f("reached").mean() * 100, "collision": f("collision").mean() * 100,
             "coll_static": np.mean([x["kind"] == "static" for x in R]) * 100,
             "coll_dynamic": np.mean([x["kind"] == "dynamic" for x in R]) * 100,
             "fall": f("fell").mean() * 100, "timeout": f("timeout").mean() * 100,
             "speed": path / tt, "hazard_dyn_100s": 100.0 * sum(x["kind"] == "dynamic" for x in R) / tt,
             "hazard_dyn_100m": 100.0 * sum(x["kind"] == "dynamic" for x in R) / path,
             "track_xy": f("track_xy").mean(), "track_wz": f("track_wz").mean(),
             "track_xy_settled": np.nanmean(f("track_xy_settled")), "track_wz_settled": np.nanmean(f("track_wz_settled")),
             "nav_nj_dec": (f("nav_nj_sram") * f("decisions")).sum() / f("decisions").sum(),
             "walk_nj_step": (f("walk_nj_regs") * f("ticks")).sum() / f("ticks").sum(),
             "uJ_per_m": (nav + walk) / path, "uJ_per_m_nav": nav / path, "uJ_per_m_walk": walk / path}
        for k in OUTCOMES5:
            m[f"o5_{k}"] = 100.0 * o5.count(k) / len(R)
        succ = [x for x in R if x["reached"]]
        m["time_to_goal"] = float(np.mean([x["t"] for x in succ])) if succ else np.nan
        m["path_succ"] = float(np.mean([x["path_m"] for x in succ])) if succ else np.nan
        out[a][u] = m
    return out


def summarize(d, xa, xb, margin=None, kind="diff"):
    res = {"n_units": int(len(d)), "mean_a": float(np.mean(xa)), "mean_b": float(np.mean(xb)),
           "delta": float(d.mean()), "ci95": boot_ci(d)}
    if np.allclose(d, 0):
        res.update(p_t=1.0, p_wilcoxon=1.0)
    else:
        res["p_t"] = float(stats.ttest_1samp(d, 0).pvalue)
        res["p_wilcoxon"] = float(stats.wilcoxon(d).pvalue)
    if kind == "tost":
        res["margin"] = margin; res["p_tost"] = tost_p(d, margin)
        se = d.std(ddof=1) / np.sqrt(len(d)); tq = stats.t.ppf(0.95, len(d) - 1)
        res["ci90"] = [float(d.mean() - tq * se), float(d.mean() + tq * se)]
    return res


def contrast(UT, a, b, key, margin=None, kind="diff"):
    us = sorted(set(UT[a]) & set(UT[b]))
    xa = np.array([UT[a][u][key] for u in us]); xb = np.array([UT[b][u][key] for u in us])
    ok = ~(np.isnan(xa) | np.isnan(xb))
    return summarize(xa[ok] - xb[ok], xa[ok], xb[ok], margin, kind)


def both_success(rows, a, b, key):
    ix = {(r["arm"], r["net"], r["seed"]): r for r in rows}
    per = {}
    for r in rows:
        if r["arm"] != a:
            continue
        o = ix.get((b, r["net"], r["seed"]))
        if o and r["reached"] and o["reached"]:
            per.setdefault(r["unit"], []).append((r[key], o[key]))
    us = sorted(per)
    xa = np.array([np.mean([p[0] for p in per[u]]) for u in us]); xb = np.array([np.mean([p[1] for p in per[u]]) for u in us])
    res = summarize(xa - xb, xa, xb)
    res["n_episodes_both_success"] = sum(len(per[u]) for u in us)
    return res


def reproduction_ratio(UT, us):
    """R = (g - b) / (c - b) on success, bootstrap over units."""
    g = np.array([UT["g_tslow"][u]["success"] for u in us]); b = np.array([UT["b_teacher"][u]["success"] for u in us])
    c = np.array([UT["c_snn"][u]["success"] for u in us])
    idx = rng().integers(0, len(us), size=(NB, len(us)))
    rb = (g[idx].mean(1) - b[idx].mean(1)) / (c[idx].mean(1) - b[idx].mean(1))
    return {"est": float((g.mean() - b.mean()) / (c.mean() - b.mean())),
            "ci95": [float(v) for v in np.percentile(rb, [2.5, 97.5])]}


def gap_closure(UT, us, new="n_lc3"):
    n = np.array([UT[new][u]["success"] for u in us]); c = np.array([UT["c_snn"][u]["success"] for u in us])
    b = np.array([UT["b_teacher"][u]["success"] for u in us])
    idx = rng().integers(0, len(us), size=(NB, len(us)))
    gb = (n[idx].mean(1) - c[idx].mean(1)) / (b[idx].mean(1) - c[idx].mean(1))
    return {"est": float((n.mean() - c.mean()) / (b.mean() - c.mean())),
            "ci95": [float(v) for v in np.percentile(gb, [2.5, 97.5])]}


def p3_reading(P3, R):
    """Pre-registered interpretation of the speed-matched-teacher contrast."""
    if not P3["supported"]:
        return "slowing the teacher does not reproduce the gap (exposure alone not supported)"
    lo, hi = R["ci95"]
    if lo <= 1.0 <= hi:
        return "slowing the teacher reproduces the gap (consistent with 'just speed')"
    if hi < 1.0:
        return "slowing the teacher reproduces part of the gap"
    return "slowing the teacher costs more than the gap"


def fullstack(path=None):
    rows = load_rows(path)
    n_exp = len(ARMS3) * 3 * NPER
    keys = {(r["arm"], r["net"], r["seed"]) for r in rows}
    assert len(rows) == n_exp and len(keys) == n_exp, (len(rows), len(keys), n_exp)
    UT = unit_table(rows)
    us = sorted(UT["b_teacher"])
    A = {"n_episodes": len(rows), "n_units_per_arm": len(us)}
    desc = {}
    for a in ARMS3:
        desc[a] = {}
        for k in next(iter(UT[a].values())):
            if k == "n":
                continue
            x = np.array([UT[a][u][k] for u in us], float)
            desc[a][k] = {"mean": float(np.nanmean(x)), "ci95": boot_ci(x)}
    A["descriptive"] = desc
    A["pooled"] = {}
    for a in ARMS3:
        R = [r for r in rows if r["arm"] == a]
        tt, pp = sum(r["t"] for r in R), sum(r["path_m"] for r in R)
        A["pooled"][a] = {"speed": pp / tt, "hazard_dyn_100s": 100.0 * sum(r["kind"] == "dynamic" for r in R) / tt,
                          "hazard_dyn_100m": 100.0 * sum(r["kind"] == "dynamic" for r in R) / pp,
                          "outcome5_counts": {k: sum(outcome5(r) == k for r in R) for k in OUTCOMES5}}
    A["per_net_success"] = {a: {n: float(np.mean([r["reached"] for r in rows if r["arm"] == a and r["net"] == n]) * 100)
                                for n in range(3)} for a in ARMS3}
    A["per_net_speed"] = {a: {n: float(sum(r["path_m"] for r in rows if r["arm"] == a and r["net"] == n)
                                       / sum(r["t"] for r in rows if r["arm"] == a and r["net"] == n)) for n in range(3)}
                          for a in ARMS3}
    # ---- primary family (Holm over P1-P3)
    P1 = contrast(UT, "n_lc3", "b_teacher", "success", SUCCESS_MARGIN, "tost")
    P2 = contrast(UT, "n_lc3", "c_snn", "success")
    P3 = contrast(UT, "g_tslow", "b_teacher", "success")
    rej, padj, _, _ = multipletests([P1["p_tost"], P2["p_t"], P3["p_t"]], method="holm")
    P1["p_holm"], P1["supported"] = float(padj[0]), bool(rej[0])
    P2["p_holm"], P2["supported"] = float(padj[1]), bool(rej[1] and P2["delta"] > 0)
    P3["p_holm"], P3["supported"] = float(padj[2]), bool(rej[2] and P3["delta"] < 0)
    A["primary"] = {"P1_n_vs_b_TOST5": P1, "P2_n_vs_c_diff": P2, "P3_g_vs_b_diff": P3}
    A["gap_closure_n"] = gap_closure(UT, us)
    A["gap_closure_e"] = gap_closure(UT, us, "e_lc2")
    A["reproduction_ratio_g"] = reproduction_ratio(UT, us)
    A["P3_reading"] = p3_reading(P3, A["reproduction_ratio_g"])
    if P1["supported"]:
        A["verdict_speed_fix"] = "closes the gap"
    elif P2["supported"]:
        A["verdict_speed_fix"] = "reduces the gap"
    else:
        A["verdict_speed_fix"] = "does not help"
    # ---- secondary family (Holm over all rows)
    S = {"n_vs_c_speed": contrast(UT, "n_lc3", "c_snn", "speed"),
         "n_vs_b_speed_TOST0.02": contrast(UT, "n_lc3", "b_teacher", "speed", SPEED_MARGIN, "tost"),
         "g_vs_c_speed_TOST0.02": contrast(UT, "g_tslow", "c_snn", "speed", SPEED_MARGIN, "tost"),
         "n_vs_c_fall": contrast(UT, "n_lc3", "c_snn", "fall"),
         "n_vs_c_hazard_dyn_100s": contrast(UT, "n_lc3", "c_snn", "hazard_dyn_100s"),
         "g_vs_b_hazard_dyn_100s": contrast(UT, "g_tslow", "b_teacher", "hazard_dyn_100s"),
         "n_vs_c_uJ_per_m": contrast(UT, "n_lc3", "c_snn", "uJ_per_m"),
         "n_vs_e_success": contrast(UT, "n_lc3", "e_lc2", "success"),
         "g_vs_c_success_TOST5": contrast(UT, "g_tslow", "c_snn", "success", SUCCESS_MARGIN, "tost")}
    pv = [S[k].get("p_tost", S[k]["p_t"]) for k in S]
    rej, padj, _, _ = multipletests(pv, method="holm")
    for k, p, r in zip(S, padj, rej):
        S[k]["p_holm"], S[k]["holm_reject"] = float(p), bool(r)
    A["secondary"] = S
    # ---- descriptive contrasts (no family)
    X = {"c_vs_b_success": contrast(UT, "c_snn", "b_teacher", "success"),
         "e_vs_b_success": contrast(UT, "e_lc2", "b_teacher", "success"),
         "e_vs_c_success": contrast(UT, "e_lc2", "c_snn", "success"),
         "n_vs_b_fall": contrast(UT, "n_lc3", "b_teacher", "fall"),
         "n_vs_c_coll_dynamic": contrast(UT, "n_lc3", "c_snn", "coll_dynamic"),
         "n_vs_b_coll_dynamic": contrast(UT, "n_lc3", "b_teacher", "coll_dynamic"),
         "g_vs_b_coll_dynamic": contrast(UT, "g_tslow", "b_teacher", "coll_dynamic"),
         "g_vs_b_fall": contrast(UT, "g_tslow", "b_teacher", "fall"),
         "c_vs_b_hazard_dyn_100s": contrast(UT, "c_snn", "b_teacher", "hazard_dyn_100s"),
         "n_vs_b_hazard_dyn_100s": contrast(UT, "n_lc3", "b_teacher", "hazard_dyn_100s"),
         "n_vs_c_track_wz": contrast(UT, "n_lc3", "c_snn", "track_wz"),
         "n_vs_c_track_xy": contrast(UT, "n_lc3", "c_snn", "track_xy"),
         "n_vs_c_walk_nj_step": contrast(UT, "n_lc3", "c_snn", "walk_nj_step"),
         "n_vs_c_time_to_goal": both_success(rows, "n_lc3", "c_snn", "t"),
         "n_vs_b_time_to_goal": both_success(rows, "n_lc3", "b_teacher", "t"),
         "g_vs_b_time_to_goal": both_success(rows, "g_tslow", "b_teacher", "t")}
    A["descriptive_contrasts"] = X
    un = np.array([UT["n_lc3"][u]["uJ_per_m"] for u in us]); ub = np.array([UT["b_teacher"][u]["uJ_per_m"] for u in us])
    wn = np.array([UT["n_lc3"][u]["walk_nj_step"] for u in us]); wc = np.array([UT["c_snn"][u]["walk_nj_step"] for u in us])
    A["energy"] = {"stack_uJ_per_m_n_over_b": {"ratio": float(un.mean() / ub.mean()), "ci95": boot_ratio_ci(un, ub)},
                   "walker_nJ_step_n_over_c": {"ratio": float(wn.mean() / wc.mean()), "ci95": boot_ratio_ci(wn, wc)}}
    ix = {(r["arm"], r["net"], r["seed"]): r for r in rows}
    conc = {}
    for a, b in (("n_lc3", "c_snn"), ("n_lc3", "b_teacher"), ("g_tslow", "b_teacher"), ("c_snn", "b_teacher"), ("n_lc3", "e_lc2")):
        lost = [ix[(a, n, s)] for n in range(3) for s in range(BASE + 1000 * n, BASE + 1000 * n + NPER)
                if ix[(b, n, s)]["reached"] and not ix[(a, n, s)]["reached"]]
        won = [ix[(b, n, s)] for n in range(3) for s in range(BASE + 1000 * n, BASE + 1000 * n + NPER)
               if ix[(a, n, s)]["reached"] and not ix[(b, n, s)]["reached"]]
        conc[f"{a}_vs_{b}"] = {"b_reached_a_not": len(lost), "a_reached_b_not": len(won),
                               "lost_by": {k: sum(outcome5(r) == k for r in lost) for k in OUTCOMES5[1:]},
                               "rescued_from": {k: sum(outcome5(r) == k for r in won) for k in OUTCOMES5[1:]}}
    A["concordance"] = conc
    out = os.path.join(D3, "analysis_fullstack.json")
    json.dump(A, open(out, "w"), indent=1)
    write_md_fullstack(A)
    return A


def f1(m, ci, f="{:.1f}"):
    return f"{f.format(m)} [{f.format(ci[0])}, {f.format(ci[1])}]"


def write_md_fullstack(A):
    d = A["descriptive"]
    L = ["# L-C3 full-stack analysis (pre-registered)", "",
         f"{A['n_episodes']} episodes; units: 3 nets × 40 blocks of 25 env seeds = {A['n_units_per_arm']} units per arm, "
         "paired by env seed. Mean [95 % bootstrap CI over units].", "",
         "| arm | success % | static / moving coll. % | fall % | timeout % | speed m/s | moving coll. /100 s | time to goal s | µJ/m | walker nJ/step | track xy | track wz |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in ARMS3:
        x = d[a]
        L.append(f"| {ARM3_LABEL[a]} | {f1(x['success']['mean'], x['success']['ci95'])} | {x['coll_static']['mean']:.1f} / "
                 f"{x['coll_dynamic']['mean']:.1f} | {f1(x['fall']['mean'], x['fall']['ci95'])} | {x['timeout']['mean']:.2f} | "
                 f"{f1(x['speed']['mean'], x['speed']['ci95'], '{:.3f}')} | {f1(x['hazard_dyn_100s']['mean'], x['hazard_dyn_100s']['ci95'], '{:.2f}')} | "
                 f"{x['time_to_goal']['mean']:.2f} | {f1(x['uJ_per_m']['mean'], x['uJ_per_m']['ci95'])} | {x['walk_nj_step']['mean']:.1f} | "
                 f"{x['track_xy']['mean']:.3f} | {x['track_wz']['mean']:.3f} |")
    L += ["", "5-way outcome split (mutually exclusive; % of episodes, unit mean):", "",
          "| arm | reached | moving collision | static collision | fall only | timeout |", "|---|---|---|---|---|---|"]
    for a in ARMS3:
        L.append(f"| {ARM3_LABEL[a]} | " + " | ".join(f"{d[a]['o5_' + k]['mean']:.1f}" for k in OUTCOMES5) + " |")
    L += ["", "Pooled speed (Σpath/Σt) and moving-collision hazard: " + "; ".join(
        f"{a} {A['pooled'][a]['speed']:.3f} m/s, {A['pooled'][a]['hazard_dyn_100s']:.2f}/100 s, {A['pooled'][a]['hazard_dyn_100m']:.2f}/100 m"
        for a in ARMS3), "",
        "Per-net success %: " + "; ".join(f"{a} " + " / ".join(f"{A['per_net_success'][a][n]:.1f}" for n in range(3)) for a in ARMS3), ""]
    P = A["primary"]
    p1, p2, p3 = P["P1_n_vs_b_TOST5"], P["P2_n_vs_c_diff"], P["P3_g_vs_b_diff"]
    L += ["## Primary family (Holm over P1–P3)", "", "| hypothesis | Δ pts [95 % CI] | test | p | Holm p | verdict |", "|---|---|---|---|---|---|",
          f"| P1 (n) − (b) success, TOST ±5 | {f1(p1['delta'], p1['ci95'], '{:+.1f}')} (90 % CI {p1['ci90'][0]:+.1f}, {p1['ci90'][1]:+.1f}) | TOST | {p1['p_tost']:.2g} (diff p {p1['p_t']:.2g}) | {p1['p_holm']:.2g} | {'**equivalent**' if p1['supported'] else 'not shown equivalent'} |",
          f"| P2 (n) − (c) success | {f1(p2['delta'], p2['ci95'], '{:+.1f}')} | paired t | {p2['p_t']:.2g} | {p2['p_holm']:.2g} | {'**new walker better**' if p2['supported'] else 'no significant gain'} |",
          f"| P3 (g) − (b) success | {f1(p3['delta'], p3['ci95'], '{:+.1f}')} | paired t | {p3['p_t']:.2g} | {p3['p_holm']:.2g} | {'**slowed teacher worse**' if p3['supported'] else 'no significant deficit'} |",
          "", f"* Verdict (speed fix): **{A['verdict_speed_fix']}**. Gap closure (n − c)/(b − c): {f1(A['gap_closure_n']['est'], A['gap_closure_n']['ci95'], '{:.2f}')}; "
              f"L-C2 walker (e − c)/(b − c): {f1(A['gap_closure_e']['est'], A['gap_closure_e']['ci95'], '{:.2f}')}",
          f"* Reproduction ratio (g − b)/(c − b): {f1(A['reproduction_ratio_g']['est'], A['reproduction_ratio_g']['ci95'], '{:.2f}')} → {A['P3_reading']}", "",
          "## Secondary family (Holm over all rows)", "", "| contrast | a | b | Δ [95 % CI] | p | Holm p |", "|---|---|---|---|---|---|"]
    for k, s in A["secondary"].items():
        p = s.get("p_tost", s["p_t"])
        f_ = "{:+.3f}" if ("speed" in k or "track" in k) else ("{:+.2f}" if ("hazard" in k or "uJ" in k) else "{:+.1f}")
        L.append(f"| {k} | {s['mean_a']:.3f} | {s['mean_b']:.3f} | {f1(s['delta'], s['ci95'], f_)} | {p:.2g} | {s['p_holm']:.2g} |")
    L += ["", "## Descriptive contrasts (no family)", "", "| contrast | Δ [95 % CI] | p (t) |", "|---|---|---|"]
    for k, s in A["descriptive_contrasts"].items():
        f_ = "{:+.3f}" if "track" in k else "{:+.2f}"
        L.append(f"| {k} | {f1(s['delta'], s['ci95'], f_)} | {s['p_t']:.2g} |")
    E = A["energy"]
    L += ["", f"Energy: stack µJ/m (n)/(b) = {E['stack_uJ_per_m_n_over_b']['ratio']:.3f} {np.round(E['stack_uJ_per_m_n_over_b']['ci95'], 3).tolist()}; "
              f"walker nJ/step (n)/(c) = {E['walker_nJ_step_n_over_c']['ratio']:.3f} {np.round(E['walker_nJ_step_n_over_c']['ci95'], 3).tolist()}",
          "", "## Outcome concordance (episode level)", ""]
    for k, c in A["concordance"].items():
        L.append(f"* {k}: lost {c['b_reached_a_not']} ({c['lost_by']}); rescued {c['a_reached_b_not']} ({c['rescued_from']})")
    open(os.path.join(D3, "analysis_fullstack.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


# ------------------------------------------------------------------ isolated walking (descriptive)
def walk():
    from l9_energy import energy_row
    from l9_stats import paired
    res = json.load(open(os.path.join(D3, "results", "walk", "walk_heldout_b.json")))
    by = {r["name"]: r for r in res}
    orig = [by[f"t2c_sp_s{k}"] for k in range(3)]
    new = [by[f"lc3_s{k}"] for k in range(3)]
    A = {"falls_vs_orig": paired(new, orig, "fell"), "xy_err_vs_orig": paired(new, orig, "xy_err"),
         "wz_err_vs_orig": paired(new, orig, "wz_err"),
         "falls": {nm: [int(sum(e["fell"] for e in r["episodes"])) for r in g] for nm, g in (("t2c_sp", orig), ("lc3", new))},
         "energy_nj": {nm: [energy_row(r)["e_int8_regs_nj"] for r in g] for nm, g in (("t2c_sp", orig), ("lc3", new))},
         "falls_by_tag": {nm: {} for nm in ("t2c_sp", "lc3")}}
    for nm, g in (("t2c_sp", orig), ("lc3", new)):
        for r in g:
            for e in r["episodes"]:
                if e["fell"]:
                    A["falls_by_tag"][nm][e["tag"]] = A["falls_by_tag"][nm].get(e["tag"], 0) + 1
    json.dump(A, open(os.path.join(D3, "analysis_walk.json"), "w"), indent=1)
    L = ["# L-C3 isolated walking, L9b heldout_b (descriptive)", "",
         f"* falls: t2c_sp {A['falls']['t2c_sp']} / 140 each, lc3 {A['falls']['lc3']} / 140 each; "
         f"Δ {100 * A['falls_vs_orig']['est']:+.1f} pts [{100 * A['falls_vs_orig']['ci95'][0]:+.1f}, {100 * A['falls_vs_orig']['ci95'][1]:+.1f}]",
         f"* falls by command tag: {A['falls_by_tag']}",
         f"* planar err Δ {A['xy_err_vs_orig']['est']:+.4f} {np.round(A['xy_err_vs_orig']['ci95'], 4).tolist()}; "
         f"yaw err Δ {A['wz_err_vs_orig']['est']:+.4f} {np.round(A['wz_err_vs_orig']['ci95'], 4).tolist()}",
         f"* int8 nJ/step: t2c_sp {np.round(A['energy_nj']['t2c_sp'], 1).tolist()}, lc3 {np.round(A['energy_nj']['lc3'], 1).tolist()}"]
    open(os.path.join(D3, "analysis_walk.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"fullstack": fullstack, "walk": walk}[sys.argv[1]](*sys.argv[2:])
