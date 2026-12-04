"""L-C2 pre-registered analysis (archive/LC2_closed_loop_dagger/preregistration.json).

  fullstack : results/episodes.jsonl (4 arms x 3 nets x 1000 env seeds 86000+1000k+i) -> analysis_fullstack.{json,md}
              units = (net, block of 25 consecutive seeds) = 120 per arm, paired by env seed (as L-C)
  walk      : results/walk/walk_{heldout,heldout_b}.json (l9b_walktest) -> analysis_walk.{json,md}
              L9 statistics (scripts/l9_stats.py): unit = training seed x held-out episode, paired by seed index
              and episode, hierarchical bootstrap 95 % CI
Run: .venv/bin/python scripts/lc2_analysis.py fullstack|walk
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
from lc_analysis import noninf_p, tost_p  # noqa: E402  (L-C helpers, read-only)
from lc2_core import ARM2_LABEL, ARMS2  # noqa: E402

D = os.path.join(ROOT, "archive", "LC2_closed_loop_dagger")
BASE, NPER, BLOCK = 86000, 1000, 25
NB = 10000
RNG = np.random.default_rng(0)


def boot_ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    idx = RNG.integers(0, len(x), size=(NB, len(x)))
    return [float(v) for v in np.percentile(x[idx].mean(1), [2.5, 97.5])]


def boot_ratio_ci(a, b):
    """CI of mean(a)/mean(b) over paired units."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = RNG.integers(0, len(a), size=(NB, len(a)))
    r = a[idx].mean(1) / b[idx].mean(1)
    return [float(v) for v in np.percentile(r, [2.5, 97.5])]


def load_rows():
    rows = [json.loads(l) for l in open(os.path.join(D, "results", "episodes.jsonl"))]
    for r in rows:
        r["unit"] = (r["net"], (r["seed"] - BASE - 1000 * r["net"]) // BLOCK)
    return rows


def unit_table(rows):
    out = {a: {} for a in ARMS2}
    by = {}
    for r in rows:
        by.setdefault((r["arm"], r["unit"]), []).append(r)
    for (a, u), R in by.items():
        f = lambda k: np.array([x[k] for x in R], float)
        path = f("path_m").sum()
        nav = (f("nav_nj_sram") * f("decisions")).sum() / 1e3
        walk = (f("walk_nj_regs") * f("ticks")).sum() / 1e3
        m = {"n": len(R), "success": f("reached").mean() * 100, "collision": f("collision").mean() * 100,
             "coll_static": np.mean([x["kind"] == "static" for x in R]) * 100,
             "coll_dynamic": np.mean([x["kind"] == "dynamic" for x in R]) * 100,
             "fall": f("fell").mean() * 100, "timeout": f("timeout").mean() * 100,
             "track_xy": f("track_xy").mean(), "track_wz": f("track_wz").mean(),
             "track_xy_settled": np.nanmean(f("track_xy_settled")), "track_wz_settled": np.nanmean(f("track_wz_settled")),
             "nav_nj_dec": (f("nav_nj_sram") * f("decisions")).sum() / f("decisions").sum(),
             "walk_nj_step": (f("walk_nj_regs") * f("ticks")).sum() / f("ticks").sum(),
             "uJ_per_m": (nav + walk) / path, "uJ_per_m_nav": nav / path, "uJ_per_m_walk": walk / path}
        if a != "b_teacher":
            m["walk_hidden_rate"] = np.mean([x["walk_hidden_rate"] for x in R])
            m["walk_enc_rate"] = np.mean([x["walk_enc_rate"] for x in R])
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
    elif kind == "noninf":
        res["margin"] = margin; res["p_noninf"] = noninf_p(d, margin)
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


def fullstack():
    rows = load_rows()
    n_exp = len(ARMS2) * 3 * NPER
    keys = {(r["arm"], r["net"], r["seed"]) for r in rows}
    assert len(rows) == n_exp and len(keys) == n_exp, (len(rows), len(keys), n_exp)
    UT = unit_table(rows)
    us = sorted(UT["b_teacher"])
    A = {"n_episodes": len(rows), "n_units_per_arm": len(us)}
    desc = {}
    for a in ARMS2:
        desc[a] = {}
        for k in next(iter(UT[a].values())):
            if k == "n":
                continue
            x = np.array([UT[a][u][k] for u in us], float)
            desc[a][k] = {"mean": float(np.nanmean(x)), "ci95": boot_ci(x)}
    A["descriptive"] = desc
    A["per_net_success"] = {a: {n: float(np.mean([r["reached"] for r in rows if r["arm"] == a and r["net"] == n]) * 100)
                                for n in range(3)} for a in ARMS2}
    A["per_net_counts"] = {a: {n: {k: int(sum(r[k] for r in rows if r["arm"] == a and r["net"] == n))
                                   for k in ("reached", "collision", "fell", "timeout")} for n in range(3)} for a in ARMS2}
    # ---- primary family (Holm over P1, P2)
    P1 = contrast(UT, "e_lc2", "b_teacher", "success", 5.0, "tost")
    P2 = contrast(UT, "e_lc2", "c_snn", "success")
    rej, padj, _, _ = multipletests([P1["p_tost"], P2["p_t"]], method="holm")
    P1["p_holm"], P1["supported"] = float(padj[0]), bool(rej[0])
    P2["p_holm"] = float(padj[1]); P2["supported"] = bool(rej[1] and P2["delta"] > 0)
    A["primary"] = {"P1_e_vs_b_TOST5": P1, "P2_e_vs_c_diff": P2}
    # gap closure (descriptive): (e - c) / (b - c)
    xe = np.array([UT["e_lc2"][u]["success"] for u in us]); xc = np.array([UT["c_snn"][u]["success"] for u in us])
    xb = np.array([UT["b_teacher"][u]["success"] for u in us])
    idx = RNG.integers(0, len(us), size=(NB, len(us)))
    gc_b = (xe[idx].mean(1) - xc[idx].mean(1)) / (xb[idx].mean(1) - xc[idx].mean(1))
    A["gap_closure"] = {"est": float((xe.mean() - xc.mean()) / (xb.mean() - xc.mean())),
                        "ci95": [float(v) for v in np.percentile(gc_b, [2.5, 97.5])]}
    # ---- energy gate E1 and E2
    ue = np.array([UT["e_lc2"][u]["uJ_per_m"] for u in us]); ub = np.array([UT["b_teacher"][u]["uJ_per_m"] for u in us])
    uc = np.array([UT["c_snn"][u]["uJ_per_m"] for u in us])
    we = np.array([UT["e_lc2"][u]["walk_nj_step"] for u in us]); wc = np.array([UT["c_snn"][u]["walk_nj_step"] for u in us])
    E1 = {"ratio_e_over_b": float(ue.mean() / ub.mean()), "ci95": boot_ratio_ci(ue, ub), "criterion": "upper < 0.5"}
    E1["holds"] = E1["ci95"][1] < 0.5
    E2 = {"ratio_e_over_c": float(we.mean() / wc.mean()), "ci95": boot_ratio_ci(we, wc), "criterion": "upper <= 1.25"}
    E2["holds"] = E2["ci95"][1] <= 1.25
    A["energy"] = {"E1_stack_uJ_per_m_e_over_b": E1, "E2_walker_nJ_step_e_over_c": E2,
                   "stack_uJ_per_m_e_over_c": {"ratio": float(ue.mean() / uc.mean()), "ci95": boot_ratio_ci(ue, uc)}}
    # ---- secondary family (Holm over all rows)
    S = {}
    for k in ("coll_dynamic", "coll_static", "fall", "track_wz", "track_xy", "uJ_per_m"):
        S[f"e_vs_c_{k}"] = contrast(UT, "e_lc2", "c_snn", k)
    S["e_vs_c_time_to_goal"] = both_success(rows, "e_lc2", "c_snn", "t")
    S["e_vs_b_coll_dynamic"] = contrast(UT, "e_lc2", "b_teacher", "coll_dynamic")
    S["f_vs_e_success_TOST5"] = contrast(UT, "f_lc2q8", "e_lc2", "success", 5.0, "tost")
    pv = [S[k].get("p_tost", S[k]["p_t"]) for k in S]
    rej, padj, _, _ = multipletests(pv, method="holm")
    for k, p, r in zip(S, padj, rej):
        S[k]["p_holm"], S[k]["holm_reject"] = float(p), bool(r)
    A["secondary"] = S
    # ---- descriptive contrasts (no family)
    X = {"c_vs_b_success": contrast(UT, "c_snn", "b_teacher", "success"),
         "f_vs_b_success": contrast(UT, "f_lc2q8", "b_teacher", "success"),
         "e_vs_b_track_wz": contrast(UT, "e_lc2", "b_teacher", "track_wz"),
         "e_vs_b_track_xy": contrast(UT, "e_lc2", "b_teacher", "track_xy"),
         "e_vs_c_track_wz_settled": contrast(UT, "e_lc2", "c_snn", "track_wz_settled"),
         "e_vs_c_track_xy_settled": contrast(UT, "e_lc2", "c_snn", "track_xy_settled"),
         "e_vs_b_time_to_goal": both_success(rows, "e_lc2", "b_teacher", "t"),
         "f_vs_e_fall": contrast(UT, "f_lc2q8", "e_lc2", "fall")}
    A["descriptive_contrasts"] = X
    ix = {(r["arm"], r["net"], r["seed"]): r for r in rows}
    conc = {}
    for a, b in (("e_lc2", "b_teacher"), ("e_lc2", "c_snn"), ("c_snn", "b_teacher")):
        lost = [ix[(a, n, s)] for n in range(3) for s in range(BASE + 1000 * n, BASE + 1000 * n + NPER)
                if ix[(b, n, s)]["reached"] and not ix[(a, n, s)]["reached"]]
        won = sum(1 for n in range(3) for s in range(BASE + 1000 * n, BASE + 1000 * n + NPER)
                  if ix[(a, n, s)]["reached"] and not ix[(b, n, s)]["reached"])
        conc[f"{a}_vs_{b}"] = {"b_reached_a_not": len(lost), "a_reached_b_not": won,
                               "lost_by": {"dynamic": sum(r["kind"] == "dynamic" for r in lost),
                                           "static": sum(r["kind"] == "static" for r in lost),
                                           "fall_only": sum(r["fell"] and not r["collision"] for r in lost),
                                           "timeout": sum(r["timeout"] for r in lost)}}
    A["concordance"] = conc
    json.dump(A, open(os.path.join(D, "analysis_fullstack.json"), "w"), indent=1)
    write_md_fullstack(A)
    return A


def f1(m, ci, f="{:.1f}"):
    return f"{f.format(m)} [{f.format(ci[0])}, {f.format(ci[1])}]"


def write_md_fullstack(A):
    d = A["descriptive"]
    L = ["# L-C2 full-stack analysis (pre-registered)", "",
         f"{A['n_episodes']} episodes; units: 3 nets × 40 blocks of 25 env seeds = {A['n_units_per_arm']} units per arm, "
         "paired by env seed. Mean [95 % bootstrap CI over units].", "",
         "| arm | success % | collision % | static / dynamic % | fall % | timeout % | time to goal s | µJ/m | walker nJ/step | track xy | track wz | hidden rate |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in ARMS2:
        x = d[a]
        hr = f"{100 * x['walk_hidden_rate']['mean']:.2f} %" if "walk_hidden_rate" in x else "–"
        L.append(f"| {ARM2_LABEL[a]} | {f1(x['success']['mean'], x['success']['ci95'])} | {f1(x['collision']['mean'], x['collision']['ci95'])} | "
                 f"{x['coll_static']['mean']:.1f} / {x['coll_dynamic']['mean']:.1f} | {f1(x['fall']['mean'], x['fall']['ci95'])} | "
                 f"{x['timeout']['mean']:.2f} | {x['time_to_goal']['mean']:.2f} | {f1(x['uJ_per_m']['mean'], x['uJ_per_m']['ci95'])} | "
                 f"{x['walk_nj_step']['mean']:.1f} | {x['track_xy']['mean']:.3f} | {x['track_wz']['mean']:.3f} | {hr} |")
    L += ["", "Per-net success %: " + "; ".join(f"{a} " + " / ".join(f"{A['per_net_success'][a][n]:.1f}" for n in range(3)) for a in ARMS2), ""]
    P = A["primary"]
    p1, p2 = P["P1_e_vs_b_TOST5"], P["P2_e_vs_c_diff"]
    L += ["## Primary family (Holm over P1, P2)", "", "| hypothesis | Δ pts [95 % CI] | test | p | Holm p | verdict |", "|---|---|---|---|---|---|",
          f"| P1 (e) − (b) success, TOST ±5 | {f1(p1['delta'], p1['ci95'], '{:+.1f}')} (90 % CI {p1['ci90'][0]:+.1f}, {p1['ci90'][1]:+.1f}) | TOST | {p1['p_tost']:.2g} (diff p {p1['p_t']:.2g}) | {p1['p_holm']:.2g} | {'**equivalent**' if p1['supported'] else 'not shown equivalent'} |",
          f"| P2 (e) − (c) success | {f1(p2['delta'], p2['ci95'], '{:+.1f}')} | paired t | {p2['p_t']:.2g} | {p2['p_holm']:.2g} | {'**LC2 better**' if p2['supported'] else 'no significant gain'} |",
          "", f"Gap closure (e − c)/(b − c): {A['gap_closure']['est']:.2f} [{A['gap_closure']['ci95'][0]:.2f}, {A['gap_closure']['ci95'][1]:.2f}]", ""]
    E = A["energy"]
    e1, e2 = E["E1_stack_uJ_per_m_e_over_b"], E["E2_walker_nJ_step_e_over_c"]
    L += ["## Energy", "", f"* E1 stack µJ/m (e)/(b) = {e1['ratio_e_over_b']:.3f} [{e1['ci95'][0]:.3f}, {e1['ci95'][1]:.3f}] (criterion upper < 0.5): {'holds' if e1['holds'] else 'FAILS'}",
          f"* E2 walker nJ/step (e)/(c) = {e2['ratio_e_over_c']:.3f} [{e2['ci95'][0]:.3f}, {e2['ci95'][1]:.3f}] (criterion upper ≤ 1.25): {'holds' if e2['holds'] else 'FAILS'}",
          f"* stack µJ/m (e)/(c) = {E['stack_uJ_per_m_e_over_c']['ratio']:.3f} {E['stack_uJ_per_m_e_over_c']['ci95']}", "",
          "## Secondary family (Holm over all rows)", "", "| contrast | a | b | Δ [95 % CI] | p | Holm p |", "|---|---|---|---|---|---|"]
    for k, s in A["secondary"].items():
        p = s.get("p_tost", s["p_t"])
        f_ = "{:+.3f}" if "track" in k else ("{:+.2f}" if ("time" in k or "uJ" in k) else "{:+.1f}")
        L.append(f"| {k} | {s['mean_a']:.3f} | {s['mean_b']:.3f} | {f1(s['delta'], s['ci95'], f_)} | {p:.2g} | {s['p_holm']:.2g} |")
    L += ["", "## Descriptive contrasts (no family)", "", "| contrast | Δ [95 % CI] | p (t) |", "|---|---|---|"]
    for k, s in A["descriptive_contrasts"].items():
        f_ = "{:+.3f}" if "track" in k else "{:+.2f}"
        L.append(f"| {k} | {f1(s['delta'], s['ci95'], f_)} | {s['p_t']:.2g} |")
    L += ["", "## Outcome concordance (episode level)", ""]
    for k, c in A["concordance"].items():
        L.append(f"* {k}: b-side reached / a-side not {c['b_reached_a_not']} (dynamic {c['lost_by']['dynamic']}, static {c['lost_by']['static']}, "
                 f"fall only {c['lost_by']['fall_only']}, timeout {c['lost_by']['timeout']}); a-side reached / b-side not {c['a_reached_b_not']}")
    open(os.path.join(D, "analysis_fullstack.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


# ------------------------------------------------------------------ walking set (non-inferiority W1-W3)
def walk():
    from l9_energy import energy_row
    from l9_stats import paired
    A = {}
    L = ["# L-C2 walking non-inferiority (pre-registered W1–W3; L9 held-out = verdict set, heldout_b = replication)", ""]
    for st in ("heldout", "heldout_b"):
        res = json.load(open(os.path.join(D, "results", "walk", f"walk_{st}.json")))
        by = {r["name"]: r for r in res}
        orig = [by[f"t2c_sp_s{k}"] for k in range(3)]
        lc2 = [by[f"lc2_s{k}"] for k in range(3)]
        W = {"W1_falls": paired(lc2, orig, "fell"), "W2_xy_err": paired(lc2, orig, "xy_err"),
             "W3_wz_err": paired(lc2, orig, "wz_err")}
        W["W1_falls"]["holds"] = W["W1_falls"]["ci95"][1] <= 0.02
        W["W2_xy_err"]["holds"] = W["W2_xy_err"]["ci95"][1] <= 0.010
        W["W3_wz_err"]["holds"] = W["W3_wz_err"]["ci95"][1] <= 0.010
        W["energy_nj"] = {nm: [energy_row(r)["e_int8_regs_nj"] for r in grp] for nm, grp in (("t2c_sp", orig), ("lc2", lc2))}
        W["falls"] = {nm: [int(sum(e["fell"] for e in r["episodes"])) for r in grp] for nm, grp in (("t2c_sp", orig), ("lc2", lc2))}
        if "teacher" in by:
            W["vs_teacher"] = {"lc2_xy": paired(lc2, [by["teacher"]], "xy_err"), "lc2_wz": paired(lc2, [by["teacher"]], "wz_err"),
                               "orig_xy": paired(orig, [by["teacher"]], "xy_err"), "orig_wz": paired(orig, [by["teacher"]], "wz_err")}
        A[st] = W
        L += [f"## {st}", "", "| criterion | t2c_sp | LC2 | Δ LC2 − t2c_sp [95 % CI] | margin | holds |", "|---|---|---|---|---|---|"]
        for k, mg, sc in (("W1_falls", "+2 pts", 100), ("W2_xy_err", "+0.010 m/s", 1), ("W3_wz_err", "+0.010 rad/s", 1)):
            w = W[k]
            fm = (lambda v: f"{100 * v:+.1f}") if k == "W1_falls" else (lambda v: f"{v:+.4f}")
            ma = f"{sum(W['falls']['t2c_sp'])}/420" if k == "W1_falls" else f"{w['mean_B']:.4f}"
            mb = f"{sum(W['falls']['lc2'])}/420" if k == "W1_falls" else f"{w['mean_A']:.4f}"
            L.append(f"| {k} | {ma} | {mb} | {fm(w['est'])} [{fm(w['ci95'][0])}, {fm(w['ci95'][1])}] | {mg} | {'yes' if w['holds'] else '**no**'} |")
        L += ["", f"int8 nJ/step (regs): t2c_sp {np.round(W['energy_nj']['t2c_sp'], 1).tolist()}, LC2 {np.round(W['energy_nj']['lc2'], 1).tolist()}", ""]
        if "vs_teacher" in W:
            v = W["vs_teacher"]
            L += [f"vs teacher: planar err t2c_sp {v['orig_xy']['est']:+.4f}, LC2 {v['lc2_xy']['est']:+.4f}; yaw err t2c_sp {v['orig_wz']['est']:+.4f}, LC2 {v['lc2_wz']['est']:+.4f}", ""]
    json.dump(A, open(os.path.join(D, "analysis_walk.json"), "w"), indent=1)
    open(os.path.join(D, "analysis_walk.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"fullstack": fullstack, "walk": walk}[sys.argv[1]]()
