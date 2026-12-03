"""L-C analysis (pre-registered protocol, archive/LC_full_stack/preregistration.json).

Units = (net, block of 25 consecutive env seeds), 120 per arm; paired across arms by env seed.
Writes archive/LC_full_stack/analysis.json + analysis.md.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from lc_core import ARMS, ARM_LABEL  # noqa: E402

D = os.path.join(ROOT, "archive", "LC_full_stack")
BASE, NPER, BLOCK = 14000, 1000, 25
RNG = np.random.default_rng(0)
NB = 10000


def load():
    rows = [json.loads(l) for l in open(os.path.join(D, "results", "episodes.jsonl"))]
    for r in rows:
        r["unit"] = (r["net"], (r["seed"] - BASE - 1000 * r["net"]) // BLOCK)
    return rows


def boot_mean_ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    idx = RNG.integers(0, len(x), size=(NB, len(x)))
    return [float(v) for v in np.percentile(x[idx].mean(1), [2.5, 97.5])]


def tost_p(d, m):
    n = len(d); se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0 if abs(d.mean()) < m else 1.0
    return float(max(1 - stats.t.cdf((d.mean() + m) / se, n - 1), stats.t.cdf((d.mean() - m) / se, n - 1)))


def noninf_p(d, m):
    """one-sided paired t of mean(d) > -m."""
    n = len(d); se = d.std(ddof=1) / np.sqrt(n)
    return float(1 - stats.t.cdf((d.mean() + m) / se, n - 1))


# ---------------------------------------------------------------- per-unit aggregation
E_KEYS = {"headline": ("nav_nj_sram", "walk_nj_regs"), "sram": ("nav_nj_sram", "walk_nj_sram"),
          "regs": ("nav_nj_regs", "walk_nj_regs")}


def unit_table(rows):
    """dict arm -> dict unit -> metrics."""
    out = {a: {} for a in ARMS}
    by = {}
    for r in rows:
        by.setdefault((r["arm"], r["unit"]), []).append(r)
    for (a, u), R in by.items():
        f = lambda k: np.array([x[k] for x in R], float)
        path = f("path_m").sum()
        m = {"n": len(R), "success": f("reached").mean() * 100, "collision": f("collision").mean() * 100,
             "coll_static": np.mean([x["kind"] == "static" for x in R]) * 100,
             "coll_dynamic": np.mean([x["kind"] == "dynamic" for x in R]) * 100,
             "fall": f("fell").mean() * 100, "timeout": f("timeout").mean() * 100,
             "track_xy": f("track_xy").mean(), "track_wz": f("track_wz").mean(),
             "track_xy_settled": np.nanmean(f("track_xy_settled")), "track_wz_settled": np.nanmean(f("track_wz_settled")),
             "nav_nj_dec": (f("nav_nj_sram") * f("decisions")).sum() / f("decisions").sum(),
             "walk_nj_step": (f("walk_nj_regs") * f("ticks")).sum() / f("ticks").sum(),
             "walk_nj_step_sram": (f("walk_nj_sram") * f("ticks")).sum() / f("ticks").sum()}
        for tag, (kn, kw) in E_KEYS.items():
            nav = (f(kn) * f("decisions")).sum() / 1e3
            walk = (f(kw) * f("ticks")).sum() / 1e3
            m[f"uJ_per_m_{tag}"] = (nav + walk) / path
            if tag == "headline":
                m["uJ_per_m_nav"], m["uJ_per_m_walk"] = nav / path, walk / path
        succ = [x for x in R if x["reached"]]
        if succ:
            g = lambda k: np.array([x[k] for x in succ], float)
            m["time_to_goal"] = g("t").mean()
            m["path_succ"] = g("path_m").mean()
            m["path_ratio"] = (g("path_m") / np.maximum(g("goal_dist0") - 0.6, 1e-6)).mean()
        else:
            m["time_to_goal"] = m["path_succ"] = m["path_ratio"] = np.nan
        out[a][u] = m
    return out


def paired_both_success(rows, a, b, key):
    """per-unit mean of key over episodes successful in BOTH arms -> (da, db) arrays over units."""
    ix = {(r["arm"], r["net"], r["seed"]): r for r in rows}
    per = {}
    for r in rows:
        if r["arm"] != a:
            continue
        o = ix.get((b, r["net"], r["seed"]))
        if o and r["reached"] and o["reached"]:
            per.setdefault(r["unit"], []).append((r[key], o[key]))
    us = sorted(per)
    return (np.array([np.mean([p[0] for p in per[u]]) for u in us]),
            np.array([np.mean([p[1] for p in per[u]]) for u in us]), sum(len(per[u]) for u in us))


def contrast(UT, a, b, key, margin=None, kind="diff"):
    us = sorted(set(UT[a]) & set(UT[b]))
    xa = np.array([UT[a][u][key] for u in us]); xb = np.array([UT[b][u][key] for u in us])
    ok = ~(np.isnan(xa) | np.isnan(xb))
    d = xa[ok] - xb[ok]
    return summarize_d(d, xa[ok], xb[ok], margin, kind)


def summarize_d(d, xa, xb, margin=None, kind="diff"):
    res = {"n_units": int(len(d)), "mean_a": float(xa.mean()), "mean_b": float(xb.mean()),
           "delta": float(d.mean()), "ci95": boot_mean_ci(d)}
    if np.allclose(d, 0):
        res.update(p_t=1.0, p_wilcoxon=1.0)
    else:
        res["p_t"] = float(stats.ttest_1samp(d, 0).pvalue)
        res["p_wilcoxon"] = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    if margin is not None:
        res["margin"] = margin
        if kind == "tost":
            res["p_tost"] = tost_p(d, margin)
            res["equivalent"] = bool(res["p_tost"] < 0.05)
        elif kind == "noninf":
            res["p_noninf"] = noninf_p(d, margin)
            res["noninferior"] = bool(res["p_noninf"] < 0.05)
    return res


def main():
    rows = load()
    n_exp = len(ARMS) * 3 * NPER
    assert len(rows) == n_exp, (len(rows), n_exp)
    assert len({(r["arm"], r["net"], r["seed"]) for r in rows}) == n_exp
    UT = unit_table(rows)
    A = {}
    # ---- descriptive
    keys = ["success", "collision", "coll_static", "coll_dynamic", "fall", "timeout", "time_to_goal", "path_succ",
            "path_ratio", "uJ_per_m_headline", "uJ_per_m_nav", "uJ_per_m_walk", "uJ_per_m_sram", "uJ_per_m_regs",
            "nav_nj_dec", "walk_nj_step", "walk_nj_step_sram", "track_xy", "track_wz", "track_xy_settled",
            "track_wz_settled"]
    desc = {}
    for a in ARMS:
        desc[a] = {}
        for k in keys:
            x = np.array([UT[a][u][k] for u in sorted(UT[a])], float)
            desc[a][k] = {"mean": float(np.nanmean(x)), "ci95": boot_mean_ci(x)}
        desc[a]["episodes"] = sum(UT[a][u]["n"] for u in UT[a])
    A["descriptive"] = desc
    # per-net success
    A["per_net_success"] = {a: {n: float(np.mean([r["reached"] for r in rows if r["arm"] == a and r["net"] == n]) * 100)
                                for n in range(3)} for a in ARMS}
    A["per_net_fall"] = {a: {n: int(sum(r["fell"] for r in rows if r["arm"] == a and r["net"] == n))
                             for n in range(3)} for a in ARMS}
    # ---- primary family
    H1 = contrast(UT, "c_snn", "b_teacher", "success", 5.0, "tost")
    H2 = contrast(UT, "c_snn", "a_kin", "success", 10.0, "noninf")
    H3 = contrast(UT, "d_snn8", "a_kin", "success", 10.0, "noninf")
    ps = [H1["p_tost"], H2["p_noninf"], H3["p_noninf"]]
    rej, padj, _, _ = multipletests(ps, method="holm")
    for H, p, r in zip((H1, H2, H3), padj, rej):
        H["p_holm"], H["supported"] = float(p), bool(r)
    H2["ci_lower_gt_-10"] = H2["ci95"][0] > -10
    H3["ci_lower_gt_-10"] = H3["ci95"][0] > -10
    A["primary"] = {"H1_c_vs_b_TOST5": H1, "H2_c_vs_a_noninf10": H2, "H3_d_vs_a_noninf10": H3}
    # ---- secondary family
    S = {}
    S["d_vs_c_success_TOST5"] = contrast(UT, "d_snn8", "c_snn", "success", 5.0, "tost")
    S["b_vs_a_success"] = contrast(UT, "b_teacher", "a_kin", "success")
    S["c_vs_b_fall"] = contrast(UT, "c_snn", "b_teacher", "fall")
    S["c_vs_b_collision"] = contrast(UT, "c_snn", "b_teacher", "collision")
    S["c_vs_b_uJ_per_m"] = contrast(UT, "c_snn", "b_teacher", "uJ_per_m_headline")
    S["c_vs_b_track_xy"] = contrast(UT, "c_snn", "b_teacher", "track_xy")
    for key, name in (("t", "c_vs_b_time_to_goal"), ("path_m", "c_vs_b_path_length")):
        xa, xb, ne = paired_both_success(rows, "c_snn", "b_teacher", key)
        S[name] = summarize_d(xa - xb, xa, xb)
        S[name]["n_episodes_both_success"] = ne
    pv = [S["d_vs_c_success_TOST5"]["p_tost"]] + [S[k]["p_t"] for k in S if k != "d_vs_c_success_TOST5"]
    rej, padj, _, _ = multipletests(pv, method="holm")
    for k, p, r in zip(S, padj, rej):
        S[k]["p_holm"], S[k]["holm_reject"] = float(p), bool(r)
    A["secondary"] = S
    # ---- descriptive extra contrasts (not in a family; reported for completeness)
    X = {}
    for a, b in (("c_snn", "a_kin"), ("d_snn8", "a_kin"), ("d_snn8", "b_teacher"), ("b_teacher", "a_kin")):
        for k in ("collision", "fall", "uJ_per_m_headline", "track_xy"):
            if k == "track_xy" and "a_kin" in (a, b):
                continue
            X[f"{a}_vs_{b}_{k}"] = contrast(UT, a, b, k)
    for a, b in (("d_snn8", "b_teacher"), ("b_teacher", "a_kin"), ("c_snn", "a_kin")):
        for key, name in (("t", "time_to_goal"), ("path_m", "path_length")):
            xa, xb, ne = paired_both_success(rows, a, b, key)
            X[f"{a}_vs_{b}_{name}"] = summarize_d(xa - xb, xa, xb)
            X[f"{a}_vs_{b}_{name}"]["n_episodes_both_success"] = ne
    A["descriptive_contrasts"] = X
    # outcome concordance c vs b (episode level)
    ix = {(r["arm"], r["net"], r["seed"]): r for r in rows}
    cb = np.array([[ix[("c_snn", n, s)]["reached"], ix[("b_teacher", n, s)]["reached"]]
                   for n in range(3) for s in range(BASE + 1000 * n, BASE + 1000 * n + NPER)])
    A["concordance_c_b"] = {"both": int((cb[:, 0] & cb[:, 1]).sum()), "c_only": int((cb[:, 0] & ~cb[:, 1].astype(bool)).sum()),
                            "b_only": int((~cb[:, 0].astype(bool) & cb[:, 1]).sum()),
                            "neither": int(((1 - cb[:, 0]) * (1 - cb[:, 1])).sum())}
    A["wall_s_per_episode"] = {a: float(np.mean([r["wall_s"] for r in rows if r["arm"] == a])) for a in ARMS}
    json.dump(A, open(os.path.join(D, "analysis.json"), "w"), indent=1)
    write_md(A)


def fmt(m, ci, f="{:.1f}"):
    return f"{f.format(m)} [{f.format(ci[0])}, {f.format(ci[1])}]"


def write_md(A):
    d = A["descriptive"]
    L = ["# L-C analysis (pre-registered; `preregistration.json` sha256 937b97fe…)", "",
         "Units: 3 nets × 40 blocks of 25 env seeds = 120 units / arm (3000 episodes / arm), paired by env seed. "
         "Mean [95 % bootstrap CI over units].", "",
         "## Descriptive", "",
         "| arm | success % | collision % | static / dynamic % | fall % | timeout % | time to goal s (succ.) | path m (succ.) | path / (d0 − 0.6) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        x = d[a]
        L.append(f"| {ARM_LABEL[a]} | {fmt(x['success']['mean'], x['success']['ci95'])} | "
                 f"{fmt(x['collision']['mean'], x['collision']['ci95'])} | {x['coll_static']['mean']:.1f} / {x['coll_dynamic']['mean']:.1f} | "
                 f"{fmt(x['fall']['mean'], x['fall']['ci95'])} | {x['timeout']['mean']:.1f} | "
                 f"{fmt(x['time_to_goal']['mean'], x['time_to_goal']['ci95'], '{:.2f}')} | "
                 f"{fmt(x['path_succ']['mean'], x['path_succ']['ci95'], '{:.2f}')} | {x['path_ratio']['mean']:.3f} |")
    L += ["", "## Energy and tracking", "",
          "| arm | nav nJ/decision | walker nJ/step (regs) | **µJ/m headline** | nav part µJ/m | walker part µJ/m | µJ/m both SRAM | µJ/m both regs | track xy m/s | track wz rad/s | settled xy | settled wz |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        x = d[a]
        L.append(f"| {ARM_LABEL[a]} | {x['nav_nj_dec']['mean']:.0f} | {x['walk_nj_step']['mean']:.1f} | "
                 f"**{fmt(x['uJ_per_m_headline']['mean'], x['uJ_per_m_headline']['ci95'], '{:.1f}')}** | "
                 f"{x['uJ_per_m_nav']['mean']:.1f} | {x['uJ_per_m_walk']['mean']:.1f} | {x['uJ_per_m_sram']['mean']:.1f} | "
                 f"{x['uJ_per_m_regs']['mean']:.1f} | {x['track_xy']['mean']:.3f} | {x['track_wz']['mean']:.3f} | "
                 f"{x['track_xy_settled']['mean']:.3f} | {x['track_wz_settled']['mean']:.3f} |")
    L += ["", "Per-net success %: " + "; ".join(
        f"{ARM_LABEL[a]} " + " / ".join(f"{A['per_net_success'][a][n]:.1f}" for n in range(3)) for a in ARMS),
        "", "Falls per net (of 1000): " + "; ".join(
        f"{ARM_LABEL[a]} " + " / ".join(str(A['per_net_fall'][a][n]) for n in range(3)) for a in ARMS), "",
        "## Primary family (Holm over H1–H3)", "",
        "| hypothesis | Δ pts [95 % CI] | test p | Holm p | verdict |", "|---|---|---|---|---|"]
    P = A["primary"]
    h = P["H1_c_vs_b_TOST5"]
    L.append(f"| H1 (c) − (b) success, TOST ±5 | {fmt(h['delta'], h['ci95'], '{:+.1f}')} | TOST {h['p_tost']:.2g} (diff p {h['p_t']:.2g}) | {h['p_holm']:.2g} | {'**equivalent**' if h['supported'] else 'not shown equivalent'} |")
    for k, lab in (("H2_c_vs_a_noninf10", "H2 (c) − (a) success > −10"), ("H3_d_vs_a_noninf10", "H3 (d) − (a) success > −10")):
        h = P[k]
        L.append(f"| {lab} | {fmt(h['delta'], h['ci95'], '{:+.1f}')} | non-inf {h['p_noninf']:.2g} (diff p {h['p_t']:.2g}) | {h['p_holm']:.2g} | {'**within 10 pts**' if h['supported'] else 'not shown'} |")
    L += ["", "## Secondary family (Holm over all rows)", "", "| contrast | a | b | Δ [95 % CI] | p | Holm p |", "|---|---|---|---|---|---|"]
    for k, s in A["secondary"].items():
        p = s.get("p_tost", s["p_t"])
        extra = f" (TOST ±5: {'≡' if s.get('equivalent') else 'not ≡'})" if "p_tost" in s else ""
        f_ = "{:+.3f}" if "track" in k else ("{:+.2f}" if ("time" in k or "path" in k) else "{:+.1f}")
        L.append(f"| {k}{extra} | {s['mean_a']:.3f} | {s['mean_b']:.3f} | {fmt(s['delta'], s['ci95'], f_)} | {p:.2g} | {s['p_holm']:.2g} |")
    L += ["", "## Other paired contrasts (descriptive, no family)", "", "| contrast | Δ [95 % CI] | p (t) |", "|---|---|---|"]
    for k, s in A["descriptive_contrasts"].items():
        f_ = "{:+.3f}" if "track" in k else "{:+.2f}"
        L.append(f"| {k} | {fmt(s['delta'], s['ci95'], f_)} | {s['p_t']:.2g} |")
    c = A["concordance_c_b"]
    L += ["", f"Episode-level outcome concordance (c) vs (b): both reach {c['both']}, only (c) {c['c_only']}, only (b) {c['b_only']}, neither {c['neither']}.",
          "", "Wall time per episode (s): " + ", ".join(f"{a} {v:.2f}" for a, v in A["wall_s_per_episode"].items())]
    open(os.path.join(D, "analysis.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
