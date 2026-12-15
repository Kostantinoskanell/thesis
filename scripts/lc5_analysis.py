"""L-C5 analysis (protocol fixed in archive/LC5_terrain_walker_stack/PLAN.md, hash in PLAN.sha256).

Units = (net, block of 25 consecutive env seeds); arms paired by env seed. Unit metric = mean over the block (rates)
or ratio of sums (energy per metre), as L-C (scripts/lc_analysis.py: unit_table / boot / tests imported read-only).
Only units present for every arm of a comparison enter it (complete paired blocks).

  python scripts/lc5_analysis.py [--res archive/LC5_terrain_walker_stack/results]
Writes <res>/analysis.json, <res>/analysis.md, <res>/episodes.csv (flat CSV of all rows).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import lc_analysis as LA  # noqa: E402  (read-only: unit_table, boot_mean_ci, noninf_p)

LA.ARMS = ["a_kin", "b_l9", "c_sstar", "c2_sstar_fl", "t_teacher", "b_l9_ice", "c_sstar_ice", "b_l9_weak", "c_sstar_weak"]
MARGIN = 5.0
D = os.path.join(ROOT, "archive", "LC5_terrain_walker_stack")


def load(res):
    rows = []
    for p in sorted(glob.glob(os.path.join(res, "units", "*.jsonl"))):
        for l in open(p):
            r = json.loads(l)
            r["unit"] = (r["net"], r["block"])
            rows.append(r)
    return rows


def unit_table(rows):
    LA.ARMS = sorted({r["arm"] for r in rows})
    return LA.unit_table(rows)


def paired(UT, a, b, key):
    us = sorted(set(UT.get(a, {})) & set(UT.get(b, {})))
    xa = np.array([UT[a][u][key] for u in us], float)
    xb = np.array([UT[b][u][key] for u in us], float)
    ok = ~(np.isnan(xa) | np.isnan(xb))
    return xa[ok], xb[ok]


def summarize(xa, xb, margin=None):
    d = xa - xb
    n = len(d)
    out = {"n_units": int(n), "mean_a": float(xa.mean()), "mean_b": float(xb.mean()), "delta": float(d.mean()),
           "ci95": LA.boot_mean_ci(d)}
    if n > 1 and d.std(ddof=1) > 0:
        out["p_two_sided"] = float(stats.ttest_rel(xa, xb).pvalue)
        try:
            out["p_wilcoxon"] = float(stats.wilcoxon(d).pvalue)
        except ValueError:
            out["p_wilcoxon"] = float("nan")
    else:
        out["p_two_sided"] = 1.0 if np.allclose(d, 0) else 0.0
    if margin is not None:
        out["p_noninf"] = LA.noninf_p(d, margin) if n > 1 and d.std(ddof=1) > 0 else (0.0 if d.mean() > -margin else 1.0)
        idx = LA.RNG.integers(0, n, size=(LA.NB, n))
        out["ci90"] = [float(v) for v in np.percentile(d[idx].mean(1), [5, 95])]
    return out


def both_success(rows, a, b, key):
    """per-unit mean of key over episodes reached in BOTH arms (LA.paired_both_success)."""
    return LA.paired_both_success(rows, a, b, key)


def ep_ci(x):
    """episode-level Wilson 95 % CI for a rate in % (descriptive)."""
    x = np.asarray(x, float)
    n, k = len(x), x.sum()
    if n == 0:
        return [float("nan")] * 2
    z = 1.959964
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(100 * (c - h)), float(100 * (c + h))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join(D, "results"))
    a = ap.parse_args()
    rows = load(a.res)
    out_dir = os.path.abspath(a.res)
    # flat CSV
    keys = ["arm", "walker", "condition", "scan", "net", "block", "seed", "reached", "collision", "kind", "fell", "timeout",
            "t", "decisions", "ticks", "path_m", "goal_dist0", "final_goal_dist", "track_xy", "track_wz", "track_xy_settled",
            "track_wz_settled", "nav_nj_sram", "nav_nj_regs", "walk_nj_regs", "walk_nj_sram", "base_contacts", "wall_s"]
    with open(os.path.join(a.res, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["arm"], r["net"], r["seed"])):
            w.writerow({k: r.get(k, "") for k in keys})
    UT = unit_table(rows)
    res = {"n_rows": len(rows), "arms": {}}
    METRICS = ["success", "collision", "coll_static", "coll_dynamic", "fall", "timeout", "time_to_goal", "path_succ",
               "track_xy", "track_wz", "track_xy_settled", "track_wz_settled", "nav_nj_dec", "walk_nj_step",
               "uJ_per_m_headline", "uJ_per_m_nav", "uJ_per_m_walk", "uJ_per_m_sram"]
    for arm, U in UT.items():
        R = [r for r in rows if r["arm"] == arm]
        e = {"n_episodes": len(R), "n_units": len(U)}
        for m in METRICS:
            x = np.array([U[u][m] for u in sorted(U)], float)
            x = x[~np.isnan(x)]
            e[m] = {"mean": float(x.mean()) if len(x) else float("nan"),
                    "ci95": LA.boot_mean_ci(x) if len(x) > 1 else [float("nan")] * 2}
        e["per_net_success"] = {n: float(np.mean([r["reached"] for r in R if r["net"] == n]) * 100) for n in (0, 1, 2)
                                if any(r["net"] == n for r in R)}
        e["falls_n"] = int(sum(r["fell"] for r in R))
        e["base_contacts_eps"] = int(sum(1 for r in R if r.get("base_contacts", 0) > 0))
        e["success_wilson"] = ep_ci([r["reached"] for r in R])
        e["fall_wilson"] = ep_ci([r["fell"] for r in R])
        res["arms"][arm] = e

    # ---- primary: (c) - (b) success, non-inferiority at -5 pts
    prim = None
    if "c_sstar" in UT and "b_l9" in UT:
        xa, xb = paired(UT, "c_sstar", "b_l9", "success")
        prim = summarize(xa, xb, MARGIN)
        lo = prim["ci95"][0]
        prim["rule"] = ("non-inferior if one-sided paired t (H0: delta <= -5) p < 0.05 AND the 95 % bootstrap CI "
                        "lower bound > -5 pts")
        prim["non_inferior"] = bool(prim["p_noninf"] < 0.05 and lo > -MARGIN)
        prim["superior_two_sided"] = bool(prim["p_two_sided"] < 0.05 and lo > 0)
    res["primary"] = prim

    # ---- secondary family (Holm)
    sec = []

    def add(name, A, B, key, both=False):
        if A not in UT or B not in UT:
            return
        if both:
            xa, xb, n_ep = both_success(rows, A, B, key)
            s = summarize(xa, xb); s["n_episodes_both"] = int(n_ep)
        else:
            xa, xb = paired(UT, A, B, key)
            s = summarize(xa, xb)
        s.update(name=name, a=A, b=B, key=key)
        sec.append(s)

    add("(c) - (a) success", "c_sstar", "a_kin", "success")
    add("(b) - (a) success", "b_l9", "a_kin", "success")
    add("(c) - (b) fall", "c_sstar", "b_l9", "fall")
    add("(c) - (b) collision", "c_sstar", "b_l9", "collision")
    add("(c) - (b) dynamic collision", "c_sstar", "b_l9", "coll_dynamic")
    add("(c) - (b) static collision", "c_sstar", "b_l9", "coll_static")
    add("(c) - (b) time to goal (both reached)", "c_sstar", "b_l9", "t", both=True)
    add("(c) - (b) tracking xy", "c_sstar", "b_l9", "track_xy")
    add("(c) - (b) tracking wz", "c_sstar", "b_l9", "track_wz")
    add("(c) - (b) uJ/m headline", "c_sstar", "b_l9", "uJ_per_m_headline")
    if sec:
        ps = [s["p_two_sided"] for s in sec]
        holm = multipletests(ps, method="holm")[1]
        for s, h in zip(sec, holm):
            s["p_holm"] = float(h)
    res["secondary"] = sec

    # ---- descriptive (no Holm, no verdict): floor-only-scan arm c2
    desc = []
    for name, A, B, key in [("(c2) - (c) success (floor-only scan vs scan sees obstacles)", "c2_sstar_fl", "c_sstar", "success"),
                            ("(c2) - (c) collision", "c2_sstar_fl", "c_sstar", "collision"),
                            ("(c2) - (c) fall", "c2_sstar_fl", "c_sstar", "fall"),
                            ("(c2) - (b) success", "c2_sstar_fl", "b_l9", "success"),
                            ("(c) - (t) teacher success [anchor; archived L-C t2c_sp - teacher -5.9, L-C2 LC2 - teacher -5.0]", "c_sstar", "t_teacher", "success"),
                            ("(b) - (t) teacher success [anchor]", "b_l9", "t_teacher", "success"),
                            ("(c) - (t) teacher fall", "c_sstar", "t_teacher", "fall"),
                            ("(c) - (t) teacher collision", "c_sstar", "t_teacher", "collision")]:
        if A in UT and B in UT:
            xa, xb = paired(UT, A, B, key)
            s_ = summarize(xa, xb); s_.update(name=name, a=A, b=B, key=key)
            desc.append(s_)
    res["descriptive_c2"] = desc

    # ---- robustness (descriptive): per condition (c) - (b)
    rob = []
    for cond in ("ice", "weak"):
        A, B = f"c_sstar_{cond}", f"b_l9_{cond}"
        for key in ("success", "fall", "collision", "track_xy", "track_wz"):
            if A in UT and B in UT:
                xa, xb = paired(UT, A, B, key)
                s = summarize(xa, xb)
                s.update(condition=cond, key=key, a=A, b=B)
                rob.append(s)
    res["robustness"] = rob
    json.dump(res, open(os.path.join(out_dir, "analysis.json"), "w"), indent=1, default=float)

    # ---- markdown
    L = ["# L-C5 analysis (auto-generated by scripts/lc5_analysis.py)", "",
         f"Rows: {len(rows)}. Units = (net, block of 25 seeds); mean [95 % bootstrap CI over units].", "",
         "| arm | episodes | success % | collision % (static / dynamic) | fall % | timeout % | time to goal s | track xy m/s | track wz rad/s | walker nJ/step | uJ/m (headline) | uJ/m nav / walker |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f1 = lambda e, m, d=1: f"{e[m]['mean']:.{d}f} [{e[m]['ci95'][0]:.{d}f}, {e[m]['ci95'][1]:.{d}f}]"
    for arm in LA.ARMS:
        if arm not in res["arms"]:
            continue
        e = res["arms"][arm]
        L.append(f"| {arm} | {e['n_episodes']} | {f1(e, 'success')} | {f1(e, 'collision')} ({e['coll_static']['mean']:.1f} / "
                 f"{e['coll_dynamic']['mean']:.1f}) | {f1(e, 'fall')} | {e['timeout']['mean']:.1f} | {f1(e, 'time_to_goal', 2)} | "
                 f"{f1(e, 'track_xy', 3)} | {f1(e, 'track_wz', 3)} | {e['walk_nj_step']['mean']:.1f} | {f1(e, 'uJ_per_m_headline')} | "
                 f"{e['uJ_per_m_nav']['mean']:.1f} / {e['uJ_per_m_walk']['mean']:.1f} |")
    L += ["", "Per-net success (nets 0 / 1 / 2): " + "; ".join(
        f"{arm} " + " / ".join(f"{v:.1f}" for v in res['arms'][arm]['per_net_success'].values()) for arm in res["arms"]), ""]
    if prim:
        L += ["## Primary: (c) S_star − (b) L9 success, non-inferiority at −5 pts", "",
              f"Δ = **{prim['delta']:+.1f} pts** [95 % CI {prim['ci95'][0]:+.1f}, {prim['ci95'][1]:+.1f}] over {prim['n_units']} paired units; "
              f"one-sided non-inferiority p = {prim['p_noninf']:.2g}; two-sided p = {prim['p_two_sided']:.2g}. "
              f"Rule: {prim['rule']}. **Non-inferior: {prim['non_inferior']}**.", ""]
    if sec:
        L += ["## Secondary family (Holm over the rows below)", "", "| contrast | n units | Δ [95 % CI] | p | Holm p |", "|---|---|---|---|---|"]
        for s in sec:
            L.append(f"| {s['name']} | {s['n_units']} | {s['delta']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] | {s['p_two_sided']:.2g} | {s['p_holm']:.2g} |")
    if desc:
        L += ["", "## Descriptive contrasts: floor-only-scan arm (c2) and the MLP-teacher anchor (t); no tests, no verdicts", "", "| contrast | n units | Δ [95 % CI] |", "|---|---|---|"]
        for s_ in desc:
            L.append(f"| {s_['name']} | {s_['n_units']} | {s_['delta']:+.3f} [{s_['ci95'][0]:+.3f}, {s_['ci95'][1]:+.3f}] |")
    if rob:
        L += ["", "## Robustness (descriptive, no tests claimed)", "", "| condition | metric | (c) S_star | (b) L9 | Δ (c) − (b) [95 % CI] | n units |", "|---|---|---|---|---|---|"]
        for s in rob:
            L.append(f"| {s['condition']} | {s['key']} | {s['mean_a']:.3f} | {s['mean_b']:.3f} | {s['delta']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] | {s['n_units']} |")
    open(os.path.join(out_dir, "analysis.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
