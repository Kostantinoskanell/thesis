"""L-C3 EXPLORATORY analysis (preregistration_amendment1.json): teacher-speed arms x_s2a (PPO) and x_s1 (gain) on the
evaluation seeds, against the confirmatory arms. Reuses scripts/lc3_analysis.py functions unchanged.

Run: .venv/bin/python scripts/lc3_explore.py  -> analysis_exploratory.{json,md}
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from statsmodels.stats.multitest import multipletests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import lc3_analysis as A  # noqa: E402
from lc3_core import D3  # noqa: E402

XARMS = ("x_s2a", "x_s1")
ALL = ("b_teacher", "c_snn", "e_lc2", "n_lc3", "g_tslow") + XARMS
LABEL = {"x_s2a": "(x) S2a PPO speed walker [exploratory]", "x_s1": "(x) S1 gain walker [exploratory]"}


def main():
    rows = A.load_rows(os.path.join(D3, "results", "episodes.jsonl")) + \
        A.load_rows(os.path.join(D3, "results", "episodes_exploratory.jsonl"))
    keys = {(r["arm"], r["net"], r["seed"]) for r in rows}
    assert len(keys) == len(rows) == len(ALL) * 3000, (len(keys), len(rows))
    UT = A.unit_table(rows, ALL)
    us = sorted(UT["b_teacher"])
    out = {"n_episodes_exploratory": sum(r["arm"] in XARMS for r in rows), "descriptive": {}, "pooled": {}}
    for a in XARMS:
        out["descriptive"][a] = {k: {"mean": float(np.nanmean([UT[a][u][k] for u in us])),
                                     "ci95": A.boot_ci([UT[a][u][k] for u in us])}
                                 for k in next(iter(UT[a].values())) if k != "n"}
        R = [r for r in rows if r["arm"] == a]
        tt, pp = sum(r["t"] for r in R), sum(r["path_m"] for r in R)
        out["pooled"][a] = {"speed": pp / tt, "hazard_dyn_100s": 100.0 * sum(r["kind"] == "dynamic" for r in R) / tt,
                            "outcome5_counts": {k: sum(A.outcome5(r) == k for r in R) for k in A.OUTCOMES5}}
    X = {}
    for a in XARMS:
        X[f"{a}_vs_c_success"] = A.contrast(UT, a, "c_snn", "success")
        X[f"{a}_vs_b_success_TOST5"] = A.contrast(UT, a, "b_teacher", "success", A.SUCCESS_MARGIN, "tost")
        X[f"{a}_vs_e_success"] = A.contrast(UT, a, "e_lc2", "success")
    pv = [X[k].get("p_tost", X[k]["p_t"]) for k in X]
    rej, padj, _, _ = multipletests(pv, method="holm")
    for k, p, r in zip(X, padj, rej):
        X[k]["p_holm"], X[k]["holm_reject"] = float(p), bool(r)
    out["family_X"] = X
    Dc = {}
    for a in XARMS:
        for ref in ("e_lc2", "b_teacher", "c_snn"):
            for k in ("speed", "hazard_dyn_100s", "coll_dynamic", "coll_static", "fall", "uJ_per_m", "track_wz", "track_xy"):
                Dc[f"{a}_vs_{ref}_{k}"] = A.contrast(UT, a, ref, k)
        Dc[f"{a}_vs_b_time_to_goal"] = A.both_success(rows, a, "b_teacher", "t")
        Dc[f"{a}_vs_e_time_to_goal"] = A.both_success(rows, a, "e_lc2", "t")
    out["descriptive_contrasts"] = Dc
    ix = {(r["arm"], r["net"], r["seed"]): r for r in rows}
    conc = {}
    for a in XARMS:
        for b in ("e_lc2", "b_teacher"):
            lost = [ix[(a, n, s)] for (aa, n, s) in keys if aa == b and ix[(b, n, s)]["reached"] and not ix[(a, n, s)]["reached"]]
            won = [ix[(b, n, s)] for (aa, n, s) in keys if aa == b and ix[(a, n, s)]["reached"] and not ix[(b, n, s)]["reached"]]
            conc[f"{a}_vs_{b}"] = {"lost": len(lost), "rescued": len(won),
                                   "lost_by": {k: sum(A.outcome5(r) == k for r in lost) for k in A.OUTCOMES5[1:]},
                                   "rescued_from": {k: sum(A.outcome5(r) == k for r in won) for k in A.OUTCOMES5[1:]}}
    out["concordance"] = conc
    json.dump(out, open(os.path.join(D3, "analysis_exploratory.json"), "w"), indent=1)
    f1 = A.f1
    L = ["# L-C3 exploratory teacher-speed arms (amendment 1; EXPLORATORY, not part of the confirmatory families)", "",
         "| arm | success % | static / moving coll. % | fall % | speed m/s | moving coll. /100 s | time to goal s | µJ/m | walker nJ/step |",
         "|---|---|---|---|---|---|---|---|---|"]
    for a in XARMS:
        x = out["descriptive"][a]
        L.append(f"| {LABEL[a]} | {f1(x['success']['mean'], x['success']['ci95'])} | {x['coll_static']['mean']:.1f} / "
                 f"{x['coll_dynamic']['mean']:.1f} | {f1(x['fall']['mean'], x['fall']['ci95'])} | "
                 f"{f1(x['speed']['mean'], x['speed']['ci95'], '{:.3f}')} | {x['hazard_dyn_100s']['mean']:.2f} | "
                 f"{x['time_to_goal']['mean']:.2f} | {x['uJ_per_m']['mean']:.1f} | {x['walk_nj_step']['mean']:.1f} |")
    L += ["", "5-way split: " + "; ".join(f"{a} " + " / ".join(f"{out['descriptive'][a]['o5_' + k]['mean']:.1f}" for k in A.OUTCOMES5)
                                         for a in XARMS) + " (reached / moving / static / fall only / timeout)", "",
          "## Family X (Holm over 6 rows, exploratory)", "", "| contrast | Δ pts [95 % CI] | p | Holm p |", "|---|---|---|---|"]
    for k, s in X.items():
        p = s.get("p_tost", s["p_t"])
        extra = f" (90 % CI {s['ci90'][0]:+.1f}, {s['ci90'][1]:+.1f})" if "ci90" in s else ""
        L.append(f"| {k} | {f1(s['delta'], s['ci95'], '{:+.1f}')}{extra} | {p:.2g} | {s['p_holm']:.2g} |")
    L += ["", "## Descriptive contrasts", "", "| contrast | Δ [95 % CI] | p (t) |", "|---|---|---|"]
    for k, s in Dc.items():
        f_ = "{:+.3f}" if ("speed" in k or "track" in k) else "{:+.2f}"
        L.append(f"| {k} | {f1(s['delta'], s['ci95'], f_)} | {s['p_t']:.2g} |")
    L += ["", "## Concordance", ""] + [f"* {k}: lost {c['lost']} {c['lost_by']}; rescued {c['rescued']} {c['rescued_from']}"
                                       for k, c in conc.items()]
    open(os.path.join(D3, "analysis_exploratory.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
