"""L-C4 pre-registered analysis (archive/LC4_turn_tracking/preregistration.json).

results/episodes.jsonl (5 arms x 3 nets x 1000 env seeds 103000+1000k+i) -> analysis_fullstack.{json,md}.
Units = (net, block of 25 consecutive seeds) = 120 per arm, paired by env seed (L-C protocol). Reuses the L-C3 analysis
functions (scripts/lc3_analysis.py, read-only) and adds the in-stack turn metrics of the L-C4 recorder.
Run: .venv/bin/python scripts/lc4_analysis.py [episodes.jsonl]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from statsmodels.stats.multitest import multipletests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import lc3_analysis as A3  # noqa: E402
from lc4_core import ARM4_LABEL, ARMS4, D4  # noqa: E402

BASE, NPER = 103000, 1000
TURN_KEYS = ("turn_wz_signed", "turn_vx", "fwd_vx", "onset_wz_0_1", "onset_wz_2_4")


def turn_unit(R):
    T = sum(r["turn_ticks"] for r in R); F = sum(r["fwd_ticks"] for r in R)
    w = lambda k, n: sum(r[k] * r[n] for r in R if r[n] > 0) / max(sum(r[n] for r in R), 1)
    an = np.sum([r["turn_age_n"] for r in R], 0); asum = np.sum([r["turn_age_wz_sum"] for r in R], 0)
    return {"turn_wz_signed": w("turn_wz_signed", "turn_ticks") if T else np.nan,
            "turn_vx": w("turn_vx", "turn_ticks") if T else np.nan, "fwd_vx": w("fwd_vx", "fwd_ticks") if F else np.nan,
            "onset_wz_0_1": asum[0] / an[0] if an[0] else np.nan, "onset_wz_2_4": asum[1] / an[1] if an[1] else np.nan,
            "turn_frac": T / sum(r["ticks"] for r in R)}


def load(path=None):
    rows = A3.load_rows(path or os.path.join(D4, "results", "episodes.jsonl"), base=BASE)
    return rows


def fullstack(path=None):
    rows = load(path)
    keys = {(r["arm"], r["net"], r["seed"]) for r in rows}
    assert len(rows) == len(keys) == len(ARMS4) * 3 * NPER, (len(rows), len(keys))
    UT = A3.unit_table(rows, ARMS4)
    by = {}
    for r in rows:
        by.setdefault((r["arm"], r["unit"]), []).append(r)
    for (a, u), R in by.items():
        UT[a][u].update(turn_unit(R))
    us = sorted(UT["b_teacher"])
    out = {"n_episodes": len(rows), "n_units_per_arm": len(us), "descriptive": {}}
    for a in ARMS4:
        out["descriptive"][a] = {k: {"mean": float(np.nanmean([UT[a][u][k] for u in us])),
                                     "ci95": A3.boot_ci([UT[a][u][k] for u in us])}
                                 for k in UT[a][us[0]] if k != "n"}
    out["per_net_success"] = {a: {n: float(np.mean([r["reached"] for r in rows if r["arm"] == a and r["net"] == n]) * 100)
                                  for n in range(3)} for a in ARMS4}
    # primary (Holm over 2)
    P1 = A3.contrast(UT, "y_lc4", "e_lc2", "success")
    P2 = A3.contrast(UT, "y_lc4", "b_teacher", "success", A3.SUCCESS_MARGIN, "tost")
    rej, padj, _, _ = multipletests([P1["p_t"], P2["p_tost"]], method="holm")
    P1["p_holm"], P1["supported"] = float(padj[0]), bool(rej[0] and P1["delta"] > 0)
    P2["p_holm"], P2["supported"] = float(padj[1]), bool(rej[1])
    out["primary"] = {"P1_y_vs_e_diff": P1, "P2_y_vs_b_TOST5": P2}
    out["verdict"] = ("closes the gap (equivalent to the teacher)" if P2["supported"] else
                      "improves on LC2" if P1["supported"] else "does not improve on LC2")
    S = {"y_vs_e_turn_wz_signed": A3.contrast(UT, "y_lc4", "e_lc2", "turn_wz_signed"),
         "y_vs_e_onset_wz_2_4": A3.contrast(UT, "y_lc4", "e_lc2", "onset_wz_2_4"),
         "y_vs_e_track_wz": A3.contrast(UT, "y_lc4", "e_lc2", "track_wz"),
         "y_vs_e_fall": A3.contrast(UT, "y_lc4", "e_lc2", "fall"),
         "y_vs_e_hazard_dyn_100s": A3.contrast(UT, "y_lc4", "e_lc2", "hazard_dyn_100s"),
         "y_vs_e_coll_static": A3.contrast(UT, "y_lc4", "e_lc2", "coll_static"),
         "y_vs_e_uJ_per_m": A3.contrast(UT, "y_lc4", "e_lc2", "uJ_per_m"),
         "y_vs_c_success": A3.contrast(UT, "y_lc4", "c_snn", "success"),
         "g_vs_b_success": A3.contrast(UT, "g_tslow", "b_teacher", "success")}
    rej, padj, _, _ = multipletests([s["p_t"] for s in S.values()], method="holm")
    for k, p, r in zip(S, padj, rej):
        S[k]["p_holm"], S[k]["holm_reject"] = float(p), bool(r)
    out["secondary"] = S
    D = {}
    for a, b in (("y_lc4", "b_teacher"), ("e_lc2", "b_teacher"), ("c_snn", "b_teacher"), ("y_lc4", "c_snn")):
        for k in ("success", "turn_wz_signed", "onset_wz_0_1", "onset_wz_2_4", "turn_vx", "fwd_vx", "speed", "fall",
                  "coll_dynamic", "coll_static", "hazard_dyn_100s", "track_wz", "track_xy"):
            D[f"{a}_vs_{b}_{k}"] = A3.contrast(UT, a, b, k)
    D["y_vs_e_time_to_goal"] = A3.both_success(rows, "y_lc4", "e_lc2", "t")
    D["y_vs_e_speed"] = A3.contrast(UT, "y_lc4", "e_lc2", "speed")
    D["y_vs_e_walk_nj_step"] = A3.contrast(UT, "y_lc4", "e_lc2", "walk_nj_step")
    out["descriptive_contrasts"] = D
    ix = {(r["arm"], r["net"], r["seed"]): r for r in rows}
    conc = {}
    for a, b in (("y_lc4", "e_lc2"), ("y_lc4", "b_teacher"), ("y_lc4", "c_snn")):
        lost = [ix[(a, n, s)] for n in range(3) for s in range(BASE + 1000 * n, BASE + 1000 * n + NPER)
                if ix[(b, n, s)]["reached"] and not ix[(a, n, s)]["reached"]]
        won = [ix[(b, n, s)] for n in range(3) for s in range(BASE + 1000 * n, BASE + 1000 * n + NPER)
               if ix[(a, n, s)]["reached"] and not ix[(b, n, s)]["reached"]]
        conc[f"{a}_vs_{b}"] = {"lost": len(lost), "rescued": len(won),
                               "lost_by": {k: sum(A3.outcome5(r) == k for r in lost) for k in A3.OUTCOMES5[1:]},
                               "rescued_from": {k: sum(A3.outcome5(r) == k for r in won) for k in A3.OUTCOMES5[1:]}}
    out["concordance"] = conc
    json.dump(out, open(os.path.join(D4, "analysis_fullstack.json"), "w"), indent=1)
    f1, d = A3.f1, out["descriptive"]
    L = ["# L-C4 full-stack analysis (pre-registered)", "",
         f"{len(rows)} episodes; 120 units per arm (net x 40 blocks of 25 seeds), paired by env seed. Mean [95 % CI].", "",
         "| arm | success % | moving / static coll. % | fall % | speed | moving coll./100 s | turn yaw → cmd rad/s | onset yaw 0–1 / 2–4 ticks | turn vx | fwd vx | µJ/m | walker nJ/step |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in ARMS4:
        x = d[a]
        L.append(f"| {ARM4_LABEL[a]} | {f1(x['success']['mean'], x['success']['ci95'])} | {x['coll_dynamic']['mean']:.1f} / {x['coll_static']['mean']:.1f} | "
                 f"{f1(x['fall']['mean'], x['fall']['ci95'])} | {x['speed']['mean']:.3f} | {x['hazard_dyn_100s']['mean']:.2f} | "
                 f"{f1(x['turn_wz_signed']['mean'], x['turn_wz_signed']['ci95'], '{:.3f}')} | {x['onset_wz_0_1']['mean']:.2f} / {x['onset_wz_2_4']['mean']:.2f} | "
                 f"{x['turn_vx']['mean']:.3f} | {x['fwd_vx']['mean']:.3f} | {x['uJ_per_m']['mean']:.1f} | {x['walk_nj_step']['mean']:.1f} |")
    L += ["", "5-way split (reached / moving / static / fall only / timeout): " + "; ".join(
        f"{a} " + " / ".join(f"{d[a]['o5_' + k]['mean']:.1f}" for k in A3.OUTCOMES5) for a in ARMS4), "",
          "Per-net success: " + "; ".join(f"{a} " + " / ".join(f"{out['per_net_success'][a][n]:.1f}" for n in range(3)) for a in ARMS4), "",
          "## Primary (Holm over 2)", "", "| hypothesis | Δ pts [95 % CI] | p | Holm p | supported |", "|---|---|---|---|---|",
          f"| P1 (y) − (e) success | {f1(P1['delta'], P1['ci95'], '{:+.1f}')} | t {P1['p_t']:.2g} (Wilcoxon {P1['p_wilcoxon']:.2g}) | {P1['p_holm']:.2g} | {P1['supported']} |",
          f"| P2 (y) − (b) success, TOST ±5 | {f1(P2['delta'], P2['ci95'], '{:+.1f}')} (90 % CI {P2['ci90'][0]:+.1f}, {P2['ci90'][1]:+.1f}) | TOST {P2['p_tost']:.2g} | {P2['p_holm']:.2g} | {P2['supported']} |",
          "", f"Verdict: **{out['verdict']}**", "", "## Secondary (Holm over 9)", "", "| contrast | Δ [95 % CI] | p | Holm p |", "|---|---|---|---|"]
    for k, s in S.items():
        L.append(f"| {k} | {f1(s['delta'], s['ci95'], '{:+.3f}')} | {s['p_t']:.2g} | {s['p_holm']:.2g} |")
    L += ["", "## Descriptive contrasts", "", "| contrast | Δ [95 % CI] | p |", "|---|---|---|"]
    for k, s in D.items():
        L.append(f"| {k} | {f1(s['delta'], s['ci95'], '{:+.3f}')} | {s['p_t']:.2g} |")
    L += ["", "## Concordance", ""] + [f"* {k}: lost {c['lost']} {c['lost_by']}; rescued {c['rescued']} {c['rescued_from']}" for k, c in conc.items()]
    open(os.path.join(D4, "analysis_fullstack.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return out


if __name__ == "__main__":
    fullstack(*sys.argv[1:])
