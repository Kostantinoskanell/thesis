"""L-B analysis: pre-registered contrasts (preregistration.json) on the evaluation JSONL files.

Primary family (Holm, 8 tests): shift weakRL0.6, metric taskfail (ALL episodes), window late (eps 10-19).
  P1 rm - frozen          P2 rm - rm_noise        P3 cpg_rm - cpg_frozen   P4 cpg_rm - cpg_noise
  P5 rstdp - frozen       P6 dr - frozen          P7 dr - nomft            P8 rm - dr
Verdicts (pre-registered):
  adapts (P1, P3, P5 arms): est < 0, Holm p < .05, 95 % CI upper < 0; AND DiD (late - early) vs its
      reference < 0 with 95 % CI upper < 0; AND gait safety: no-shift taskfail (all eps) arm - reference,
      90 % CI upper < +0.05; AND arm - dr point estimate <= 0 (R4: no worse than DR).
  harms: est > 0 with Holm p < .05.     equivalent: 90 % CI inside +-0.05 (TOST).     else inconclusive.
  P2 / P4 "learning beyond exploration noise": est < 0, Holm p < .05.
  P6 "DR helps": est < 0, Holm p < .05;  P7 "DR data, not extra training": est < 0, Holm p < .05.
Secondary (reported, no Holm verdict): falls, heading drift, forward-speed error (late), DiD for each
adaptive arm, the same 8 contrasts under the secondary shift (own Holm family, labelled secondary),
no-shift costs. Exploratory: ta (ThreshAdapt) vs frozen, everything else.
Also prints a cross-check: paired delta vs the difference of pooled rates (must agree for taskfail).
Run: .venv/bin/python scripts/lb_analysis.py archive/LB_weak_leg/results/eval_*.jsonl
"""
from __future__ import annotations

import json
import zlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

from lb_stats import contrast, did, fmt, holm, load_rows, pooled_rate, unit_table

PRIMARY = "weakRL0.6"
MARGIN = 0.05
CONTRASTS = [("P1", "rm", "frozen"), ("P2", "rm", "rm_noise"), ("P3", "cpg_rm", "cpg_frozen"),
             ("P4", "cpg_rm", "cpg_noise"), ("P5", "rstdp", "frozen"), ("P6", "dr", "frozen"),
             ("P7", "dr", "nomft"), ("P8", "rm", "dr")]
ADAPT_REF = {"rm": "frozen", "cpg_rm": "cpg_frozen", "rstdp": "frozen"}
SECONDARY_METRICS = ["fell", "drift", "drift_surv", "speed_err", "speed_err_surv", "xy_err_surv", "action_jitter",
                     "height_mean"]


def family(rows, shift):
    out = {}
    have = {r["arm"] for r in rows if r["shift"] == shift}
    for cid, a, b in CONTRASTS:
        if a not in have or b not in have:
            continue
        c = contrast(unit_table(rows, a, shift, "taskfail", "late"), unit_table(rows, b, shift, "taskfail", "late"),
                     margin=MARGIN, seed=zlib.crc32(cid.encode()) % 1000)
        pa, _ = pooled_rate(rows, a, shift, "taskfail"); pb, _ = pooled_rate(rows, b, shift, "taskfail")
        c["pooled_diff_check"] = pa - pb
        out[cid] = dict(A=a, B=b, **c)
    ps = [out[k]["p_perm"] for k in out]
    for k, h in zip(out, holm(ps)):
        out[k]["p_holm"] = h
    return out


def verdicts(rows, fam, shift):
    v = {}
    have = {r["arm"] for r in rows}
    noshift = "none" in {r["shift"] for r in rows}
    for cid, d in fam.items():
        sig = d["p_holm"] < 0.05
        if d["tost_equivalent"]:
            base = "equivalent (TOST ±5 pts)"
        elif sig and d["est"] < 0 and d["ci95"][1] < 0:
            base = "lower task failure"
        elif sig and d["est"] > 0:
            base = "higher task failure (harm)"
        else:
            base = "inconclusive"
        v[cid] = dict(contrast=f"{d['A']} - {d['B']}", result=base)
    for arm, ref in ADAPT_REF.items():
        cid = {"rm": "P1", "cpg_rm": "P3", "rstdp": "P5"}[arm]
        if cid not in fam:
            continue
        d = fam[cid]
        dd = did(rows, arm, ref, shift, "taskfail")
        c1 = d["est"] < 0 and d["p_holm"] < 0.05 and d["ci95"][1] < 0
        c2 = dd["est"] < 0 and dd["ci95"][1] < 0
        c3 = None
        if noshift and arm in have:
            try:
                g = contrast(unit_table(rows, arm, "none", "taskfail", "all"), unit_table(rows, ref, "none", "taskfail", "all"))
                c3 = g["ci90"][1] < MARGIN
                v[cid]["gait_safety_noshift"] = g
            except (KeyError, ValueError):
                c3 = None
        c4 = None
        if "dr" in {r["arm"] for r in rows if r["shift"] == shift}:
            x = contrast(unit_table(rows, arm, shift, "taskfail", "late"), unit_table(rows, "dr", shift, "taskfail", "late"))
            c4 = x["est"] <= 0
            v[cid]["vs_dr"] = x
        v[cid].update(did=dd, criteria=dict(effect=c1, learning_curve=c2, gait_safety=c3, no_worse_than_dr=c4),
                      adapts=bool(c1 and c2 and c3 and c4))
    for cid in ("P2", "P4"):
        if cid in fam:
            v[cid]["learning_beyond_noise"] = bool(fam[cid]["est"] < 0 and fam[cid]["p_holm"] < 0.05)
    if "P6" in fam:
        v["P6"]["dr_helps"] = bool(fam["P6"]["est"] < 0 and fam["P6"]["p_holm"] < 0.05)
    if "P7" in fam:
        v["P7"]["dr_data_not_training"] = bool(fam["P7"]["est"] < 0 and fam["P7"]["p_holm"] < 0.05)
    return v


def secondary(rows, shift):
    out = {}
    arms = sorted({r["arm"] for r in rows if r["shift"] == shift})
    for m in SECONDARY_METRICS:
        out[m] = {}
        for a in arms:
            out[m][a] = {w: float(np.nanmean(unit_table(rows, a, shift, m, w))) for w in ("early", "late", "all")}
        for cid, a, b in CONTRASTS + [("X_ta", "ta", "frozen"), ("X_nomft", "nomft", "frozen")]:
            if a in arms and b in arms:
                out[m][cid] = contrast(unit_table(rows, a, shift, m, "late"), unit_table(rows, b, shift, m, "late"))
    out["taskfail_by_window"] = {a: {w: float(np.nanmean(unit_table(rows, a, shift, "taskfail", w))) for w in ("early", "late", "all")}
                                 for a in arms}
    out["did_taskfail"] = {a: did(rows, a, ADAPT_REF.get(a, "frozen") if a not in ("cpg_noise",) else "cpg_frozen", shift, "taskfail")
                           for a in arms if a in ADAPT_REF or a in ("rm_noise", "cpg_noise", "ta")}
    if "ta" in arms:
        out["X_ta_taskfail"] = contrast(unit_table(rows, "ta", shift, "taskfail", "late"),
                                        unit_table(rows, "frozen", shift, "taskfail", "late"), margin=MARGIN)
    return out


def per_command(rows, shift):
    out = {}
    for r in rows:
        if r["shift"] != shift or r["ep"] < 10:
            continue
        k = (r["arm"], r["tag"])
        out.setdefault(k, []).append(r)
    tab = {}
    for (a, t), L in out.items():
        tab.setdefault(a, {})[t] = dict(n=len(L), falls=float(np.mean([x["fell"] for x in L])),
                                        taskfail=float(np.mean([x["fell"] or not (x["xy_err"] <= 0.35) for x in L])),
                                        wz_dev=float(np.nanmean([x["wz_mean"] - x["cmd"][2] for x in L if not x["fell"]] or [np.nan])),
                                        vx=float(np.nanmean([x["vx_body"] for x in L if not x["fell"]] or [np.nan])))
    return tab


def main():
    rows = load_rows(sys.argv[1:])
    shifts = sorted({r["shift"] for r in rows})
    res = dict(files=sys.argv[1:], n_rows=len(rows), shifts=shifts)
    res["primary"] = family(rows, PRIMARY)
    res["verdicts"] = verdicts(rows, res["primary"], PRIMARY)
    res["secondary"] = {PRIMARY: secondary(rows, PRIMARY)}
    res["per_command"] = {PRIMARY: {a: v for a, v in per_command(rows, PRIMARY).items()}}
    for sh in shifts:
        if sh in (PRIMARY, "none"):
            continue
        fam = family(rows, sh)
        res.setdefault("secondary_shift", {})[sh] = dict(family=fam, verdicts=verdicts(rows, fam, sh),
                                                          secondary=secondary(rows, sh))
        res["per_command"][sh] = per_command(rows, sh)
    if "none" in shifts:
        res["noshift"] = {a: dict(taskfail_all=float(np.nanmean(unit_table(rows, a, "none", "taskfail", "all"))),
                                  fell_all=float(np.nanmean(unit_table(rows, a, "none", "fell", "all"))),
                                  xy_err_surv_all=float(np.nanmean(unit_table(rows, a, "none", "xy_err_surv", "all"))))
                          for a in sorted({r["arm"] for r in rows if r["shift"] == "none"})}
    out = os.path.join(ROOT, "archive/LB_weak_leg/results/analysis.json")
    json.dump(res, open(out, "w"), indent=1, default=float)
    print(f"primary family ({PRIMARY}, taskfail late, all episodes):")
    for cid, d in res["primary"].items():
        print(f"  {cid} {d['A']:>10s} - {d['B']:<10s} {fmt(d)}  p {d['p_perm']:.4f}  Holm {d['p_holm']:.4f}  "
              f"[A {100*d['mean_A']:.1f} B {100*d['mean_B']:.1f}; pooled diff {100*d['pooled_diff_check']:+.1f}] per seed "
              f"{[round(100*x, 1) for x in d['per_seed']]}")
    for cid, v in res["verdicts"].items():
        print(f"  {cid}: {v['result']}" + (f"  adapts={v['adapts']} {v['criteria']}" if "adapts" in v else ""))
    for sh, d in res.get("secondary_shift", {}).items():
        print(f"secondary shift {sh}:")
        for cid, c in d["family"].items():
            print(f"  {cid} {c['A']:>10s} - {c['B']:<10s} {fmt(c)}  Holm {c['p_holm']:.4f}")
    print("saved", out)


if __name__ == "__main__":
    main()
