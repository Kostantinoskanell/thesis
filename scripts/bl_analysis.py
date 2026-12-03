"""BL analysis: pre-registered contrasts (preregistration.json) + analysis-only extras.

  .venv/bin/python scripts/bl_analysis.py main      -> analysis/main.json, analysis/main.md
  .venv/bin/python scripts/bl_analysis.py extras    -> analysis/split5_archives.md/.json, analysis/da_n3.md/.json
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "archive"
D = A / "BL_deadlock_baselines"
OUTD = D / "analysis"
CATS = ["success", "timeout", "static", "dynamic", "fall"]
DOOR = {86, 93, 90, 37, 88}
REF = {"e1": "P4_dr_ceiling/ref_pc2/e1/episodes_e1.csv",
       "cmd_latency": "P4_dr_ceiling/ref_pc2/cmd_latency/episodes_cmd_latency.csv",
       "steer_bias": "P4_dr_ceiling/ref_pc2/steer_bias/episodes_steer_bias.csv",
       "none": "P4_dr_ceiling/ref_pc2/none/episodes_none.csv",
       "drop": "DA_device_plasticity/grid_t1/episodes_grid_t1.csv"}
BOOT = 10000


def cat5(r):
    if int(r["reached"]):
        return "success"
    if int(r["collision"]):
        return "dynamic" if r["collision_kind"] == "dynamic" else "static"
    if int(r["fell"]):
        return "fall"
    return "timeout"


def load(path, keep=None):
    """{arm: {unit: [rows]}}, unit = (net, seed)."""
    d = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(path)):
        if keep and r["controller"] not in keep:
            continue
        d[r["controller"]][(int(r["net"]), int(r["seed"]))].append(r)
    return d


def unit_rates(rows_by_unit, units=None):
    """{unit: {cat: pct}} (+ 'deadlock_to', 'wander_to', 'still5' when the BL columns exist)."""
    out = {}
    for u, rows in rows_by_unit.items():
        if units is not None and u not in units:
            continue
        n = len(rows)
        c = {k: 0 for k in CATS}
        for r in rows:
            c[cat5(r)] += 1
        res = {k: 100.0 * v / n for k, v in c.items()}
        if "max_still_s" in rows[0]:
            dl = sum(1 for r in rows if cat5(r) == "timeout" and float(r["max_still_s"]) >= 5.0)
            res["deadlock_to"] = 100.0 * dl / n
            res["wander_to"] = res["timeout"] - res["deadlock_to"]
            res["still5"] = 100.0 * sum(float(r["max_still_s"]) >= 5.0 for r in rows) / n
        res["_n"] = n
        out[u] = res
    return out


def boot_ci(x, rng):
    x = np.asarray(x)
    idx = rng.integers(0, len(x), (BOOT, len(x)))
    m = x[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def contrast(ra, rb, units=None, cats=CATS, bound=5.0):
    """a - b, paired over shared units. ra/rb from unit_rates."""
    us = sorted(set(ra) & set(rb) & (set(units) if units is not None else set(ra)))
    rng = np.random.default_rng(0)
    out = {"n_units": len(us)}
    for k in cats:
        if k not in ra[us[0]] or k not in rb[us[0]]:
            continue
        x = np.array([ra[u][k] - rb[u][k] for u in us])
        e = {"mean_a": float(np.mean([ra[u][k] for u in us])), "mean_b": float(np.mean([rb[u][k] for u in us])),
             "diff": float(x.mean()), "ci": boot_ci(x, rng)}
        if k == "success":
            sd = x.std(ddof=1)
            se = sd / np.sqrt(len(x))
            df = len(x) - 1
            if se > 0:
                t = x.mean() / se
                e["p"] = float(2 * stats.t.sf(abs(t), df))
                p_lo = stats.t.sf((x.mean() + bound) / se, df)       # H0: diff <= -bound
                p_hi = stats.t.cdf((x.mean() - bound) / se, df)      # H0: diff >= +bound
                e["tost_p"] = float(max(p_lo, p_hi))
                try:
                    e["wilcoxon_p"] = float(stats.wilcoxon(x).pvalue)
                except ValueError:
                    e["wilcoxon_p"] = 1.0
                e["mde80"] = float((stats.t.ppf(0.975, df) + stats.t.ppf(0.8, df)) * se)
                e["t_ci"] = [float(x.mean() - stats.t.ppf(0.975, df) * se),
                             float(x.mean() + stats.t.ppf(0.975, df) * se)]
            else:
                e.update(p=1.0, tost_p=0.0 if abs(x.mean()) < bound else 1.0, wilcoxon_p=1.0, mde80=0.0)
        out[k] = e
    return out


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj.tolist()


def frac_matched(rbrk, rpl, rfr, units, rng):
    """(breaker - Frozen) / (plastic - Frozen) with a unit bootstrap CI (ratio of means)."""
    us = sorted(set(rbrk) & set(rpl) & set(rfr) & set(units))
    b = np.array([rbrk[u]["success"] - rfr[u]["success"] for u in us])
    p = np.array([rpl[u]["success"] - rfr[u]["success"] for u in us])
    idx = rng.integers(0, len(us), (BOOT, len(us)))
    r = b[idx].mean(1) / p[idx].mean(1)
    return {"frac": float(b.mean() / p.mean()), "ci": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]}


def slopes(rows_by_unit, units=None):
    """unit-level OLS slope of success over episode index (pts / episode) + first5/last5 success."""
    sl, f5, l5 = {}, {}, {}
    for u, rows in rows_by_unit.items():
        if units is not None and u not in units:
            continue
        ep = np.array([int(r["ep"]) for r in rows]); y = 100.0 * np.array([int(r["reached"]) for r in rows])
        sl[u] = float(np.polyfit(ep, y, 1)[0])
        f5[u] = float(y[ep < 5].mean()); l5[u] = float(y[ep >= 25].mean())
    return sl, f5, l5


# --------------------------------------------------------------------------- main
def main():
    OUTD.mkdir(exist_ok=True)
    ch = json.loads((D / "choice.json").read_text())["choice"]
    ESC, NOI = "+escape", "+noise"
    res = {"choice": ch}
    data = {}
    for exp in ("e1", "drop", "cmd_latency", "steer_bias", "none"):
        p = D / "eval" / exp / f"episodes_{exp}.csv"
        if not p.exists():
            continue
        new = load(p)
        ref = load(A / REF[exp], keep={"Frozen SNNv2", "ThreshAdapt SNNv2", "Frozen SNN", "e-prop SNN"})
        rr = D / "eval_ref" / exp / f"episodes_{exp}.csv"           # S3 re-runs (BL columns)
        rerun = load(rr) if rr.exists() else {}
        nref = len(next(iter(ref.values())))
        want = {"e1": 3}.get(exp, 2)
        if len(new) < want or any(len(v) < nref or any(len(x) < 30 for x in v.values()) for v in new.values()):
            print(f"[skip {exp}: incomplete]", file=sys.stderr)
            continue
        if rerun and any(len(v) < nref or any(len(x) < 30 for x in v.values()) for v in rerun.values()):
            print(f"[{exp}: re-run incomplete, ignored]", file=sys.stderr)
            rerun = {}
        data[exp] = (new, ref, rerun)
    fam = {"e1": ("Frozen SNNv2", "ThreshAdapt SNNv2"), "drop": ("Frozen SNN", "e-prop SNN"),
           "cmd_latency": ("Frozen SNNv2", "ThreshAdapt SNNv2"), "steer_bias": ("Frozen SNNv2", "ThreshAdapt SNNv2"),
           "none": ("Frozen SNNv2", "ThreshAdapt SNNv2")}
    rng = np.random.default_rng(1)

    def rates(exp, units=None):
        new, ref, rerun = data[exp]
        fr, pl = fam[exp]
        r = {"Frozen": unit_rates(ref[fr], units), "plastic": unit_rates(ref[pl], units),
             "escape": unit_rates(new[fr + ESC], units), "noise": unit_rates(new[fr + NOI], units)}
        if exp == "e1" and "ThreshAdapt SNNv2" + ESC in new:
            r["TA+escape"] = unit_rates(new["ThreshAdapt SNNv2" + ESC], units)
        return r

    # ---- primary
    prim, labels = [], []
    for exp in ("e1", "drop"):
        if exp not in data:
            continue
        r = rates(exp)
        for a, b in (("escape", "Frozen"), ("noise", "Frozen"), ("plastic", "escape"), ("plastic", "noise")):
            c = contrast(r[a], r[b]); labels.append(f"{exp}: {a} - {b}"); prim.append(c)
        res.setdefault("frac_matched", {})[exp] = {k: frac_matched(r[k], r["plastic"], r["Frozen"], r["Frozen"], rng)
                                                   for k in ("escape", "noise")}
        res.setdefault("arm_rates", {})[exp] = {k: {c: float(np.mean([v[c] for v in r[k].values()])) for c in CATS}
                                                for k in r}
    if prim:
        hp = holm([c["success"]["p"] for c in prim])
        eq_idx = [i for i, l in enumerate(labels) if "plastic" in l]
        ht = holm([prim[i]["success"]["tost_p"] for i in eq_idx])
        for i, c in enumerate(prim):
            c["success"]["p_holm"] = hp[i]
        for j, i in enumerate(eq_idx):
            s = prim[i]["success"]; s["tost_p_holm"] = ht[j]
            eq = ht[j] < 0.05
            if s["p_holm"] < 0.05 and s["diff"] > 0:
                v = "plastic better" + (" (and equivalent within +-5)" if eq else "")
            elif s["p_holm"] < 0.05 and s["diff"] < 0:
                v = "breaker better" + (" (and equivalent within +-5)" if eq else "")
            else:
                v = "equivalent" if eq else "inconclusive"
            s["verdict"] = v
        res["primary"] = dict(zip(labels, prim))
    # ---- S1, S5
    if "e1" in data:
        r = rates("e1")
        if "TA+escape" in r:
            s1 = {"TA+escape - escape": contrast(r["TA+escape"], r["escape"]),
                  "TA+escape - ThreshAdapt": contrast(r["TA+escape"], r["plastic"])}
            for c, p in zip(s1.values(), holm([c["success"]["p"] for c in s1.values()])):
                c["success"]["p_holm"] = p
            res["S1"] = s1
        static_units = {u for u in r["Frozen"] if e1_layout_of(u[1]) not in DOOR}
        r5 = rates("e1", static_units)
        s5 = {}
        for a, b in (("escape", "Frozen"), ("noise", "Frozen"), ("plastic", "escape"), ("plastic", "noise"),
                     ("plastic", "Frozen"), ("TA+escape", "escape")):
            if a in r5:
                s5[f"{a} - {b}"] = contrast(r5[a], r5[b])
        res["S5_no_sliding_door"] = s5
        # S6 learning curves
        new, ref, _ = data["e1"]
        s6 = {}
        for k, rows in (("Frozen", ref["Frozen SNNv2"]), ("ThreshAdapt", ref["ThreshAdapt SNNv2"]),
                        ("escape", new["Frozen SNNv2" + ESC]), ("noise", new["Frozen SNNv2" + NOI]),
                        ("TA+escape", new.get("ThreshAdapt SNNv2" + ESC, {}))):
            if not rows:
                continue
            sl, f5, l5 = slopes(rows)
            s6[k] = {"slope_pts_per_ep": float(np.mean(list(sl.values()))), "ci": boot_ci(list(sl.values()), rng),
                     "first5": float(np.mean(list(f5.values()))), "last5": float(np.mean(list(l5.values())))}
            s6[k]["_sl"] = sl
        for k in [k for k in s6 if k not in ("Frozen",)]:
            us = sorted(set(s6[k]["_sl"]) & set(s6["Frozen"]["_sl"]))
            x = [s6[k]["_sl"][u] - s6["Frozen"]["_sl"][u] for u in us]
            s6[k]["slope_minus_frozen"] = float(np.mean(x)); s6[k]["slope_minus_frozen_p"] = float(stats.ttest_1samp(x, 0).pvalue)
        for k in s6:
            s6[k].pop("_sl")
        res["S6_e1_learning_curve"] = s6
    if "drop" in data:
        new, ref, _ = data["drop"]
        s6 = {}
        for k, rows in (("Frozen", ref["Frozen SNN"]), ("e-prop", ref["e-prop SNN"]),
                        ("escape", new["Frozen SNN" + ESC]), ("noise", new["Frozen SNN" + NOI])):
            sl, f5, l5 = slopes(rows)
            s6[k] = {"slope_pts_per_ep": float(np.mean(list(sl.values()))), "ci": boot_ci(list(sl.values()), rng),
                     "first5": float(np.mean(list(f5.values()))), "last5": float(np.mean(list(l5.values())))}
        res["S6_drop_learning_curve"] = s6
    # ---- S4
    s4, lab4 = [], []
    for exp in ("cmd_latency", "steer_bias", "none"):
        if exp not in data:
            continue
        r = rates(exp)
        for a, b in (("escape", "Frozen"), ("noise", "Frozen"), ("plastic", "escape"), ("plastic", "noise")):
            s4.append(contrast(r[a], r[b])); lab4.append(f"{exp}: {a} - {b}")
        res.setdefault("arm_rates", {})[exp] = {k: {c: float(np.mean([v[c] for v in r[k].values()])) for c in CATS}
                                                for k in r}
        res.setdefault("plastic_minus_frozen", {})[exp] = contrast(r["plastic"], r["Frozen"])
    if s4:
        for c, p in zip(s4, holm([c["success"]["p"] for c in s4])):
            c["success"]["p_holm"] = p
        res["S4"] = dict(zip(lab4, s4))
    for exp in ("e1", "drop"):
        if exp in data:
            r = rates(exp)
            res.setdefault("plastic_minus_frozen", {})[exp] = contrast(r["plastic"], r["Frozen"])
    # ---- S3 deadlock relabel (BL-column rows: new arms + re-run references)
    s3 = {}
    for exp, (new, ref, rerun) in data.items():
        e = {}
        for arm, rows in list(new.items()) + list(rerun.items()):
            ur = unit_rates(rows)
            if "deadlock_to" not in next(iter(ur.values())):
                continue
            e[arm] = {k: float(np.mean([v[k] for v in ur.values()])) for k in
                      ("success", "timeout", "deadlock_to", "wander_to", "still5")}
            e[arm]["n_units"] = len(ur)
            e[arm]["override_pct"] = float(100 * np.mean([int(r["n_override"]) / int(r["steps"])
                                                          for rs in rows.values() for r in rs]))
            e[arm]["escapes_per_ep"] = float(np.mean([int(r["n_escape"]) for rs in rows.values() for r in rs]))
        s3[exp] = e
        if rerun:  # bit-identity of the re-runs against the archived reference rows
            n = same = 0
            for arm, rows in rerun.items():
                for u, rs in rows.items():
                    refrows = {int(x["ep"]): x for x in ref.get(arm, {}).get(u, [])}
                    for x in rs:
                        y = refrows.get(int(x["ep"]))
                        if y is None:
                            continue
                        n += 1
                        same += all(x[k] == y[k] for k in ("reached", "collision", "collision_kind", "fell", "steps"))
            s3[exp]["_rerun_identity"] = {"compared": n, "identical": same}
    res["S3_deadlock"] = s3
    (OUTD / "main.json").write_text(json.dumps(res, indent=1))
    write_md(res)


def f1(x):
    return f"{x:+.1f}"


def ci(c):
    return f"{c['diff']:+.1f} [{c['ci'][0]:+.1f}, {c['ci'][1]:+.1f}]"


def write_md(res):
    L = ["# BL analysis (generated by scripts/bl_analysis.py main)", ""]
    L += ["Chosen breakers: " + "; ".join(f"{k}: `{v['config']}`" for k, v in res["choice"].items()), ""]
    if "arm_rates" in res:
        L += ["## Arm rates (% of episodes, mean over units; 5-way exclusive split)", "",
              "| exp | arm | success | timeout | static | moving | fall |", "|---|---|---|---|---|---|---|"]
        for exp, d in res["arm_rates"].items():
            for arm, v in d.items():
                L.append(f"| {exp} | {arm} | " + " | ".join(f"{v[c]:.1f}" for c in CATS) + " |")
        L.append("")

    def block(title, dd, holm_key="p_holm"):
        L.extend([f"## {title}", "",
                  "| contrast | n | Δ success [95% CI] | p (Holm) | TOST ±5 p (Holm) | Δ timeout | Δ static | Δ moving | Δ fall | verdict |",
                  "|---|---|---|---|---|---|---|---|---|---|"])
        for k, c in dd.items():
            s = c["success"]
            ph = s.get(holm_key, s["p"])
            tp = f"{s['tost_p']:.3g}" + (f" ({s['tost_p_holm']:.3g})" if "tost_p_holm" in s else "")
            L.append(f"| {k} | {c['n_units']} | {ci(s)} | {s['p']:.2g} ({ph:.2g}) | {tp} | " +
                     " | ".join(ci(c[x]) for x in ("timeout", "static", "dynamic", "fall")) +
                     f" | {s.get('verdict', '')} |")
        L.append("")
    if "primary" in res:
        block("Primary (Holm over 8; TOST Holm over the 4 plastic-minus-breaker rows)", res["primary"])
        L += ["Fraction of the plastic gain matched by the breaker: " +
              "; ".join(f"{e} {k} {v['frac']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]"
                        for e, d in res["frac_matched"].items() for k, v in d.items()), ""]
    if "plastic_minus_frozen" in res:
        block("Reference: plastic − Frozen (archived rows, 5-way split)", res["plastic_minus_frozen"])
    if "S1" in res:
        block("S1: does ThreshAdapt add anything once deadlocks are broken? (E1, Holm over 2)", res["S1"])
    if "S5_no_sliding_door" in res:
        block("S5: E1 without the 5 sliding-door layouts (45 units; unadjusted p)", res["S5_no_sliding_door"])
    if "S4" in res:
        block("S4: other shifts (Holm over 12)", res["S4"])
    for key in ("S6_e1_learning_curve", "S6_drop_learning_curve"):
        if key in res:
            L += [f"## {key}", "", "| arm | slope (pts/episode) [95% CI] | first 5 eps | last 5 eps | slope − Frozen (p) |",
                  "|---|---|---|---|---|"]
            for k, v in res[key].items():
                sm = f"{v['slope_minus_frozen']:+.3f} ({v['slope_minus_frozen_p']:.2g})" if "slope_minus_frozen" in v else ""
                L.append(f"| {k} | {v['slope_pts_per_ep']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] | "
                         f"{v['first5']:.1f} | {v['last5']:.1f} | {sm} |")
            L.append("")
    if res.get("S3_deadlock"):
        L += ["## S3: deadlock relabel (timeouts with a ≥ 5 s standstill within 0.10 m)", "",
              "| exp | arm | success | timeout | deadlock timeout | wandering timeout | any ≥5 s standstill | overridden decisions % | escapes / ep |",
              "|---|---|---|---|---|---|---|---|---|"]
        for exp, d in res["S3_deadlock"].items():
            for arm, v in d.items():
                if arm.startswith("_"):
                    continue
                L.append(f"| {exp} | {arm} | {v['success']:.1f} | {v['timeout']:.1f} | {v['deadlock_to']:.1f} | "
                         f"{v['wander_to']:.1f} | {v['still5']:.1f} | {v['override_pct']:.2f} | {v['escapes_per_ep']:.2f} |")
            if "_rerun_identity" in d:
                L.append(f"| {exp} | re-run identity vs archive | {d['_rerun_identity']['identical']} / {d['_rerun_identity']['compared']} rows identical | | | | | | |")
        L.append("")
    (OUTD / "main.md").write_text("\n".join(L))
    print("\n".join(L))


# --------------------------------------------------------------------------- extras
def extras():
    OUTD.mkdir(exist_ok=True)
    rows_out, L = [], ["# 5-way outcome split of the main archives' contrasts (analysis-only, BL)", "",
                       "Exclusive priority reached > collision (static | moving) > fall > timeout (AU problem H). "
                       "Δ = arm − reference, pts of episodes, mean over paired units, bootstrap 95 % CI.", "",
                       "| archive / experiment | arm − reference | n | Δ success | Δ timeout | Δ static | Δ moving | Δ fall |",
                       "|---|---|---|---|---|---|---|---|"]
    jobs = []
    for exp in ("e1", "steer_bias", "cmd_latency", "lidar_yaw", "none"):
        jobs.append((f"P3 (PC 1) {exp}", A / f"P3_adaptation/episodes_{exp}.csv", "Frozen SNNv2", None))
    jobs.append(("P3 (PC 1) mech_e1", A / "P3_adaptation/episodes_mech_e1_merged.csv", "Frozen SNNv2", None))
    for exp in ("e1", "steer_bias", "cmd_latency", "lidar_yaw", "none"):
        jobs.append((f"P4 ref_pc2 {exp}", A / f"P4_dr_ceiling/ref_pc2/{exp}/episodes_{exp}.csv", "Frozen SNNv2", None))
        jobs.append((f"P4 new {exp}", A / f"P4_dr_ceiling/new/p4_{exp}/episodes_p4_{exp}.csv", "Frozen SNNv2",
                     A / f"P4_dr_ceiling/ref_pc2/{exp}/episodes_{exp}.csv"))
    for f in ("sensor_0.2", "sensor_bias_3", "none_0"):
        jobs.append((f"P1 (PC 1) {f}", A / f"P1_powered_retest/episodes_{f}.csv", "Frozen SNN", None))
    jobs.append(("D-A grid_t1 (PC 2) float", A / "DA_device_plasticity/grid_t1/episodes_grid_t1.csv", "Frozen SNN", None))
    out = []
    for name, path, refarm, refpath in jobs:
        if not path.exists():
            continue
        d = load(path)
        refd = load(refpath, keep={refarm}) if refpath else d
        rref = unit_rates(refd[refarm])
        for arm in sorted(d):
            if arm == refarm or (name.startswith("D-A") and " dev " in arm):
                continue
            c = contrast(unit_rates(d[arm]), rref)
            out.append({"set": name, "arm": arm, "ref": refarm, **{k: c[k] for k in CATS}, "n": c["n_units"]})
            L.append(f"| {name} | {arm} − {refarm} | {c['n_units']} | " + " | ".join(ci(c[k]) for k in CATS) + " |")
    # D-A device arms vs matched Frozen dev
    d = load(A / "DA_device_plasticity/grid_t1/episodes_grid_t1.csv")
    for arm in sorted(d):
        if arm.startswith("e-prop dev") or arm.startswith("Anchor dev"):
            m = "Frozen dev" + arm.split(" dev", 1)[1]
            c = contrast(unit_rates(d[arm]), unit_rates(d[m]))
            out.append({"set": "D-A grid_t1 device", "arm": arm, "ref": m, **{k: c[k] for k in CATS}, "n": c["n_units"]})
            L.append(f"| D-A grid_t1 device | {arm} − {m} | {c['n_units']} | " + " | ".join(ci(c[k]) for k in CATS) + " |")
    (OUTD / "split5_archives.md").write_text("\n".join(L) + "\n")
    (OUTD / "split5_archives.json").write_text(json.dumps(out, indent=1))
    da_n3(d)


def da_n3(d):
    """D-A noiseless (linear) device arms with the programmed net as the unit (n = 3)."""
    L = ["# D-A tier 1, noiseless linear device arms re-analysed with net as the unit (n = 3) — analysis-only, BL", "",
         "Each linear arm holds 3 deterministic programmed networks (AU problem D). Per-net Δ = mean over the net's "
         "40 seeds × 30 episodes. t-test over the 3 per-net Δs (df = 2); 'sign' = nets with Δ > 0. "
         "Realistic noisy arms (per-unit device draws) shown for comparison with the same n = 3 aggregation.", "",
         "| contrast | net 0 | net 1 | net 2 | mean | 95 % t-CI (df 2) | p (df 2) | sign | 120-unit CI (original) | Δ timeout per net | retained (per net) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    ur = {a: unit_rates(v) for a, v in d.items()}
    ideal = {n: np.mean([ur["e-prop SNN"][u]["success"] - ur["Frozen SNN"][u]["success"] for u in ur["Frozen SNN"] if u[0] == n])
             for n in (0, 1, 2)}
    out = {"ideal_gain_per_net": ideal}
    pairs = [("e-prop SNN", "Frozen SNN")]
    for lv in ("L64", "L32", "L16", "L8"):
        pairs += [(f"e-prop dev {lv} SNN", f"Frozen dev {lv} SNN"), (f"Frozen dev {lv} SNN", "Frozen SNN"),
                  (f"e-prop dev {lv} SNN", "Frozen SNN")]
    for real in ("L32 nl2 s2 d5", "L16 nl2 s2 d5", "L8 nl3 s5 d5"):
        pairs += [(f"e-prop dev {real} SNN", f"Frozen dev {real} SNN")]
    pairs += [("Anchor dev L16 nl2 s2 d5 SNN", "Frozen dev L16 nl2 s2 d5 SNN")]
    for a, b in pairs:
        per, pto = [], []
        for n in (0, 1, 2):
            us = [u for u in ur[b] if u[0] == n]
            per.append(float(np.mean([ur[a][u]["success"] - ur[b][u]["success"] for u in us])))
            pto.append(float(np.mean([ur[a][u]["timeout"] - ur[b][u]["timeout"] for u in us])))
        x = np.array(per); m = x.mean(); se = x.std(ddof=1) / np.sqrt(3)
        tq = stats.t.ppf(0.975, 2)
        p = float(2 * stats.t.sf(abs(m / se), 2)) if se > 0 else 0.0
        c120 = contrast(ur[a], ur[b], cats=["success"])["success"]
        ret = "" if not (a.startswith("e-prop dev") and b.startswith("Frozen dev")) else \
            " / ".join(f"{100 * per[n] / ideal[n]:.0f} %" for n in (0, 1, 2))
        out[f"{a} - {b}"] = {"per_net": per, "mean": m, "ci_df2": [m - tq * se, m + tq * se], "p_df2": p,
                             "timeout_per_net": pto, "ci_120": c120["ci"]}
        L.append(f"| {a} − {b} | " + " | ".join(f"{v:+.1f}" for v in per) +
                 f" | {m:+.1f} | [{m - tq * se:+.1f}, {m + tq * se:+.1f}] | {p:.2g} | {int((x > 0).sum())}/3 | "
                 f"{c120['diff']:+.1f} [{c120['ci'][0]:+.1f}, {c120['ci'][1]:+.1f}] | " +
                 " / ".join(f"{v:+.1f}" for v in pto) + f" | {ret} |")
    (OUTD / "da_n3.md").write_text("\n".join(L) + "\n")
    (OUTD / "da_n3.json").write_text(json.dumps(out, indent=1))
    print("\n".join(L))


def e1_layout_of(seed):
    """unit seed -> E1 layout id (31000 + index into E1_LAYOUTS)."""
    sys.path.insert(0, str(ROOT / "src"))
    from nmc.envs.trap_layouts import E1_LAYOUTS
    return E1_LAYOUTS[seed - 31000]


if __name__ == "__main__":
    {"main": main, "extras": extras}[sys.argv[1]]()
