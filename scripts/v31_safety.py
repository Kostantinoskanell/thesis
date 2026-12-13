"""V3.1 stage 2 -- safety trigger v2: calibration, pre-registration addendum, evaluation, analysis.

Plan pre-registered in preregistration.json -> "stage2_safety_v2_plan"; thresholds fixed in
preregistration_stage2.json (+ sha256) BEFORE the main evaluation (whose G arms carry the read-only monitor).

  python scripts/v31_safety.py calib --workers 10       G arms (monitor th=None), 20 in-manifold conds, seeds 66000-66004
  python scripts/v31_safety.py addendum                 thresholds + hashes -> preregistration_stage2.json
  python scripts/v31_safety.py eval --block mon|safe|safe_d42 --workers 10
  python scripts/v31_safety.py analyze                  -> results/safety_results.json/.md, figures/fig_safety*.png
Blocks (eval seeds 66100-66119):
  mon       CL-Heur-G, CL-SNN-G (monitor, safe=None) on OOM5
  safe      CL-{Heur,SNN}-G-{Stop,Evade} and Frozen on OOM5
  safe_d42  the 4 safe arms on the D42 14, ONLY for units whose main-evaluation G rows contain a trigger (+ every 12th
            untriggered unit in sorted (cond, net, seed) order, re-run to verify that untriggered units are identical);
            the other untriggered units' rows are the main-evaluation G rows (derived, flagged in the analysis)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import v31_runner as V  # noqa: E402

OUT, RES = V.OUT, V.RES
ADD = V.ADD
G_ARMS = ["CL-Heur-G", "CL-SNN-G"]
SAFE_ARMS = [f"{g}-{m}" for g in G_ARMS for m in ("Stop", "Evade")]
OOM5 = V.OOM5
INMAN20 = V.COND14 + V.OOR6
CALIB = {"seeds": [66000, 66004], "arms": G_ARMS, "conds": INMAN20}
Q_TH = 99.0
FLOORS = {"y": 1.0, "f": 0.02, "s": 0.1, "st": 0.5}
VERIFY_EVERY = 12
KEY = ["arm", "cond", "net", "seed", "ep"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def calib(workers):
    V.check_prereg()
    if ADD.exists():
        raise SystemExit("addendum already written; calibration is closed")
    V.run_tasks(V.tasks_for(CALIB["seeds"], CALIB["arms"], CALIB["conds"]), RES / "safety_calib.csv", workers,
                "safety calib", V.ctx(True, False))


def addendum():
    import pandas as pd
    V.check_prereg()
    V.load_choice()
    if ADD.exists():
        raise SystemExit("preregistration_stage2.json exists (locked)")
    for n in ("eval_d42.csv", "eval_oor.csv", "safety_mon.csv", "safety_safe.csv", "safety_safe_d42.csv"):
        if (RES / n).exists():
            raise SystemExit(f"evaluation rows already exist ({n}): too late for the addendum")
    df = pd.read_csv(RES / "safety_calib.csv", keep_default_na=False).drop_duplicates(KEY)
    need = len(V.NETS) * (CALIB["seeds"][1] - CALIB["seeds"][0] + 1) * V.N_EPS
    cnt = df.groupby(["arm", "cond"]).size()
    for a in CALIB["arms"]:
        for c in CALIB["conds"]:
            if cnt.get((a, c), 0) != need:
                raise SystemExit(f"calibration incomplete: {a} {c}")
    ths = {}
    for a in G_ARMS:
        s = df[df.arm == a]
        q = {k: float(np.percentile(pd.to_numeric(s[f"m_{k}"]), Q_TH)) for k in ("y", "f", "s", "st")}
        ths[a] = {k: max(q[k], FLOORS[k]) for k in q}
        ths[a + "_q99"] = q
    files = ["src/nmc/controllers/rtma_safety_v2.py", "src/nmc/controllers/rtma_closed_loop_gated.py",
             "scripts/v31_safety.py", "scripts/v31_runner.py", "archive/V3_1_gated_closed_loop/results/safety_calib.csv",
             "archive/V3_1_gated_closed_loop/preregistration.json", "archive/V3_1_gated_closed_loop/choice.json"]
    plan = json.loads(V.PREREG.read_text())["stage2_safety_v2_plan"]
    pr = {"experiment": "V3.1 stage 2: safety trigger v2 (addendum)",
          "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
          "written_before": "any main-evaluation or stage-2 evaluation episode (seeds 66100-66119); calibration used "
                            "seeds 66000-66004 only",
          "thresholds_rule": f"{Q_TH}th percentile of the per-episode maxima on the calibration episodes, floored {FLOORS}",
          "thresholds": {a: ths[a] for a in G_ARMS}, "q99_raw": {a: ths[a + "_q99"] for a in G_ARMS},
          "n_calibration_episodes": {a: int((df.arm == a).sum()) for a in G_ARMS},
          "plan": plan, "verify_every": VERIFY_EVERY,
          "hashed_files": {f: sha(ROOT / f) for f in files}}
    ADD.write_text(json.dumps(pr, indent=1))
    h = sha(ADD)
    (OUT / "preregistration_stage2.sha256").write_text(f"{h}  preregistration_stage2.json\n")
    print(json.dumps(pr["thresholds"], indent=1), "\nq99", json.dumps(pr["q99_raw"]))
    print("addendum sha256", h, pr["created_local"])


def triggered_units(arm: str):
    """(trig, untrig) sets of (cond, net, seed) on the D42 14 from the main-evaluation rows of G arm `arm`."""
    import pandas as pd
    ev = pd.read_csv(RES / "eval_d42.csv", keep_default_na=False).drop_duplicates(KEY)
    e = ev[ev.arm == arm]
    need = len(V.COND14) * 60 * V.N_EPS
    if len(e) != need:
        raise SystemExit(f"main evaluation of {arm} incomplete ({len(e)}/{need}); safe_d42 must wait")
    e = e.assign(tr=pd.to_numeric(e.t_trig) >= 0)
    g = e.groupby(["cond", "net", "seed"]).tr.any()
    trig = sorted(k for k, v in g.items() if v)
    untrig = sorted(k for k, v in g.items() if not v)
    return trig, untrig


def evaluate(block, workers):
    V.check_prereg()
    c = V.ctx(True, True)
    s = V.EVAL_SEEDS
    if block == "mon":
        tasks = V.tasks_for(s, G_ARMS, OOM5)
    elif block == "safe":
        tasks = V.tasks_for(s, SAFE_ARMS + ["Frozen"], OOM5)
    else:
        tasks = []
        for g in G_ARMS:
            trig, untrig = triggered_units(g)
            ver = untrig[::VERIFY_EVERY]
            for m in ("Stop", "Evade"):
                tasks += [(f"{g}-{m}", cd, n, sd, V.N_EPS) for cd, n, sd in trig + ver]
            print(f"{g}: {len(trig)} triggered units, {len(untrig)} untriggered ({len(ver)} re-run for verification)")
    V.run_tasks(tasks, RES / f"safety_{block}.csv", workers, f"safety {block}", c)


# ------------------------------------------------------------------ analysis
def _auc(pos, neg):
    from sklearn.metrics import roc_auc_score
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos, neg]))


def analyze():
    import pandas as pd
    from statsmodels.stats.multitest import multipletests
    th = json.loads(ADD.read_text())["thresholds"]
    rd = lambda n: pd.read_csv(RES / n, keep_default_na=False).drop_duplicates(KEY)  # noqa: E731
    ev = pd.concat([rd("eval_d42.csv"), rd("eval_oor.csv")], ignore_index=True)
    mon, safe, sd42 = rd("safety_mon.csv"), rd("safety_safe.csv"), rd("safety_safe_d42.csv")
    num = ["reached", "collision", "m_y", "m_f", "m_s", "m_st", "sat_any", "satres_any", "z_max", "t_trig", "steps",
           "safe_overrides", "dodge_steps"]
    for d in (ev, mon, safe, sd42):
        for c in num:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    nets, seeds = list(V.NETS), list(range(V.EVAL_SEEDS[0], V.EVAL_SEEDS[1] + 1))
    rng = np.random.default_rng(20261214)
    B = 2000
    bn = rng.integers(0, 3, size=(B, 3))
    bs = rng.integers(0, 20, size=(B, 3, 20))
    res = {"thresholds": th}
    # ---- verification of derived rows: re-run untriggered units must equal the main-evaluation G rows
    cols = [c for c in V.FIELDS if c not in KEY + ["safe_overrides", "dodge_steps"]]
    ver = {}
    for g in G_ARMS:
        trig, untrig = triggered_units(g)
        ug = set(untrig)
        e = ev[ev.arm == g].set_index(["cond", "net", "seed", "ep"])
        for m in ("Stop", "Evade"):
            a = f"{g}-{m}"
            s = sd42[sd42.arm == a]
            s = s[[(c, n, sd) in ug for c, n, sd in zip(s.cond, s.net, s.seed)]].set_index(["cond", "net", "seed", "ep"])
            idx = s.index.intersection(e.index)
            same = (s.loc[idx, cols].astype(str).values == e.loc[idx, cols].astype(str).values).all(1)
            ver[a] = {"rows_compared": int(len(idx)), "identical": int(same.sum()), "triggered_units": len(trig),
                      "untriggered_units": len(untrig)}
    res["derived_rows_verification"] = ver
    derived_ok = all(v["rows_compared"] > 0 and v["rows_compared"] == v["identical"] for v in ver.values())
    res["derived_rows_ok"] = bool(derived_ok)

    def safe_d42_rows(a):
        g = a.rsplit("-", 1)[0]
        trig, _ = triggered_units(g)
        ts = set(trig)
        run = sd42[(sd42.arm == a)]
        run = run[[(c, n, s) in ts for c, n, s in zip(run.cond, run.net, run.seed)]]
        base = ev[(ev.arm == g) & ev.cond.isin(V.COND14)]
        base = base[[(c, n, s) not in ts for c, n, s in zip(base.cond, base.net, base.seed)]].assign(arm=a)
        return pd.concat([run, base], ignore_index=True)

    # ---- H5a AUROC
    def unit_groups(d, col):
        return {(n, s): (d[(d.net == n) & (d.seed == s) & d.pos][col].values, d[(d.net == n) & (d.seed == s) & ~d.pos][col].values)
                for n in nets for s in seeds}

    def boot_auc(d, col):
        grp = unit_groups(d, col)
        point = _auc(d[d.pos][col].values, d[~d.pos][col].values)
        vals = []
        for b in range(B):
            P, N = [], []
            for i in range(3):
                n = nets[bn[b, i]]
                for j in range(20):
                    p, q = grp[(n, seeds[bs[b, i, j]])]
                    P.append(p)
                    N.append(q)
            vals.append(_auc(np.concatenate(P), np.concatenate(N)))
        vals = np.array(vals)
        return point, np.nanpercentile(vals, [2.5, 97.5]).tolist(), vals

    h5a = {}
    for g in G_ARMS:
        t = th[g]
        d = pd.concat([ev[ev.arm == g].assign(pos=False), mon[mon.arm == g].assign(pos=True)], ignore_index=True)
        d = d[d.cond.isin(INMAN20 + OOM5)]
        d["z_v1"] = np.maximum.reduce([d.m_y / t["y"], d.m_f / t["f"], d.m_s / t["s"], 2.0 * d.sat_any])
        p, ci, bv = boot_auc(d, "z_max")
        p1, ci1, bv1 = boot_auc(d, "z_v1")
        neg, pos = d[~d.pos], d[d.pos]
        h5a[g] = {"auroc": p, "ci95": ci, "supported_ci_lower_ge_0.85": bool(ci[0] >= 0.85),
                  "v1_rule_auroc": p1, "v1_rule_ci95": ci1, "v2_minus_v1": float(p - p1),
                  "v2_minus_v1_ci95": np.nanpercentile(bv - bv1, [2.5, 97.5]).tolist(),
                  "trigger_rate_oom": float((pos.t_trig >= 0).mean()),
                  "false_alarm_rate_inman": float((neg.t_trig >= 0).mean()),
                  "per_fault_detection": {c: float((pos[pos.cond == c].t_trig >= 0).mean()) for c in OOM5},
                  "per_fault_auroc": {c: _auc(pos[pos.cond == c].z_max.values, neg.z_max.values) for c in OOM5},
                  "median_delay_after_onset_s": {c: (float((pos[(pos.cond == c) & (pos.t_trig >= 0)].t_trig - 3.0).median())
                                                     if ((pos.cond == c) & (pos.t_trig >= 0)).any() else None) for c in OOM5},
                  "trigger_component_oom": pos[pos.t_trig >= 0].trig_comp.value_counts().to_dict(),
                  "false_alarm_by_cond": {c: float((neg[neg.cond == c].t_trig >= 0).mean()) for c in INMAN20},
                  "false_alarm_component": neg[neg.t_trig >= 0].trig_comp.value_counts().to_dict()}
    res["H5a"] = h5a

    # ---- unit-level paired contrasts
    idx60 = pd.MultiIndex.from_product([nets, seeds], names=["net", "seed"])

    def unit(d, arm, conds, col):
        x = d[(d.arm == arm) & d.cond.isin(conds)].groupby(["cond", "net", "seed"])[col].mean().unstack("cond")
        x = x.reindex(idx60)
        return 100.0 * x[conds].mean(1).to_numpy(float)

    def boot(dv):
        ix = (bn[:, :, None] * 20 + bs).reshape(B, 60)
        bm = dv[ix].mean(1)
        sgn = rng.choice([-1.0, 1.0], size=(20000, len(dv)))
        p = float((np.sum(np.abs((sgn * dv).mean(1)) >= abs(dv.mean()) - 1e-12) + 1) / 20001)
        return {"delta": float(dv.mean()), "ci95": np.percentile(bm, [2.5, 97.5]).tolist(),
                "ci90": np.percentile(bm, [5, 95]).tolist(), "p_perm": p,
                "per_net": [float(dv[i * 20:(i + 1) * 20].mean()) for i in range(3)]}

    h5b, h5c, h5e = {}, {}, {}
    for g in G_ARMS:
        cg = unit(mon, g, OOM5, "collision")
        stops = {}
        for m in ("Stop", "Evade"):
            a = f"{g}-{m}"
            cs = unit(safe, a, OOM5, "collision")
            stops[m] = cs
            h5b[a] = boot(cs - cg)
            h5b[a].update({"coll_safe": float(np.nanmean(cs)), "coll_g": float(np.nanmean(cg))})
            sd = safe_d42_rows(a)
            sa, sb = unit(sd, a, V.COND14, "reached"), unit(ev, g, V.COND14, "reached")
            h5c[a] = boot(sa - sb)
            h5c[a]["noninferior_m3"] = bool(h5c[a]["ci90"][0] > -3.0)
            h5c[a].update({"succ_safe": float(np.nanmean(sa)), "succ_g": float(np.nanmean(sb))})
        h5e[g] = boot(stops["Evade"] - stops["Stop"])
    ph = multipletests([h5b[a]["p_perm"] for a in h5b], method="holm")[1]
    for a, p in zip(h5b, ph):
        h5b[a]["p_holm"] = float(p)
        h5b[a]["supported"] = bool(p < 0.05 and h5b[a]["ci95"][1] < 0)
    res["H5b_collisions_OOM5"] = h5b
    res["H5c_success_cost_D42_14"] = h5c
    res["H5e_evade_minus_stop_collisions_OOM5"] = h5e
    a, g = "CL-Heur-G-Stop", "CL-Heur-G"
    d5 = boot(unit(safe, a, ["yaw_180"], "reached") - unit(mon, g, ["yaw_180"], "reached"))
    d5["supported_ci_lower_gt_-10"] = bool(d5["ci95"][0] > -10.0)
    res["H5d_yaw180_CLHeurGStop_minus_CLHeurG_success"] = d5
    d5s = boot(unit(safe, "CL-SNN-G-Stop", ["yaw_180"], "reached") - unit(mon, "CL-SNN-G", ["yaw_180"], "reached"))
    res["H5d_secondary_CLSNNG"] = d5s
    pf = {}
    for c in OOM5:
        r = {"Frozen": {"coll": float(safe[(safe.arm == "Frozen") & (safe.cond == c)].collision.mean()),
                        "succ": float(safe[(safe.arm == "Frozen") & (safe.cond == c)].reached.mean())}}
        for g in G_ARMS:
            x = mon[(mon.arm == g) & (mon.cond == c)]
            r[g] = {"coll": float(x.collision.mean()), "succ": float(x.reached.mean()), "det": float((x.t_trig >= 0).mean())}
            for m in ("Stop", "Evade"):
                y = safe[(safe.arm == f"{g}-{m}") & (safe.cond == c)]
                r[f"{g}-{m}"] = {"coll": float(y.collision.mean()), "succ": float(y.reached.mean()),
                                 "coll_kind_dynamic": float((y.collision_kind == "dynamic").mean())}
        pf[c] = r
    res["per_fault"] = pf
    (RES / "safety_results.json").write_text(json.dumps(res, indent=1))
    L = ["# V3.1 stage 2 (safety trigger v2) results (auto-generated by scripts/v31_safety.py analyze)", "",
         f"thresholds: {json.dumps(th)}", "",
         f"derived D42-suite rows of the safe arms: verification {json.dumps(ver)} -> OK {derived_ok}", "",
         "## H5a AUROC (OOM5 positives vs 20 in-manifold conditions; 60 units)", ""]
    for g, v in h5a.items():
        L.append(f"* **{g}**: AUROC {v['auroc']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] -> CI lower >= 0.85: "
                 f"**{v['supported_ci_lower_ge_0.85']}**; V3-rule control on the same episodes {v['v1_rule_auroc']:.3f} "
                 f"[{v['v1_rule_ci95'][0]:.3f}, {v['v1_rule_ci95'][1]:.3f}], v2 - v1 {v['v2_minus_v1']:+.3f} "
                 f"[{v['v2_minus_v1_ci95'][0]:+.3f}, {v['v2_minus_v1_ci95'][1]:+.3f}]")
        L.append(f"  * detection on OOM5 {v['trigger_rate_oom']:.2f}; false alarms in-manifold {v['false_alarm_rate_inman']:.3f}; "
                 f"per fault {json.dumps({k: round(x, 2) for k, x in v['per_fault_detection'].items()})}")
        L.append(f"  * per-fault AUROC {json.dumps({k: round(x, 3) for k, x in v['per_fault_auroc'].items()})}; median "
                 f"delay after onset (s) {json.dumps(v['median_delay_after_onset_s'])}")
        L.append(f"  * firing component on OOM {v['trigger_component_oom']}; false alarms by component "
                 f"{v['false_alarm_component']}; by condition "
                 f"{ {k: round(x, 2) for k, x in v['false_alarm_by_cond'].items() if x > 0} }")
    L.append("\n## H5b collisions on OOM5 (Safe - G, pts; Holm 4)\n")
    for a, v in h5b.items():
        L.append(f"* {a}: {v['delta']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}], Holm p {v['p_holm']:.3g}, "
                 f"supported {v['supported']} ({v['coll_g']:.1f} % -> {v['coll_safe']:.1f} %)")
    L.append("\n## H5c success cost on the D42 suite (mean of 14 incl. none; Safe - G)\n")
    for a, v in h5c.items():
        L.append(f"* {a}: {v['delta']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}], 90 % [{v['ci90'][0]:+.2f}, "
                 f"{v['ci90'][1]:+.2f}] -> non-inferior (-3) {v['noninferior_m3']} ({v['succ_g']:.1f} -> {v['succ_safe']:.1f})")
    v = res["H5d_yaw180_CLHeurGStop_minus_CLHeurG_success"]
    L.append(f"\n## H5d yaw_180 (fixed-flag check)\n\n* CL-Heur-G-Stop - CL-Heur-G success: {v['delta']:+.1f} "
             f"[{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}] -> CI lower > -10: **{v['supported_ci_lower_gt_-10']}** "
             f"(V3 flag: 59 -> 10 %, -49 pts)")
    v = res["H5d_secondary_CLSNNG"]
    L.append(f"* (secondary) CL-SNN-G-Stop - CL-SNN-G success on yaw_180: {v['delta']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}]")
    L.append("\n## H5e evade - stop, collisions on OOM5 (pts)\n")
    for g, v in h5e.items():
        L.append(f"* {g}: {v['delta']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}], p {v['p_perm']:.3g}")
    L.append("\n## Per fault (episode rates, 240 eps each)\n")
    L.append("| fault | Frozen coll / succ | arm | detection | coll G / Stop / Evade | succ G / Stop / Evade |")
    L.append("|---|---|---|---|---|---|")
    for c, r in pf.items():
        for g in G_ARMS:
            L.append(f"| {c} | {r['Frozen']['coll']:.2f} / {r['Frozen']['succ']:.2f} | {g} | {r[g]['det']:.2f} | "
                     f"{r[g]['coll']:.2f} / {r[g + '-Stop']['coll']:.2f} / {r[g + '-Evade']['coll']:.2f} | "
                     f"{r[g]['succ']:.2f} / {r[g + '-Stop']['succ']:.2f} / {r[g + '-Evade']['succ']:.2f} |")
    (RES / "safety_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    _fig(ev, mon, th, h5a, pf)


def _fig(ev, mon, th, h5a, pf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.metrics import roc_curve
    (OUT / "figures").mkdir(exist_ok=True)
    col = {"CL-Heur-G": "#b8420f", "CL-SNN-G": "#2a1a7a"}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    ax = axs[0]
    for g in G_ARMS:
        t = th[g]
        d = pd.concat([ev[(ev.arm == g) & ev.cond.isin(INMAN20)].assign(pos=0), mon[mon.arm == g].assign(pos=1)])
        f, tp, _ = roc_curve(d.pos, d.z_max)
        ax.plot(f, tp, color=col[g], lw=1.6, label=f"{g} v2 ({h5a[g]['auroc']:.2f})")
        z1 = np.maximum.reduce([d.m_y / t["y"], d.m_f / t["f"], d.m_s / t["s"], 2.0 * d.sat_any])
        f, tp, _ = roc_curve(d.pos, z1)
        ax.plot(f, tp, color=col[g], lw=1.0, ls=":", label=f"{g} V3 rule ({h5a[g]['v1_rule_auroc']:.2f})")
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8)
    ax.set_xlabel("false-positive rate (in-manifold episodes)")
    ax.set_ylabel("true-positive rate (OOM5 episodes)")
    ax.set_title("H5a: episode score max Z (v2 vs V3 rule, same episodes)", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    x = np.arange(len(OOM5))
    ax = axs[1]
    for i, g in enumerate(G_ARMS):
        ax.bar(x + (i - 0.5) * 0.36, [h5a[g]["per_fault_detection"][c] * 100 for c in OOM5], 0.34, color=col[g], label=g)
    ax.set_xticks(x)
    ax.set_xticklabels(OOM5, fontsize=7)
    ax.set_ylabel("detected episodes %")
    ax.set_title(f"per-fault detection (false alarms: " + ", ".join(
        f"{g} {100 * h5a[g]['false_alarm_rate_inman']:.1f} %" for g in G_ARMS) + ")", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    ax = axs[2]
    w = 0.13
    for i, g in enumerate(G_ARMS):
        for j, (k, alpha) in enumerate(((g, 0.35), (g + "-Stop", 0.7), (g + "-Evade", 1.0))):
            ax.bar(x + (i * 3 + j - 2.5) * w, [pf[c][k]["coll"] * 100 for c in OOM5], w, color=col[g], alpha=alpha,
                   label=k.replace(g, g if j == 0 else "  + " + k.rsplit("-", 1)[1].lower()))
    ax.plot(x, [pf[c]["Frozen"]["coll"] * 100 for c in OOM5], "k_", ms=14, label="Frozen")
    ax.set_xticks(x)
    ax.set_xticklabels(OOM5, fontsize=7)
    ax.set_ylabel("collision % (240 eps)")
    ax.set_title("collisions per fault: no safe mode / stop / evade", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig_safety.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calib", "addendum", "eval", "analyze"])
    ap.add_argument("--block", choices=["mon", "safe", "safe_d42"])
    ap.add_argument("--workers", type=int, default=V.MAX_WORKERS)
    a = ap.parse_args()
    if a.workers > V.MAX_WORKERS:
        raise SystemExit(f"budget: <= {V.MAX_WORKERS} workers")
    {"calib": lambda: calib(a.workers), "addendum": addendum, "eval": lambda: evaluate(a.block, a.workers),
     "analyze": analyze}[a.cmd]()


if __name__ == "__main__":
    main()
