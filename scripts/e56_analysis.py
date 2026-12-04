"""E5 / E6 analysis (archive/E56_dose_onset/preregistration.json, sha256-locked).

  python scripts/e56_analysis.py        -> results.md, results.json, fig_e6_dose_response.png, fig_e5_curves.png
Helpers (bootstrap CI, TOST, failure mix) from scripts/s4_analysis.py.
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from s4_analysis import boot, tost, fails, MARGIN  # noqa: E402

OUT = ROOT / "archive" / "E56_dose_onset"
F, TA, G = "Frozen SNNv2", "ThreshAdapt SNNv2", "ThreshAdapt gated SNNv2"
ARMS = (F, TA, G)
LAB = {F: "Frozen", TA: "ThreshAdapt", G: "ThreshAdapt + gate"}
COL = {F: "#4d4d4d", TA: "#257de0", G: "#f47230"}
SCALE = {"steer_bias": 0.1, "cmd_latency": 10.0}          # slope units: per 0.1 rad/s, per 10 steps
UNIT_TXT = {"steer_bias": "pts per 0.1 rad/s", "cmd_latency": "pts per 10 steps (0.4 s)"}


def check_prereg():
    h = hashlib.sha256((OUT / "preregistration.json").read_bytes()).hexdigest()
    if h != (OUT / "preregistration.sha256").read_text().split()[0]:
        raise SystemExit("preregistration.json changed")
    return h, json.loads((OUT / "preregistration.json").read_text())


def dstats(d):
    d = np.asarray(d, float)
    lo, hi = boot(d)
    return {"delta": float(d.mean()), "ci": [float(lo), float(hi)],
            "p_t": float(stats.ttest_1samp(d, 0.0).pvalue) if np.any(d != d[0]) else (1.0 if d[0] == 0 else 0.0),
            "p_tost": tost(d), "n": int(len(d))}


def fmt(r, k="delta"):
    return f"{r[k]:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]"


def holm(ps):
    return list(multipletests(ps, method="holm")[1])


def seed_prefix(units_ok, all_seeds):
    """largest prefix of seeds (in order) whose 3 nets are all complete"""
    keep = []
    for s in all_seeds:
        if all(f"{n}_{s}" in units_ok for n in (0, 1, 2)):
            keep.append(s)
        else:
            break
    return keep


# ---------------------------------------------------------------------------------------------- E6
def load_e6(pr):
    df = pd.read_csv(OUT / "runs" / "e6" / "episodes_e6.csv")
    df["unit"] = df.net.astype(str) + "_" + df.seed.astype(str)
    sev = pr["E6"]["severities"]
    cells = [(sh, float(v)) for sh, vs in sev.items() for v in vs]
    cnt = df.groupby(["unit", "shift", "severity", "controller"]).size()
    ok = set(df.unit.unique())
    for u in list(ok):
        for sh, v in cells:
            for a in ARMS:
                if cnt.get((u, sh, v, a), 0) < pr["E6"]["eps"]:
                    ok.discard(u)
                    break
    seeds = list(range(pr["E6"]["seeds"][0], pr["E6"]["seeds"][1] + 1))
    keep = seed_prefix(ok, seeds)
    df = df[df.seed.isin(keep)]
    return df, cells, keep


def gate_wl(sub, sh, v, arm):
    d = OUT / "runs" / "e6" / "weightlog" / f"{sh}_{v:g}"
    out = {}
    for f in d.glob(f"{arm.replace(' ', '_')}_net*_seed*.csv"):
        n = int(f.name.split("_net")[1].split("_")[0])
        s = int(f.name.split("_seed")[1].split(".")[0])
        out[f"{n}_{s}"] = pd.read_csv(f)
    return out


def analyse_e6(pr, res, md):
    df, cells, keep = load_e6(pr)
    nU = df.unit.nunique()
    md.append(f"## E6 dose-response\n\nComplete units: {nU} (seeds {keep[0]}–{keep[-1]} × 3 nets), 30 episodes per "
              f"unit × cell × arm; {len(df):,} episodes.\n")
    U = df.groupby(["shift", "severity", "unit", "controller"]).reached.mean().unstack() * 100
    e6 = {"n_units": nU, "cells": {}, "slopes": {}, "closure_slopes": {}}
    rows = []
    for sh, v in cells:
        u = U.loc[(sh, v)]
        c = {"success": {a: float(u[a].mean()) for a in ARMS},
             "success_ci": {a: [float(x) for x in boot(u[a].values)] for a in ARMS},
             "TA-F": dstats(u[TA] - u[F]), "G-F": dstats(u[G] - u[F]), "G-TA": dstats(u[G] - u[TA])}
        # relative harm 1 - TA/F (pooled), bootstrap over units
        r = np.random.default_rng(0)
        idx = r.integers(0, len(u), (10000, len(u)))
        for k, arm in (("rel_TA", TA), ("rel_G", G)):
            q = 1 - u[arm].values[idx].mean(1) / np.maximum(u[F].values[idx].mean(1), 1e-9)
            c[k] = [float(1 - u[arm].mean() / u[F].mean()), float(np.percentile(q, 2.5)), float(np.percentile(q, 97.5))]
        sub = df[(df["shift"] == sh) & (df.severity == v)]
        c["fails"] = {a: fails(sub, a) for a in ARMS}
        wl = gate_wl(sub, sh, v, G)
        wl_ta = gate_wl(sub, sh, v, TA)
        units = list(u.index)
        c["closure_per_unit"] = {k: float(wl[k].gate_closed_frac.mean()) for k in units if k in wl}
        c["closure"] = float(np.mean(list(c["closure_per_unit"].values())))
        c["m_mean"] = float(np.mean([wl[k].gate_m_mean.mean() for k in units if k in wl]))
        c["dth_L0_G"] = float(np.mean([wl[k].dth_absmean_L0.mean() for k in units if k in wl]))
        c["dth_L0_TA"] = float(np.mean([wl_ta[k].dth_absmean_L0.mean() for k in units if k in wl_ta]))
        tad = c["TA-F"]
        if tad["p_t"] < 0.05:
            g, t = (u[G] - u[F]).values, (u[TA] - u[F]).values
            num, den = g[idx].mean(1), t[idx].mean(1)
            okk = np.abs(den) > 1e-9
            c["R"] = [float(g.mean() / t.mean()), float(np.percentile(num[okk] / den[okk], 2.5)),
                      float(np.percentile(num[okk] / den[okk], 97.5))]
        e6["cells"][f"{sh}|{v:g}"] = c
        rows.append((sh, v, c))
    # Holm across 8 cells per contrast (secondary)
    for k in ("TA-F", "G-F", "G-TA"):
        hp = holm([c[k]["p_t"] for _, _, c in rows])
        ht = holm([c[k]["p_tost"] for _, _, c in rows])
        for (_, _, c), a, b in zip(rows, hp, ht):
            c[k]["p_holm8"], c[k]["p_tost_holm8"] = a, b
    # P6.2: G-F TOST at the 4 steer severities, Holm over 4
    st = [c for sh, v, c in rows if sh == "steer_bias"]
    for c, p in zip(st, holm([c["G-F"]["p_tost"] for c in st])):
        c["G-F"]["p_tost_holm4"] = p

    # slopes
    fam = []
    for sh in pr["E6"]["severities"]:
        sevs = [float(v) for v in pr["E6"]["severities"][sh]]
        x = np.array(sevs) / SCALE[sh]
        for name, (a, b) in (("TA-F", (TA, F)), ("G-F", (G, F)), ("G-TA", (G, TA))):
            Y = np.stack([(U.loc[(sh, v)][a] - U.loc[(sh, v)][b]).values for v in sevs], 1)   # units x 4
            sl = np.polyfit(x, Y.T, 1)[0]
            s = dstats(sl)
            s["mixedlm"] = mixed(x, Y)
            e6["slopes"][f"{name}|{sh}"] = s
            if name != "G-TA":
                fam.append(f"{name}|{sh}")
        Ycl = np.stack([[e6["cells"][f"{sh}|{v:g}"]["closure_per_unit"].get(k, np.nan) for v in sevs]
                        for k in U.loc[(sh, sevs[0])].index])
        Ycl = Ycl[~np.isnan(Ycl).any(1)]
        e6["closure_slopes"][sh] = dstats(np.polyfit(x, Ycl.T, 1)[0])
    for k, p in zip(fam, holm([e6["slopes"][k]["p_t"] for k in fam])):
        e6["slopes"][k]["p_holm"] = p
    cs = list(e6["closure_slopes"])
    for k, p in zip(cs, holm([e6["closure_slopes"][k]["p_t"] for k in cs])):
        e6["closure_slopes"][k]["p_holm"] = p

    # ------------------ markdown
    md.append("| shift | severity | Frozen | ThreshAdapt | gated | Δ TA − F [95 % CI] | Δ gated − F [95 % CI] | "
              "TOST ±5 p (G−F) | Δ gated − TA | gate closed | mean abs Δθ L0 TA / G |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for sh, v, c in rows:
        s = c["success"]
        tp = c["G-F"].get("p_tost_holm4", c["G-F"]["p_tost"])
        md.append(f"| {sh} | {v:g} | {s[F]:.1f} % | {s[TA]:.1f} % | {s[G]:.1f} % | {fmt(c['TA-F'])} (p {c['TA-F']['p_t']:.1g}) | "
                  f"{fmt(c['G-F'])} (p {c['G-F']['p_t']:.1g}) | {tp:.1g} | {fmt(c['G-TA'])} | {c['closure']:.2f} | "
                  f"{c['dth_L0_TA']:.4f} / {c['dth_L0_G']:.4f} |")
    md.append("\nTOST column: Holm over the 4 steer_bias severities for steer_bias (P6.2), unadjusted for cmd_latency. "
              "p in the Δ columns: paired t, two-sided, unadjusted (Holm-8 values in results.json).\n")
    md.append("**Dose-response slopes** (per-unit OLS slope of the paired Δ on severity; one-sample t over units):\n")
    md.append("| contrast | shift | slope [95 % CI] | units | p (two-sided) | Holm p (primary family of 4) | MixedLM slope (p) |")
    md.append("|---|---|---|---|---|---|---|")
    for k, s in e6["slopes"].items():
        name, sh = k.split("|")
        ml = s["mixedlm"]
        mls = f"{ml['slope']:+.2f} (p {ml['p']:.1g})" if ml else "n/a"
        md.append(f"| {name} | {sh} | {fmt(s)} | {UNIT_TXT[sh]} | {s['p_t']:.2g} | "
                  f"{s.get('p_holm', float('nan')):.2g}{'' if 'p_holm' in s else ' (secondary)'} | {mls} |")
    md.append("\n**Gate closure slope** (fraction of decisions with m < 0.5, per unit):\n")
    md.append("| shift | closure by severity | slope [95 % CI] | Holm p (family of 2) |")
    md.append("|---|---|---|---|")
    for sh, s in e6["closure_slopes"].items():
        cl = ", ".join(f"{v:g}: {e6['cells'][f'{sh}|{float(v):g}']['closure']:.2f}" for v in pr["E6"]["severities"][sh])
        md.append(f"| {sh} | {cl} | {s['delta']:+.3f} [{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}] per {UNIT_TXT[sh][4:]} | {s['p_holm']:.2g} |")
    md.append("\n**Relative harm / retention:**\n")
    md.append("| shift | severity | 1 − TA/F [95 % CI] | 1 − G/F | R = (G−F)/(TA−F) [95 % CI] (where TA−F p < 0.05) |")
    md.append("|---|---|---|---|---|")
    for sh, v, c in rows:
        rr = f"{c['R'][0]:.2f} [{c['R'][1]:.2f}, {c['R'][2]:.2f}]" if "R" in c else "—"
        md.append(f"| {sh} | {v:g} | {c['rel_TA'][0]:+.2f} [{c['rel_TA'][1]:+.2f}, {c['rel_TA'][2]:+.2f}] | "
                  f"{c['rel_G'][0]:+.2f} | {rr} |")
    md.append("\n**Failure composition** (% of episodes: static / dynamic collision / timeout / fell):\n")
    md.append("| shift | severity | Frozen | ThreshAdapt | gated |")
    md.append("|---|---|---|---|---|")
    for sh, v, c in rows:
        f = c["fails"]
        md.append(f"| {sh} | {v:g} | " + " | ".join(
            f"{f[a]['static']:.1f} / {f[a]['dynamic']:.1f} / {f[a]['timeout']:.1f} / {f[a]['fell']:.1f}" for a in ARMS) + " |")
    # per net
    md.append("\n**Per net** (Δ TA − F / Δ G − F, pts):\n")
    md.append("| shift | severity | net 0 | net 1 | net 2 |")
    md.append("|---|---|---|---|---|")
    for sh, v, c in rows:
        u = U.loc[(sh, v)]
        nets = [u[u.index.str.startswith(f"{n}_")] for n in (0, 1, 2)]
        md.append(f"| {sh} | {v:g} | " + " | ".join(f"{(x[TA] - x[F]).mean():+.1f} / {(x[G] - x[F]).mean():+.1f}"
                                                for x in nets) + " |")
    res["E6"] = e6
    return U, rows


def mixed(x, Y):
    try:
        import statsmodels.formula.api as smf
        n, k = Y.shape
        d = pd.DataFrame({"y": Y.ravel(), "x": np.tile(x, n), "u": np.repeat(np.arange(n), k)})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = smf.mixedlm("y ~ x", d, groups="u", re_formula="~x").fit()
        return {"slope": float(m.params["x"]), "p": float(m.pvalues["x"]), "converged": bool(m.converged)}
    except Exception as e:     # noqa: BLE001
        return {"slope": float("nan"), "p": float("nan"), "error": str(e)[:200]}


# ---------------------------------------------------------------------------------------------- E5
def load_e5(pr):
    df = pd.read_csv(OUT / "runs" / "e5" / "episodes_e5.csv")
    df["unit"] = df.net.astype(str) + "_" + df.seed.astype(str)
    cnt = df.groupby(["unit", "seq", "controller"]).size()
    ok = set(df.unit.unique())
    for u in list(ok):
        if any(cnt.get((u, s, a), 0) < pr["E5"]["eps_per_block"] for s in pr["E5"]["sequences"] for a in ARMS):
            ok.discard(u)
    seeds = list(range(pr["E5"]["seeds"][0], pr["E5"]["seeds"][1] + 1))
    keep = seed_prefix(ok, seeds)
    return df[df.seed.isin(keep)], keep


def e5_wl(seq, arm):
    d = OUT / "runs" / "e5" / "weightlog" / seq
    out = []
    for f in d.glob(f"{arm.replace(' ', '_')}_net*_seed*_{seq}.csv"):
        w = pd.read_csv(f)
        w["unit"] = f.name.split("_net")[1].split("_")[0] + "_" + f.name.split("_seed")[1].split("_")[0]
        out.append(w)
    return pd.concat(out) if out else None


def analyse_e5(pr, res, md):
    df, keep = load_e5(pr)
    nU = df.unit.nunique()
    e5 = {"n_units": nU}
    md.append(f"\n## E5 onset → offset → second shift\n\nComplete units: {nU} (seeds {keep[0]}–{keep[-1]} × 3 nets); "
              f"{len(df):,} episodes. Sequence A = none ×10 → steer_bias 0.7 ×10 → none ×10 → cmd_latency 25 ×10; "
              f"B = none ×30 → cmd_latency 25 ×10 (same units, same env seeds).\n")
    # Frozen determinism check A vs B in W1, W3, W4
    fz = df[df.controller == F].set_index(["unit", "seq", "ep"])[["reached", "steps", "collision_kind"]]
    same, tot = 0, 0
    for (u, ep), _ in fz.xs("A", level="seq").iterrows():
        if 10 <= ep < 20:
            continue
        a = fz.loc[(u, "A", ep)]
        b = fz.loc[(u, "B", ep)]
        tot += 1
        same += int(a.reached == b.reached and a.steps == b.steps)
    e5["frozen_AB_identical"] = [same, tot]
    md.append(f"Frozen rows identical in A and B outside W2 (determinism check): **{same}/{tot}** episodes.\n")
    W = df.groupby(["seq", "window", "unit", "controller"]).reached.mean().unstack() * 100
    tests = {}
    for name, arm, win in (("Q5.1 drift cost TA", TA, "W3_offset"), ("Q5.2 drift cost gated", G, "W3_offset"),
                           ("Q5.3 transfer TA", TA, "W4_latency"), ("Q5.4 transfer gated", G, "W4_latency")):
        a, b = W.loc[("A", win)], W.loc[("B", win)]
        b = b.loc[a.index]
        tests[name] = dstats((a[arm] - a[F]) - (b[arm] - b[F]))
    names = list(tests)
    p2 = holm([tests[k]["p_t"] for k in names])
    pt = holm([tests[k]["p_tost"] for k in names])
    for k, a, b in zip(names, p2, pt):
        t = tests[k]
        t["p_holm"], t["p_tost_holm"] = a, b
        if "drift" in k:
            t["verdict"] = ("drift cost" if (t["delta"] < 0 and a < 0.05) else
                            "no drift cost (equivalent)" if b < 0.05 else "inconclusive")
        else:
            t["verdict"] = ("positive transfer" if (t["delta"] > 0 and a < 0.05) else
                            "interference" if (t["delta"] < 0 and a < 0.05) else
                            "no transfer effect (equivalent)" if b < 0.05 else "inconclusive")
    e5["primary"] = tests
    md.append("**Primary tests** (paired over units; Holm over the 4):\n")
    md.append("| question | Δ [95 % CI] (pts) | p two-sided (Holm) | TOST ±5 p (Holm) | verdict | prediction |")
    md.append("|---|---|---|---|---|---|")
    pred = {"Q5.1 drift cost TA": "no drift cost", "Q5.2 drift cost gated": "no drift cost",
            "Q5.3 transfer TA": "equivalent", "Q5.4 transfer gated": "equivalent"}
    for k, t in tests.items():
        md.append(f"| {k} | {fmt(t)} | {t['p_holm']:.2g} | {t['p_tost_holm']:.2g} | **{t['verdict']}** | {pred[k]} |")
    # per window table
    md.append("\n**Per window** (success %, and Δ vs Frozen [95 % CI]):\n")
    md.append("| seq | window | episodes | Frozen | ThreshAdapt | gated | Δ TA − F | Δ gated − F | Δ gated − TA |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    e5["windows"] = {}
    for seq in ("A", "B"):
        for i, w in enumerate(pr["E5"]["sequences"][seq]):
            u = W.loc[(seq, w["label"])]
            r = {"success": {a: float(u[a].mean()) for a in ARMS}, "TA-F": dstats(u[TA] - u[F]),
                 "G-F": dstats(u[G] - u[F]), "G-TA": dstats(u[G] - u[TA])}
            e5["windows"][f"{seq}|{w['label']}"] = r
            md.append(f"| {seq} | {w['label']} ({w['shift']}{'' if w['shift'] == 'none' else ' ' + format(w['severity'], 'g')}) | "
                      f"{10 * i + 1}–{10 * i + 10} | {r['success'][F]:.1f} | {r['success'][TA]:.1f} | {r['success'][G]:.1f} | "
                      f"{fmt(r['TA-F'])} | {fmt(r['G-F'])} | {fmt(r['G-TA'])} |")
    # secondary: transients
    E = df.pivot_table(index=["unit", "ep"], columns=["seq", "controller"], values="reached") * 100
    sec = {}
    for lab, eps in (("first offset episode (21)", [20]), ("offset episodes 21–22", [20, 21]),
                     ("offset episodes 23–30", list(range(22, 30))),
                     ("first latency episode (31)", [30])):
        sub = E[E.index.get_level_values("ep").isin(eps)].groupby(level="unit").mean()
        sec[lab] = {arm: dstats((sub[("A", arm)] - sub[("A", F)]) - (sub[("B", arm)] - sub[("B", F)])) for arm in (TA, G)}
    for lab, eps in (("first steer episode (11)", [10]), ("steer episodes 12–20", list(range(11, 20)))):
        sub = E[E.index.get_level_values("ep").isin(eps)].groupby(level="unit").mean()
        sec[lab] = {arm: dstats(sub[("A", arm)] - sub[("A", F)]) for arm in (TA, G)}
    e5["transients"] = sec
    md.append("\n**Transients** (secondary, descriptive; A − B difference of (arm − F), or arm − F within A for the steer rows):\n")
    md.append("| episodes | contrast | ThreshAdapt [95 % CI] | gated [95 % CI] |")
    md.append("|---|---|---|---|")
    for lab, r in sec.items():
        con = "(arm − F) in A" if "steer" in lab else "(arm − F)_A − (arm − F)_B"
        md.append(f"| {lab} | {con} | {fmt(r[TA])} | {fmt(r[G])} |")
    # exploratory: how fast the steer_bias history is erased -- fraction of units whose episode is
    # bit-identical (reached, steps) in A and B, per episode index after the offset
    X = df.set_index(["unit", "seq", "controller", "ep"])[["reached", "steps"]]
    ident = {}
    for arm in ARMS:
        a = X.xs(("A", arm), level=("seq", "controller"))
        b = X.xs(("B", arm), level=("seq", "controller")).loc[a.index]
        same_ = ((a.reached == b.reached) & (a.steps == b.steps)).groupby(level="ep").mean()
        ident[arm] = [float(same_.get(e, np.nan)) for e in range(40)]
    e5["identical_AB_frac"] = ident
    md.append("\n**History erasure (exploratory):** fraction of units whose episode is identical (reached, steps) "
              "in A and B:\n")
    md.append("| arm | ep 21 | ep 22 | ep 23 | ep 25 | ep 30 | ep 31 | ep 35 | ep 40 | W4 mean |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        v = ident[arm]
        md.append(f"| {LAB[arm]} | " + " | ".join(f"{v[i - 1]:.2f}" for i in (21, 22, 23, 25, 30, 31, 35, 40)) +
                  f" | {np.mean(v[30:40]):.2f} |")
    # drift trajectories
    traj = {}
    for seq in ("A", "B"):
        for arm in (TA, G):
            w = e5_wl(seq, arm)
            if w is None:
                continue
            w = w[w.unit.isin(df.unit.unique())]
            traj[f"{seq}|{arm}"] = w.groupby("ep").dth_absmean_L0.mean().tolist()
            if arm == G:
                traj[f"{seq}|closure"] = w.groupby("ep").gate_closed_frac.mean().tolist()
    e5["dth_traj"] = traj
    if traj:
        md.append("\n**Threshold drift** (mean |Δθ| layer 0 at episode end, mean over units):\n")
        md.append("| episode (1-based) | 10 | 11 | 15 | 20 | 21 | 22 | 25 | 30 | 31 | 40 |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for k, v in traj.items():
            md.append(f"| {k.replace(TA, 'TA').replace(G, 'gated')} | " +
                      " | ".join(f"{v[i - 1]:.4f}" if "closure" not in k else f"{v[i - 1]:.2f}"
                                 for i in (10, 11, 15, 20, 21, 22, 25, 30, 31, 40)) + " |")
    # failure composition per window, seq A
    md.append("\n**Failure composition, sequence A** (% static / dynamic / timeout / fell):\n")
    md.append("| window | Frozen | ThreshAdapt | gated |")
    md.append("|---|---|---|---|")
    e5["fails"] = {}
    for w in pr["E5"]["sequences"]["A"]:
        sub = df[(df.seq == "A") & (df.window == w["label"])]
        f = {a: fails(sub, a) for a in ARMS}
        e5["fails"][w["label"]] = f
        md.append(f"| {w['label']} | " + " | ".join(
            f"{f[a]['static']:.1f} / {f[a]['dynamic']:.1f} / {f[a]['timeout']:.1f} / {f[a]['fell']:.1f}" for a in ARMS) + " |")
    res["E5"] = e5
    return df, E


# ---------------------------------------------------------------------------------------------- figures
def fig_e6(pr, U, rows, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 2, figsize=(10, 9.5), sharex="col", gridspec_kw={"height_ratios": [1.2, 1.2, 0.7]})
    for j, sh in enumerate(pr["E6"]["severities"]):
        sevs = [float(v) for v in pr["E6"]["severities"][sh]]
        cs = [res["E6"]["cells"][f"{sh}|{v:g}"] for v in sevs]
        ax = axs[0, j]
        for k, a in enumerate(ARMS):
            m = [c["success"][a] for c in cs]
            lo = [m[i] - c["success_ci"][a][0] for i, c in enumerate(cs)]
            hi = [c["success_ci"][a][1] - m[i] for i, c in enumerate(cs)]
            off = (k - 1) * 0.012 * (sevs[-1] - sevs[0])
            ax.errorbar(np.array(sevs) + off, m, yerr=[lo, hi], color=COL[a], marker="o", ms=6, lw=2, capsize=3,
                        label=LAB[a])
        ax.set_ylabel("success (%)")
        ax.set_title(f"{sh}: success per arm", fontsize=10)
        ax.axvline(0.7 if sh == "steer_bias" else 25, color="#bbbbbb", lw=1, ls=":", zorder=0)
        ax.legend(fontsize=8, frameon=False)
        ax = axs[1, j]
        ax.axhspan(-MARGIN, MARGIN, color="#efefef", zorder=0)
        ax.axhline(0, color="#999999", lw=1)
        for k, (key, a) in enumerate((("TA-F", TA), ("G-F", G))):
            m = [c[key]["delta"] for c in cs]
            lo = [m[i] - c[key]["ci"][0] for i, c in enumerate(cs)]
            hi = [c[key]["ci"][1] - m[i] for i, c in enumerate(cs)]
            off = (k - 0.5) * 0.012 * (sevs[-1] - sevs[0])
            sl = res["E6"]["slopes"][f"{key}|{sh}"]
            ax.errorbar(np.array(sevs) + off, m, yerr=[lo, hi], color=COL[a], marker="o", ms=6, lw=2, capsize=3,
                        label=f"{LAB[a]} − Frozen (slope {sl['delta']:+.1f} [{sl['ci'][0]:+.1f}, {sl['ci'][1]:+.1f}] "
                              f"{UNIT_TXT[sh]})")
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0 - 0.35 * (y1 - y0), y1)          # room for the legend below the data
        ax.set_ylabel("Δ vs Frozen (pts, 95 % CI)")
        ax.set_title(f"{sh}: paired Δ vs Frozen (grey band = ±5 TOST margin)", fontsize=10)
        ax.legend(fontsize=7, frameon=False, loc="lower left")
        ax = axs[2, j]
        ax.plot(sevs, [c["closure"] for c in cs], color=COL[G], marker="o", ms=6, lw=2)
        ax.set_ylim(0, 1)
        ax.set_ylabel("gate closed\n(frac. decisions)")
        ax.set_xlabel("steer bias (rad/s)" if sh == "steer_bias" else "command latency (steps × 40 ms)")
        ax.set_xticks(sevs)
        for a_ in axs[:, j]:
            a_.spines[["top", "right"]].set_visible(False)
            a_.grid(axis="y", color="#eeeeee", lw=0.8)
    fig.suptitle(f"E6 dose-response, {res['E6']['n_units']} units × 30 episodes per cell (dotted = R4-chosen severity)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_e6_dose_response.png", dpi=130)
    plt.close(fig)


def fig_e5(pr, df, E, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 1, figsize=(10, 9.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0, 0.8]})
    eps = np.arange(40)
    bands = [(0, 10, "none"), (10, 20, "steer_bias 0.7"), (20, 30, "none (offset)"), (30, 40, "cmd_latency 25")]
    rng = np.random.default_rng(0)

    def curve(seq, arm, roll=3):
        P = E[(seq, arm)].unstack("ep")               # units x 40
        # rolling within windows only (do not smooth across a switch)
        S = P.copy()
        for a0 in range(0, 40, 10):
            S.iloc[:, a0:a0 + 10] = P.iloc[:, a0:a0 + 10].T.rolling(roll, min_periods=1).mean().T.values
        m = S.mean(axis=0).values
        idx = rng.integers(0, len(S), (2000, len(S)))
        bs = S.values[idx].mean(1)
        return m, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)

    for ax in axs:
        for a0, a1, lab in bands:
            if "steer" in lab or "latency" in lab:
                ax.axvspan(a0 + 0.5, a1 + 0.5, color="#f6f6f6", zorder=0)
            ax.axvline(a0 + 0.5, color="#cccccc", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    ax = axs[0]
    for a in ARMS:
        m, lo, hi = curve("A", a)
        ax.plot(eps + 1, m, color=COL[a], lw=2, label=LAB[a])
        ax.fill_between(eps + 1, lo, hi, color=COL[a], alpha=0.15, lw=0)
    for a0, a1, lab in bands:
        ax.text((a0 + a1) / 2 + 0.5, 101, lab, ha="center", fontsize=8, color="#666666")
    ax.set_ylim(0, 105)
    ax.set_ylabel("success (%), seq. A\n(3-episode rolling mean\nwithin windows, 95 % CI)")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax = axs[1]
    ax.axhline(0, color="#999999", lw=1)
    for a in (TA, G):
        for seq, ls in (("A", "-"), ("B", "--")):
            P = (E[(seq, a)] - E[(seq, F)]).unstack("ep")
            S = P.copy()
            for a0 in range(0, 40, 10):
                S.iloc[:, a0:a0 + 10] = P.iloc[:, a0:a0 + 10].T.rolling(3, min_periods=1).mean().T.values
            m = S.mean(axis=0).values
            idx = rng.integers(0, len(S), (2000, len(S)))
            bs = S.values[idx].mean(1)
            ax.plot(eps + 1, m, color=COL[a], lw=2, ls=ls, label=f"{LAB[a]} − Frozen, seq. {seq}")
            if seq == "A":
                ax.fill_between(eps + 1, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0), color=COL[a],
                                alpha=0.15, lw=0)
    ax.set_ylabel("Δ vs Frozen (pts)\nA solid (CI), B dashed")
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="lower left")
    ax = axs[2]
    tr = res["E5"]["dth_traj"]
    for a in (TA, G):
        for seq, ls in (("A", "-"), ("B", "--")):
            if f"{seq}|{a}" in tr:
                ax.plot(eps + 1, tr[f"{seq}|{a}"], color=COL[a], lw=2, ls=ls, label=f"{LAB[a]}, seq. {seq}")
    ax.set_ylabel("mean |Δθ| layer 0\n(episode end)")
    ax.set_xlabel("episode in block")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.suptitle(f"E5 onset → offset → second shift, {res['E5']['n_units']} units (thresholds carried across all 40 episodes)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_e5_curves.png", dpi=130)
    plt.close(fig)


def main():
    sha, pr = check_prereg()
    res, md = {"prereg_sha256": sha}, [f"# E5 / E6 results (auto-generated by scripts/e56_analysis.py)\n\n"
                                       f"Pre-registration sha256 `{sha}`.\n"]
    which = sys.argv[1:] or ["e6", "e5"]
    if "e6" in which and (OUT / "runs" / "e6" / "episodes_e6.csv").exists():
        U, rows = analyse_e6(pr, res, md)
        fig_e6(pr, U, rows, res)
    if "e5" in which and (OUT / "runs" / "e5" / "episodes_e5.csv").exists():
        df, E = analyse_e5(pr, res, md)
        fig_e5(pr, df, E, res)
    for k in ("E6",):
        if k in res:
            for c in res[k]["cells"].values():
                c.pop("closure_per_unit", None)
    (OUT / "results.md").write_text("\n".join(md) + "\n")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("\n".join(md))


if __name__ == "__main__":
    main()
