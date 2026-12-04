"""E4 analysis (pre-registered statistics in archive/E4_world_shifts/preregistration.json).

  .venv/bin/python scripts/e4_analysis.py [--partial]
Output: archive/E4_world_shifts/analysis/main.json + main.md (+ screening.md).
--partial: allow incomplete conditions (interim look; numbers are NOT the pre-registered result).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import e4_runner as R  # noqa: E402

AN = R.OUT / "analysis"
SHIFTS = ["fast_movers", "pursuer", "crowd"]
CONDS = SHIFTS + ["none"]
V2 = [R.TA, R.G, R.INT, R.ESC, R.DR]
PLASTIC = [R.TA, R.G, R.INT, R.PE]
CONTRASTS = [(a, R.F) for a in V2] + [(R.PE, R.PF)]
SHORT = {R.F: "Frozen", R.TA: "ThreshAdapt", R.G: "D30 gated", R.INT: "D34 integral", R.ESC: "Frozen+escape",
         R.DR: "DR-frozen", R.PF: "Frozen (old nets)", R.PE: "e-prop (old nets)"}
OUT5 = ["success", "static", "moving", "fall", "timeout"]
MARGIN = 5.0
NBOOT = 10_000


def out5(df):
    o = np.where(df.reached == 1, "success",
                 np.where((df.collision == 1) & (df.collision_kind == "static"), "static",
                          np.where((df.collision == 1) & (df.collision_kind == "dynamic"), "moving",
                                   np.where(df.fell == 1, "fall", "timeout"))))
    return o


def load(partial=False):
    dfs = []
    for c in CONDS:
        p = R.OUT / "runs" / f"ev_{c}" / f"episodes_ev_{c}.csv"
        if p.exists():
            d = pd.read_csv(p, keep_default_na=False, na_values=[""])
            d["cond"] = c
            dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df["collision_kind"] = df["collision_kind"].fillna("")
    df["out"] = out5(df)
    df["deadlock_to"] = (df.out == "timeout") & (df.t_still5 >= 0)
    if df.duplicated(["cond", "controller", "net", "seed", "ep"]).any():
        raise SystemExit("duplicate rows")
    return df


def unit_table(df, partial):
    """unit rates (pts) per (cond, arm, net, seed) for complete units only."""
    g = df.groupby(["cond", "controller", "net", "seed"])
    n = g.size()
    if not partial and (n != R.EPS).any():
        raise SystemExit(f"incomplete units: {n[n != R.EPS].head()}")
    n = n[n == R.EPS]
    keep = df.set_index(["cond", "controller", "net", "seed"]).index.isin(n.index)
    d = df[keep]
    g = d.groupby(["cond", "controller", "net", "seed"])
    u = pd.DataFrame({o: g.apply(lambda x, o=o: 100 * (x.out == o).mean()) for o in OUT5})
    u["deadlock_to"] = g.apply(lambda x: 100 * x.deadlock_to.mean())
    u["wander_to"] = u["timeout"] - u["deadlock_to"]
    mv = g.apply(lambda x: (x.out == "moving").sum())
    ex = g.t_exposed.sum()
    u["moving_per100s"] = 100 * mv / ex.replace(0, np.nan)
    u["exposed_s"] = g.t_exposed.mean()
    u["n_escape"] = g.n_escape.mean()
    u["first5"] = g.apply(lambda x: 100 * x[x.ep < 5].reached.mean())
    u["last5"] = g.apply(lambda x: 100 * x[x.ep >= 25].reached.mean())
    return u.reset_index()


def paired(u, cond, a, b, col):
    A = u[(u.cond == cond) & (u.controller == a)].set_index(["net", "seed"])[col]
    B = u[(u.cond == cond) & (u.controller == b)].set_index(["net", "seed"])[col]
    idx = A.index.intersection(B.index)
    d = (A.loc[idx] - B.loc[idx]).dropna().to_numpy(float)
    n = len(d)
    if n < 3:
        return {"n": n}
    rng = np.random.default_rng(0)
    bs = d[rng.integers(0, n, (NBOOT, n))].mean(1)
    sd = d.std(ddof=1)
    se = sd / np.sqrt(n)
    if se > 0:
        p = float(stats.ttest_1samp(d, 0).pvalue)
        t_lo = (d.mean() + MARGIN) / se
        t_hi = (d.mean() - MARGIN) / se
        p_tost = float(max(stats.t.sf(t_lo, n - 1), stats.t.cdf(t_hi, n - 1)))
    else:
        p, p_tost = (1.0 if d.mean() == 0 else 0.0), (0.0 if abs(d.mean()) < MARGIN else 1.0)
    try:
        pw = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        pw = 1.0
    return {"n": n, "delta": float(d.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "sd": float(sd), "p": p, "p_wilcoxon": pw, "p_tost": p_tost,
            "mean_a": float(A.loc[idx].mean()), "mean_b": float(B.loc[idx].mean())}


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * ps[i]))
        adj[i] = run
    return adj.tolist()


def label(r):
    if r["p_holm"] < 0.05:
        return "helps" if r["delta"] > 0 else "hurts"
    return "equivalent" if r["p_tost_holm"] < 0.05 else "inconclusive"


def label_floor(r):
    if r["p_holm"] < 0.05:
        return "moves floor (fewer)" if r["delta"] < 0 else "moves floor (more)"
    return "equivalent" if r["p_tost_holm"] < 0.05 else "inconclusive"


def mde80(sd, n, m):
    return float((stats.norm.ppf(1 - 0.05 / m / 2) + stats.norm.ppf(0.8)) * sd / np.sqrt(n))


def f1(x, nd=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{nd}f}"


def ci(r, nd=1):
    return f"{r['delta']:+.{nd}f} [{r['ci'][0]:+.{nd}f}, {r['ci'][1]:+.{nd}f}]"


def pf(p):
    return "<1e-4" if p < 1e-4 else (f"{p:.4f}" if p < 0.01 else f"{p:.3f}")


def anatomy(df):
    """problem B anatomy over moving collisions (descriptive)."""
    m = df[df.out == "moving"].copy()
    res = {}
    for (c, a), g in m.groupby(["cond", "controller"]):
        tot = df[(df.cond == c) & (df.controller == a)]
        fails = (tot.out != "success").sum()
        b = pd.to_numeric(g.coll_bearing_deg, errors="coerce").abs()
        closing = pd.to_numeric(g.coll_mover_closing, errors="coerce")
        toward = pd.to_numeric(g.coll_robot_toward, errors="coerce")
        res[f"{c}|{a}"] = {
            "n_moving": int(len(g)), "share_of_failures": float(len(g) / max(1, fails)),
            "src": {k: int(v) for k, v in g.coll_src.value_counts().items()},
            "side_hits": float(((b >= 45) & (b <= 135)).mean()), "frontal": float((b < 45).mean()),
            "rear": float((b > 135).mean()),
            "mover_ran_into_robot": float(((closing > 0) & (toward <= 0.05)).mean()),
            "median_t_after_onset": float((pd.to_numeric(g.coll_t, errors="coerce") - g.onset_s).median()),
        }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    AN.mkdir(parents=True, exist_ok=True)
    pr = R.prereg()
    ch = R.choice()
    df = load(args.partial)
    u = unit_table(df, args.partial)
    res = {"prereg_sha256": R.sha(R.PREREG), "choice_sha256": R.sha(R.CHOICE), "partial": args.partial,
           "chosen": ch["chosen"], "n_episodes": int(len(df))}
    # ---------------- arm summary (5-way split, % of episodes, complete units only)
    summ = {}
    for (c, a), g in u.groupby(["cond", "controller"]):
        summ[f"{c}|{a}"] = {"units": int(len(g)), **{k: float(g[k].mean()) for k in
                                                     OUT5 + ["deadlock_to", "wander_to", "moving_per100s",
                                                             "exposed_s", "n_escape", "first5", "last5"]}}
    res["summary"] = summ
    # ---------------- primary: 18 success contrasts
    prim = []
    for c in SHIFTS:
        for a, b in CONTRASTS:
            r = paired(u, c, a, b, "success")
            if r.get("n", 0) >= 3:
                prim.append({"cond": c, "arm": a, "ref": b, **r})
    if prim:
        hp = holm([r["p"] for r in prim])
        ht = holm([r["p_tost"] for r in prim])
        for r, x, y in zip(prim, hp, ht):
            r["p_holm"], r["p_tost_holm"] = x, y
            r["label"] = label(r)
            r["mde80"] = mde80(r["sd"], r["n"], len(prim))
            if r["arm"] in (R.TA, R.G, R.INT):
                vdr = paired(u, r["cond"], r["arm"], R.DR, "success")
                r["vs_DR"] = {k: vdr.get(k) for k in ("delta", "ci", "p")}
                r["adapts_R4"] = bool(r["label"] == "helps" and vdr.get("delta", -1) >= 0)
            elif r["arm"] == R.PE:
                r["adapts_R4"] = bool(r["label"] == "helps")
    res["primary"] = prim
    pl = [r for r in prim if r["arm"] in PLASTIC]
    if any(r.get("adapts_R4") for r in pl):
        v = "FALSIFIED"
    elif pl and all(r["label"] in ("equivalent", "hurts") for r in pl):
        v = "STRONGLY SUPPORTED"
    else:
        v = "SUPPORTED"
    res["H1p_verdict"] = v if len(pl) == 12 else f"{v} (INCOMPLETE: {len(pl)}/12 plastic cells)"
    # ---------------- HB1: Frozen moving-collision % shift - none
    hb1 = []
    for c in SHIFTS:
        for col in ("moving", "moving_per100s"):
            A = u[(u.controller == R.F) & (u.cond == c)].set_index(["net", "seed"])[col]
            B = u[(u.controller == R.F) & (u.cond == "none")].set_index(["net", "seed"])[col]
            uu = pd.concat([A.rename("a"), B.rename("b")], axis=1).dropna()
            tmp = pd.DataFrame({"cond": "x", "controller": ["A"] * len(uu) + ["B"] * len(uu),
                                "net": list(uu.index.get_level_values(0)) * 2,
                                "seed": list(uu.index.get_level_values(1)) * 2,
                                col: list(uu.a) + list(uu.b)})
            r = paired(tmp, "x", "A", "B", col)
            if r.get("n", 0) >= 3:
                hb1.append({"cond": c, "measure": col, **r})
    for col in ("moving", "moving_per100s"):
        sub = [r for r in hb1 if r["measure"] == col]
        for r, x in zip(sub, holm([r["p"] for r in sub])):
            r["p_holm"] = x
    res["HB1"] = hb1
    res["HB1_verdict"] = ("SUPPORTED" if len([r for r in hb1 if r["measure"] == "moving"]) == 3 and
                          all(r["delta"] > 0 and r["p_holm"] < 0.05 for r in hb1 if r["measure"] == "moving")
                          else "NOT SUPPORTED")
    # ---------------- HB2: delta moving % (arm - its Frozen), 4 conditions x 6
    hb2 = []
    for c in CONDS:
        for a, b in CONTRASTS:
            r = paired(u, c, a, b, "moving")
            if r.get("n", 0) >= 3:
                hb2.append({"cond": c, "arm": a, "ref": b, **r})
    if hb2:
        for r, x, y in zip(hb2, holm([r["p"] for r in hb2]), holm([r["p_tost"] for r in hb2])):
            r["p_holm"], r["p_tost_holm"] = x, y
            r["label"] = label_floor(r)
    res["HB2"] = hb2
    res["HB2_verdict"] = ("SUPPORTED (every cell TOST-equivalent)" if len(hb2) == 24 and
                          all(r["p_tost_holm"] < 0.05 for r in hb2) else
                          "NOT SUPPORTED: " + "; ".join(f"{SHORT[r['arm']]} {r['cond']} {r['label']}"
                                                        for r in hb2 if r["p_tost_holm"] >= 0.05))
    # ---------------- secondary
    sec = {"split5": [], "shift_specific": [], "none_success": [], "per_net": []}
    for c in CONDS:
        for a, b in CONTRASTS:
            row = {"cond": c, "arm": a}
            for col in OUT5 + ["deadlock_to", "wander_to"]:
                r = paired(u, c, a, b, col)
                row[col] = {k: r.get(k) for k in ("delta", "ci", "p")}
            sec["split5"].append(row)
            if c == "none":
                r = paired(u, c, a, b, "success")
                sec["none_success"].append({"arm": a, **{k: r.get(k) for k in ("n", "delta", "ci", "p", "p_tost")}})
    for c in SHIFTS:
        for a, b in CONTRASTS:
            ua = u[u.controller.isin([a, b]) & u.cond.isin([c, "none"])].pivot_table(
                index=["net", "seed"], columns=["cond", "controller"], values="success")
            try:
                d = (ua[(c, a)] - ua[(c, b)]) - (ua[("none", a)] - ua[("none", b)])
            except KeyError:
                continue
            d = d.dropna().to_numpy()
            if len(d) >= 3:
                rng = np.random.default_rng(0)
                bs = d[rng.integers(0, len(d), (NBOOT, len(d)))].mean(1)
                sec["shift_specific"].append({"cond": c, "arm": a, "n": len(d), "delta": float(d.mean()),
                                              "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                              "p": float(stats.ttest_1samp(d, 0).pvalue)})
        for a, b in CONTRASTS:
            for net in (0, 1, 2):
                r = paired(u[u.net == net], c, a, b, "success")
                if r.get("n", 0) >= 3:
                    sec["per_net"].append({"cond": c, "arm": a, "net": net, "delta": r["delta"], "p": r["p"]})
    res["secondary"] = sec
    res["anatomy"] = anatomy(df[df.set_index(["cond", "controller", "net", "seed"]).index.isin(
        u.set_index(["cond", "controller", "net", "seed"]).index)])
    (AN / ("main_partial.json" if args.partial else "main.json")).write_text(json.dumps(res, indent=1))
    write_md(res, args.partial)


def write_md(res, partial):
    L = [f"# E4 analysis{' (PARTIAL, interim)' if partial else ''}", "",
         f"prereg sha256 `{res['prereg_sha256']}`, choice sha256 `{res['choice_sha256']}`; "
         f"{res['n_episodes']} episodes. Chosen severities: " +
         ", ".join(f"{k} = {v['severity']:g} (screen {v['frozen_screen_success']:.1f} %)" for k, v in res["chosen"].items()),
         "", "## 5-way outcome split (% of episodes, unit means; complete units)", "",
         "| condition | arm | units | success | static | moving | fall | timeout (deadlock) | moving / 100 s exposed | escapes/ep |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in res["summary"].items():
        c, a = k.split("|")
        L.append(f"| {c} | {SHORT.get(a, a)} | {s['units']} | {s['success']:.1f} | {s['static']:.1f} | {s['moving']:.1f} | "
                 f"{s['fall']:.1f} | {s['timeout']:.1f} ({s['deadlock_to']:.1f}) | {s['moving_per100s']:.2f} | {s['n_escape']:.2f} |")
    L += ["", f"## Primary: Δ success vs Frozen (Holm over {len(res['primary'])}; TOST ±5 Holm over the same)", "",
          "| shift | arm | n | Δ success [95 % CI] | p (Holm) | TOST p (Holm) | Wilcoxon p | vs DR-frozen | MDE80 | label | adapts (R4) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["primary"]:
        vd = r.get("vs_DR")
        L.append(f"| {r['cond']} | {SHORT[r['arm']]} | {r['n']} | {ci(r)} | {pf(r['p'])} ({pf(r['p_holm'])}) | "
                 f"{pf(r['p_tost'])} ({pf(r['p_tost_holm'])}) | {pf(r['p_wilcoxon'])} | "
                 f"{f1(vd['delta']) if vd else '—'} | {r['mde80']:.1f} | **{r['label']}** | "
                 f"{'yes' if r.get('adapts_R4') else ('no' if 'adapts_R4' in r else '—')} |")
    L += ["", f"**H1′ (E4) verdict: {res['H1p_verdict']}**", "",
          "## HB1: Frozen moving collisions, shift − none (Holm over 3 per measure)", "",
          "| shift | measure | Frozen shift | Frozen none | Δ [95 % CI] | p (Holm) |", "|---|---|---|---|---|---|"]
    for r in res["HB1"]:
        L.append(f"| {r['cond']} | {r['measure']} | {r['mean_a']:.2f} | {r['mean_b']:.2f} | {ci(r, 2)} | "
                 f"{pf(r['p'])} ({pf(r['p_holm'])}) |")
    L += ["", f"**HB1 verdict: {res['HB1_verdict']}**", "",
          f"## HB2: Δ moving-collision % vs Frozen (TOST ±5 and t, Holm over {len(res['HB2'])})", "",
          "| condition | arm | Δ moving [95 % CI] | p (Holm) | TOST p (Holm) | label |", "|---|---|---|---|---|---|"]
    for r in res["HB2"]:
        L.append(f"| {r['cond']} | {SHORT[r['arm']]} | {ci(r)} | {pf(r['p'])} ({pf(r['p_holm'])}) | "
                 f"{pf(r['p_tost'])} ({pf(r['p_tost_holm'])}) | {r['label']} |")
    L += ["", f"**HB2 verdict: {res['HB2_verdict']}**", "",
          "## Secondary: 5-way Δ vs Frozen (pts; unadjusted)", "",
          "| condition | arm | Δ success | Δ static | Δ moving | Δ fall | Δ timeout | Δ deadlock TO | Δ wandering TO |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in res["secondary"]["split5"]:
        L.append(f"| {r['cond']} | {SHORT[r['arm']]} | " + " | ".join(
            f1(r[k]["delta"]) for k in OUT5 + ["deadlock_to", "wander_to"]) + " |")
    L += ["", "## Secondary: shift-specific effect (arm − Frozen | shift) − (arm − Frozen | none), unadjusted", "",
          "| shift | arm | n | Δ [95 % CI] | p |", "|---|---|---|---|---|"]
    for r in res["secondary"]["shift_specific"]:
        L.append(f"| {r['cond']} | {SHORT[r['arm']]} | {r['n']} | {ci(r)} | {pf(r['p'])} |")
    L += ["", "## Problem B anatomy (moving collisions; descriptive)", "",
          "| condition | arm | n | share of failures | source | side / front / rear | mover ran into robot | median t after onset (s) |",
          "|---|---|---|---|---|---|---|---|"]
    for k, a in res["anatomy"].items():
        c, arm = k.split("|")
        L.append(f"| {c} | {SHORT.get(arm, arm)} | {a['n_moving']} | {100 * a['share_of_failures']:.0f} % | "
                 f"{', '.join(f'{s} {n}' for s, n in a['src'].items())} | {100 * a['side_hits']:.0f} / {100 * a['frontal']:.0f} / "
                 f"{100 * a['rear']:.0f} % | {100 * a['mover_ran_into_robot']:.0f} % | {a['median_t_after_onset']:.1f} |")
    L += ["", "## Per-net Δ success (sign check)", "", "| shift | arm | net 0 | net 1 | net 2 |", "|---|---|---|---|---|"]
    pn = {}
    for r in res["secondary"]["per_net"]:
        pn.setdefault((r["cond"], r["arm"]), {})[r["net"]] = r["delta"]
    for (c, a), d in pn.items():
        L.append(f"| {c} | {SHORT[a]} | " + " | ".join(f1(d.get(n)) for n in (0, 1, 2)) + " |")
    (AN / ("main_partial.md" if partial else "main.md")).write_text("\n".join(L) + "\n")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
