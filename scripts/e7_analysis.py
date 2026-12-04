"""E7 analysis (pre-registered in archive/E7_heldout_family/preregistration.json).

Unit = (net, seed); unit success = mean 'reached' over its 30 episodes. Paired over the 120 shared units.
Re-uses scripts/bl_analysis.py (cat5, unit_rates, contrast = paired t + Wilcoxon + bootstrap CI + TOST +-5 + MDE,
holm) -- imported, not modified.

  python scripts/e7_analysis.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bl_analysis import CATS, contrast, holm, unit_rates  # noqa: E402

D = ROOT / "archive" / "E7_heldout_family"
EVAL = D / "eval" / "episodes_steer_bias.csv"
BL = ROOT / "archive" / "BL_deadlock_baselines" / "eval" / "steer_bias" / "episodes_steer_bias.csv"
A, B, C = "Frozen SNNv2", "Frozen SNNv2@DR3", "Meta SNNv2@DR3"
TA, GATED, CEIL, DR4 = "ThreshAdapt SNNv2", "ThreshAdapt gated SNNv2", "Frozen SNNv2@ceil", "Frozen SNNv2@DR4"
SHUF = "Meta SNNv2@DR3 shufmod"
MSN = "Meta SNNv2@SNNv2 (expl)"
PRIMARY = [(C, B), (C, A), (B, A), (TA, B), (GATED, B)]
BOOT = 10000


def load(path, rename=None):
    d = defaultdict(lambda: defaultdict(list))
    if not Path(path).exists():
        return d
    for r in csv.DictReader(open(path)):
        arm = (rename or {}).get(r["controller"], r["controller"])
        d[arm][(int(r["net"]), int(r["seed"]))].append(r)
    return d


def complete(rows_by_unit, n=30):
    return {u: rows for u, rows in rows_by_unit.items() if len(rows) >= n}


def ratio(rates, num_arm, base_arm, ceil_arm, units, seed=0):
    rng = np.random.default_rng(seed)
    us = sorted(units)
    a = np.array([rates[num_arm][u]["success"] - rates[base_arm][u]["success"] for u in us])
    c = np.array([rates[ceil_arm][u]["success"] - rates[base_arm][u]["success"] for u in us])
    idx = rng.integers(0, len(us), (BOOT, len(us)))
    r = a[idx].mean(1) / c[idx].mean(1)
    return {"pct": 100 * float(a.mean() / c.mean()),
            "ci": [100 * float(np.percentile(r, 2.5)), 100 * float(np.percentile(r, 97.5))],
            "gap_pts": float(c.mean())}


def curve(rows_by_unit, units):
    """per-episode mean success (pts) over units, and the unit-level first10/last10."""
    m = np.zeros(30)
    f10, l10 = [], []
    for u in units:
        rr = sorted(rows_by_unit[u], key=lambda r: int(r["ep"]))
        s = np.array([int(r["reached"]) for r in rr[:30]], float)
        m += s
        f10.append(s[:10].mean() * 100)
        l10.append(s[-10:].mean() * 100)
    return (100 * m / len(units)).tolist(), np.array(f10), np.array(l10)


def main():
    data = load(EVAL)
    bl = load(BL)
    for arm in list(bl):
        if arm != "Frozen SNNv2":
            data[f"BL:{arm}"] = bl[arm]
    data = {k: complete(v) for k, v in data.items() if v}
    rates = {k: unit_rates(v) for k, v in data.items()}
    units = set.intersection(*[set(rates[k]) for k in (A, B, C) if k in rates])
    res = {"n_units": len(units), "arms": {}, "primary": {}, "secondary": {}, "exploratory": {}}
    rng = np.random.default_rng(0)
    for k, r in rates.items():
        us = sorted(set(r) & units)
        if not us:
            continue
        row = {"n_units": len(us), "n_episodes": int(sum(len(data[k][u]) for u in us))}
        for c in CATS + ["deadlock_to", "still5"]:
            if c in r[us[0]]:
                x = np.array([r[u][c] for u in us])
                idx = rng.integers(0, len(x), (BOOT, len(x)))
                mm = x[idx].mean(1)
                row[c] = [float(x.mean()), float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))]
        if data[k][us[0]][0].get("drift", "") not in ("", None):
            row["drift_end"] = float(np.mean([float(sorted(data[k][u], key=lambda q: int(q["ep"]))[-1]["drift"])
                                              for u in us]))
        res["arms"][k] = row
    # primary (Holm over 5)
    prim = [(a, b) for a, b in PRIMARY if a in rates and b in rates]
    cs = [contrast(rates[a], rates[b], units) for a, b in prim]
    adj = holm([c["success"]["p"] for c in cs])
    adj_t = holm([c["success"]["tost_p"] for c in cs])
    for (a, b), c, p, pt in zip(prim, cs, adj, adj_t):
        c["success"]["p_holm"] = p
        c["success"]["tost_p_holm"] = pt
        res["primary"][f"{a} - {b}"] = c
    k = f"{C} - {B}"
    if k in res["primary"]:
        s = res["primary"][k]["success"]
        res["H1_supported"] = bool(s["diff"] > 0 and s["p_holm"] < 0.05)
        res["H1_equivalent"] = bool(s["tost_p_holm"] < 0.05)
    # R4 "adapts" for each plastic arm: > Frozen (Holm, primary family where present) and >= DR3
    for arm in (C, TA, GATED):
        if arm in rates:
            vf = contrast(rates[arm], rates[A], units)["success"]
            vd = contrast(rates[arm], rates[B], units)["success"]
            res["secondary"][f"adapts:{arm}"] = {"vs_frozen": vf["diff"], "p_vs_frozen_raw": vf["p"],
                                                  "vs_dr3": vd["diff"], "p_vs_dr3_raw": vd["p"]}
    # % of ceiling
    if CEIL in rates:
        cu = units & set(rates[CEIL])
        for arm in (C, B, TA, GATED, DR4) + tuple(x for x in rates if x.startswith("BL:")):
            if arm in rates:
                uu = cu & set(rates[arm])
                res["secondary"][f"pct_ceiling:{arm}"] = ratio(rates, arm, A, CEIL, uu)
        if C in rates:
            res["secondary"][f"pct_ceiling_vs_DR3:{C}"] = ratio(rates, C, B, CEIL, cu & set(rates[C]))
        res["secondary"][f"{CEIL} - {A}"] = contrast(rates[CEIL], rates[A], cu)
    # learning curves / DiD (C vs B)
    if C in data and B in data:
        cc, fc, lc = curve(data[C], sorted(units))
        cb, fb, lb = curve(data[B], sorted(units))
        did = (lc - fc) - (lb - fb)
        idx = rng.integers(0, len(did), (BOOT, len(did)))
        res["secondary"]["DiD_last10_first10_C_vs_B"] = {"diff": float(did.mean()),
                                                          "ci": [float(np.percentile(did[idx].mean(1), 2.5)),
                                                                 float(np.percentile(did[idx].mean(1), 97.5))]}
        res["curves"] = {C: cc, B: cb}
        for arm in (A, TA, GATED, CEIL, DR4):
            if arm in data:
                res["curves"][arm] = curve(data[arm], sorted(units & set(data[arm])))[0]
    # exploratory references
    for a, b in [(DR4, B), (DR4, A), (C, TA), (C, GATED), (SHUF, C), (SHUF, B), (MSN, A)] + \
            [(x, A) for x in rates if x.startswith("BL:")] + [(C, x) for x in rates if x.startswith("BL:")]:
        if a in rates and b in rates:
            uu = units & set(rates[a]) & set(rates[b])
            res["exploratory"][f"{a} - {b}"] = contrast(rates[a], rates[b], uu)
    # per net
    res["per_net"] = {}
    for arm in rates:
        res["per_net"][arm] = [float(np.mean([rates[arm][u]["success"] for u in units if u[0] == n and u in rates[arm]] or [np.nan]))
                               for n in (0, 1, 2)]
    (D / "analysis" / "results.json").write_text(json.dumps(res, indent=1))
    write_md(res)


def f(x, nd=1):
    return f"{x:+.{nd}f}"


def write_md(res):
    L = [f"# E7 results (auto-generated by scripts/e7_analysis.py)", "",
         f"Units: {res['n_units']} (3 nets x seeds 8000-8039), 30 episodes each, steer_bias 0.7 rad/s onset 3 s.", "",
         "## Per-arm outcome split (% of episodes, mean over units [95% bootstrap CI])", "",
         "| arm | units | success | timeout | static coll. | moving coll. | fall | deadlock timeouts (>=5 s still) |",
         "|---|---|---|---|---|---|---|---|"]
    for k, r in res["arms"].items():
        cell = lambda c: (f"{r[c][0]:.1f} [{r[c][1]:.1f}, {r[c][2]:.1f}]" if c in r else "-")
        L.append(f"| {k} | {r['n_units']} | {cell('success')} | {cell('timeout')} | {cell('static')} | "
                 f"{cell('dynamic')} | {cell('fall')} | {cell('deadlock_to')} |")
    L += ["", "## Primary contrasts (Holm over 5, two-sided paired t on unit success; TOST +-5)", "",
          "| contrast | diff [95% boot CI] | p | p Holm | TOST p Holm | Wilcoxon p | MDE80 | d timeout | d static | d moving | d fall |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]

    def row(name, c, holm_=True):
        s = c["success"]
        d = lambda k: f"{c[k]['diff']:+.1f} [{c[k]['ci'][0]:+.1f}, {c[k]['ci'][1]:+.1f}]" if k in c else "-"
        return (f"| {name} | {s['diff']:+.1f} [{s['ci'][0]:+.1f}, {s['ci'][1]:+.1f}] | {s['p']:.2g} | "
                f"{s.get('p_holm', float('nan')):.2g} | {s.get('tost_p_holm', s['tost_p']):.2g} | {s['wilcoxon_p']:.2g} | "
                f"{s['mde80']:.1f} | {d('timeout')} | {d('static')} | {d('dynamic')} | {d('fall')} |")
    for k, c in res["primary"].items():
        L.append(row(k, c))
    if "H1_supported" in res:
        L += ["", f"**H1 (Meta@DR3 > DR3-frozen, Holm p < 0.05): {'SUPPORTED' if res['H1_supported'] else 'NOT supported'}**"
              f"; equivalent within +-5 (TOST, Holm): {res['H1_equivalent']}"]
    L += ["", "## Secondary", ""]
    for k, v in res["secondary"].items():
        if k.startswith("pct_ceiling"):
            L.append(f"* {k}: {v['pct']:.0f}% [{v['ci'][0]:.0f}, {v['ci'][1]:.0f}] (gap {v['gap_pts']:+.1f} pts)")
        elif k.startswith("adapts:"):
            L.append(f"* {k}: vs Frozen {v['vs_frozen']:+.1f} (raw p {v['p_vs_frozen_raw']:.2g}), vs DR3 {v['vs_dr3']:+.1f} "
                     f"(raw p {v['p_vs_dr3_raw']:.2g})")
        elif k.startswith("DiD"):
            L.append(f"* {k}: {v['diff']:+.1f} [{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}] pts")
        else:
            s = v["success"]
            L.append(f"* {k}: {s['diff']:+.1f} [{s['ci'][0]:+.1f}, {s['ci'][1]:+.1f}] (p {s['p']:.2g})")
    L += ["", "## Exploratory contrasts (no multiplicity control)", "",
          "| contrast | diff [95% boot CI] | p | p Holm | TOST p | Wilcoxon p | MDE80 | d timeout | d static | d moving | d fall |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in res["exploratory"].items():
        L.append(row(k, c))
    L += ["", "## Per net (unit success, nets 0/1/2)", ""]
    for k, v in res["per_net"].items():
        L.append(f"* {k}: " + " / ".join(f"{x:.1f}" for x in v))
    (D / "analysis" / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
