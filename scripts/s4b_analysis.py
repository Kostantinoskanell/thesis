"""S4b analysis: the pre-registered held-out-shift test of the S4' gate
(archive/S4b_gate_heldout/preregistration.json, sha256-locked).

  python scripts/s4b_analysis.py            -> results.md, results.json, fig_forest_heldout.png, fig_curves_heldout.png
Statistic helpers (bootstrap, TOST, paired compare, failure mix) imported from scripts/s4_analysis.py.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from s4_analysis import compare, complete, fails, MARGIN  # noqa: E402

OUT = ROOT / "archive" / "S4b_gate_heldout"
F, TA, G = "Frozen SNNv2", "ThreshAdapt SNNv2", "ThreshAdapt gated SNNv2"
ARMS = (F, TA, G)
PRIMARY = ["actuator_asym", "torque_loss", "payload"]
SECONDARY = ["terrain", "lidar_stale"]
EPS = 30


def check_prereg():
    h = hashlib.sha256((OUT / "preregistration.json").read_bytes()).hexdigest()
    if h != (OUT / "preregistration.sha256").read_text().split()[0]:
        raise SystemExit("preregistration.json changed")
    return h


def retention_ci(U, n=10000, seed=0):
    r = np.random.default_rng(seed)
    g = (U[G] - U[F]).values
    t = (U[TA] - U[F]).values
    idx = r.integers(0, len(g), (n, len(g)))
    num, den = g[idx].mean(1), t[idx].mean(1)
    ok = np.abs(den) > 1e-12
    q = num[ok] / den[ok]
    return [float(np.percentile(q, 2.5)), float(np.percentile(q, 97.5))]


def duty(exp):
    wl = OUT / "runs" / exp / "weightlog"
    fs = sorted(wl.glob("ThreshAdapt_gated_SNNv2_net*_seed*.csv"))
    if not fs:
        return None
    per_net, allv = {}, []
    for f in fs:
        v = pd.read_csv(f)
        n = int(f.name.split("_net")[1].split("_")[0])
        per_net.setdefault(n, []).append(v)
        allv.append(v)
    v = pd.concat(allv)
    return {"m_mean": float(v.gate_m_mean.mean()), "closed_frac": float(v.gate_closed_frac.mean()),
            "closed_frac_per_net": {n: float(pd.concat(x).gate_closed_frac.mean()) for n, x in sorted(per_net.items())},
            "s_motor_end_mean": float(v.s_motor_end.mean()),
            "dth_absmean_L0": float(v.dth_absmean_L0.mean()), "units": len(fs)}


def ta_dth(exp):
    fs = sorted((OUT / "runs" / exp / "weightlog").glob("ThreshAdapt_SNNv2_net*_seed*.csv"))
    if not fs:
        return None
    return float(pd.concat([pd.read_csv(f) for f in fs]).dth_absmean_L0.mean())


def fmt(r):
    return f"{r['delta']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]"


def analyse():
    sha = check_prereg()
    res = {}
    for exp in PRIMARY + SECONDARY:
        p = OUT / "runs" / exp / f"episodes_{exp}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df["unit"] = df.net.astype(str) + "_" + df.seed.astype(str)
        df = complete(df, list(ARMS), EPS)
        if df.empty:
            continue
        U = df.groupby(["unit", "controller"]).reached.mean().unstack()
        r = {"units": int(len(U)), "success": {a: float(100 * U[a].mean()) for a in ARMS},
             "G-F": compare(U, G, F), "TA-F": compare(U, TA, F), "G-TA": compare(U, G, TA),
             "fails": {a: fails(df, a) for a in ARMS}, "duty": duty(exp), "ta_dth_absmean_L0": ta_dth(exp)}
        name = {"G": G, "TA": TA, "F": F}
        for k in ("G-F", "TA-F", "G-TA"):
            a, b = k.split("-")
            d = 100 * (U[name[a]] - U[name[b]]).values
            r[k]["p_t_less"] = float(stats.ttest_1samp(d, 0.0, alternative="less").pvalue)
        ta = r["TA-F"]["delta"]
        r["retention"] = r["G-F"]["delta"] / ta if abs(ta) > 1e-9 else None
        r["retention_ci"] = retention_ci(U) if abs(ta) > 1e-9 else None
        r["per_net"] = {}
        for n in (0, 1, 2):
            Un = U[U.index.str.startswith(f"{n}_")]
            r["per_net"][n] = {"G-F": float(100 * (Un[G] - Un[F]).mean()),
                               "TA-F": float(100 * (Un[TA] - Un[F]).mean()),
                               "G-TA": float(100 * (Un[G] - Un[TA]).mean())}
        r["curve"] = {a: df[df.controller == a].groupby("ep").reached.mean().mul(100).round(2).tolist() for a in ARMS}
        r["fell_any"] = {a: float(df[df.controller == a].fell.mean() * 100) for a in ARMS}
        res[exp] = r

    def family(shifts, tag):
        sh = [s for s in shifts if s in res]
        if not sh:
            return
        for key, pk in (("TA-F", "p_t"), ("G-F", "p_tost"), ("G-F", "p_t_greater"), ("G-F", "p_t_less")):
            adj = multipletests([res[s][key][pk] for s in sh], method="holm")[1]
            for s, a in zip(sh, adj):
                res[s][key][pk + "_holm"] = float(a)
        for s in sh:
            r = res[s]
            t = r["TA-F"]
            r["Q0"] = ("TA helps" if t["delta"] > 0 and t["p_t_holm"] < 0.05 else
                       "TA hurts" if t["delta"] < 0 and t["p_t_holm"] < 0.05 else "TA null")
            g = r["G-F"]
            if g["p_tost_holm"] < 0.05 or (g["delta"] > 0 and g["p_t_greater_holm"] < 0.05):
                r["Q1"] = "NON-HARM"
            elif g["delta"] < 0 and g["p_t_less_holm"] < 0.05:
                r["Q1"] = "HARM"
            else:
                r["Q1"] = "INCONCLUSIVE"
            r["family"] = tag
        q2 = [s for s in sh if res[s]["Q0"] != "TA null"]
        if q2:
            adj = multipletests([res[s]["G-TA"]["p_t"] for s in q2], method="holm")[1]
            for s, a in zip(q2, adj):
                res[s]["G-TA"]["p_t_holm_q2"] = float(a)
                if res[s]["Q0"] == "TA helps":
                    res[s]["Q2"] = "gain kept" if res[s]["retention"] >= 0.5 else "gain NOT kept"
                else:
                    res[s]["Q2"] = "harm blocked" if res[s]["Q1"] == "NON-HARM" else "harm NOT blocked"
    family(PRIMARY, "primary")
    family(SECONDARY, "secondary (not in verdict)")

    verdict = "PENDING"
    if all(s in res for s in PRIMARY):
        q1 = [res[s]["Q1"] for s in PRIMARY]
        helps = [s for s in PRIMARY if res[s]["Q0"] == "TA helps"]
        if "HARM" in q1 or any(res[s]["retention"] < 0 for s in helps):
            verdict = "FAILS"
        elif all(q == "NON-HARM" for q in q1) and all(res[s]["retention"] >= 0.5 for s in helps):
            verdict = "GENERALISES"
        else:
            verdict = "PARTIAL"

    L = ["# S4b — held-out-shift test of the S4' efference-copy gate (pre-registered)\n",
         f"Pre-registration sha256 `{sha}`. Units: 3 nets × seeds 9200–9219 (60 per shift), 30 episodes, "
         "all arms run on PC 2. Δ in success-rate points, paired over units, bootstrap 95% CI. "
         "Holm over the 3 primary shifts (secondary: over the 2 secondary shifts).\n",
         "| shift | family | units | Frozen | ThreshAdapt | gated | Δ TA − F | p TA−F (two-sided, Holm) | Q0 | "
         "Δ gated − F | TOST ±5 p (Holm) | p gated<F (Holm) | Q1 | Δ gated − TA | p (Holm, Q2 family) | retention R [95% CI] | Q2 | "
         "gate closed frac. / m̄ |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, r in res.items():
        du = r["duty"]
        ret = "—" if r["retention"] is None or r["Q0"] == "TA null" else \
            f"{r['retention']:.2f} [{r['retention_ci'][0]:.2f}, {r['retention_ci'][1]:.2f}]"
        pq2 = r["G-TA"].get("p_t_holm_q2")
        dus = "" if du is None else f"{du['closed_frac']:.2f} / {du['m_mean']:.2f}"
        L.append(f"| {s} | {r.get('family', '')} | {r['units']} | {r['success'][F]:.1f}% | {r['success'][TA]:.1f}% | "
                 f"{r['success'][G]:.1f}% | {fmt(r['TA-F'])} | {r['TA-F'].get('p_t_holm', float('nan')):.2g} | "
                 f"{r.get('Q0', '')} | **{fmt(r['G-F'])}** | {r['G-F'].get('p_tost_holm', float('nan')):.2g} | "
                 f"{r['G-F'].get('p_t_less_holm', float('nan')):.2g} | **{r.get('Q1', '')}** | {fmt(r['G-TA'])} | "
                 f"{'—' if pq2 is None else f'{pq2:.2g}'} | {ret} | {r.get('Q2', '—')} | "
                 f"{dus} |")
    L.append(f"\n**Verdict (pre-registered rule, primary shifts): {verdict}**\n")
    L.append("Unadjusted p (paired t two-sided TA−F / TOST G−F / Wilcoxon G−F): " + "; ".join(
        f"{s}: {r['TA-F']['p_t']:.2g} / {r['G-F']['p_tost']:.2g} / {r['G-F']['p_wilcoxon']:.2g}" for s, r in res.items()))
    L.append("\nFailure composition (% of episodes: static / dynamic collision / timeout / fell):\n")
    for s, r in res.items():
        L.append(f"* {s}: " + "; ".join(f"{ {F: 'Frozen', TA: 'TA', G: 'gated'}[a]} "
                                        f"{r['fails'][a]['static']:.1f} / {r['fails'][a]['dynamic']:.1f} / "
                                        f"{r['fails'][a]['timeout']:.1f} / {r['fails'][a]['fell']:.1f}" for a in ARMS))
    L.append("\nPer net (net 0 / 1 / 2): Δ gated − F | Δ TA − F | Δ gated − TA | gate closed fraction\n")
    for s, r in res.items():
        pn = r["per_net"]
        cl = r["duty"]["closed_frac_per_net"] if r["duty"] else {}
        L.append(f"* {s}: " + " / ".join(f"{pn[n]['G-F']:+.1f}" for n in (0, 1, 2)) + " | " +
                 " / ".join(f"{pn[n]['TA-F']:+.1f}" for n in (0, 1, 2)) + " | " +
                 " / ".join(f"{pn[n]['G-TA']:+.1f}" for n in (0, 1, 2)) + " | " +
                 " / ".join(f"{cl.get(n, float('nan')):.2f}" for n in (0, 1, 2)))
    L.append("\nThreshold drift (mean |Δθ| layer 0 at episode end): " + "; ".join(
        f"{s}: TA {r['ta_dth_absmean_L0']:.4f}, gated {r['duty']['dth_absmean_L0']:.4f}" for s, r in res.items()
        if r["duty"] and r["ta_dth_absmean_L0"] is not None))
    (OUT / "results.md").write_text("\n".join(L) + "\n")
    (OUT / "results.json").write_text(json.dumps({"prereg_sha256": sha, "verdict": verdict, "results": res},
                                                 indent=1, default=str))
    print("\n".join(L))
    figures(res)


def figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {F: "#7f7f7f", TA: "#dd8452", G: "#4c72b0"}
    lab = {F: "Frozen", TA: "ThreshAdapt", G: "ThreshAdapt + efference gate"}
    ex = list(res)
    fig, a_ = plt.subplots(figsize=(7.2, 0.62 * len(ex) + 1.4), dpi=100)
    y = np.arange(len(ex))
    for off, key, arm in ((-0.17, "TA-F", TA), (0.17, "G-F", G)):
        m = [res[e][key]["delta"] for e in ex]
        lo = [res[e][key]["delta"] - res[e][key]["ci"][0] for e in ex]
        hi = [res[e][key]["ci"][1] - res[e][key]["delta"] for e in ex]
        a_.errorbar(m, y + off, xerr=[lo, hi], fmt="o", color=col[arm], label=lab[arm] + " − Frozen", capsize=3)
    a_.axvspan(-MARGIN, MARGIN, color="#cccccc", alpha=0.35, lw=0, label="±5 pts equivalence margin")
    a_.axvline(0, color="k", lw=0.8)
    names = [f"{e}{'' if res[e].get('family') == 'primary' else ' (sec.)'}\nclosed {res[e]['duty']['closed_frac']:.2f}"
             if res[e]["duty"] else e for e in ex]
    a_.set_yticks(y, names, fontsize=8)
    a_.invert_yaxis()
    a_.set_xlabel("Δ success vs Frozen (pts, paired bootstrap 95% CI, 60 units)")
    a_.set_title("S4b: S4′ gate on held-out shifts (gate parameters locked from S4′)", fontsize=9)
    a_.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_forest_heldout.png")
    fig, ax = plt.subplots(1, len(ex), figsize=(2.9 * len(ex), 2.9), dpi=90, sharey=True)
    ax = np.atleast_1d(ax)
    for a_, e in zip(ax, ex):
        for arm in ARMS:
            c = np.array(res[e]["curve"][arm])
            k = np.convolve(c, np.ones(5) / 5, mode="valid")
            a_.plot(np.arange(len(k)) + 3, k, color=col[arm], label=lab[arm], lw=1.6)
        a_.set_title(f"{e} ({res[e]['units']} units)", fontsize=9)
        a_.set_xlabel("episode")
    ax[0].set_ylabel("success % (5-ep rolling)")
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_curves_heldout.png")


if __name__ == "__main__":
    analyse()
