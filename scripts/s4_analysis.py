"""S4' evaluation analysis: the pre-registered criteria (archive/S4_homeostatic_gate/preregistration.json).

  python scripts/s4_analysis.py gate [--ref archive/P4_dr_ceiling/ref_pc2]
  python scripts/s4_analysis.py asd  [--ref archive/P4_dr_ceiling/ref_pc2]
Gate: rows of the gated arm (runs/ev_<exp>/) + PC-2 Frozen / ThreshAdapt reference rows (Track B's
ref_pc2/<exp>/episodes_<exp>.csv, or own rows in runs/ev_<exp>/ if present there). Complete units
only (all three arms x 30 episodes). Writes results_gate.md, results_gate.json, figures.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
S4 = ROOT / "archive" / "S4_homeostatic_gate"
F, TA, G = "Frozen SNNv2", "ThreshAdapt SNNv2", "ThreshAdapt gated SNNv2"
A1, ASD = "Frozen ASD SNNv2@a1", "Frozen ASD SNNv2"
MARGIN = 5.0
EXPS = ["e1", "cmd_latency", "steer_bias", "lidar_yaw", "none"]


def boot(d, n=10000, seed=0):
    r = np.random.default_rng(seed)
    m = d[r.integers(0, len(d), (n, len(d)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def tost(d, margin=MARGIN):
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0 if abs(d.mean()) < margin else 1.0
    return float(max(1 - stats.t.cdf((d.mean() + margin) / se, n - 1),
                     stats.t.cdf((d.mean() - margin) / se, n - 1)))


def compare(U, a, b):
    d = 100 * (U[a] - U[b]).values
    lo, hi = boot(d)
    t = stats.ttest_1samp(d, 0.0)
    try:
        w = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    except ValueError:
        w = 1.0
    return {"delta": float(d.mean()), "ci": [float(lo), float(hi)], "p_t": float(t.pvalue),
            "p_t_greater": float(stats.ttest_1samp(d, 0.0, alternative="greater").pvalue),
            "p_wilcoxon": float(w), "p_tost": tost(d), "n": int(len(d))}


def load_rows(exp, ref_dir, mine_prefix="ev_"):
    parts = []
    mine = S4 / "runs" / f"{mine_prefix}{exp}" / f"episodes_{mine_prefix}{exp}.csv"
    if mine.exists():
        parts.append(pd.read_csv(mine))
    if ref_dir is not None:
        rf = Path(ref_dir) / exp / f"episodes_{exp}.csv"
        if rf.exists():
            r = pd.read_csv(rf)
            have = set(parts[0].controller.unique()) if parts else set()
            parts.append(r[~r.controller.isin(have)])
    df = pd.concat(parts, ignore_index=True)
    df["unit"] = df.net.astype(str) + "_" + df.seed.astype(str)
    return df


def complete(df, arms, n_eps):
    df = df[df.controller.isin(arms)]
    cnt = df.groupby(["unit", "controller"]).size().unstack().reindex(columns=arms)
    full = cnt[(cnt >= n_eps).all(axis=1)].index
    return df[df.unit.isin(full)]


def fails(df, arm):
    d = df[df.controller == arm]
    return {"static": float((d.collision_kind == "static").mean() * 100),
            "dynamic": float((d.collision_kind == "dynamic").mean() * 100),
            "timeout": float(((d.reached == 0) & (d.collision == 0) & (d.fell == 0)).mean() * 100),
            "fell": float(d.fell.mean() * 100)}


def gate_duty(exp):
    wl = S4 / "runs" / f"ev_{exp}" / "weightlog"
    fs = sorted(wl.glob("ThreshAdapt_gated_SNNv2_net*_seed*.csv"))
    if not fs:
        return None
    v = pd.concat([pd.read_csv(f) for f in fs])
    return {"m_mean": float(v.gate_m_mean.mean()), "closed_frac": float(v.gate_closed_frac.mean()),
            "dth_absmean_L0": float(v.dth_absmean_L0.mean())}


def fmt(r):
    return f"{r['delta']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]"


def run_gate(ref_dir):
    res, L = {}, []
    for exp in EXPS:
        try:
            df = load_rows(exp, ref_dir)
        except ValueError:
            continue
        df = complete(df, [F, TA, G], 30)
        if df.empty:
            continue
        U = df.groupby(["unit", "controller"]).reached.mean().unstack()
        r = {"units": int(len(U)), "success": {a: float(100 * U[a].mean()) for a in (F, TA, G)},
             "G-F": compare(U, G, F), "TA-F": compare(U, TA, F), "G-TA": compare(U, G, TA),
             "fails": {a: fails(df, a) for a in (F, TA, G)}, "duty": gate_duty(exp)}
        ta_gain = r["TA-F"]["delta"]
        r["retained"] = r["G-F"]["delta"] / ta_gain if abs(ta_gain) > 1e-9 else None
        pn = {}
        for n in (0, 1, 2):
            Un = U[U.index.str.startswith(f"{n}_")]
            pn[n] = float(100 * (Un[G] - Un[F]).mean())
        r["per_net_G-F"] = pn
        # learning curve (success by episode index)
        r["curve"] = {a: df[df.controller == a].groupby("ep").reached.mean().mul(100).round(2).tolist()
                      for a in (F, TA, G)}
        res[exp] = r
    # criteria
    crit = {}
    sup = [e for e in ("e1", "cmd_latency") if e in res]
    if sup:
        ps = [res[e]["G-F"]["p_t_greater"] for e in sup]
        holm = multipletests(ps, method="holm")[1]
        for e, p in zip(sup, holm):
            res[e]["G-F"]["p_holm_greater"] = float(p)
        names = {"e1": "C1", "cmd_latency": "C2"}
        for e in sup:
            crit[names[e]] = bool(res[e]["G-F"]["delta"] > 0 and res[e]["G-F"]["p_holm_greater"] < 0.05)
    if "steer_bias" in res:
        crit["C3"] = bool(res["steer_bias"]["G-F"]["p_tost"] < 0.05)
    if "none" in res:
        crit["C4"] = bool(res["none"]["G-F"]["p_tost"] < 0.05)
    allc = all(crit.get(c, False) for c in ("C1", "C2", "C3", "C4"))
    L.append("# S4' homeostatic gate — evaluation against the pre-registered criteria\n")
    L.append("| shift | units | Frozen | ThreshAdapt | gated | Δ TA − F [95% CI] | Δ gated − F [95% CI] | p (one-sided t; Holm for E1/latency) | TOST ±5 p (gated vs F) | Δ gated − TA [95% CI] | TA gain retained | gate m̄ / closed |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for e, r in res.items():
        g = r["G-F"]
        p = g.get("p_holm_greater", g["p_t_greater"])
        du = r["duty"]
        ret = "" if r["retained"] is None else f"{100 * r['retained']:.0f}%"
        dus = "" if du is None else f"{du['m_mean']:.2f} / {du['closed_frac']:.2f}"
        L.append(f"| {e} | {r['units']} | {r['success'][F]:.1f}% | {r['success'][TA]:.1f}% | {r['success'][G]:.1f}% | "
                 f"{fmt(r['TA-F'])} | {fmt(g)} | {p:.2g} | {g['p_tost']:.2g} | {fmt(r['G-TA'])} | {ret} | {dus} |")
    L.append("")
    for c in ("C1", "C2", "C3", "C4"):
        L.append(f"* **{c}**: {'met' if crit.get(c) else ('NOT met' if c in crit else 'pending')}")
    L.append(f"\n**Overall (all of C1–C4): {'SUCCESS' if allc else ('NOT met' if len(crit) == 4 else 'pending')}**\n")
    L.append("Failure composition (% of episodes: static / dynamic collision / timeout / fell):\n")
    for e, r in res.items():
        L.append(f"* {e}: " + "; ".join(f"{a.split()[0] if a != G else 'gated'} "
                                        f"{r['fails'][a]['static']:.1f} / {r['fails'][a]['dynamic']:.1f} / "
                                        f"{r['fails'][a]['timeout']:.1f} / {r['fails'][a]['fell']:.1f}"
                                        for a in (F, TA, G)))
    L.append("\nPer net, Δ gated − Frozen: " + "; ".join(
        f"{e}: " + ", ".join(f"{v:+.1f}" for v in r["per_net_G-F"].values()) for e, r in res.items()))
    (S4 / "results_gate.md").write_text("\n".join(L) + "\n")
    (S4 / "results_gate.json").write_text(json.dumps({"results": res, "criteria": crit, "all": allc}, indent=1))
    print("\n".join(L))
    figure_gate(res)


def figure_gate(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {F: "#7f7f7f", TA: "#dd8452", G: "#4c72b0"}
    lab = {F: "Frozen", TA: "ThreshAdapt", G: "ThreshAdapt + efference gate"}
    ex = list(res)
    fig, ax = plt.subplots(1, len(ex), figsize=(3.2 * len(ex), 3.0), dpi=90, sharey=True)
    ax = np.atleast_1d(ax)
    for a_, e in zip(ax, ex):
        for arm in (F, TA, G):
            c = np.array(res[e]["curve"][arm])
            k = np.convolve(c, np.ones(5) / 5, mode="valid")
            a_.plot(np.arange(len(k)) + 3, k, color=col[arm], label=lab[arm], lw=1.6)
        a_.set_title(f"{e} ({res[e]['units']} units)", fontsize=9)
        a_.set_xlabel("episode")
    ax[0].set_ylabel("success % (5-ep rolling)")
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(S4 / "fig_curves_gate.png")
    fig, a_ = plt.subplots(figsize=(6.4, 3.2), dpi=90)
    y = np.arange(len(ex))
    for off, key, arm in ((-0.17, "TA-F", TA), (0.17, "G-F", G)):
        m = [res[e][key]["delta"] for e in ex]
        lo = [res[e][key]["delta"] - res[e][key]["ci"][0] for e in ex]
        hi = [res[e][key]["ci"][1] - res[e][key]["delta"] for e in ex]
        a_.errorbar(m, y + off, xerr=[lo, hi], fmt="o", color=col[arm], label=lab[arm] + " − Frozen", capsize=3)
    a_.axvspan(-MARGIN, MARGIN, color="#cccccc", alpha=0.35, lw=0, label="±5 pts equivalence")
    a_.axvline(0, color="k", lw=0.8)
    a_.set_yticks(y, ex)
    a_.invert_yaxis()
    a_.set_xlabel("Δ success vs Frozen (pts, paired 95% CI)")
    a_.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(S4 / "fig_forest_gate.png")


def run_asd(ref_dir):
    res, L = {}, ["# S4' adaptive-threshold sigma-delta encoder — evaluation\n"]
    # lidar_yaw: ASD rows vs PC-2 Frozen SNNv2 rows (a1 is bit-identical to Frozen)
    specs = []
    yaw_mine = S4 / "runs" / "asd_lidar_yaw" / "episodes_asd_lidar_yaw.csv"
    if yaw_mine.exists():
        d = pd.read_csv(yaw_mine)
        ref = None
        if A1 not in set(d.controller) and ref_dir is not None:
            rf = Path(ref_dir) / "lidar_yaw" / "episodes_lidar_yaw.csv"
            if rf.exists():
                ref = pd.read_csv(rf)
                ref = ref[ref.controller == F].assign(controller=A1)
        if ref is not None:
            d = pd.concat([d, ref])
        specs.append(("lidar_yaw", d, 30))
    for e in ("sensor_bias", "range_noise"):
        p = S4 / "runs" / f"asd_{e}" / f"episodes_asd_{e}.csv"
        if p.exists():
            specs.append((e, pd.read_csv(p), 30))
    p = S4 / "runs" / "asd_trained_faults" / "episodes_asd_trained_faults.csv"
    if p.exists():
        specs.append(("trained_faults", pd.read_csv(p), 1))
    for e, d, n in specs:
        d = d.copy()
        d["unit"] = d.net.astype(str) + "_" + d.seed.astype(str)
        d = complete(d, [A1, ASD], n)
        if d.empty:
            continue
        U = d.groupby(["unit", "controller"]).reached.mean().unstack()
        r = {"units": int(len(U)), "success": {a: float(100 * U[a].mean()) for a in (A1, ASD)},
             "ASD-F": compare(U, ASD, A1), "fails": {a: fails(d, a) if "fell" in d else None for a in (A1, ASD)}}
        res[e] = r
    # events per decision
    ev = {}
    for e in ("sensor_bias", "range_noise", "lidar_yaw"):
        wl = S4 / "runs" / f"asd_{e}" / "weightlog"
        per = {}
        for a in (A1, ASD):
            fs = sorted(wl.glob(f"{a.replace(' ', '_')}_net*_seed*.csv"))
            if fs:
                per[a] = {f.name.split("_net")[1]: pd.read_csv(f).input_events_per_decision.mean() for f in fs}
        if len(per) == 2:
            ks = sorted(set(per[A1]) & set(per[ASD]))
            ratio = np.array([per[ASD][k] / per[A1][k] for k in ks])
            lo, hi = boot(ratio)
            ev[e] = {"a1": float(np.mean([per[A1][k] for k in ks])), "asd": float(np.mean([per[ASD][k] for k in ks])),
                     "ratio": float(ratio.mean()), "ci": [float(lo), float(hi)], "units": len(ks)}
    if p.exists():
        d = pd.read_csv(p)
        P = d.pivot_table(index=["net", "seed"], columns="controller", values="input_events_per_decision").dropna()
        if A1 in P and ASD in P:
            ratio = (P[ASD] / P[A1]).values
            lo, hi = boot(ratio)
            ev["trained_faults"] = {"a1": float(P[A1].mean()), "asd": float(P[ASD].mean()),
                                    "ratio": float(ratio.mean()), "ci": [float(lo), float(hi)], "units": len(P)}
    helps = [e for e in ("lidar_yaw", "sensor_bias", "trained_faults") if e in res]
    if helps:
        holm = multipletests([res[e]["ASD-F"]["p_t_greater"] for e in helps], method="holm")[1]
        for e, ph in zip(helps, holm):
            res[e]["ASD-F"]["p_holm_greater"] = float(ph)
    L.append("| shift | units | fixed θ (a = 1) | adaptive θ | Δ [95% CI] | p one-sided (Holm) | TOST ±5 p | events/decision fixed → adaptive (ratio [95% CI]) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for e, r in res.items():
        g = r["ASD-F"]
        evs = ev.get(e)
        es = "" if evs is None else f"{evs['a1']:.1f} → {evs['asd']:.1f} ({evs['ratio']:.2f} [{evs['ci'][0]:.2f}, {evs['ci'][1]:.2f}])"
        L.append(f"| {e} | {r['units']} | {r['success'][A1]:.1f}% | {r['success'][ASD]:.1f}% | {fmt(g)} | "
                 f"{g.get('p_holm_greater', g['p_t_greater']):.2g} | {g['p_tost']:.2g} | {es} |")
    (S4 / "results_asd.md").write_text("\n".join(L) + "\n")
    (S4 / "results_asd.json").write_text(json.dumps({"results": res, "events": ev}, indent=1))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=("gate", "asd"))
    ap.add_argument("--ref", default=str(ROOT / "archive" / "P4_dr_ceiling" / "ref_pc2"))
    args = ap.parse_args()
    ref = Path(args.ref) if args.ref else None
    (run_gate if args.which == "gate" else run_asd)(ref)


if __name__ == "__main__":
    main()
