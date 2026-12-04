"""S5 analysis: pre-registered criteria C1-C6 + secondary outputs (archive/S5_integral_threshold).

  python scripts/s5_analysis.py            -> results.md, results.json, fig_forest_s5.png, fig_curves_s5.png
P1 statistics through scripts/p3_analysis.analyse (paired t on unit means, Holm across the 4 non-Frozen
arms, Wilcoxon, bootstrap CI, TOST +-5, learning-curve DiD, GEE slope interaction, MDE)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p3_analysis as P  # noqa: E402
from s5_runner import OUT, F, TA, G, INT, CTL, prereg  # noqa: E402

ARMS = [TA, G, INT, CTL]
SHORT = {F: "Frozen", TA: "ThreshAdapt", G: "D30-gated", INT: "Integral (D34e)", CTL: "Integral sign-shuffled"}
EXPS = ["ev_steer_bias", "ev_cmd_latency", "ev_e1", "ev_lidar_yaw", "ev_none"]
GAP = {"ev_steer_bias": 23.5, "ev_cmd_latency": 7.2, "ev_e1": 50.4, "ev_lidar_yaw": 13.6}
RNG = np.random.default_rng(0)


def boot(d, n=10000):
    d = np.asarray(d, float)
    return np.percentile(d[RNG.integers(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5])


def noninf_p(d, margin=0.05):
    """one-sided paired t of H0: mean <= -margin."""
    se = d.std(ddof=1) / np.sqrt(len(d))
    return float(1 - stats.t.cdf((d.mean() + margin) / se, len(d) - 1)) if se > 0 else float(d.mean() <= -margin)


def wlog_stats(exp):
    """gate closure and integral-state statistics per arm (mean over units of the per-unit mean)."""
    wd = OUT / "runs" / exp / "weightlog"
    out = {}
    for arm in (G, INT, CTL):
        fs = sorted(wd.glob(f"{arm.replace(' ', '_')}_net*_seed*.csv"))
        if arm == G:   # exclude the integral files that share the prefix
            fs = [f for f in fs if "ThreshIntegral" not in f.name]
        if not fs:
            continue
        w = pd.concat([pd.read_csv(f) for f in fs])
        keys = [k for k in ("gate_closed_frac", "gate_m_mean", "dth_absmean_L0", "dth_absmean_L1", "I_absmean_L0",
                            "I_absmean_L1", "I_kproj_L0", "I_kproj_L1", "I_frac_sat_L0", "I_frac_sat_L1",
                            "i_drive_mean") if k in w.columns]
        out[SHORT[arm]] = {k: float(w[k].mean()) for k in keys}
    return out


def main():
    pr = prereg()
    eps = pr["evaluation"]["eps"]
    R, lines = {}, ["# S5 results (pre-registered; `preregistration.json` sha256 "
                    f"`{(OUT / 'preregistration.sha256').read_text().split()[0]}`)", ""]
    for exp in EXPS:
        df = pd.read_csv(OUT / "runs" / exp / f"episodes_{exp}.csv")
        df = P.complete(df, eps)
        res, unit, mde = P.analyse(df, ARMS, "e1" if exp == "ev_e1" else "e23")
        u = unit * 100
        r = {"n_units": int(len(unit)), "mde_pts": float(mde * 100), "arms": {}}
        for x in res:
            a = x["arm"]
            r["arms"][SHORT[a]] = {"success": x["success"] * 100, "success_ci": [c * 100 for c in x["success_ci"]],
                                   "d_vs_F": x["delta"] * 100, "d_ci": [c * 100 for c in x["delta_ci"]],
                                   "p_holm": x["p_holm"], "p_w": x["p_w"], "p_tost": x["p_tost"],
                                   "p_noninf": noninf_p(unit[a].values - unit[F].values),
                                   "did": x["did"] * 100, "did_ci": [c * 100 for c in x["did_ci"]],
                                   "p_did_holm": x["p_did_holm"], "gee_coef": x["gee"]["coef"], "gee_p": x["gee"]["p"],
                                   "criterion_p3": x["criterion"]}
            if exp in GAP:
                dd = (u[a] - u[F]).values
                r["arms"][SHORT[a]]["pct_gap"] = float(dd.mean() / GAP[exp] * 100)
                r["arms"][SHORT[a]]["pct_gap_ci"] = (boot(dd) / GAP[exp] * 100).tolist()
        r["frozen"] = {"success": float(u[F].mean()), "success_ci": boot(u[F]).tolist()}
        for ref in (G, TA, CTL):
            d = (u[INT] - u[ref]).values
            t = stats.ttest_rel(u[INT], u[ref])
            r[f"int_vs_{SHORT[ref]}"] = {"d": float(d.mean()), "ci": boot(d).tolist(), "p": float(t.pvalue),
                                          "p_noninf": noninf_p(d / 100)}
        d = (u[G] - u[TA]).values
        r["gated_vs_TA"] = {"d": float(d.mean()), "ci": boot(d).tolist()}
        # failure mix (episode level)
        mix = {}
        for a in [F] + ARMS:
            e = df[df.controller == a]
            mix[SHORT[a]] = {"reached": float(e.reached.mean() * 100),
                             "static": float(((e.collision == 1) & (e.collision_kind == "static")).mean() * 100),
                             "dynamic": float(((e.collision == 1) & (e.collision_kind == "dynamic")).mean() * 100),
                             "timeout": float(((e.reached == 0) & (e.collision == 0) & (e.fell == 0)).mean() * 100),
                             "fell": float(e.fell.mean() * 100)}
        r["failure_mix"] = mix
        # secondary (lead request after the AU audit): outcome-split contrasts on unit means
        df2 = df.copy()
        df2["timeout"] = ((df2.reached == 0) & (df2.collision == 0) & (df2.fell == 0)).astype(float)
        df2["static"] = ((df2.collision == 1) & (df2.collision_kind == "static")).astype(float)
        df2["moving"] = ((df2.collision == 1) & (df2.collision_kind == "dynamic")).astype(float)
        df2["fall"] = df2.fell.astype(float)
        split = {}
        for oc in ("reached", "timeout", "static", "moving", "fall"):
            um = df2.groupby(["unit", "controller"])[oc].mean().unstack() * 100
            split[oc] = {}
            for a, ref in [(x, F) for x in ARMS] + [(INT, G)]:
                d = (um[a] - um[ref]).values
                split[oc][f"{SHORT[a]} - {SHORT[ref]}"] = {"d": float(d.mean()), "ci": boot(d).tolist()}
        r["outcome_split"] = split
        if exp == "ev_e1":
            from nmc.envs.trap_layouts import E1_LAYOUTS, CANDIDATES
            slide = [L for L in E1_LAYOUTS if "slidedoor" in CANDIDATES[L].name]
            keep = df[~df.severity.round().astype(int).isin(slide)]
            uk = keep.groupby(["unit", "controller"]).reached.mean().unstack() * 100
            r["e1_no_slidedoor"] = {"excluded_layouts": slide, "n_units": int(len(uk)), "frozen": float(uk[F].mean())}
            for a, ref in [(x, F) for x in ARMS] + [(INT, G)]:
                d = (uk[a] - uk[ref]).values
                r["e1_no_slidedoor"][f"{SHORT[a]} - {SHORT[ref]}"] = {
                    "d": float(d.mean()), "ci": boot(d).tolist(), "p_noninf": noninf_p(d / 100),
                    "p_t": float(stats.ttest_rel(uk[a], uk[ref]).pvalue)}
        r["per_net"] = {int(n): {SHORT[a]: float((u[a] - u[F])[u.index.str.startswith(f"{n}_")].mean())
                                 for a in ARMS} for n in (0, 1, 2)}
        r["wlog"] = wlog_stats(exp)
        R[exp] = r
    # criteria
    st, no = R["ev_steer_bias"]["arms"][SHORT[INT]], R["ev_none"]["arms"][SHORT[INT]]
    C = {"C1_steer_gain": bool(st["d_vs_F"] > 0 and st["p_holm"] < 0.05),
         "C2_noshift_equiv": bool(no["p_tost"] < 0.05),
         "C3_e1_noninf": bool(R["ev_e1"]["arms"][SHORT[INT]]["p_noninf"] < 0.05),
         "C4_latency_noninf": bool(R["ev_cmd_latency"]["arms"][SHORT[INT]]["p_noninf"] < 0.05),
         "C5_yaw_noninf": bool(R["ev_lidar_yaw"]["arms"][SHORT[INT]]["p_noninf"] < 0.05),
         "C6_sign_matters": bool(R["ev_steer_bias"][f"int_vs_{SHORT[CTL]}"]["d"] > 0
                                 and R["ev_steer_bias"][f"int_vs_{SHORT[CTL]}"]["p"] < 0.05)}
    rest = all(C[k] for k in ("C2_noshift_equiv", "C3_e1_noninf", "C4_latency_noninf", "C5_yaw_noninf"))
    if C["C1_steer_gain"] and rest:
        verdict = "PROTECTIVE AND ADAPTIVE"
    elif rest and st["p_tost"] < 0.05:
        verdict = "protective only (as D30)"
    else:
        verdict = "fails"
    R["criteria"], R["verdict"] = C, verdict
    (OUT / "results.json").write_text(json.dumps(R, indent=1))
    # markdown
    lines += [f"**Verdict: {verdict}**; sign matters (C6): {C['C6_sign_matters']}", "",
              "| criterion | pass |", "|---|---|"] + [f"| {k} | {v} |" for k, v in C.items()] + [""]
    for exp in EXPS:
        r = R[exp]
        lines += [f"## {exp} ({r['n_units']} units, MDE {r['mde_pts']:.1f} pts; Frozen "
                  f"{r['frozen']['success']:.1f}% [{r['frozen']['success_ci'][0]:.1f}, {r['frozen']['success_ci'][1]:.1f}])", "",
                  "| arm | success % [CI] | Δ vs Frozen [CI] | Holm p | TOST p | non-inf p | % P4 gap [CI] | DiD | GEE p |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for a in ARMS:
            x = r["arms"][SHORT[a]]
            gap = (f"{x['pct_gap']:+.0f}% [{x['pct_gap_ci'][0]:+.0f}, {x['pct_gap_ci'][1]:+.0f}]" if "pct_gap" in x else "—")
            lines.append(f"| {SHORT[a]} | {x['success']:.1f} [{x['success_ci'][0]:.1f}, {x['success_ci'][1]:.1f}] | "
                         f"{x['d_vs_F']:+.1f} [{x['d_ci'][0]:+.1f}, {x['d_ci'][1]:+.1f}] | {x['p_holm']:.2g} | "
                         f"{x['p_tost']:.2g} | {x['p_noninf']:.2g} | {gap} | {x['did']:+.1f} | {x['gee_p']:.2g} |")
        lines.append("")
        for ref in (G, TA, CTL):
            y = r[f"int_vs_{SHORT[ref]}"]
            lines.append(f"* Integral − {SHORT[ref]}: {y['d']:+.1f} [{y['ci'][0]:+.1f}, {y['ci'][1]:+.1f}] (p {y['p']:.2g}, "
                         f"non-inf −5 p {y['p_noninf']:.2g})")
        lines.append(f"* gated − ThreshAdapt: {r['gated_vs_TA']['d']:+.1f} [{r['gated_vs_TA']['ci'][0]:+.1f}, "
                     f"{r['gated_vs_TA']['ci'][1]:+.1f}]")
        lines.append("* failure mix (episodes %, reached/static/dynamic/timeout/fell): " + "; ".join(
            f"{k} {v['reached']:.0f}/{v['static']:.0f}/{v['dynamic']:.0f}/{v['timeout']:.0f}/{v['fell']:.0f}"
            for k, v in r["failure_mix"].items()))
        lines.append("* outcome split, Δ unit-mean % [95% CI] (secondary): " + " | ".join(
            oc + ": " + "; ".join(f"{k} {v['d']:+.1f} [{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}]" for k, v in d.items())
            for oc, d in r["outcome_split"].items()))
        if "e1_no_slidedoor" in r:
            z = r["e1_no_slidedoor"]
            lines.append(f"* E1 sensitivity without sliding-door layouts {z['excluded_layouts']} ({z['n_units']} units, "
                         f"Frozen {z['frozen']:.1f}%): " + "; ".join(
                f"{k} {v['d']:+.1f} [{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}] (non-inf p {v['p_noninf']:.2g})"
                for k, v in z.items() if isinstance(v, dict)))
        lines.append("* per net Δ vs Frozen: " + "; ".join(
            f"net {n}: " + ", ".join(f"{k} {v:+.1f}" for k, v in d.items()) for n, d in r["per_net"].items()))
        lines.append("* weight logs: " + "; ".join(f"{k}: " + ", ".join(f"{kk} {vv:.3g}" for kk, vv in v.items())
                                                 for k, v in r["wlog"].items()))
        lines.append("")
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    figures(R)


def figures(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {TA: "#d62728", G: "#7f7f7f", INT: "#1f77b4", CTL: "#9467bd"}
    fig, axs = plt.subplots(1, len(EXPS), figsize=(16, 3.6), sharey=True)
    for ax, exp in zip(axs, EXPS):
        for i, a in enumerate(ARMS):
            x = R[exp]["arms"][SHORT[a]]
            ax.errorbar(x["d_vs_F"], i, xerr=[[x["d_vs_F"] - x["d_ci"][0]], [x["d_ci"][1] - x["d_vs_F"]]],
                        fmt="o", color=col[a], capsize=3)
            ax.annotate(f"{x['d_vs_F']:+.1f}", (x["d_vs_F"], i + 0.22), ha="center", fontsize=7, color=col[a])
        ax.axvline(0, color="k", lw=0.8)
        ax.axvspan(-5, 5, color="0.9", zorder=0)
        if exp in GAP:
            ax.axvline(GAP[exp], color="g", ls="--", lw=0.8)
            ax.text(GAP[exp], len(ARMS) - 0.5, "P4 ceiling", color="g", fontsize=7, ha="right")
        ax.set_title(f"{exp[3:]} ({R[exp]['n_units']} units)", fontsize=9)
        ax.set_xlabel("Δ success vs Frozen (pts, 95% CI)", fontsize=8)
    axs[0].set_yticks(range(len(ARMS)))
    axs[0].set_yticklabels([SHORT[a] for a in ARMS], fontsize=8)
    axs[0].set_ylim(-0.6, len(ARMS) - 0.2)
    fig.suptitle("S5: task-signed integral threshold term vs references (fresh evaluation units; grey band = ±5 pts)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_forest_s5.png", dpi=130)
    plt.close(fig)
    # learning curves (success per episode index, mean over units)
    fig, axs = plt.subplots(1, len(EXPS), figsize=(16, 3.4), sharey=False)
    for ax, exp in zip(axs, EXPS):
        df = P.complete(pd.read_csv(OUT / "runs" / exp / f"episodes_{exp}.csv"), 30)
        for a in [F] + ARMS:
            c = df[df.controller == a].groupby("ep").reached.mean() * 100
            ax.plot(c.index + 1, c.rolling(3, center=True, min_periods=1).mean(), color=col.get(a, "k"),
                    label=SHORT[a], lw=1.4 if a in (F, INT) else 1.0)
        ax.set_title(exp[3:], fontsize=9)
        ax.set_xlabel("episode (thresholds carried)", fontsize=8)
    axs[0].set_ylabel("success % (3-ep rolling mean)", fontsize=8)
    axs[-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_curves_s5.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
