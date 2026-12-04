"""E2b analysis: pre-registered comparison of all arms on the body shifts
(archive/E2b_body_shifts/preregistration.json, sha256-locked).

  python scripts/e2b_analysis.py      -> results.md, results.json, fig_forest_e2b.png, fig_outcomes_e2b.png,
                                         fig_curves_e2b.png, reuse_check.json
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
OUT = ROOT / "archive" / "E2b_body_shifts"
S4B = ROOT / "archive" / "S4b_gate_heldout" / "runs"
SHIFTS = ["actuator_asym", "torque_loss", "payload", "terrain"]
F, TA, G = "Frozen SNNv2", "ThreshAdapt SNNv2", "ThreshAdapt gated SNNv2"
DR, INT, EP, RS, ESC = ("Frozen SNNv2@DR", "ThreshIntegral SNNv2", "e-prop SNNv2", "R-STDP SNNv2",
                        "Frozen SNNv2+escape")
ARMS = [F, TA, G, INT, DR, EP, RS, ESC]
OTHERS = ARMS[1:]
SHORT = {F: "Frozen", TA: "ThreshAdapt", G: "D30 gated", INT: "D34 integral", DR: "DR-frozen",
         EP: "e-prop", RS: "R-STDP", ESC: "BL escape"}
CATS = ["success", "static", "moving", "fall", "timeout"]
KEYS = ["reached", "collision", "collision_kind", "fell", "steps", "env_seed"]
EPS, MARGIN, NB = 30, 5.0, 10000
S4B_SEEDS = set(range(9200, 9220))
# default palette (dataviz skill references/palette.md), categorical slots in fixed order
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def check_prereg():
    h = hashlib.sha256((OUT / "preregistration.json").read_bytes()).hexdigest()
    if h != (OUT / "preregistration.sha256").read_text().split()[0]:
        raise SystemExit("preregistration.json changed")
    return h


def boot(d, n=NB, seed=0):
    d = np.asarray(d, float)
    r = np.random.default_rng(seed)
    m = d[r.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def tost(d, margin=MARGIN):
    d = np.asarray(d, float)
    p1 = stats.ttest_1samp(d, -margin, alternative="greater").pvalue
    p2 = stats.ttest_1samp(d, margin, alternative="less").pvalue
    return float(max(p1, p2))


def outcome(r, collapse=False):
    if r["reached"]:
        return "success"
    if collapse and r["t_collapse"] >= 0:
        return "fall"
    if r["collision"]:
        return "static" if r["collision_kind"] == "static" else "moving"
    if r["fell"]:
        return "fall"
    return "timeout"


def load(shift):
    d = pd.read_csv(OUT / "runs" / shift / f"episodes_{shift}.csv", keep_default_na=False)
    d["collision_kind"] = d["collision_kind"].astype(str)
    s4 = pd.read_csv(S4B / shift / f"episodes_{shift}.csv", keep_default_na=False)
    s4["collision_kind"] = s4["collision_kind"].astype(str)
    # reuse check: re-run rows of F/TA/G on S4b units must equal the S4b rows
    m = d[d.controller.isin([F, TA, G]) & d.seed.isin(S4B_SEEDS)].merge(
        s4, on=["controller", "net", "seed", "ep"], suffixes=("", "_s4b"))
    same = np.ones(len(m), bool)
    for k in KEYS:
        same &= (m[k].astype(str) == m[k + "_s4b"].astype(str)).values
    chk = {"compared": int(len(m)), "identical": int(same.sum()), "s4b_rows": int(len(s4))}
    # primary rows: S4b rows for (F/TA/G, S4b units) -- identical by the check; heights from the re-run
    if chk["identical"] != chk["compared"]:
        bad = m.loc[~same, ["controller", "net", "seed", "ep"]]
        for _, b in bad.iterrows():
            sel = (d.controller == b.controller) & (d.net == b.net) & (d.seed == b.seed) & (d.ep == b.ep)
            src = s4[(s4.controller == b.controller) & (s4.net == b.net) & (s4.seed == b.seed) & (s4.ep == b.ep)].iloc[0]
            for k in ["reached", "collision", "collision_kind", "fell", "steps"]:
                d.loc[sel, k] = src[k]
    d["out"] = [outcome(r) for r in d.to_dict("records")]
    d["out_c"] = [outcome(r, True) for r in d.to_dict("records")]
    return d, chk


def complete(d):
    n = d.groupby(["controller", "net", "seed"]).size().unstack(0)
    n = n.reindex(columns=ARMS)
    ok = n[(n >= EPS).all(axis=1)].index
    return d.set_index(["net", "seed"]).loc[ok].reset_index()


def unit_mat(d, col="reached", val=None):
    x = d[col] if val is None else (d[col] == val).astype(float)
    return (d.assign(_x=x).groupby(["controller", "net", "seed"])._x.mean().unstack(0) * 100)[ARMS]


def compare(U, a, b):
    x = (U[a] - U[b]).values
    t = stats.ttest_1samp(x, 0.0)
    w = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
    return {"delta": float(x.mean()), "ci": boot(x), "p": float(t.pvalue), "p_wilcoxon": float(w),
            "p_greater": float(stats.ttest_1samp(x, 0, alternative="greater").pvalue),
            "p_less": float(stats.ttest_1samp(x, 0, alternative="less").pvalue),
            "tost": tost(x), "sd": float(x.std(ddof=1)), "n": int(len(x)),
            "per_net": {int(n): float(np.mean(v)) for n, v in pd.Series(x, index=U.index).groupby(level=0)}}


def mde(sd, n, alpha):
    return float((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(0.8)) * sd / np.sqrt(n))


def wlog_summary(shift):
    wl = OUT / "runs" / shift / "weightlog"
    res = {}
    for arm in [TA, G, INT, EP, RS]:
        fs = sorted(wl.glob(f"{arm.replace(' ', '_')}_net*_seed*.csv"))
        if not fs:
            continue
        v = pd.concat([pd.read_csv(f) for f in fs])
        cols = [c for c in v.columns if c not in ("ep", "reached")]
        res[arm] = {c: float(v[c].mean()) for c in cols if v[c].dtype.kind in "fi"}
    return res


def fmt(r):
    return f"{r['delta']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]"


def main():
    sha = check_prereg()
    R = {"prereg_sha256": sha, "shifts": {}}
    reuse = {}
    data = {}
    for s in SHIFTS:
        d, chk = load(s)
        reuse[s] = chk
        d = complete(d)
        data[s] = d
    # ---------------- primary family: 7 arms x 4 shifts
    rows = []
    for s in SHIFTS:
        U = unit_mat(data[s])
        R["shifts"][s] = {"n_units": int(len(U)), "success": {a: float(U[a].mean()) for a in ARMS},
                          "success_ci": {a: boot(U[a].values) for a in ARMS}, "vs_frozen": {}}
        for a in OTHERS:
            c = compare(U, a, F)
            R["shifts"][s]["vs_frozen"][a] = c
            rows.append((s, a, c))
    holm = multipletests([c["p"] for _, _, c in rows], method="holm")[1]
    for (s, a, c), ph in zip(rows, holm):
        c["p_holm28"] = float(ph)
        c["call"] = ("helps" if c["delta"] > 0 else "hurts") if ph < 0.05 else "null"
    # ---------------- TOST for gated and integral (Holm 8) + non-harm verdict
    trow = [(s, a) for a in (G, INT) for s in SHIFTS]
    th = multipletests([R["shifts"][s]["vs_frozen"][a]["tost"] for s, a in trow], method="holm")[1]
    verdict = {}
    for (s, a), ph in zip(trow, th):
        c = R["shifts"][s]["vs_frozen"][a]
        c["tost_holm8"] = float(ph)
        if ph < 0.05 or c["call"] == "helps":
            c["non_harm"] = "NON-HARM"
        elif c["call"] == "hurts":
            c["non_harm"] = "HARM"
        else:
            c["non_harm"] = "INCONCLUSIVE"
        verdict.setdefault(a, []).append(c["non_harm"])
    R["verdict"] = {a: ("PROTECTIVE" if all(v == "NON-HARM" for v in vs) else
                        "NOT PROTECTIVE" if "HARM" in vs else "PARTIAL") for a, vs in verdict.items()}
    R["d34_adaptive"] = {s: R["shifts"][s]["vs_frozen"][INT]["call"] == "helps" for s in SHIFTS}
    # ---------------- secondary contrasts (Holm 12) and vs DR, R4 adapts
    sec = []
    for s in SHIFTS:
        U = unit_mat(data[s])
        R["shifts"][s]["secondary"] = {}
        for a, b in ((INT, G), (INT, TA), (G, TA)):
            c = compare(U, a, b)
            R["shifts"][s]["secondary"][f"{a} - {b}"] = c
            sec.append(c)
        R["shifts"][s]["vs_dr"] = {a: compare(U, a, DR) for a in ARMS if a != DR}
        R["shifts"][s]["r4_adapts"] = {a: bool(R["shifts"][s]["vs_frozen"][a]["call"] == "helps"
                                               and R["shifts"][s]["vs_dr"][a]["delta"] >= 0)
                                       for a in OTHERS if a != DR}
        # S4b-unit-only and fresh-only
        for lab, mask in (("s4b_units", U.index.get_level_values(1).isin(S4B_SEEDS)),
                          ("fresh_units", ~U.index.get_level_values(1).isin(S4B_SEEDS))):
            Uu = U[mask]
            R["shifts"][s][lab] = {a: {"delta": float((Uu[a] - Uu[F]).mean()), "ci": boot((Uu[a] - Uu[F]).values),
                                       "tost": tost((Uu[a] - Uu[F]).values), "n": int(len(Uu))} for a in OTHERS}
        # MDE
        R["shifts"][s]["mde"] = {a: {"a05": mde(R["shifts"][s]["vs_frozen"][a]["sd"], len(U), 0.05),
                                     "holm28_worst": mde(R["shifts"][s]["vs_frozen"][a]["sd"], len(U), 0.05 / 28)}
                                 for a in OTHERS}
    for c, ph in zip(sec, multipletests([c["p"] for c in sec], method="holm")[1]):
        c["p_holm12"] = float(ph)
    # ---------------- outcome split, collapse relabel
    for s in SHIFTS:
        d = data[s]
        split, splitc, dsplit, dsplitc = {}, {}, {}, {}
        for a in ARMS:
            da = d[d.controller == a]
            split[a] = {k: float((da.out == k).mean() * 100) for k in CATS}
            splitc[a] = {k: float((da.out_c == k).mean() * 100) for k in CATS}
        for col, dst in (("out", dsplit), ("out_c", dsplitc)):
            for k in CATS:
                U = unit_mat(d, col, k)
                dst[k] = {a: {"delta": float((U[a] - U[F]).mean()), "ci": boot((U[a] - U[F]).values)} for a in OTHERS}
        moved = {}
        for a in ARMS:
            da = d[(d.controller == a) & (d.out != d.out_c)]
            moved[a] = da.out.value_counts().to_dict()
        fz = d[d.controller == F]
        R["shifts"][s]["outcomes"] = {"split": split, "split_collapse": splitc, "delta": dsplit,
                                      "delta_collapse": dsplitc, "relabelled_from": moved,
                                      "frozen_h_min_median_nonreached": float(fz[fz.reached == 0].h_min.median()),
                                      "frozen_timeouts_collapsed": int(((fz.out == "timeout") & (fz.t_collapse >= 0)).sum()),
                                      "frozen_timeouts": int((fz.out == "timeout").sum()),
                                      "collapse_then_reached": {a: int(((d.controller == a) & (d.reached == 1) & (d.t_collapse >= 0)).sum()) for a in ARMS},
                                      "time_to_failure_s": {a: float(d[(d.controller == a) & (d.reached == 0)].t_end.mean()) for a in ARMS}}
        # learning curves (descriptive DiD: last 5 - first 5 episodes, arm - Frozen)
        cur, did = {}, {}
        for a in ARMS:
            da = d[d.controller == a]
            cur[a] = da.groupby("ep").reached.mean().mul(100).tolist()
        e = d.assign(late=np.where(d.ep >= 25, 1, np.where(d.ep < 5, 0, -1)))
        e = e[e.late >= 0].groupby(["controller", "net", "seed", "late"]).reached.mean().unstack(-1)
        e = (e[1] - e[0]).unstack(0) * 100
        for a in OTHERS:
            x = (e[a] - e[F]).values
            did[a] = {"delta": float(x.mean()), "ci": boot(x), "p": float(stats.ttest_1samp(x, 0).pvalue)}
        R["shifts"][s]["curves"], R["shifts"][s]["did"] = cur, did
        esc = d[d.controller == ESC]
        R["shifts"][s]["escape"] = {"episodes_with_escape_pct": float((esc.n_escape > 0).mean() * 100),
                                    "mean_escapes": float(esc.n_escape.mean()),
                                    "frozen_max_still_s_mean": float(fz.max_still_s.mean()),
                                    "frozen_still5_pct": float((fz.t_still5 >= 0).mean() * 100)}
        R["shifts"][s]["weightlog"] = wlog_summary(s)
    R["reuse_check"] = reuse
    (OUT / "reuse_check.json").write_text(json.dumps(reuse, indent=1))
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=float))
    write_md(R)
    figures(R)


def write_md(R):
    L = [f"# E2b results (prereg sha256 `{R['prereg_sha256'][:12]}…`)\n",
         "Reuse check (re-run F/TA/gated rows on S4b units vs archived S4b rows): " +
         ", ".join(f"{s} {c['identical']}/{c['compared']}" for s, c in R["reuse_check"].items()) + "\n",
         "## Success per arm (% of episodes; unit mean [95% bootstrap CI])\n",
         "| shift | units | " + " | ".join(SHORT[a] for a in ARMS) + " |", "|---|---|" + "---|" * len(ARMS)]
    for s, X in R["shifts"].items():
        L.append(f"| {s} | {X['n_units']} | " + " | ".join(
            f"{X['success'][a]:.1f} [{X['success_ci'][a][0]:.1f}, {X['success_ci'][a][1]:.1f}]" for a in ARMS) + " |")
    L += ["\n## Primary: Δ vs Frozen (pts, 95% CI; Holm over 7 arms × 4 shifts = 28)\n",
          "| shift | arm | Δ [95% CI] | p | Holm p (28) | call | Wilcoxon p | per-net Δ | MDE (α .05 / Holm-28) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s, X in R["shifts"].items():
        for a in OTHERS:
            c = X["vs_frozen"][a]
            L.append(f"| {s} | {SHORT[a]} | {fmt(c)} | {c['p']:.3g} | {c['p_holm28']:.3g} | {c['call']} | "
                     f"{c['p_wilcoxon']:.3g} | {' / '.join(f'{v:+.1f}' for v in c['per_net'].values())} | "
                     f"{X['mde'][a]['a05']:.1f} / {X['mde'][a]['holm28_worst']:.1f} |")
    L += ["\n## Primary: non-harm of D30 and D34 (TOST ±5, Holm over 8)\n",
          "| shift | arm | Δ [95% CI] | TOST p | TOST Holm p (8) | primary call | non-harm |", "|---|---|---|---|---|---|---|"]
    for a in (G, INT):
        for s, X in R["shifts"].items():
            c = X["vs_frozen"][a]
            L.append(f"| {s} | {SHORT[a]} | {fmt(c)} | {c['tost']:.3g} | {c['tost_holm8']:.3g} | {c['call']} | **{c['non_harm']}** |")
    L.append("\n**Verdicts:** " + "; ".join(f"{SHORT[a]}: **{v}**" for a, v in R["verdict"].items()) +
             ". D34 adaptive (helps) on: " + (", ".join(s for s, v in R["d34_adaptive"].items() if v) or "no shift") + "\n")
    L += ["## Secondary contrasts (Holm over 12)\n", "| shift | contrast | Δ [95% CI] | p | Holm p (12) |", "|---|---|---|---|---|"]
    for s, X in R["shifts"].items():
        for k, c in X["secondary"].items():
            a, b = k.split(" - ")
            L.append(f"| {s} | {SHORT[a]} − {SHORT[b]} | {fmt(c)} | {c['p']:.3g} | {c['p_holm12']:.3g} |")
    L += ["\n## Secondary: Δ vs DR-frozen and R4 §5 'adapts' (helps vs Frozen AND Δ vs DR ≥ 0)\n",
          "| shift | " + " | ".join(SHORT[a] for a in ARMS if a != DR) + " | adapts |", "|---|" + "---|" * (len(ARMS))]
    for s, X in R["shifts"].items():
        ad = [SHORT[a] for a, v in X["r4_adapts"].items() if v]
        L.append(f"| {s} | " + " | ".join(fmt(X["vs_dr"][a]) for a in ARMS if a != DR) + f" | {', '.join(ad) or 'none'} |")
    L += ["\n## Secondary: S4b units (9200–9219) vs fresh units (9700–9719), Δ vs Frozen\n",
          "| shift | arm | S4b units Δ [CI] | fresh units Δ [CI] (TOST p) |", "|---|---|---|---|"]
    for s, X in R["shifts"].items():
        for a in OTHERS:
            u, v = X["s4b_units"][a], X["fresh_units"][a]
            L.append(f"| {s} | {SHORT[a]} | {fmt(u)} | {fmt(v)} ({v['tost']:.3g}) |")
    for tag, key, dkey in (("original labels", "split", "delta"), ("collapse relabel (trunk < 0.20 m > 1 s → fall)", "split_collapse", "delta_collapse")):
        L += [f"\n## Secondary: 5-way outcome split, {tag} (% of episodes: success / static / moving / fall / timeout)\n",
              "| shift | " + " | ".join(SHORT[a] for a in ARMS) + " |", "|---|" + "---|" * len(ARMS)]
        for s, X in R["shifts"].items():
            sp = X["outcomes"][key]
            L.append(f"| {s} | " + " | ".join(" / ".join(f"{sp[a][k]:.1f}" for k in CATS) for a in ARMS) + " |")
        L += [f"\nΔ vs Frozen per outcome ({tag}; pts [95% CI]) for the arms whose success differs or that are pre-registered:\n",
              "| shift | arm | " + " | ".join(CATS) + " |", "|---|---|" + "---|" * len(CATS)]
        for s, X in R["shifts"].items():
            for a in OTHERS:
                L.append(f"| {s} | {SHORT[a]} | " + " | ".join(fmt(X["outcomes"][dkey][k][a]) for k in CATS) + " |")
    L += ["\n## Collapse relabel bookkeeping\n", "| shift | Frozen timeouts (collapsed) | relabelled → fall, by original label (Frozen) | collapse then reached (Frozen) | median h_min of Frozen failures (m) |",
          "|---|---|---|---|---|"]
    for s, X in R["shifts"].items():
        o = X["outcomes"]
        L.append(f"| {s} | {o['frozen_timeouts']} ({o['frozen_timeouts_collapsed']}) | {o['relabelled_from'][F]} | "
                 f"{o['collapse_then_reached'][F]} | {o['frozen_h_min_median_nonreached']:.3f} |")
    L += ["\nRelabelled episodes per arm (all original labels): " + "; ".join(
        f"{s}: " + ", ".join(f"{SHORT[a]} {sum(X['outcomes']['relabelled_from'][a].values())}" for a in ARMS)
        for s, X in R["shifts"].items())]
    L += ["\n## Learning curves (descriptive): DiD = (last 5 − first 5 episodes) of arm minus that of Frozen\n",
          "| shift | " + " | ".join(SHORT[a] for a in OTHERS) + " |", "|---|" + "---|" * len(OTHERS)]
    for s, X in R["shifts"].items():
        L.append(f"| {s} | " + " | ".join(f"{X['did'][a]['delta']:+.1f} (p {X['did'][a]['p']:.2g})" for a in OTHERS) + " |")
    L += ["\n## BL escape reflex and standstills\n", "| shift | escape episodes % | mean escapes/ep | Frozen ≥5 s standstill % | Frozen mean longest standstill (s) |", "|---|---|---|---|---|"]
    for s, X in R["shifts"].items():
        e = X["escape"]
        L.append(f"| {s} | {e['episodes_with_escape_pct']:.1f} | {e['mean_escapes']:.2f} | {e['frozen_still5_pct']:.1f} | {e['frozen_max_still_s_mean']:.1f} |")
    L += ["\n## Weight logs (mean over unit-episodes)\n"]
    for s, X in R["shifts"].items():
        for a, w in X["weightlog"].items():
            keep = {k: v for k, v in w.items() if any(t in k for t in ("dth_absmean", "gate_closed", "s_motor_end", "I_absmean", "I_frac_sat", "i_drive", "dW", "W_", "td_absmean", "hidden_rate"))}
            L.append(f"* {s} · {SHORT[a]}: " + ", ".join(f"{k} {v:.4g}" for k, v in list(keep.items())[:10]))
    (OUT / "results.md").write_text("\n".join(L) + "\n")


def figures(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    # forest
    fig, axs = plt.subplots(1, 4, figsize=(13, 4.2), sharey=True)
    for ax, s in zip(axs, SHIFTS):
        X = R["shifts"][s]
        for i, a in enumerate(OTHERS):
            c = X["vs_frozen"][a]
            y = len(OTHERS) - 1 - i
            ax.plot(c["ci"], [y, y], color=PAL[i], lw=2, solid_capstyle="round")
            ax.plot(c["delta"], y, "o", ms=8, color=PAL[i], mec="white", mew=1.5)
            star = "*" if c["call"] != "null" else ""
            ax.text(max(c["ci"][1], 0) + 0.6, y, f"{c['delta']:+.1f}{star}", va="center", fontsize=8, color="#333")
        ax.axvspan(-MARGIN, MARGIN, color="#bbbbbb", alpha=0.18, lw=0)
        ax.axvline(0, color="#666", lw=0.8)
        ax.set_title(f"{s}\nFrozen {X['success'][F]:.1f}%  (n = {X['n_units']} units)", fontsize=9)
        ax.set_xlabel("Δ success vs Frozen (pts)")
        ax.set_xlim(-14, 14)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    axs[0].set_yticks(range(len(OTHERS)))
    axs[0].set_yticklabels([SHORT[a] for a in OTHERS][::-1])
    fig.suptitle("E2b: every arm vs Frozen SNN v2 on the body shifts (95% bootstrap CI; grey = ±5 TOST band; * Holm-28 p < 0.05)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_forest_e2b.png", dpi=150)
    plt.close(fig)
    # outcomes: original vs collapse relabel
    fig, axs = plt.subplots(2, 4, figsize=(14, 6.4), sharey=True)
    for row, key in enumerate(("split", "split_collapse")):
        for ax, s in zip(axs[row], SHIFTS):
            sp = R["shifts"][s]["outcomes"][key]
            left = np.zeros(len(ARMS))
            for j, k in enumerate(CATS):
                v = np.array([sp[a][k] for a in ARMS])
                ax.barh(range(len(ARMS))[::-1], v, left=left, color=PAL[j], edgecolor="white", lw=1.5,
                        label=k if (row == 0 and s == SHIFTS[0]) else None, height=0.75)
                for yy, (l, w) in enumerate(zip(left[::-1], v[::-1])):
                    if w >= 7:
                        ax.text(l + w / 2, yy, f"{w:.0f}", ha="center", va="center", fontsize=7, color="white")
                left += v
            ax.set_xlim(0, 100)
            ax.set_title(f"{s} — {'original labels' if row == 0 else 'collapse → fall'}", fontsize=9)
            ax.set_yticks(range(len(ARMS)))
            ax.set_yticklabels([SHORT[a] for a in ARMS][::-1])
            if row == 1:
                ax.set_xlabel("% of episodes")
    fig.legend(loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "fig_outcomes_e2b.png", dpi=150)
    plt.close(fig)
    # curves
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, s in zip(axs, SHIFTS):
        for i, a in enumerate(ARMS):
            y = pd.Series(R["shifts"][s]["curves"][a]).rolling(5, min_periods=1).mean()
            ax.plot(np.arange(1, len(y) + 1), y, color="#222" if a == F else PAL[i - 1], lw=2.4 if a == F else 1.6,
                    label=SHORT[a])
        ax.set_title(s, fontsize=9)
        ax.set_xlabel("episode")
        ax.grid(color="#eee", lw=0.6)
    axs[0].set_ylabel("success % (5-episode rolling mean)")
    axs[-1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_curves_e2b.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
