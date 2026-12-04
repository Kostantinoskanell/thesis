"""D-A2 accumulate-then-write -- pre-registered read-out.

Pre-registration: archive/DA2_accumulate_write/preregistration.json (sha256 in
preregistration.sha256; this script refuses to run if the hash differs).
New rows: archive/DA2_accumulate_write/episodes_da2.csv (accumulate arms, PC 2).
Reused rows (bit-reproducibility verified, bitcheck/): tier-1 grid CSV (PC 2).

Run: python scripts/da2_analysis.py
Writes archive/DA2_accumulate_write/{da2_analysis.md, da2_summary.json, fig_retention_da2.png,
retention_da2.gif}
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from da_grid_analysis import boot_ci, boot_ratio, tost_paired, mde80, did  # noqa: E402

import os
D = Path(os.environ.get("DA2_DIR", ROOT / "archive/DA2_accumulate_write"))
T1 = ROOT / "archive/DA_device_plasticity/grid_t1/episodes_grid_t1.csv"
FROZEN, EPROP = "Frozen SNN", "e-prop SNN"
N_SYN = 73 * 512 + 512 * 64                     # plastic synapses per network


def check_prereg():
    h = hashlib.sha256((D / "preregistration.json").read_bytes()).hexdigest()
    ref = (D / "preregistration.sha256").read_text().split()[0]
    if h != ref:
        raise SystemExit(f"preregistration hash mismatch {h} != {ref}")
    return h


def strip_acc(name):
    return re.sub(r" acc\d+( th[0-9.]+)?( rn)?( gt)?", "", name)


def main():
    h = check_prereg()
    bits = json.loads((D / "screening/screening_choice.json").read_text())["chosen_bits"]
    acc = pd.read_csv(D / "episodes_da2.csv")
    am = D / "episodes_da2_amend1.csv"
    if am.exists():                       # amendment 1 (strict threshold), separate Holm family
        h1 = hashlib.sha256((D / "preregistration_amendment1.json").read_bytes()).hexdigest()
        if h1 != (D / "preregistration_amendment1.sha256").read_text().split()[0]:
            raise SystemExit("amendment hash mismatch")
        acc = pd.concat([acc, pd.read_csv(am)], ignore_index=True)
    t1 = pd.read_csv(T1)
    df = pd.concat([t1, acc], ignore_index=True)
    g = df.groupby(["controller", "net", "seed"])["reached"]
    n = g.size().unstack("controller")
    m = g.mean().unstack("controller")
    arms = [c for c in acc.controller.unique()]
    complete = {a: (int((n[a] == 30).sum()) if a in n else 0) for a in arms}
    need = {FROZEN, EPROP}
    for a in arms:
        if complete[a] < 120:            # incomplete arms are reported, never analysed
            continue
        base = strip_acc(a)
        need |= {a, base.replace("e-prop", "Frozen").replace("Anchor", "Frozen")}
        if a.startswith("e-prop"):
            need.add(base)
    need = sorted(need)
    full_arms = [a for a in arms if complete[a] == 120]
    rng = np.random.default_rng(20261203)
    ok = (n[need].fillna(0) >= 30).all(axis=1) if full_arms else None
    L = ["# D-A2 accumulate-then-write -- pre-registered read-out\n",
         f"Pre-registration sha256 `{h}` (verified). Buffer width chosen on screening units: **{bits} bit**.\n",
         "Completed units per new arm: " + ", ".join(f"`{a}` {complete[a]}/120" for a in arms) + ".\n"]
    m_full = m.loc[ok[ok].index] if full_arms else m.iloc[:0]
    units = list(m_full.index)
    L.append(f"Analysis units (all needed arms complete): **{len(units)}**.\n")
    ideal = (m_full[EPROP] - m_full[FROZEN]).values
    lo, hi = boot_ci(ideal, rng)
    summary = {"prereg_sha256": h, "bits": bits, "units": len(units), "complete": complete,
               "ideal_gain": dict(delta=float(ideal.mean()), ci=[lo, hi])}
    L += [f"Ideal gain (tier-1 rows on these units): e-prop SNN − Frozen SNN = **{ideal.mean()*100:+.1f}** "
          f"[{lo*100:+.1f}, {hi*100:+.1f}] pts.\n",
          "## 1. Success per arm\n", "| arm | success | 95% CI |", "|---|---|---|"]
    for c in need:
        if c in m_full:
            a, b = boot_ci(m_full[c].values, rng)
            L.append(f"| {c} | {m_full[c].mean():.1%} | [{a:.1%}, {b:.1%}] |")

    res = []
    for a in full_arms:
        mode = a.split(" ")[0]
        base_sr = strip_acc(a)
        frz = base_sr.replace("e-prop", "Frozen").replace("Anchor", "Frozen")
        dv = (m_full[a] - m_full[frz]).values
        r = dict(arm=a, mode=mode, frozen=frz, sr=base_sr, delta=float(dv.mean()), ci=boot_ci(dv, rng),
                 p_t=float(stats.ttest_rel(m_full[a], m_full[frz]).pvalue),
                 p_w=float(stats.wilcoxon(dv).pvalue) if np.any(dv != 0) else 1.0,
                 p_tost0=tost_paired(dv), mde=mde80(dv),
                 retained=float(dv.mean() / ideal.mean()), retained_ci=boot_ratio(dv, ideal, rng),
                 did=float(did(df[df.controller.isin([a, frz])], a, frz, units).mean()),
                 per_net={int(k): float(v) for k, v in (m_full[a] - m_full[frz]).groupby(level="net").mean().items()})
        if mode == "e-prop":
            ds = (m_full[a] - m_full[base_sr]).values
            r.update(sr_delta=float(ds.mean()), sr_ci=boot_ci(ds, rng),
                     p_sr=float(stats.ttest_rel(m_full[a], m_full[base_sr]).pvalue), p_sr_tost=tost_paired(ds),
                     sr_retained=float((m_full[base_sr] - m_full[frz]).mean() / ideal.mean()),
                     sr_retained_ci=boot_ratio((m_full[base_sr] - m_full[frz]).values, ideal, rng))
            dd = dv - ideal
            r.update(full_delta=float(dd.mean()), full_ci=boot_ci(dd, rng), p_full_tost=tost_paired(dd))
        res.append(r)
    ep = [r for r in res if r["mode"] == "e-prop"]
    for fam in ([r for r in ep if " gt" not in r["arm"]], [r for r in ep if " gt" in r["arm"]]):
        if not fam:
            continue
        for r, p in zip(fam, multipletests([r["p_t"] for r in fam], method="holm")[1]):
            r["p_holm"] = float(p)
        for r, p in zip(fam, multipletests([r["p_sr"] for r in fam], method="holm")[1]):
            r["p_sr_holm"] = float(p)
    for r in ep:
        if " gt" in r["arm"]:
            ge = r["arm"].replace(" gt", "")
            if ge in m_full:
                dg = (m_full[r["arm"]] - m_full[ge]).values
                r.update(ge_arm=ge, ge_delta=float(dg.mean()), ge_ci=boot_ci(dg, rng),
                         p_ge=float(stats.ttest_rel(m_full[r["arm"]], m_full[ge]).pvalue), p_ge_tost=tost_paired(dg))
    if ep:
        for r in ep:
            gain = r["p_holm"] < .05 and r["delta"] > 0
            if gain and r["p_full_tost"] < .05:
                v = "FULL recovery"
            elif gain and r["p_sr_holm"] < .05 and r["sr_delta"] > 0:
                v = "PARTIAL recovery"
            elif r["p_sr_holm"] < .05 and r["sr_delta"] < 0:
                v = "WORSE than SR"
            elif r["p_sr_holm"] < .05 and r["sr_delta"] > 0:
                v = "better than SR, gain vs frozen not significant"
            else:
                v = "NO improvement over SR (" + ("TOST-equivalent ±5" if r["p_sr_tost"] < .05 else "inconclusive") + ")"
            r["verdict"] = v
    L += ["\n## 2. Accumulate arms vs matched Frozen dev (family 1, Holm over the e-prop acc arms)\n",
          "| arm | Δ vs matched Frozen dev [95% CI] | Holm p | Wilcoxon p | MDE80 | **gain retained [95% CI]** | tier-1 SR retained [95% CI] | DiD late−early | per net Δ (0/1/2) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        if r["mode"] != "e-prop":
            continue
        L.append(f"| {r['arm']} | {r['delta']*100:+.1f} [{r['ci'][0]*100:+.1f}, {r['ci'][1]*100:+.1f}] | {r['p_holm']:.2g} | "
                 f"{r['p_w']:.2g} | {r['mde']*100:.1f} | **{r['retained']:.0%} [{r['retained_ci'][0]:.0%}, {r['retained_ci'][1]:.0%}]** | "
                 f"{r['sr_retained']:.0%} [{r['sr_retained_ci'][0]:.0%}, {r['sr_retained_ci'][1]:.0%}] | {r['did']*100:+.1f} | "
                 + " / ".join(f"{r['per_net'][k]*100:+.1f}" for k in sorted(r['per_net'])) + " |")
    L += ["\n## 3. Accumulate vs per-update stochastic rounding (family 2, Holm) and full-recovery TOST\n",
          "| arm | acc − SR [95% CI] | Holm p | TOST ±5 p (vs SR) | (Δacc − Δideal) [95% CI] | TOST ±5 p (full recovery) | **verdict** |",
          "|---|---|---|---|---|---|---|"]
    for r in ep:
        L.append(f"| {r['arm']} | {r['sr_delta']*100:+.1f} [{r['sr_ci'][0]*100:+.1f}, {r['sr_ci'][1]*100:+.1f}] | {r['p_sr_holm']:.2g} | "
                 f"{r['p_sr_tost']:.2g} | {r['full_delta']*100:+.1f} [{r['full_ci'][0]*100:+.1f}, {r['full_ci'][1]*100:+.1f}] | "
                 f"{r['p_full_tost']:.2g} | **{r['verdict']}** |")
    gts = [r for r in ep if "ge_arm" in r]
    if gts:
        L += ["\n## 3b. Amendment 1 (strict threshold 'gt'; SECONDARY, post-hoc-motivated; Holm family of its own)\n",
              "| arm | vs pre-registered '>=' arm [95% CI] | p | TOST ±5 p |", "|---|---|---|---|"]
        for r in gts:
            L.append(f"| {r['arm']} vs {r['ge_arm']} | {r['ge_delta']*100:+.1f} [{r['ge_ci'][0]*100:+.1f}, {r['ge_ci'][1]*100:+.1f}] | "
                     f"{r['p_ge']:.2g} | {r['p_ge_tost']:.2g} |")
    for r in res:
        if r["mode"] == "Anchor":
            r["passes"] = not (r["p_t"] < .05 and r["delta"] > 0)
            L += ["\n## 4. Anchor-only control (accumulated anchor writes, η = 0)\n",
                  f"`{r['arm']}` vs `{r['frozen']}`: Δ {r['delta']*100:+.1f} [{r['ci'][0]*100:+.1f}, {r['ci'][1]*100:+.1f}], "
                  f"p {r['p_t']:.2g}, TOST ±5 p {r['p_tost0']:.2g} → "
                  + ("passes (no gain from dither)" if r["passes"] else "**FAILS: a gain without TD credit**")]
    L += ["\n## 5. Buffer memory cost\n",
          f"{bits} bit × {N_SYN:,} plastic synapses = {bits*N_SYN/8/1024:.0f} KiB = {bits*N_SYN/1e6:.2f} Mbit per network "
          f"({bits*N_SYN/36864:.0f} BRAM36 ideal packing)." if bits else "float buffer (cost counted as 32 bit)."]
    # write-pulse statistics from the weight logs
    wl = []
    for p in sorted((D / "weightlog/sensor_0.2").glob("*.csv")):
        w = pd.read_csv(p).iloc[-1]
        mt = re.match(r"(.*)_net(\d)_seed(\d+)\.csv", p.name)
        wl.append({"arm": mt.group(1).replace("_", " "), "net": int(mt.group(2)), "seed": int(mt.group(3)), **w.to_dict()})
    if wl:
        wl = pd.DataFrame(wl)
        wl.to_csv(D / "weightlog_summary_lastep.csv", index=False)
        t1w = pd.read_csv(ROOT / "archive/DA_device_plasticity/grid_t1/weightlog_summary_lastep.csv")
        L += ["\n## 6. Write pulses per unit (cumulative over 30 episodes, mean over units; energy / endurance proxy)\n",
              "| arm | pulses L0 | pulses L2 | write events L0 | write events L2 | buffer saturations | tier-1 SR arm pulses L0 / L2 |",
              "|---|---|---|---|---|---|---|"]
        for a in sorted(wl.arm.unique()):
            x = wl[wl.arm == a]
            sat = x.filter(like="accsat").sum(axis=1).mean()
            y = t1w[t1w["arm"] == strip_acc(a)]
            ref = f"{y['pulses_L0'].mean():.3g} / {y['pulses_L2'].mean():.3g}" if len(y) else "—"
            L.append(f"| {a} | {x['pulses_L0'].mean():.3g} | {x['pulses_L2'].mean():.3g} | {x['events_L0'].mean():.3g} | "
                     f"{x['events_L2'].mean():.3g} | {sat:.3g} | {ref} |")
    # 7. SECONDARY (requested after the AU audit, not pre-registered): outcome split and per-net CIs
    df2 = df.copy()
    df2["ck"] = df2["collision_kind"].fillna("").astype(str)
    df2["o_success"] = df2.reached
    df2["o_fall"] = ((df2.reached == 0) & (df2.fell == 1)).astype(int)
    df2["o_static"] = ((df2.reached == 0) & (df2.fell == 0) & (df2.collision == 1) & (df2.ck == "static")).astype(int)
    df2["o_moving"] = ((df2.reached == 0) & (df2.fell == 0) & (df2.collision == 1) & (df2.ck != "static")).astype(int)
    df2["o_timeout"] = ((df2.reached == 0) & (df2.fell == 0) & (df2.collision == 0)).astype(int)
    cats = ["o_success", "o_timeout", "o_static", "o_moving", "o_fall"]
    um = df2.groupby(["controller", "net", "seed"])[cats].mean()
    L += ["\n## 7. Outcome split vs matched Frozen dev (SECONDARY, requested after the AU audit; not pre-registered)\n",
          "Per-unit outcome rates, paired Δ (arm − matched Frozen dev) in pts [bootstrap 95 % CI over units]. "
          "timeout = not reached, no collision, no fall (mostly standstill deadlocks per the AU audit). "
          "Δsuccess = −(Δtimeout + Δstatic + Δmoving + Δfall).\n",
          "| arm | Δ success | Δ timeout | Δ static coll. | Δ moving coll. | Δ fall | share of Δsuccess from fewer timeouts |",
          "|---|---|---|---|---|---|---|"]
    split = {}
    for r in res:
        a, b = r["arm"], r["frozen"]
        ua, ub = um.loc[a].reindex(units), um.loc[b].reindex(units)
        row, split[a] = [], {}
        for c in cats:
            d = (ua[c] - ub[c]).values
            lo_, hi_ = boot_ci(d, rng)
            split[a][c] = dict(delta=float(d.mean()), ci=[lo_, hi_],
                               base=float(ub[c].mean()), arm=float(ua[c].mean()))
            row.append(f"{d.mean()*100:+.1f} [{lo_*100:+.1f}, {hi_*100:+.1f}]")
        ds = split[a]["o_success"]["delta"]
        share = -split[a]["o_timeout"]["delta"] / ds if ds != 0 else float("nan")
        L.append(f"| {a} | " + " | ".join(row) + f" | {share:.0%} |")
    L += ["", "Base rates (matched Frozen dev → arm): " + "; ".join(
        f"`{a}`: timeout {split[a]['o_timeout']['base']:.1%} → {split[a]['o_timeout']['arm']:.1%}, "
        f"static {split[a]['o_static']['base']:.1%} → {split[a]['o_static']['arm']:.1%}, "
        f"moving {split[a]['o_moving']['base']:.1%} → {split[a]['o_moving']['arm']:.1%}" for a in split) + "."]
    # per-net CI (net as the unit; t with df = 2) -- the right unit for deterministic (noiseless) programming
    L += ["\n### Per-net view (net as the unit, n = 3, t-interval df = 2)\n",
          "Noiseless linear devices are programmed deterministically per net, so their device contrasts have "
          "n_eff = 3 programmed networks; realistic devices are seeded per unit (programming noise, d2d).\n",
          "| arm | per-net Δ (0/1/2) | mean | 95 % CI (df = 2) | per-net gain retained (0/1/2) |", "|---|---|---|---|---|"]
    ideal_net = (m_full[EPROP] - m_full[FROZEN]).groupby(level="net").mean()
    for r in res:
        pn = (m_full[r["arm"]] - m_full[r["frozen"]]).groupby(level="net").mean()
        hw = stats.t.ppf(0.975, 2) * pn.std(ddof=1) / np.sqrt(3)
        r["per_net_ci_df2"] = [float(pn.mean() - hw), float(pn.mean() + hw)]
        L.append(f"| {r['arm']} | " + " / ".join(f"{v*100:+.1f}" for v in pn.values) + f" | {pn.mean()*100:+.1f} | "
                 f"[{(pn.mean()-hw)*100:+.1f}, {(pn.mean()+hw)*100:+.1f}] | "
                 + " / ".join(f"{v:.0%}" for v in (pn / ideal_net).values) + " |")
    summary["outcome_split"] = split
    summary["results"] = res
    (D / "da2_analysis.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (D / "da2_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    figure(res, ideal, len(units), bits)
    print("\n".join(L))


def figure(res, ideal, n_units, bits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    t1 = json.loads((ROOT / "archive/DA_device_plasticity/grid_t1/grid_t1_summary.json").read_text())["contrasts"]
    pts = lambda rs: [(int(r["levels"]), r["retained"] * 100, r["retained_ci"][0] * 100, r["retained_ci"][1] * 100) for r in rs]
    t1_lin = sorted(pts([r for r in t1 if r["mode"] == "e-prop" and r["realism"] == "linear, noiseless"]))
    t1_real = sorted(pts([r for r in t1 if r["mode"] == "e-prop" and r["realism"] != "linear, noiseless"]))
    t1_anc = pts([r for r in t1 if r["mode"] == "Anchor"])
    lev = lambda a: int(re.search(r"L(\d+)", a).group(1))
    real = lambda a: " nl" in a
    a_real = sorted([(lev(r["arm"]), r["retained"]*100, r["retained_ci"][0]*100, r["retained_ci"][1]*100)
                     for r in res if r["mode"] == "e-prop" and real(r["arm"])])
    a_lin = [(lev(r["arm"]), r["retained"]*100, r["retained_ci"][0]*100, r["retained_ci"][1]*100)
             for r in res if r["mode"] == "e-prop" and not real(r["arm"])]
    a_anc = [(lev(r["arm"]), r["retained"]*100, r["retained_ci"][0]*100, r["retained_ci"][1]*100)
             for r in res if r["mode"] == "Anchor"]
    gt = lambda a: " gt" in a
    a_real_gt = [q for q, r in zip([(lev(r["arm"]), r["retained"]*100, r["retained_ci"][0]*100, r["retained_ci"][1]*100) for r in res], res)
                 if r["mode"] == "e-prop" and gt(r["arm"]) and real(r["arm"])]
    a_lin_gt = [q for q, r in zip([(lev(r["arm"]), r["retained"]*100, r["retained_ci"][0]*100, r["retained_ci"][1]*100) for r in res], res)
                if r["mode"] == "e-prop" and gt(r["arm"]) and not real(r["arm"])]
    a_real = [q for q in a_real if q not in a_real_gt]
    a_lin = [q for q in a_lin if q not in a_lin_gt]
    series = [  # label, points, color, marker, linestyle, x-offset, filled
        ("tier 1 SR, linear noiseless", t1_lin, "#257de0", "o", "--", -0.09, False),
        ("tier 1 SR, realistic (nl, c2c, d2d)", t1_real, "#f47230", "s", "--", -0.03, False),
        ("tier 1 SR, anchor only (L16 realistic)", t1_anc, "#8a8a8a", "D", "none", -0.15, False),
        (f"D-A2 accumulate ({bits}-bit), realistic", a_real, "#00b894", "s", "-", 0.03, True),
        (f"D-A2 accumulate ({bits}-bit), linear noiseless", a_lin, "#6a4ce2", "o", "-", 0.09, True),
        (f"D-A2 accumulate ({bits}-bit), anchor only", a_anc, "#3c3c3c", "D", "none", 0.15, True),
        (f"amendment: strict '>' threshold, realistic", a_real_gt, "#008a17", "P", "none", 0.21, True),
        (f"amendment: strict '>' threshold, linear", a_lin_gt, "#ee7fac", "X", "none", 0.27, True),
    ]

    def draw(ax, upto=None):
        ax.axhline(100, color="#555", lw=1, ls=":")
        ax.axhline(0, color="#aaa", lw=0.8)
        for k, (lab, p, col, mk, ls, off, fill) in enumerate(series):
            if not p or (upto is not None and k >= upto):
                continue
            x = np.log2([q[0] for q in p]) + off
            y = np.array([q[1] for q in p]); lo = np.array([q[2] for q in p]); hi = np.array([q[3] for q in p])
            ax.errorbar(x, y, yerr=[y - lo, hi - y], color=col, marker=mk, ms=8, lw=2, capsize=3,
                        ls=ls if len(p) > 1 else "none", mfc=col if fill else "white", mew=2, label=lab)
        ax.set_xticks([3, 4, 5, 6]); ax.set_xticklabels(["8", "16", "32", "64"])
        ax.set_xlim(2.6, 6.4)
        ax.set_xlabel("conductance levels per device")
        ax.set_ylabel("% of ideal e-prop gain retained\n(vs matched frozen device)")
        ax.set_title(f"D-A2: accumulate-then-write vs per-update SR ({n_units} units)\n"
                     f"ideal gain {ideal.mean()*100:+.1f} pts; bars = paired bootstrap 95% CI", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#eee")

    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=110)
    draw(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.tight_layout()
    fig.savefig(D / "fig_retention_da2.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=72)
    def upd(i):
        ax.clear(); draw(ax, upto=[3, 8][i])
        ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
        fig.tight_layout()
    FuncAnimation(fig, upd, frames=2, interval=2000).save(D / "retention_da2.gif", writer=PillowWriter(fps=0.5))
    plt.close(fig)


def figure_screening():
    """Buffer-width screening (screening units only): integrated-update error vs buffer bits."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = pd.read_csv(D / "screening/screening_fidelity.csv")
    ch = json.loads((D / "screening/screening_choice.json").read_text())["chosen_bits"]
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=110)
    sty = {("L16 nl2 s2 d5", 0): ("#257de0", "o", "-", -0.24), ("L16 nl2 s2 d5", 2): ("#84b9f3", "^", "--", -0.08),
           ("L8 nl3 s5 d5", 0): ("#f47230", "s", "-", 0.08), ("L8 nl3 s5 d5", 2): ("#c0501a", "v", "--", 0.24)}
    for (dev, lay), x in s.groupby(["device", "layer"]):
        col, mk, ls, off = sty[(dev, lay)]
        mx = x.groupby("bits")["E"].max()
        md = x.groupby("bits")["E"].median()
        ax.plot(mx.index + off, mx.values * 100, color=col, marker=mk, ls=ls, lw=2, ms=7,
                label=f"{dev}, {'input' if lay == 0 else 'readout'} layer (max over 6 units)")
        ax.plot(md.index + off, md.values * 100, color=col, marker=mk, ls="none", ms=4, alpha=0.5)
    ax.axhline(5, color="#555", ls=":", lw=1)
    ax.text(16, 6.2, "pre-registered tolerance 5 %", ha="left", fontsize=8, color="#555")
    ax.text(20, 0.62, "L16 input-layer floor: 4-5 buffer saturations\nper unit (|acc| > 4 steps) -- format limit",
            ha="center", fontsize=7.5, color="#257de0")
    ax.axvline(ch, color="#00b894", lw=1.5)
    ax.text(ch + 0.3, 2.5e-2, f"chosen: {ch} bit\n(smallest b passing\non all units)", color="#00806a", fontsize=9)
    ax.set_yscale("log")
    ax.set_xticks([8, 10, 12, 14, 16, 20, 24])
    ax.set_xlabel("accumulator width b (1 sign + 2 integer + b−3 fraction bits, in device steps)")
    ax.set_ylabel("error of integrated update vs float buffer (%)")
    ax.set_title("D-A2 screening (nets 0-2 x seeds 6000-6001, never evaluated)\n"
                 "small dots = median over units", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(D / "fig_screening_bits.png")
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--screening-fig":
        figure_screening()
    else:
        main()
