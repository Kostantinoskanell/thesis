"""D-A2 amendment 2 (theta = 1 hysteresis; optional write-verify) -- pre-registered read-out.

Lock: archive/DA2_accumulate_write/preregistration_amendment2.json (+ .sha256; refuses to run on a
mismatch). New rows: archive/DA2_accumulate_write/amend2/episodes_amend2.csv. Reused rows (PC 2):
tier-1 grid CSV (Frozen dev, float arms) and ../episodes_da2.csv (A1, A2).

Run: python scripts/da2_amend2_analysis.py
Writes amend2/{amend2_analysis.md, amend2_summary.json, fig_amend2.png, amend2.gif}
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

D = ROOT / "archive/DA2_accumulate_write"
A = D / "amend2"
FROZEN, EPROP = "Frozen SNN", "e-prop SNN"
A1, A2 = "e-prop dev L16 nl2 s2 d5 acc12 SNN", "e-prop dev L8 nl3 s5 d5 acc12 SNN"
A7, A8, A9 = ("e-prop dev L16 nl2 s2 d5 acc12 th1 SNN", "e-prop dev L8 nl3 s5 d5 acc12 th1 SNN",
              "e-prop dev L16 nl2 s2 d5 acc12 th1 wv SNN")
FRZ = {A7: "Frozen dev L16 nl2 s2 d5 SNN", A8: "Frozen dev L8 nl3 s5 d5 SNN", A9: "Frozen dev L16 nl2 s2 d5 SNN",
       A1: "Frozen dev L16 nl2 s2 d5 SNN", A2: "Frozen dev L8 nl3 s5 d5 SNN"}
SR = {A1: "e-prop dev L16 nl2 s2 d5 SNN", A2: "e-prop dev L8 nl3 s5 d5 SNN"}
TWIN = {A7: A1, A8: A2, A9: A7}            # pre-registered paired comparisons


def wlog(dirp: Path):
    rows = []
    for p in sorted(dirp.glob("*.csv")):
        w = pd.read_csv(p).iloc[-1]
        m = re.match(r"(.*)_net(\d)_seed(\d+)\.csv", p.name)
        d = {"arm": m.group(1).replace("_", " "), "net": int(m.group(2)), "seed": int(m.group(3))}
        d["pulses"] = float(w.get("pulses_L0", 0) + w.get("pulses_L2", 0))
        d["events"] = float(w.get("events_L0", 0) + w.get("events_L2", 0))
        if "rev_L0" in w:
            d["rev"] = float(w["rev_L0"] + w["rev_L2"])
        rows.append(d)
    return pd.DataFrame(rows)


def main():
    h = hashlib.sha256((D / "preregistration_amendment2.json").read_bytes()).hexdigest()
    if h != (D / "preregistration_amendment2.sha256").read_text().split()[0]:
        raise SystemExit("amendment-2 lock hash mismatch")
    t1 = pd.read_csv(ROOT / "archive/DA_device_plasticity/grid_t1/episodes_grid_t1.csv")
    df = pd.concat([t1, pd.read_csv(D / "episodes_da2.csv"), pd.read_csv(A / "episodes_amend2.csv")],
                   ignore_index=True)
    g = df.groupby(["controller", "net", "seed"])["reached"]
    n, m = g.size().unstack("controller"), g.mean().unstack("controller")
    comp = {a: int((n[a] == 30).sum()) if a in n else 0 for a in (A7, A8, A9)}
    arms = [a for a in (A7, A8, A9) if comp[a] == 120]
    need = sorted({FROZEN, EPROP, A1, A2, *SR.values(), *[FRZ[a] for a in arms], *arms})
    ok = (n[need].fillna(0) >= 30).all(axis=1)
    mf = m.loc[ok[ok].index]
    units = list(mf.index)
    rng = np.random.default_rng(20261204)
    ideal = (mf[EPROP] - mf[FROZEN]).values
    L = ["# D-A2 amendment 2 (theta = 1 hysteresis) -- pre-registered read-out\n",
         f"Lock sha256 `{h}` (verified). Completed units: " + ", ".join(f"`{a}` {comp[a]}/120" for a in comp)
         + f". Analysis units: **{len(units)}**. Ideal gain {ideal.mean()*100:+.1f} "
         f"[{boot_ci(ideal, rng)[0]*100:+.1f}, {boot_ci(ideal, rng)[1]*100:+.1f}] pts.\n",
         "## 1. Success per arm\n", "| arm | success | 95% CI |", "|---|---|---|"]
    for c in need:
        lo, hi = boot_ci(mf[c].values, rng)
        L.append(f"| {c} | {mf[c].mean():.1%} | [{lo:.1%}, {hi:.1%}] |")
    res = {}
    for a in [A1, A2] + arms:
        d = (mf[a] - mf[FRZ[a]]).values
        res[a] = dict(delta=float(d.mean()), ci=boot_ci(d, rng), p=float(stats.ttest_rel(mf[a], mf[FRZ[a]]).pvalue),
                      retained=float(d.mean() / ideal.mean()), retained_ci=boot_ratio(d, ideal, rng), mde=mde80(d),
                      did=float(did(df[df.controller.isin([a, FRZ[a]])], a, FRZ[a], units).mean()),
                      per_net=[float(v) for v in (mf[a] - mf[FRZ[a]]).groupby(level="net").mean().values])
    holm = multipletests([res[a]["p"] for a in arms], method="holm")[1] if arms else []
    for a, ph in zip(arms, holm):
        res[a]["p_holm"] = float(ph)
    for a in arms:
        tw = TWIN[a]
        d = (mf[a] - mf[tw]).values
        res[a].update(twin=tw, tw_delta=float(d.mean()), tw_ci=boot_ci(d, rng),
                      tw_p=float(stats.ttest_rel(mf[a], mf[tw]).pvalue), tw_tost=tost_paired(d))
    L += ["\n## 2. Superiority vs matched Frozen dev (Holm over the completed amendment-2 arms) and the "
          "pre-registered twin comparison\n",
          "| arm | Δ vs matched Frozen dev [95% CI] | Holm p | gain retained [95% CI] | per net Δ | DiD | vs twin | Δ vs twin [95% CI] | p (two-sided) | TOST ±5 p |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        r = res[a]
        L.append(f"| {a} | {r['delta']*100:+.1f} [{r['ci'][0]*100:+.1f}, {r['ci'][1]*100:+.1f}] | {r['p_holm']:.2g} | "
                 f"{r['retained']:.0%} [{r['retained_ci'][0]:.0%}, {r['retained_ci'][1]:.0%}] | "
                 + " / ".join(f"{v*100:+.1f}" for v in r["per_net"]) + f" | {r['did']*100:+.1f} | "
                 f"{r['twin']} | {r['tw_delta']*100:+.1f} [{r['tw_ci'][0]*100:+.1f}, {r['tw_ci'][1]*100:+.1f}] | "
                 f"{r['tw_p']:.2g} | {r['tw_tost']:.2g} |")
    L.append("\nReference (earlier locks): " + "; ".join(
        f"`{a}` Δ {res[a]['delta']*100:+.1f}, retained {res[a]['retained']:.0%} "
        f"[{res[a]['retained_ci'][0]:.0%}, {res[a]['retained_ci'][1]:.0%}]" for a in (A1, A2)) + ".")

    # traffic and reversals
    w = pd.concat([wlog(D / "weightlog/sensor_0.2"), wlog(A / "weightlog/sensor_0.2"),
                   wlog(A / "a1_rerun/weightlog/sensor_0.2").assign(src="a1_rerun")], ignore_index=True)
    w.to_csv(A / "weightlog_summary_lastep_amend2.csv", index=False)
    traffic = {}
    L += ["\n## 3. Write traffic (pre-registered secondary)\n",
          "Pulses = both plastic layers, cumulative after 30 episodes. Ratio = per-unit pulses(arm)/pulses(twin), "
          "mean with bootstrap CI; 'cuts write traffic' = upper CI bound < 0.5.\n",
          "| arm | pulses per unit (mean) | twin | twin pulses | mean ratio [95% CI] | traffic cut? |", "|---|---|---|---|---|---|"]
    main_w = w[w.get("src").isna()] if "src" in w else w
    for a in arms:
        x = main_w[main_w.arm == a].set_index(["net", "seed"])["pulses"]
        y = main_w[main_w.arm == TWIN[a]].set_index(["net", "seed"])["pulses"]
        j = pd.concat([x, y], axis=1, keys=["a", "t"]).dropna()
        ratio = (j.a / j.t).values
        lo, hi = boot_ci(ratio, rng)
        traffic[a] = dict(pulses=float(j.a.mean()), twin=float(j.t.mean()), ratio=float(ratio.mean()), ci=[lo, hi],
                          cut=bool(hi < 0.5), n=len(j))
        L.append(f"| {a} | {j.a.mean():.3g} | {TWIN[a]} | {j.t.mean():.3g} | {ratio.mean():.3g} [{lo:.3g}, {hi:.3g}] | "
                 f"{'**yes**' if hi < 0.5 else 'no'} |")
    L += ["\n**Reversal rate** (fraction of writes opposite in sign to that synapse's previous write):\n",
          "| arm | units | reversal fraction (mean [range]) |", "|---|---|---|"]
    rev = {}
    for a, sub in ((A7, main_w), (A8, main_w), (A9, main_w), (A1, w[w.get("src") == "a1_rerun"] if "src" in w else w.iloc[:0])):
        x = sub[(sub.arm == a) & sub["rev"].notna()] if "rev" in sub else sub.iloc[:0]
        if len(x):
            fr = (x.rev / x.events).values
            rev[a] = dict(n=len(x), mean=float(fr.mean()), min=float(fr.min()), max=float(fr.max()))
            L.append(f"| {a}{' (6 re-run units)' if a == A1 else ''} | {len(x)} | {fr.mean():.1%} [{fr.min():.1%}, {fr.max():.1%}] |")

    # outcome split
    d2 = df.copy()
    d2["ck"] = d2["collision_kind"].fillna("").astype(str)
    d2["o_success"] = d2.reached
    d2["o_fall"] = ((d2.reached == 0) & (d2.fell == 1)).astype(int)
    d2["o_static"] = ((d2.reached == 0) & (d2.fell == 0) & (d2.collision == 1) & (d2.ck == "static")).astype(int)
    d2["o_moving"] = ((d2.reached == 0) & (d2.fell == 0) & (d2.collision == 1) & (d2.ck != "static")).astype(int)
    d2["o_timeout"] = ((d2.reached == 0) & (d2.fell == 0) & (d2.collision == 0)).astype(int)
    cats = ["o_success", "o_timeout", "o_static", "o_moving", "o_fall"]
    um = d2.groupby(["controller", "net", "seed"])[cats].mean()
    L += ["\n## 4. Outcome split vs matched Frozen dev (pre-registered secondary)\n",
          "| arm | Δ success | Δ timeout | Δ static | Δ moving | Δ fall |", "|---|---|---|---|---|---|"]
    split = {}
    for a in [A1] + arms:
        ua, ub = um.loc[a].reindex(units), um.loc[FRZ[a]].reindex(units)
        cells, split[a] = [], {}
        for c in cats:
            dd = (ua[c] - ub[c]).values
            lo, hi = boot_ci(dd, rng)
            split[a][c] = [float(dd.mean()), lo, hi]
            cells.append(f"{dd.mean()*100:+.1f} [{lo*100:+.1f}, {hi*100:+.1f}]")
        L.append(f"| {a} | " + " | ".join(cells) + " |")

    # verdict for A7
    verdict = None
    if A7 in arms:
        r, tr = res[A7], traffic.get(A7, {})
        p1 = r["p_holm"] < .05 and r["delta"] > 0
        p2 = r["tw_tost"] < .05
        if r["tw_p"] < .05 and r["tw_delta"] < 0:
            verdict = "PING-PONG WAS HELPING"
        elif p1 and p2 and tr.get("cut"):
            verdict = "KEEPS GAIN AND CUTS TRAFFIC"
        elif p1 and p2:
            verdict = "KEEPS GAIN, TRAFFIC NOT CUT"
        else:
            verdict = "INCONCLUSIVE"
        L += [f"\n## 5. Verdict (A7, pre-registered rules)\n\n**{verdict}** -- P1 Holm p {r['p_holm']:.2g} (Δ {r['delta']*100:+.1f}); "
              f"P2 A7 − A1 {r['tw_delta']*100:+.1f} [{r['tw_ci'][0]*100:+.1f}, {r['tw_ci'][1]*100:+.1f}], TOST p {r['tw_tost']:.2g}, "
              f"two-sided p {r['tw_p']:.2g}; traffic ratio {tr.get('ratio', float('nan')):.3g} "
              f"[{tr.get('ci', [np.nan]*2)[0]:.3g}, {tr.get('ci', [np.nan]*2)[1]:.3g}]."]
    summ = dict(lock=h, completed=comp, units=len(units), ideal=float(ideal.mean()), results=res, traffic=traffic,
                reversals=rev, outcome_split=split, verdict=verdict)
    (A / "amend2_analysis.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (A / "amend2_summary.json").write_text(json.dumps(summ, indent=1, default=float), encoding="utf-8")
    pm = {a: float(v) for a, v in main_w.groupby('arm')['pulses'].mean().items()}
    figure(res, pm, ideal, len(units), arms)
    print("\n".join(L))


def figure(res, pm, ideal, n_units, arms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    t1 = json.loads((ROOT / "archive/DA_device_plasticity/grid_t1/grid_t1_summary.json").read_text())["contrasts"]
    sr_real = sorted([(int(r["levels"]), r["retained"]*100, r["retained_ci"][0]*100, r["retained_ci"][1]*100)
                      for r in t1 if r["mode"] == "e-prop" and r["realism"] != "linear, noiseless"])
    pt = lambda a, lv: (lv, res[a]["retained"]*100, res[a]["retained_ci"][0]*100, res[a]["retained_ci"][1]*100)
    half = [pt(A2, 8), pt(A1, 16)]
    one = [pt(a, lv) for a, lv in ((A8, 8), (A7, 16)) if a in arms]
    wv = [pt(A9, 16)] if A9 in arms else []
    series = [("tier 1: per-update SR (realistic)", sr_real, "#f47230", "s", "--", -0.08, False),
              ("D-A2: 12-bit buffer, theta = 1/2 (A2, A1)", half, "#00b894", "s", "-", 0.0, True),
              ("amend. 2: 12-bit buffer, theta = 1 (A8, A7)", one, "#257de0", "o", "-", 0.08, True),
              ("amend. 2: theta = 1 + write-verify (A9)", wv, "#6a4ce2", "D", "none", 0.16, True)]

    def draw(ax, bx, upto=None):
        ax.clear(); bx.clear()
        ax.axhline(100, color="#555", lw=1, ls=":"); ax.axhline(0, color="#aaa", lw=0.8)
        for k, (lab, p, col, mk, ls, off, fill) in enumerate(series):
            if not p or (upto is not None and k >= upto):
                continue
            x = np.log2([q[0] for q in p]) + off
            y = np.array([q[1] for q in p]); lo = np.array([q[2] for q in p]); hi = np.array([q[3] for q in p])
            ax.errorbar(x, y, yerr=[y - lo, hi - y], color=col, marker=mk, ms=8, lw=2, capsize=3,
                        ls=ls if len(p) > 1 else "none", mfc=col if fill else "white", mew=2, label=lab)
        ax.set_xticks([3, 4, 5, 6]); ax.set_xticklabels(["8", "16", "32", "64"]); ax.set_xlim(2.6, 6.4)
        ax.set_xlabel("conductance levels per device (realistic: nl, c2c, d2d)")
        ax.set_ylabel("% of ideal e-prop gain retained\n(vs matched frozen device)")
        ax.set_title(f"(a) gain retained ({n_units} units; 95% CI)", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#eee")
        ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
        # (b) traffic, log scale, one dot per arm (twin shown too)
        rows = [(lab, pm[a], col) for a, lab, col in
                ((A2, "A2 θ=½ L8", "#00b894"), (A8, "A8 θ=1 L8", "#257de0"),
                 (A1, "A1 θ=½ L16", "#00b894"), (A7, "A7 θ=1 L16", "#257de0"), (A9, "A9 θ=1+wv L16", "#6a4ce2"))
                if a in pm]
        if upto is None or upto >= 3:
            for i, (lab, v, col) in enumerate(rows):
                bx.scatter([v], [i], s=70, color=col, zorder=3)
                bx.hlines(i, min([r[1] for r in rows] + [1e6]) / 3, v, color=col, lw=2)
                bx.text(v * 1.15, i, f"{v:.2g}", va="center", fontsize=8)
            bx.axvline(1.26e6 + 0.92e6, color="#f47230", ls="--", lw=1)
            bx.text(1.26e6 + 0.92e6, len(rows) - 0.4, " tier-1 SR L16", color="#c0501a", fontsize=7.5)
            bx.set_yticks(range(len(rows))); bx.set_yticklabels([r[0] for r in rows], fontsize=8)
            bx.set_xscale("log"); bx.set_xlim(min([r[1] for r in rows] + [1e6]) / 3, 4e7)
        bx.set_xlabel("write pulses per unit (both layers, 30 episodes)")
        bx.set_title("(b) write traffic", fontsize=10)
        bx.spines[["top", "right"]].set_visible(False)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 5.4), dpi=105, gridspec_kw=dict(width_ratios=[1.25, 1]))
    draw(ax, bx); fig.suptitle(f"D-A2 amendment 2: hysteresis write threshold; ideal gain {ideal.mean()*100:+.1f} pts", fontsize=11)
    fig.tight_layout(); fig.savefig(A / "fig_amend2.png"); plt.close(fig)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.5, 4.8), dpi=70, gridspec_kw=dict(width_ratios=[1.25, 1]))
    def upd(i):
        draw(ax, bx, upto=[1, 2, 4][i]); fig.tight_layout()
    FuncAnimation(fig, upd, frames=3, interval=1800).save(A / "amend2.gif", writer=PillowWriter(fps=0.55))
    plt.close(fig)


if __name__ == "__main__":
    main()
