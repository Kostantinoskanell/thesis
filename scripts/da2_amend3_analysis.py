"""D-A2 amendment 3 (dither test: cancel suppression A10, random dither A11) -- pre-registered read-out.

Lock: archive/DA2_accumulate_write/preregistration_amendment3.json (+ .sha256), k choice:
amend3/screening/k_choice.json (+ .sha256). Refuses to run on a hash mismatch.
Run: python scripts/da2_amend3_analysis.py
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
from da_grid_analysis import boot_ci, boot_ratio, tost_paired, did  # noqa: E402
from da2_amend2_analysis import wlog  # noqa: E402

D = ROOT / "archive/DA2_accumulate_write"
A = D / "amend3"
FROZEN, EPROP, FRZ = "Frozen SNN", "e-prop SNN", "Frozen dev L16 nl2 s2 d5 SNN"
A1, A7 = "e-prop dev L16 nl2 s2 d5 acc12 SNN", "e-prop dev L16 nl2 s2 d5 acc12 th1 SNN"
A11 = "e-prop dev L16 nl2 s2 d5 acc12 th1 dith0.0035 SNN"


def chk(f, h):
    if hashlib.sha256(f.read_bytes()).hexdigest() != h.read_text().split()[0]:
        raise SystemExit(f"hash mismatch {f}")
    return h.read_text().split()[0]


def main():
    hl = chk(D / "preregistration_amendment3.json", D / "preregistration_amendment3.sha256")
    hk = chk(A / "screening/k_choice.json", A / "screening/k_choice.sha256")
    k = json.loads((A / "screening/k_choice.json").read_text())["chosen_k"]
    A10 = f"e-prop dev L16 nl2 s2 d5 acc12 cs{k} SNN"
    df = pd.concat([pd.read_csv(ROOT / "archive/DA_device_plasticity/grid_t1/episodes_grid_t1.csv"),
                    pd.read_csv(D / "episodes_da2.csv"), pd.read_csv(D / "amend2/episodes_amend2.csv"),
                    pd.read_csv(A / "episodes_amend3.csv")], ignore_index=True)
    g = df.groupby(["controller", "net", "seed"])["reached"]
    n, m = g.size().unstack("controller"), g.mean().unstack("controller")
    comp = {a: int((n[a] == 30).sum()) if a in n else 0 for a in (A10, A11)}
    arms = [a for a in (A10, A11) if comp[a] == 120]
    need = sorted({FROZEN, EPROP, FRZ, A1, A7, *arms})
    ok = (n[need].fillna(0) >= 30).all(axis=1)
    mf = m.loc[ok[ok].index]
    units = list(mf.index)
    rng = np.random.default_rng(20261205)
    ideal = (mf[EPROP] - mf[FROZEN]).values
    L = ["# D-A2 amendment 3 (dither test) -- pre-registered read-out\n",
         f"Lock `{hl}` and k choice `{hk}` verified; **k = {k}**. Completed: "
         + ", ".join(f"`{a}` {comp[a]}/120" for a in comp) + f". Units: **{len(units)}**. "
         f"Ideal gain {ideal.mean()*100:+.1f} pts.\n", "## 1. Success\n", "| arm | success | 95% CI |", "|---|---|---|"]
    for c in need:
        lo, hi = boot_ci(mf[c].values, rng)
        L.append(f"| {c} | {mf[c].mean():.1%} | [{lo:.1%}, {hi:.1%}] |")
    res = {}
    for a in [A1, A7] + arms:
        d = (mf[a] - mf[FRZ]).values
        res[a] = dict(delta=float(d.mean()), ci=boot_ci(d, rng), p=float(stats.ttest_rel(mf[a], mf[FRZ]).pvalue),
                      retained=float(d.mean() / ideal.mean()), retained_ci=boot_ratio(d, ideal, rng),
                      did=float(did(df[df.controller.isin([a, FRZ])], a, FRZ, units).mean()),
                      per_net=[float(v) for v in (mf[a] - mf[FRZ]).groupby(level="net").mean().values])
    for a, ph in zip(arms, multipletests([res[a]["p"] for a in arms], method="holm")[1] if arms else []):
        res[a]["p_holm"] = float(ph)
    twin = {A10: A1, A11: A7}
    for a in arms:
        d = (mf[a] - mf[twin[a]]).values
        res[a].update(twin=twin[a], tw_delta=float(d.mean()), tw_ci=boot_ci(d, rng),
                      tw_p=float(stats.ttest_rel(mf[a], mf[twin[a]]).pvalue), tw_tost=tost_paired(d))
    if A11 in arms:
        d = (mf[A11] - mf[A1]).values
        res[A11].update(vsA1_delta=float(d.mean()), vsA1_ci=boot_ci(d, rng))
    L += ["\n## 2. vs matched Frozen dev (Holm over A10/A11) and twin comparisons\n",
          "| arm | Δ vs Frozen dev [95% CI] | Holm p | gain retained [95% CI] | per net | DiD | twin | Δ vs twin [95% CI] | p | TOST ±5 p |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        r = res[a]
        L.append(f"| {a} | {r['delta']*100:+.1f} [{r['ci'][0]*100:+.1f}, {r['ci'][1]*100:+.1f}] | {r['p_holm']:.2g} | "
                 f"{r['retained']:.0%} [{r['retained_ci'][0]:.0%}, {r['retained_ci'][1]:.0%}] | "
                 + " / ".join(f"{v*100:+.1f}" for v in r["per_net"]) + f" | {r['did']*100:+.1f} | {r['twin']} | "
                 f"{r['tw_delta']*100:+.1f} [{r['tw_ci'][0]*100:+.1f}, {r['tw_ci'][1]*100:+.1f}] | {r['tw_p']:.2g} | {r['tw_tost']:.2g} |")
    L.append("\nReferences: " + "; ".join(f"`{a}` retained {res[a]['retained']:.0%} [{res[a]['retained_ci'][0]:.0%}, "
                                          f"{res[a]['retained_ci'][1]:.0%}]" for a in (A1, A7)) + ".")
    w = pd.concat([wlog(D / "weightlog/sensor_0.2"), wlog(D / "amend2/weightlog/sensor_0.2"),
                   wlog(A / "weightlog/sensor_0.2")], ignore_index=True)
    w = w.drop_duplicates(["arm", "net", "seed"], keep="last")
    extra = []
    for p in sorted((A / "weightlog/sensor_0.2").glob("*.csv")):
        x = pd.read_csv(p).iloc[-1]
        extra.append(dict(file=p.name, supp=float(x.get("supp_L0", 0) + x.get("supp_L2", 0)),
                          dith=float(x.get("dith_L0", 0) + x.get("dith_L2", 0))))
    w.to_csv(A / "weightlog_summary_lastep_amend3.csv", index=False)
    pv = w.pivot_table(index=["net", "seed"], columns="arm", values="pulses")
    rv = w.assign(fr=w.rev / w.events).pivot_table(index=["net", "seed"], columns="arm", values="fr")
    traffic = {}
    L += ["\n## 3. Write traffic and reversals\n",
          "| arm | pulses/unit | ratio vs A1 [95% CI] | traffic cut (<0.5)? | reversing writes |", "|---|---|---|---|---|"]
    for a in [A7] + arms:
        r_ = (pv[a] / pv[A1]).dropna().values
        lo, hi = boot_ci(r_, rng)
        traffic[a] = dict(pulses=float(pv[a].mean()), ratio=float(r_.mean()), ci=[lo, hi], cut=bool(hi < 0.5),
                          rev=float(rv[a].mean()) if a in rv else float("nan"))
        L.append(f"| {a} | {pv[a].mean():.3g} | {r_.mean():.3g} [{lo:.3g}, {hi:.3g}] | {'yes' if hi < 0.5 else 'no'} | "
                 f"{traffic[a]['rev']:.1%} |")
    L.append(f"| {A1} (reference) | {pv[A1].mean():.3g} | 1 | — | (89.2 % on 6 re-run units) |")
    if extra:
        e = pd.DataFrame(extra)
        L.append(f"\nWithheld (suppressed) reversing writes per A10 unit: {e[e.file.str.contains('cs')].supp.mean():.3g}; "
                 f"dither pulses per A11 unit: {e[e.file.str.contains('dith')].dith.mean():.3g}.")
    # outcome split
    d2 = df.copy()
    d2["ck"] = d2.collision_kind.fillna("").astype(str)
    d2["o_success"] = d2.reached
    d2["o_fall"] = ((d2.reached == 0) & (d2.fell == 1)).astype(int)
    d2["o_static"] = ((d2.reached == 0) & (d2.fell == 0) & (d2.collision == 1) & (d2.ck == "static")).astype(int)
    d2["o_moving"] = ((d2.reached == 0) & (d2.fell == 0) & (d2.collision == 1) & (d2.ck != "static")).astype(int)
    d2["o_timeout"] = ((d2.reached == 0) & (d2.fell == 0) & (d2.collision == 0)).astype(int)
    cats = ["o_success", "o_timeout", "o_static", "o_moving", "o_fall"]
    um = d2.groupby(["controller", "net", "seed"])[cats].mean()
    L += ["\n## 4. Outcome split vs Frozen dev\n", "| arm | Δ success | Δ timeout | Δ static | Δ moving | Δ fall |",
          "|---|---|---|---|---|---|"]
    for a in [A1, A7] + arms:
        ua, ub = um.loc[a].reindex(units), um.loc[FRZ].reindex(units)
        cells = []
        for c in cats:
            dd = (ua[c] - ub[c]).values
            lo, hi = boot_ci(dd, rng)
            cells.append(f"{dd.mean()*100:+.1f} [{lo*100:+.1f}, {hi*100:+.1f}]")
        L.append(f"| {a} | " + " | ".join(cells) + " |")
    v10 = v11 = None
    if A10 in arms:
        r, t = res[A10], traffic[A10]
        if t["cut"] and r["tw_p"] < .05 and r["tw_delta"] < 0:
            v10 = "DITHER IS NECESSARY"
        elif t["cut"] and r["tw_tost"] < .05 and r["p_holm"] < .05 and r["delta"] > 0:
            v10 = "DITHER NOT NECESSARY (traffic can be cut freely)"
        else:
            v10 = "INCONCLUSIVE" + ("" if t["cut"] else " (traffic not cut: manipulation failed)")
    if A11 in arms:
        r = res[A11]
        if r["tw_p"] < .05 and r["tw_delta"] > 0:
            v11 = "DITHER ALONE HELPS"
        elif r["tw_tost"] < .05:
            v11 = "DITHER ALONE DOES NOT HELP"
        else:
            v11 = "INCONCLUSIVE"
    L += [f"\n## 5. Verdicts (pre-registered rules)\n", f"* A10: **{v10}**", f"* A11: **{v11}**"]
    (A / "amend3_analysis.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (A / "amend3_summary.json").write_text(json.dumps(dict(lock=hl, k_choice=hk, k=k, completed=comp, units=len(units),
                                                           results=res, traffic=traffic, verdict_A10=v10, verdict_A11=v11),
                                                      indent=1, default=float), encoding="utf-8")
    figure(res, traffic, pv, k, len(units), arms, A10)
    print("\n".join(L))


def figure(res, traffic, pv, k, n_units, arms, A10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    t1 = json.loads((ROOT / "archive/DA_device_plasticity/grid_t1/grid_t1_summary.json").read_text())["contrasts"]
    sr = [r for r in t1 if r["arm"] == "e-prop dev L16 nl2 s2 d5 SNN"][0]
    pts = [("tier-1 SR", 2.18e6, sr["retained"], sr["retained_ci"], "#f47230", "s"),
           ("A7 θ=1", pv[A7].mean(), res[A7]["retained"], res[A7]["retained_ci"], "#257de0", "o"),
           ("A1 θ=½", pv[A1].mean(), res[A1]["retained"], res[A1]["retained_ci"], "#00b894", "s")]
    if A10 in arms:
        pts.append((f"A10 θ=½ + cancel suppr. k={k}", pv[A10].mean(), res[A10]["retained"], res[A10]["retained_ci"], "#ec4647", "D"))
    if A11 in arms:
        pts.append(("A11 θ=1 + random dither", pv[A11].mean(), res[A11]["retained"], res[A11]["retained_ci"], "#6a4ce2", "P"))

    def draw(ax, upto=None):
        ax.clear()
        ax.axhline(100, color="#555", ls=":", lw=1); ax.axhline(0, color="#aaa", lw=0.8)
        for i, (lab, x, y, ci, col, mk) in enumerate(pts):
            if upto is not None and i >= upto:
                continue
            ax.errorbar([x], [y * 100], yerr=[[y * 100 - ci[0] * 100], [ci[1] * 100 - y * 100]], color=col, marker=mk,
                        ms=9, capsize=3, lw=2, ls="none", label=lab)
        ax.set_xscale("log"); ax.set_xlim(1e6, 1.5e7); ax.set_ylim(-55, 135)
        ax.set_xlabel("write pulses per unit (both plastic layers, 30 episodes; log scale)")
        ax.set_ylabel("% of ideal e-prop gain retained (95% CI)")
        ax.set_title(f"D-A2 amendment 3: is it the dither? (L16 realistic, {n_units} units)", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#eee")
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=110)
    draw(ax); fig.tight_layout(); fig.savefig(A / "fig_amend3.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=72)
    def upd(i):
        draw(ax, upto=[3, len(pts)][i]); fig.tight_layout()
    FuncAnimation(fig, upd, frames=2, interval=2000).save(A / "amend3.gif", writer=PillowWriter(fps=0.5))
    plt.close(fig)


if __name__ == "__main__":
    main()
