"""M12p analysis (pre-registered in archive/M12p_motion_input/preregistration.json "analysis").

Arms: Frozen SNN v2 (E4 rows), Motion SNNv2@M12p, Frozen SNNv2@M12p-ctrl (same-recipe control), T1 (AV rows:
MPC-exact on none / fast / crowd, which is T1's code path there (AV identity 180/180); MPC-T1 on pursuer).
Episode outcome (exclusive): success = reached; else moving = collision_kind 'dynamic'; else static; else fall;
else timeout.
Statistics: per condition, SNN arms are averaged over the 3 nets within each env seed -> one value per seed
(T1 is net-independent); contrasts are paired over seeds (n = n_eval_seeds).
  * Delta = mean of the per-seed differences, 95 % CI = seed bootstrap (10,000 resamples, rng 0, percentile),
    p = two-sided paired t-test on the per-seed differences.
  * Primary family (Holm over 9): motion - Frozen on moving %, motion - Frozen on success %, motion - control on
    moving %, each in none / fast_movers / crowd.
  * Gap closed G = (Frozen - motion) / (Frozen - T1) on moving %, ratio of means, seed-bootstrap CI (same draws);
    also for the control.
  * Secondary (Holm over its own family): static % (motion - Frozen, motion - control; 3 in-dist conditions),
    motion - control on success (3), and the held-out pursuer (motion - Frozen moving / success, motion - control
    moving / success). No-shift non-inferiority: one-sided paired t-test of H0 Delta_success(motion - Frozen) <= -3 pts
    (TOST lower half, alpha 0.05; equivalently the 90 % t-CI lower bound > -3); also for the control.
  * Per-net deltas (training-seed replication) are reported descriptively.
  python scripts/m12p_analysis.py  -> archive/M12p_motion_input/analysis/main.json, main.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive/M12p_motion_input"
E4D = ROOT / "archive/E4_world_shifts/runs"
AVD = ROOT / "archive/AV_avoidability/runs"
F, MOT, CTL, T1 = "Frozen SNNv2", "Motion SNNv2@M12p", "Frozen SNNv2@M12p-ctrl", "T1"
CONDS = ("none", "fast_movers", "crowd", "pursuer")
IN_DIST = ("none", "fast_movers", "crowd")
OUTCOMES = ("success", "moving", "static", "fall", "timeout")
NB = 10_000


def outcome(r) -> str:
    if int(r["reached"]):
        return "success"
    k = str(r["collision_kind"])
    if k == "dynamic":
        return "moving"
    if k == "static":
        return "static"
    if int(r["fell"]):
        return "fall"
    return "timeout"


def load(cond, seeds) -> pd.DataFrame:
    fr = pd.read_csv(E4D / f"ev_{cond}/episodes_ev_{cond}.csv", keep_default_na=False)
    fr = fr[fr.controller == F]
    me = pd.read_csv(OUT / f"runs/ev_{cond}/episodes_ev_{cond}.csv", keep_default_na=False)
    pv = pd.read_csv(AVD / f"pv_{cond}/episodes_pv_{cond}.csv", keep_default_na=False)
    pv = pv[pv.controller == ("MPC-T1" if cond == "pursuer" else "MPC-exact")].copy()
    pv["controller"] = T1
    d = pd.concat([fr, me, pv], ignore_index=True)
    d = d[d.seed.astype(int).isin(seeds)].copy()
    d["o"] = [outcome(r) for _, r in d.iterrows()]
    for o in OUTCOMES:
        d[o] = (d.o == o).astype(float) * 100
    return d


def seed_table(d, arm, metric):
    x = d[d.controller == arm]
    return x.groupby(["seed", "net"])[metric].mean().groupby("seed").mean()


def check_complete(d, seeds):
    for arm in (F, MOT, CTL):
        n = d[d.controller == arm].groupby(["net", "seed"]).size()
        assert len(n) == 3 * len(seeds) and (n == 30).all(), f"{arm}: incomplete units"
    n = d[d.controller == T1].groupby("seed").size()
    assert len(n) == len(seeds) and (n == 30).all(), "T1: incomplete"


def contrast(a: pd.Series, b: pd.Series, rng_idx):
    diff = (a - b).values
    boots = diff[rng_idx].mean(1)
    t = stats.ttest_1samp(diff, 0.0)
    return {"delta": float(diff.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p": float(t.pvalue), "n": int(len(diff)), "sd": float(diff.std(ddof=1))}


def gap(fz, arm, t1, rng_idx):
    f, m, t = fz.values, arm.values, t1.values
    g = (f.mean() - m.mean()) / (f.mean() - t.mean())
    gb = (f[rng_idx].mean(1) - m[rng_idx].mean(1)) / (f[rng_idx].mean(1) - t[rng_idx].mean(1))
    return {"G_pct": float(100 * g), "ci": [float(100 * np.percentile(gb, 2.5)), float(100 * np.percentile(gb, 97.5))],
            "frozen_minus_t1": float(f.mean() - t.mean())}


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        adj[k] = run
    return adj.tolist()


def tost_lower(a, b, margin=-3.0):
    diff = (a - b).values
    n = len(diff)
    se = diff.std(ddof=1) / np.sqrt(n)
    t = (diff.mean() - margin) / se
    p = float(1 - stats.t.cdf(t, n - 1))
    lo90 = float(diff.mean() - stats.t.ppf(0.95, n - 1) * se)
    return {"delta": float(diff.mean()), "margin": margin, "p": p, "lower90": lo90, "noninferior": bool(p < 0.05)}


def label(c, p_holm, good_sign):
    if p_holm >= 0.05:
        return "n.s."
    return "helps" if (c["delta"] < 0) == good_sign else "hurts"


def main():
    pr = json.loads((OUT / "preregistration.json").read_text())
    ch = json.loads((OUT / "choice.json").read_text())
    seeds = list(range(53000, 53000 + int(ch["n_eval_seeds"])))
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(seeds), size=(NB, len(seeds)))
    res = {"n_eval_seeds": len(seeds), "split": {}, "per_net": {}, "primary": [], "secondary": [], "gap": {},
           "tost_none": {}, "rates": {}}
    for c in CONDS:
        d = load(c, seeds)
        check_complete(d, seeds)
        res["split"][c] = {a: {o: float(d[d.controller == a][o].mean()) for o in OUTCOMES} for a in (F, MOT, CTL, T1)}
        res["split"][c]["n_eps"] = {a: int((d.controller == a).sum()) for a in (F, MOT, CTL, T1)}
        S = {(a, m): (seed_table(d, a, m) if a != T1 else d[d.controller == T1].groupby("seed")[m].mean())
             for a in (F, MOT, CTL, T1) for m in OUTCOMES}
        for (a, m), v in S.items():
            assert list(v.index) == seeds, (a, m)
        res["gap"][c] = {"motion": gap(S[(F, "moving")], S[(MOT, "moving")], S[(T1, "moving")], idx),
                         "control": gap(S[(F, "moving")], S[(CTL, "moving")], S[(T1, "moving")], idx)}
        res["per_net"][c] = {}
        for n in (0, 1, 2):
            dn = d[(d.net.astype(int) == n)]
            res["per_net"][c][n] = {a: {m: float(dn[dn.controller == a][m].mean()) for m in ("success", "moving", "static")}
                                    for a in (F, MOT, CTL)}
        fam = res["primary"] if c in IN_DIST else res["secondary"]
        if c in IN_DIST:
            fam.append({"cond": c, "contrast": "motion - Frozen", "metric": "moving", "good_if_negative": True,
                        **contrast(S[(MOT, "moving")], S[(F, "moving")], idx)})
            fam.append({"cond": c, "contrast": "motion - Frozen", "metric": "success", "good_if_negative": False,
                        **contrast(S[(MOT, "success")], S[(F, "success")], idx)})
            fam.append({"cond": c, "contrast": "motion - control", "metric": "moving", "good_if_negative": True,
                        **contrast(S[(MOT, "moving")], S[(CTL, "moving")], idx)})
            sec = res["secondary"]
            for k, a in (("motion - Frozen", F), ("motion - control", CTL)):
                sec.append({"cond": c, "contrast": k, "metric": "static", "good_if_negative": True,
                            **contrast(S[(MOT, "static")], S[(a, "static")], idx)})
            sec.append({"cond": c, "contrast": "motion - control", "metric": "success", "good_if_negative": False,
                        **contrast(S[(MOT, "success")], S[(CTL, "success")], idx)})
        else:
            for k, a in (("motion - Frozen", F), ("motion - control", CTL)):
                for m, neg in (("moving", True), ("success", False)):
                    fam.append({"cond": c, "contrast": k, "metric": m, "good_if_negative": neg,
                                **contrast(S[(MOT, m)], S[(a, m)], idx)})
        # descriptive: control - Frozen (the "more DAgger in mover worlds" effect), motion - T1
        res.setdefault("descriptive", []).extend([
            {"cond": c, "contrast": "control - Frozen", "metric": m, **contrast(S[(CTL, m)], S[(F, m)], idx)}
            for m in ("moving", "success", "static")] + [
            {"cond": c, "contrast": "motion - T1", "metric": m, **contrast(S[(MOT, m)], S[(T1, m)], idx)}
            for m in ("moving", "success")])
        if c == "none":
            res["tost_none"] = {"motion - Frozen": tost_lower(S[(MOT, "success")], S[(F, "success")]),
                                "control - Frozen": tost_lower(S[(CTL, "success")], S[(F, "success")])}
    for fam in ("primary", "secondary"):
        adj = holm([r["p"] for r in res[fam]])
        for r, a in zip(res[fam], adj):
            r["p_holm"] = a
            r["verdict"] = label(r, a, r["good_if_negative"])
    # hidden rates (energy): weightlog hidden_rate per episode
    for c in CONDS:
        for a in (MOT, CTL):
            wl = sorted((OUT / f"runs/ev_{c}/weightlog").glob(f"{a.replace(' ', '_')}_net*_seed*.csv"))
            if wl:
                hr = [pd.read_csv(p)["hidden_rate"].iloc[-1] for p in wl]
                res["rates"].setdefault(c, {})[a] = {"hidden_rate_mean": float(np.mean(hr)), "n_units": len(hr)}
    (OUT / "analysis").mkdir(exist_ok=True)
    (OUT / "analysis/main.json").write_text(json.dumps(res, indent=1))
    L = [f"# M12p main analysis (n = {len(seeds)} seeds x 3 nets x 30 eps per SNN arm; T1 {len(seeds)} x 30)", "",
         "## 5-way outcome split (% of episodes: success / moving / static / fall / timeout)", "",
         "| arm | " + " | ".join(CONDS) + " |", "|---|" + "---|" * len(CONDS)]
    for a in (F, MOT, CTL, T1):
        L.append(f"| {a} | " + " | ".join(" / ".join(f"{res['split'][c][a][o]:.1f}" for o in OUTCOMES) for c in CONDS) + " |")
    L += ["", "## Gap closed on moving % (Frozen -> T1), seed bootstrap 95 % CI", "",
          "| cond | Frozen - T1 (pts) | motion G % | control G % |", "|---|---|---|---|"]
    for c in CONDS:
        g = res["gap"][c]
        L.append(f"| {c} | {g['motion']['frozen_minus_t1']:.1f} | {g['motion']['G_pct']:.1f} [{g['motion']['ci'][0]:.1f}, "
                 f"{g['motion']['ci'][1]:.1f}] | {g['control']['G_pct']:.1f} [{g['control']['ci'][0]:.1f}, {g['control']['ci'][1]:.1f}] |")
    for fam in ("primary", "secondary"):
        L += ["", f"## {fam.capitalize()} contrasts (Holm within family)", "",
              "| cond | contrast | metric | delta (pts) [95 % CI] | p | p Holm | verdict |", "|---|---|---|---|---|---|---|"]
        for r in res[fam]:
            L.append(f"| {r['cond']} | {r['contrast']} | {r['metric']} | {r['delta']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] "
                     f"| {r['p']:.2g} | {r['p_holm']:.2g} | {r['verdict']} |")
    L += ["", "## Descriptive contrasts", "", "| cond | contrast | metric | delta [95 % CI] | p |", "|---|---|---|---|---|"]
    for r in res["descriptive"]:
        L.append(f"| {r['cond']} | {r['contrast']} | {r['metric']} | {r['delta']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | {r['p']:.2g} |")
    L += ["", "## No-shift non-inferiority on success (margin -3 pts, one-sided alpha 0.05)", ""]
    for k, v in res["tost_none"].items():
        L.append(f"* {k}: delta {v['delta']:+.2f}, 90 % lower bound {v['lower90']:+.2f}, p {v['p']:.2g} -> "
                 f"{'NON-INFERIOR' if v['noninferior'] else 'not shown non-inferior'}")
    L += ["", "## Per net (success / moving / static %)", "", "| cond | net | Frozen | motion | control |", "|---|---|---|---|---|"]
    for c in CONDS:
        for n in (0, 1, 2):
            pn = res["per_net"][c][n]
            L.append(f"| {c} | {n} | " + " | ".join(f"{pn[a]['success']:.1f} / {pn[a]['moving']:.1f} / {pn[a]['static']:.1f}"
                                                   for a in (F, MOT, CTL)) + " |")
    if res["rates"]:
        L += ["", "## Mean hidden spike rate (last weightlog row per unit, cumulative over the unit)", ""]
        for c, v in res["rates"].items():
            L.append(f"* {c}: " + ", ".join(f"{a} {x['hidden_rate_mean']:.4f} ({x['n_units']} units)" for a, x in v.items()))
    (OUT / "analysis/main.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
