"""AV analysis (pre-registered plan, archive/AV_avoidability/preregistration.json).

  .venv/bin/python scripts/av_analysis.py   -> archive/AV_avoidability/analysis/main.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import av_runner as R  # noqa: E402
import e4_runner as E4  # noqa: E402

OUT = R.OUT / "analysis"
CONDS = R.CONDS
B = 10_000
TOST_M = 3.0
T1 = "T1 teacher"


def out5(df):
    o = np.where(df.reached == 1, "success", np.where(df.collision == 1, np.where(df.collision_kind == "dynamic",
                 "moving", "static"), np.where(df.fell == 1, "fall", "timeout")))
    return pd.Series(o, index=df.index)


def load():
    fr = []
    for c in CONDS:
        d = pd.read_csv(E4.OUT / f"runs/ev_{c}/episodes_ev_{c}.csv", keep_default_na=False)
        fr.append(d[d.controller == E4.F])
    fr = pd.concat(fr)
    pv = pd.concat([pd.read_csv(R.OUT / f"runs/pv_{c}/episodes_pv_{c}.csv", keep_default_na=False) for c in CONDS])
    lm = [R.OUT / f"runs/lm_{c}/episodes_lm_{c}.csv" for c in CONDS]
    lm = pd.concat([pd.read_csv(p, keep_default_na=False) for p in lm if p.exists()]) if all(p.exists() for p in lm) else None
    d = pd.concat([fr, pv] + ([lm] if lm is not None else []), ignore_index=True)
    d["out"] = out5(d)
    for k in ("success", "moving", "static", "fall", "timeout"):
        d[k] = 100.0 * (d.out == k)
    return d


def seed_table(d, arm, cond, col):
    g = d[(d.controller == arm) & (d["shift"] == cond)]
    return g.groupby("seed")[col].mean()


def unit_table(d, arm, cond, col):
    g = d[(d.controller == arm) & (d["shift"] == cond)]
    return g.groupby(["net", "seed"])[col].mean()


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj.tolist()


def paired(a, b, margin=TOST_M):
    """a - b, aligned on the index."""
    a, b = a.align(b, join="inner")
    x = (a - b).values
    n = len(x)
    m, sd = x.mean(), x.std(ddof=1)
    se = sd / np.sqrt(n)
    t = stats.t.ppf(0.975, n - 1)
    p = float(stats.ttest_1samp(x, 0).pvalue) if sd > 0 else (1.0 if m == 0 else 0.0)
    if sd > 0:
        p_lo = 1 - stats.t.cdf((m + margin) / se, n - 1)
        p_hi = stats.t.cdf((m - margin) / se, n - 1)
        p_tost = float(max(p_lo, p_hi))
        pw = float(stats.wilcoxon(x).pvalue) if np.any(x != 0) else 1.0
    else:
        p_tost, pw = (0.0 if abs(m) < margin else 1.0), 1.0
    return {"n": n, "delta": round(float(m), 2), "ci": [round(float(m - t * se), 2), round(float(m + t * se), 2)],
            "sd": round(float(sd), 2), "p": p, "p_tost": p_tost, "p_wilcoxon": pw}


def rel_reduction(arm_s, fro_s, rng, thr=0.5):
    a, f = arm_s.align(fro_s, join="inner")
    a, f = a.values, f.values
    R0 = 1 - a.mean() / f.mean()
    idx = rng.integers(0, len(a), size=(B, len(a)))
    Rb = 1 - a[idx].mean(1) / f[idx].mean(1)
    return {"R": round(100 * float(R0), 1), "ci": [round(100 * float(np.percentile(Rb, 2.5)), 1),
                                                   round(100 * float(np.percentile(Rb, 97.5)), 1)],
            "p_le_thr": float((np.sum(Rb <= thr) + 1) / (B + 1)), "n": len(a)}


def label(p_holm, p_tost_holm, delta, good_if_negative=True):
    if p_holm < 0.05:
        better = delta < 0 if good_if_negative else delta > 0
        return "helps" if better else "hurts"
    if p_tost_holm < 0.05:
        return "equivalent"
    return "inconclusive"


def main():
    d = load()
    pr = R.prereg()
    # T1 teacher = MPC-exact where no pursuer exists (same code path; t1_identity), MPC-T1 on pursuer
    t1 = d[((d.controller == R.MX) & (d["shift"] != "pursuer")) | ((d.controller == R.MT) & (d["shift"] == "pursuer"))].copy()
    t1["controller"] = T1
    d = pd.concat([d, t1], ignore_index=True)
    rng = np.random.default_rng(0)
    res = {"prereg_sha256": R.sha(R.PREREG), "n_rows": {}, "split": {}, "H1": {}, "H2": {}, "H3": {}, "H4": {},
           "R": {}, "episode_level": {}, "success": {}, "anatomy": {}, "timing": {}}
    arms = [E4.F, R.MX, R.MP, T1, R.AS] + ([R.LOOM] if (d.controller == R.LOOM).any() else [])
    for c in CONDS:
        for a in arms + ([R.MT] if c == "pursuer" else []):
            g = d[(d.controller == a) & (d["shift"] == c)]
            res["n_rows"][f"{a}|{c}"] = len(g)
            res["split"][f"{a}|{c}"] = {k: round(float(g[k].mean()), 2) for k in ("success", "moving", "static", "fall", "timeout")}
            if a in (R.MX, R.MP, R.MT, R.AS, R.LOOM):
                res["timing"][f"{a}|{c}"] = {"ms_per_dec_median": round(float(g.ms_per_dec.median()), 2),
                                             "brake_frac": round(float(g.n_brake.sum() / g.steps.sum()), 3),
                                             "mean_t_end_success": round(float(g[g.reached == 1].t_end.mean()), 2)}
    # ---- H1
    ps = []
    for c in CONDS:
        r = rel_reduction(seed_table(d, R.MX, c, "moving"), seed_table(d, E4.F, c, "moving"), rng)
        r["delta"] = paired(seed_table(d, R.MX, c, "moving"), seed_table(d, E4.F, c, "moving"))
        res["H1"][c] = r
        ps.append(r["p_le_thr"])
    for c, ph in zip(CONDS, holm(ps)):
        res["H1"][c]["p_holm"] = ph
        res["H1"][c]["supported"] = ph < 0.05
    # ---- avoidable fractions for every arm (relative to Frozen), success deltas
    for a in arms[1:]:
        for c in CONDS:
            fr_s = seed_table(d, E4.F, c, "moving") if a != R.LOOM else None
            if a == R.LOOM:
                res["R"][f"{a}|{c}"] = rel_reduction(unit_table(d, a, c, "moving"), unit_table(d, E4.F, c, "moving"), rng, 0)
                res["success"][f"{a}|{c}"] = paired(unit_table(d, a, c, "success"), unit_table(d, E4.F, c, "success"))
            else:
                res["R"][f"{a}|{c}"] = rel_reduction(seed_table(d, a, c, "moving"), fr_s, rng, 0)
                res["success"][f"{a}|{c}"] = paired(seed_table(d, a, c, "success"), seed_table(d, E4.F, c, "success"))
    if True:
        for c in ("pursuer",):
            res["R"][f"{R.MT}|{c}"] = rel_reduction(seed_table(d, R.MT, c, "moving"), seed_table(d, E4.F, c, "moving"), rng, 0)
    # ---- H2
    ps, pt = [], []
    for c in CONDS:
        r = paired(seed_table(d, R.MP, c, "moving"), seed_table(d, R.MX, c, "moving"))
        Rx, Rp = res["R"][f"{R.MX}|{c}"]["R"], res["R"][f"{R.MP}|{c}"]["R"]
        r["share_needing_velocity_pct"] = round(100 * (Rx - Rp) / Rx, 1) if Rx > 0 else None
        res["H2"][c] = r
        ps.append(r["p"]); pt.append(r["p_tost"])
    for c, ph, th in zip(CONDS, holm(ps), holm(pt)):
        r = res["H2"][c]
        r["p_holm"], r["p_tost_holm"] = ph, th
        r["label"] = ("velocity helps" if r["delta"] > 0 else "velocity hurts") if ph < 0.05 else \
            ("equivalent" if th < 0.05 else "inconclusive")
    # ---- H3
    keys, ps, pt = [], [], []
    for a in (T1, R.AS):
        for c in CONDS:
            r = paired(seed_table(d, a, c, "moving"), seed_table(d, E4.F, c, "moving"))
            res["H3"][f"{a}|{c}"] = r
            keys.append(f"{a}|{c}"); ps.append(r["p"]); pt.append(r["p_tost"])
    for k, ph, th in zip(keys, holm(ps), holm(pt)):
        r = res["H3"][k]
        r["p_holm"], r["p_tost_holm"] = ph, th
        r["label"] = label(ph, th, r["delta"])
    res["H3"]["MPC-T1_vs_MPC-exact|pursuer"] = paired(seed_table(d, R.MT, "pursuer", "moving"),
                                                     seed_table(d, R.MX, "pursuer", "moving"))
    res["H3"]["Astar_vs_MPC-exact"] = {c: paired(seed_table(d, R.AS, c, "moving"), seed_table(d, R.MX, c, "moving"))
                                       for c in CONDS}
    res["H3"]["student_gap_Frozen_minus_T1"] = {c: paired(seed_table(d, E4.F, c, "moving"), seed_table(d, T1, c, "moving"))
                                                for c in CONDS}
    # ---- H4 (exploratory)
    if R.LOOM in arms:
        keys, ps, pt = [], [], []
        for col in ("moving", "success"):
            for c in CONDS:
                r = paired(unit_table(d, R.LOOM, c, col), unit_table(d, E4.F, c, col))
                res["H4"][f"{col}|{c}"] = r
                keys.append(f"{col}|{c}"); ps.append(r["p"]); pt.append(r["p_tost"])
        for k, ph, th in zip(keys, holm(ps), holm(pt)):
            r = res["H4"][k]
            r["p_holm"], r["p_tost_holm"] = ph, th
            r["label"] = label(ph, th, r["delta"], good_if_negative=k.startswith("moving"))
        for c in CONDS:
            f = d[(d.controller == E4.F) & (d["shift"] == c)].moving.mean()
            x = d[(d.controller == R.MX) & (d["shift"] == c)].moving.mean()
            lmv = d[(d.controller == R.LOOM) & (d["shift"] == c)].moving.mean()
            res["H4"][f"recovered_share|{c}"] = round(100 * (f - lmv) / (f - x), 1) if f > x else None
        g = d[d.controller == R.LOOM]
        res["H4"]["triggers_per_episode"] = {c: round(float(g[g["shift"] == c].n_reflex_trig.mean()), 2) for c in CONDS}
        res["H4"]["override_frac"] = {c: round(float(g[g["shift"] == c].n_override.sum() / g[g["shift"] == c].steps.sum()), 3)
                                      for c in CONDS}
    # ---- episode level: Frozen moving-collision episodes, outcome of the arm in the same env episode
    for c in CONDS:
        fr = d[(d.controller == E4.F) & (d["shift"] == c) & (d.out == "moving")]
        for a in (R.MX, R.MP, T1, R.AS):
            o = d[(d.controller == a) & (d["shift"] == c)].set_index("env_seed").out
            oo = o.reindex(fr.env_seed.values)
            res["episode_level"][f"{a}|{c}"] = {"n_frozen_moving": int(len(fr)),
                                                **{k: round(100 * float((oo == k).mean()), 1)
                                                   for k in ("success", "moving", "static", "fall", "timeout")}}
    # ---- anatomy of the privileged arms' own moving collisions
    for a in (E4.F, R.MX, R.MP, R.AS) + ((R.MT,) if True else ()):
        for c in CONDS:
            g = d[(d.controller == a) & (d["shift"] == c) & (d.out == "moving")]
            if not len(g):
                continue
            b = pd.to_numeric(g.coll_bearing_deg, errors="coerce").abs()
            tw = pd.to_numeric(g.coll_robot_toward, errors="coerce")
            res["anatomy"][f"{a}|{c}"] = {"n": int(len(g)), "side_pct": round(100 * float(((b >= 45) & (b <= 135)).mean()), 1),
                                          "rear_pct": round(100 * float((b > 135).mean()), 1),
                                          "robot_not_toward_pct": round(100 * float((tw <= 0.05).mean()), 1),
                                          "src": g.coll_src.value_counts().to_dict(),
                                          "median_coll_t": round(float(pd.to_numeric(g.coll_t, errors='coerce').median()), 2)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "main.json").write_text(json.dumps(res, indent=1, default=float))
    write_md(res, arms)
    print((OUT / "main.md").read_text())


def f(x, nd=1):
    return "–" if x is None else f"{x:+.{nd}f}"


def pf(p):
    return "< 1e-4" if p < 1e-4 else f"{p:.3g}"


def write_md(res, arms):
    L = ["# AV analysis (pre-registered; `scripts/av_analysis.py`)", "",
         f"prereg sha256 `{res['prereg_sha256']}`", "", "## 5-way outcome split (% of episodes)", "",
         "| arm | condition | n | success | moving | static | fall | timeout |", "|---|---|---|---|---|---|---|---|"]
    for c in CONDS:
        for a in arms + ([R.MT] if c == "pursuer" else []):
            s = res["split"][f"{a}|{c}"]
            L.append(f"| {a} | {c} | {res['n_rows'][f'{a}|{c}']} | {s['success']:.1f} | {s['moving']:.1f} | {s['static']:.1f} | "
                     f"{s['fall']:.1f} | {s['timeout']:.1f} |")
    L += ["", "## Avoidable fraction R = 1 − moving(arm)/moving(Frozen) (%, seed bootstrap 95% CI)", "",
          "| arm | " + " | ".join(CONDS) + " |", "|---|" + "---|" * len(CONDS)]
    for a in arms[1:]:
        L.append(f"| {a} | " + " | ".join(f"{res['R'][f'{a}|{c}']['R']:.1f} {res['R'][f'{a}|{c}']['ci']}" for c in CONDS) + " |")
    L.append(f"| {R.MT} | – | – | {res['R'][f'{R.MT}|pursuer']['R']:.1f} {res['R'][f'{R.MT}|pursuer']['ci']} | – |")
    L += ["", "## H1 — MPC-exact cuts moving collisions by ≥ 50 % relative (one-sided bootstrap, Holm over 4)", "",
          "| condition | Frozen − exact Δ moving (pts) | R % [CI] | p(R ≤ 50 %) | Holm | supported |", "|---|---|---|---|---|---|"]
    for c in CONDS:
        r = res["H1"][c]
        L.append(f"| {c} | {f(-r['delta']['delta'])} {[-r['delta']['ci'][1], -r['delta']['ci'][0]]} | {r['R']} {r['ci']} | "
                 f"{pf(r['p_le_thr'])} | {pf(r['p_holm'])} | {'yes' if r['supported'] else 'no'} |")
    L += ["", "## H2 — velocity information (MPC-pos − MPC-exact, moving pts; paired t, TOST ±3, Holm over 4)", "",
          "| condition | Δ [CI] | p Holm | TOST Holm | label | share of avoidability needing velocity |", "|---|---|---|---|---|---|"]
    for c in CONDS:
        r = res["H2"][c]
        L.append(f"| {c} | {f(r['delta'])} {r['ci']} | {pf(r['p_holm'])} | {pf(r['p_tost_holm'])} | {r['label']} | "
                 f"{r['share_needing_velocity_pct']} % |")
    L += ["", "## H3 — teachers vs Frozen (moving pts; paired t over 40 seeds, Holm over 8)", "",
          "| teacher | condition | Δ vs Frozen [CI] | p Holm | label |", "|---|---|---|---|---|"]
    for a in (T1, R.AS):
        for c in CONDS:
            r = res["H3"][f"{a}|{c}"]
            L.append(f"| {a} | {c} | {f(r['delta'])} {r['ci']} | {pf(r['p_holm'])} | {r['label']} |")
    r = res["H3"]["MPC-T1_vs_MPC-exact|pursuer"]
    L += ["", f"Pursuer: MPC-T1 (constant-velocity pursuer) − MPC-exact (pursuit law) = {f(r['delta'])} {r['ci']} pts moving "
          f"(p {pf(r['p'])}, unadjusted).", "",
          "A* − MPC-exact (moving pts): " + "; ".join(f"{c} {f(res['H3']['Astar_vs_MPC-exact'][c]['delta'])} "
                                                      f"{res['H3']['Astar_vs_MPC-exact'][c]['ci']}" for c in CONDS), "",
          "Student gap Frozen − T1 teacher (moving pts): " + "; ".join(
              f"{c} {f(res['H3']['student_gap_Frozen_minus_T1'][c]['delta'])} {res['H3']['student_gap_Frozen_minus_T1'][c]['ci']}"
              for c in CONDS)]
    if res["H4"]:
        L += ["", "## H4 (EXPLORATORY) — LiDAR looming reflex on Frozen SNN v2 (120 paired units, Holm over 8)", "",
              "| outcome | condition | Δ vs Frozen [CI] | p Holm | TOST Holm | label |", "|---|---|---|---|---|---|"]
        for col in ("moving", "success"):
            for c in CONDS:
                r = res["H4"][f"{col}|{c}"]
                L.append(f"| {col} | {c} | {f(r['delta'])} {r['ci']} | {pf(r['p_holm'])} | {pf(r['p_tost_holm'])} | {r['label']} |")
        L += ["", "Recovered share of the MPC-exact gap: " + "; ".join(f"{c} {res['H4'][f'recovered_share|{c}']} %" for c in CONDS),
              "", f"Triggers / episode: {res['H4']['triggers_per_episode']}; override fraction of decisions: {res['H4']['override_frac']}"]
    L += ["", "## Success Δ vs Frozen (pts, paired)", "", "| arm | " + " | ".join(CONDS) + " |", "|---|" + "---|" * len(CONDS)]
    for a in arms[1:]:
        L.append(f"| {a} | " + " | ".join(f"{f(res['success'][f'{a}|{c}']['delta'])} {res['success'][f'{a}|{c}']['ci']}" for c in CONDS) + " |")
    L += ["", "## Episode level: outcome of the arm in the env episodes where Frozen hit a mover (%)", "",
          "| arm | condition | n Frozen moving | success | moving | static | fall | timeout |", "|---|---|---|---|---|---|---|---|"]
    for k, v in res["episode_level"].items():
        a, c = k.split("|")
        L.append(f"| {a} | {c} | {v['n_frozen_moving']} | {v['success']} | {v['moving']} | {v['static']} | {v['fall']} | {v['timeout']} |")
    L += ["", "## Anatomy of moving collisions", "", "| arm | condition | n | side % | rear % | robot not moving toward % | source | median t |",
          "|---|---|---|---|---|---|---|---|"]
    for k, v in res["anatomy"].items():
        a, c = k.split("|")
        L.append(f"| {a} | {c} | {v['n']} | {v['side_pct']} | {v['rear_pct']} | {v['robot_not_toward_pct']} | {v['src']} | {v['median_coll_t']} |")
    L += ["", "## Timing / behaviour", "", "| arm | condition | ms / decision (median) | brake fraction | mean t to goal (s) |", "|---|---|---|---|---|"]
    for k, v in res["timing"].items():
        a, c = k.split("|")
        L.append(f"| {a} | {c} | {v['ms_per_dec_median']} | {v['brake_frac']} | {v['mean_t_end_success']} |")
    (OUT / "main.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
