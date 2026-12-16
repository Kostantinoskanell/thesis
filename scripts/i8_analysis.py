"""I8 analysis (statistics fixed in archive/I8_observable_velocity_mpc/PLAN.md section 6).

  python scripts/i8_analysis.py [--exp eval] [--interim]
--interim: only seeds that are complete for EVERY arm in EVERY condition (descriptive interim look; PLAN 6.6).
Output: analysis/main.json + analysis/main.md (or analysis/interim.{json,md}).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "I8_observable_velocity_mpc"
F, LOOM, MX, MP, MT = "Frozen SNNv2", "Frozen SNNv2+loom", "MPC-exact", "MPC-pos", "MPC-T1"
OBS, PA, VIS = "MPC-obs", "MPC-PA", "MPC-vis"
CONDS = ("none", "fast_movers", "pursuer", "crowd")
REF = {"none": MX, "fast_movers": MX, "pursuer": MT, "crowd": MX}    # privileged, same mover model (CV)
B = 10_000
NETS = 3


def out5(r):
    if int(r["reached"]):
        return "success"
    if int(r["collision"]):
        return "static" if r["collision_kind"] == "static" else "moving"
    return "fall" if int(r["fell"]) else "timeout"


def load(exp):
    rows = []
    with open(OUT / "results" / exp / "episodes.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (m - i) * ps[k]))
        adj[k] = run
    return adj


def seed_table(rows, arms, cond, seeds):
    """{arm: {outcome: array over seeds (fraction)}}; SNN arms: mean over nets per seed."""
    res = {}
    for a in arms:
        per = {s: [] for s in seeds}
        for r in rows:
            if r["controller"] == a and r["cond"] == cond and int(r["seed"]) in per:
                per[int(r["seed"])].append(out5(r))
        if not all(per[s] for s in seeds):
            continue
        res[a] = {k: np.array([np.mean([o == k for o in per[s]]) for s in seeds])
                  for k in ("success", "moving", "static", "fall", "timeout")}
        res[a]["n_eps"] = int(sum(len(per[s]) for s in seeds))
    return res


def boot_idx(n, rng):
    return rng.integers(0, n, size=(B, n))


def ratio_test(mF, mA, mR, idx):
    """rho = (M_F - M_A) / (M_F - M_R), seed means; bootstrap over seeds (paired)."""
    rho = (mF.mean() - mA.mean()) / (mF.mean() - mR.mean())
    fb, ab, rb = mF[idx].mean(1), mA[idx].mean(1), mR[idx].mean(1)
    den = fb - rb
    rb_ = np.where(np.abs(den) > 1e-12, (fb - ab) / np.where(np.abs(den) > 1e-12, den, 1), np.nan)
    rb_ = rb_[np.isfinite(rb_)]
    return {"rho": float(rho), "ci": [float(np.percentile(rb_, 2.5)), float(np.percentile(rb_, 97.5))],
            "p_support": float((np.sum(rb_ <= 0.5) + 1) / (len(rb_) + 1)),
            "p_reject": float((np.sum(rb_ >= 0.5) + 1) / (len(rb_) + 1))}


def R_of(mF, mA, idx):
    r = 1 - mA.mean() / mF.mean()
    rb = 1 - mA[idx].mean(1) / mF[idx].mean(1)
    return {"R": float(r), "ci": [float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))]}


def paired(a, b, idx, eq=0.03):
    """a - b (fractions) per seed: mean, bootstrap CI, two-sided paired t p, TOST(+-eq) p."""
    from scipy import stats
    d = a - b
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    p = float(stats.ttest_rel(a, b).pvalue) if n > 1 and d.std() > 0 else 1.0
    if se and se > 0:
        p_lo = 1 - stats.t.cdf((d.mean() + eq) / se, n - 1)
        p_hi = stats.t.cdf((d.mean() - eq) / se, n - 1)
        p_tost = float(max(p_lo, p_hi))
    else:
        p_tost = 0.0 if abs(d.mean()) < eq else 1.0
    db = d[idx].mean(1)
    return {"diff_pts": float(100 * d.mean()), "ci_pts": [float(100 * np.percentile(db, 2.5)),
                                                          float(100 * np.percentile(db, 97.5))],
            "p": p, "p_tost": p_tost}


def label3(p_sup, p_rej, alpha=0.05):
    return "supported" if p_sup < alpha else ("rejected" if p_rej < alpha else "inconclusive")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="eval")
    ap.add_argument("--interim", action="store_true")
    args = ap.parse_args()
    rows = load(args.exp)
    for r in rows:
        r.setdefault("cond", r.get("shift"))
    arms_all = [F, LOOM, MX, MP, MT, OBS, PA, VIS]
    # seeds per arm/cond with a full unit (30 eps; SNN arms: 3 nets x 30)
    cnt = {}
    for r in rows:
        k = (r["controller"], r["cond"], int(r["seed"]))
        cnt[k] = cnt.get(k, 0) + 1
    need = {a: (90 if a in (F, LOOM) else 30) for a in arms_all}
    seeds_all = sorted({int(r["seed"]) for r in rows})
    primary = (F, MX, MP, OBS, PA)

    def complete(a, c, s):
        return cnt.get((a, c, s), 0) >= need[a]
    if args.interim:
        seeds = [s for s in seeds_all if all(complete(a, c, s) for c in CONDS for a in primary)
                 and complete(MT, "pursuer", s)]
    else:
        seeds = seeds_all
    rng = np.random.default_rng(0)
    idx = boot_idx(len(seeds), rng)
    res = {"exp": args.exp, "interim": args.interim, "seeds": seeds, "n_seeds": len(seeds), "conds": {}}
    h1p_s, h1p_r, s1p_s, s1p_r, s2p, s3p, s3t = [], [], [], [], [], [], []
    for c in CONDS:
        arms = [a for a in arms_all if all(complete(a, c, s) for s in seeds)]
        T = seed_table(rows, arms, c, seeds)
        cr = {"arms": {a: {"n_eps": T[a]["n_eps"], **{k: float(100 * T[a][k].mean()) for k in
                                                      ("success", "moving", "static", "fall", "timeout")}}
                       for a in T}}
        mF = T[F]["moving"]
        cr["R"] = {a: R_of(mF, T[a]["moving"], idx) for a in T if a != F}
        ref = REF[c]
        cr["ref"] = ref
        cr["H1_obs"] = ratio_test(mF, T[OBS]["moving"], T[ref]["moving"], idx)
        cr["S1_pa"] = ratio_test(mF, T[PA]["moving"], T[ref]["moving"], idx)
        if VIS in T:
            cr["X_vis"] = ratio_test(mF, T[VIS]["moving"], T[ref]["moving"], idx)
        if c == "pursuer" and MX in T:
            cr["X_obs_vs_exact"] = ratio_test(mF, T[OBS]["moving"], T[MX]["moving"], idx)
            cr["X_pa_vs_exact"] = ratio_test(mF, T[PA]["moving"], T[MX]["moving"], idx)
        cr["X_pos"] = ratio_test(mF, T[MP]["moving"], T[ref]["moving"], idx)
        if LOOM in T:
            cr["X_loom"] = ratio_test(mF, T[LOOM]["moving"], T[ref]["moving"], idx)
        cr["S2_obs_minus_pos_moving"] = paired(T[OBS]["moving"], T[MP]["moving"], idx)
        cr["S3_obs_minus_pa_moving"] = paired(T[OBS]["moving"], T[PA]["moving"], idx)
        cr["S4_success"] = {f"{OBS}-{F}": paired(T[OBS]["success"], T[F]["success"], idx),
                            f"{OBS}-{ref}": paired(T[OBS]["success"], T[ref]["success"], idx),
                            f"{PA}-{ref}": paired(T[PA]["success"], T[ref]["success"], idx),
                            f"{OBS}-{MP}": paired(T[OBS]["success"], T[MP]["success"], idx)}
        cr["S4_static"] = {f"{OBS}-{ref}": paired(T[OBS]["static"], T[ref]["static"], idx)}
        # tracker metrics (episode medians, pooled)
        trk = {}
        for a in (OBS, PA, VIS):
            vals = {}
            for k in ("trk_recall_2m", "trk_recall_vis_2m", "trk_pos_med", "trk_vel_med", "trk_vel_med_conf",
                      "trk_close_err_med_2m", "trk_ms", "ms_per_dec", "range_mismatch_m"):
                v = [float(r[k]) for r in rows if r["controller"] == a and r["cond"] == c
                     and int(r["seed"]) in seeds and r.get(k) not in (None, "")]
                vals[k] = float(np.median(v)) if v else None
                if k == "range_mismatch_m":
                    vals[k] = float(np.max(v)) if v else None
            trk[a] = vals
        cr["tracker"] = trk
        # episode level (descriptive): Frozen net-0..2 moving-collision episodes avoided by the arm in the same env ep
        fz = {(int(r["seed"]), int(r["ep"])) for r in rows if r["controller"] == F and r["cond"] == c
              and int(r["seed"]) in seeds and out5(r) == "moving"}
        ep = {}
        for a in (MX, MT, MP, OBS, PA, VIS):
            o = {(int(r["seed"]), int(r["ep"])): out5(r) for r in rows if r["controller"] == a and r["cond"] == c
                 and int(r["seed"]) in seeds}
            ks = [k for k in fz if k in o]
            if ks:
                ep[a] = {"n": len(ks), "not_moving_pct": float(100 * np.mean([o[k] != "moving" for k in ks]))}
        cr["episode_level"] = ep
        res["conds"][c] = cr
        h1p_s.append(cr["H1_obs"]["p_support"]); h1p_r.append(cr["H1_obs"]["p_reject"])
        s1p_s.append(cr["S1_pa"]["p_support"]); s1p_r.append(cr["S1_pa"]["p_reject"])
        s2p.append(cr["S2_obs_minus_pos_moving"]["p"])
        s3p.append(cr["S3_obs_minus_pa_moving"]["p"]); s3t.append(cr["S3_obs_minus_pa_moving"]["p_tost"])
    for name, ps, pr in (("H1_obs", h1p_s, h1p_r), ("S1_pa", s1p_s, s1p_r)):
        hs, hr = holm(ps), holm(pr)
        for i, c in enumerate(CONDS):
            res["conds"][c][name]["holm_support"] = float(hs[i])
            res["conds"][c][name]["holm_reject"] = float(hr[i])
            res["conds"][c][name]["label"] = label3(hs[i], hr[i])
    h2, h3, h3t = holm(s2p), holm(s3p), holm(s3t)
    for i, c in enumerate(CONDS):
        s2 = res["conds"][c]["S2_obs_minus_pos_moving"]
        s2["holm"] = float(h2[i])
        s2["label"] = ("velocity estimate helps" if h2[i] < 0.05 and s2["diff_pts"] < 0 else
                       ("hurts" if h2[i] < 0.05 else "inconclusive"))
        s3 = res["conds"][c]["S3_obs_minus_pa_moving"]
        s3["holm"], s3["holm_tost"] = float(h3[i]), float(h3t[i])
        s3["label"] = ("equivalent (+-3 pts)" if h3t[i] < 0.05 else
                       ("hand tracker worse" if h3[i] < 0.05 and s3["diff_pts"] > 0 else
                        ("hand tracker better" if h3[i] < 0.05 else "inconclusive")))
    lab = [res["conds"][c]["H1_obs"]["label"] for c in CONDS]
    labpa = [res["conds"][c]["S1_pa"]["label"] for c in CONDS]
    if lab.count("supported") >= 3:
        dec = "CONTINUE: the information is in the scan (H1 supported in >= 3 of 4 conditions)"
    elif lab.count("rejected") >= 3 and labpa.count("rejected") >= 3:
        dec = "CLOSE: neither the hand tracker nor perfect association reaches half the privileged reduction"
    elif lab.count("rejected") >= 3 and labpa.count("rejected") < 3:
        dec = "TRACKER-LIMITED: the hand tracker fails but perfect association does not (information present, extraction is the problem)"
    else:
        dec = "MIXED: see per-condition labels"
    res["decision"] = dec
    res["labels"] = {"H1_obs": dict(zip(CONDS, lab)), "S1_pa": dict(zip(CONDS, labpa))}
    name = "interim" if args.interim else "main"
    (OUT / "analysis").mkdir(exist_ok=True)
    (OUT / "analysis" / f"{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (OUT / "analysis" / f"{name}.md").write_text(to_md(res), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(to_md(res))


def f1(x):
    return f"{x:.1f}"


def to_md(res):
    L = [f"# I8 {'INTERIM' if res['interim'] else 'main'} analysis — {res['n_seeds']} seeds "
         f"({res['seeds'][0] if res['seeds'] else ''}–{res['seeds'][-1] if res['seeds'] else ''})", "",
         f"**Decision rule outcome:** {res['decision']}", ""]
    L += ["## 5-way outcomes (% of episodes: success / moving / static / fall / timeout)", "",
          "| arm | " + " | ".join(CONDS) + " |", "|---" * (len(CONDS) + 1) + "|"]
    arms = [F, LOOM, MP, OBS, PA, VIS, MX, MT]
    for a in arms:
        cells = []
        for c in CONDS:
            d = res["conds"][c]["arms"].get(a)
            cells.append("–" if d is None else " / ".join(f1(d[k]) for k in
                                                          ("success", "moving", "static", "fall", "timeout")))
        L.append(f"| {a} | " + " | ".join(cells) + " |")
    L += ["", "## R = relative moving-collision reduction vs Frozen SNN v2 (%, seed-bootstrap 95 % CI)", "",
          "| arm | " + " | ".join(CONDS) + " |", "|---" * (len(CONDS) + 1) + "|"]
    for a in arms[1:]:
        cells = []
        for c in CONDS:
            d = res["conds"][c]["R"].get(a)
            cells.append("–" if d is None else f"{100 * d['R']:.1f} [{100 * d['ci'][0]:.1f}, {100 * d['ci'][1]:.1f}]")
        L.append(f"| {a} | " + " | ".join(cells) + " |")
    L += ["", "## rho = R(arm) / R(privileged ref) (ref: MPC-exact; pursuer: MPC-T1). H1: rho(MPC-obs) >= 0.5", "",
          "| test | " + " | ".join(CONDS) + " |", "|---" * (len(CONDS) + 1) + "|"]
    for key, nm in (("H1_obs", "**H1** MPC-obs"), ("S1_pa", "S1 MPC-PA"), ("X_vis", "X MPC-vis"),
                    ("X_pos", "X MPC-pos"), ("X_loom", "X Frozen+loom"), ("X_obs_vs_exact", "X MPC-obs vs MPC-exact"),
                    ("X_pa_vs_exact", "X MPC-PA vs MPC-exact")):
        cells = []
        for c in CONDS:
            d = res["conds"][c].get(key)
            if d is None:
                cells.append("–"); continue
            s = f"{d['rho']:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]"
            if "label" in d:
                s += f" Holm p_sup {d['holm_support']:.2g} / p_rej {d['holm_reject']:.2g} → **{d['label']}**"
            cells.append(s)
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    L += ["", "## Paired differences (pts, seed means, bootstrap CI; Holm over 4 conditions)", "",
          "| contrast | " + " | ".join(CONDS) + " |", "|---" * (len(CONDS) + 1) + "|"]
    for key, nm in (("S2_obs_minus_pos_moving", "S2 moving: obs − pos"), ("S3_obs_minus_pa_moving",
                                                                         "S3 moving: obs − PA")):
        cells = []
        for c in CONDS:
            d = res["conds"][c][key]
            cells.append(f"{d['diff_pts']:+.1f} [{d['ci_pts'][0]:+.1f}, {d['ci_pts'][1]:+.1f}] Holm {d['holm']:.2g}"
                         + (f", TOST Holm {d['holm_tost']:.2g}" if "holm_tost" in d else "") + f" → {d['label']}")
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    for j, k in enumerate(res["conds"]["none"]["S4_success"]):
        cells = []
        for c in CONDS:
            d = list(res["conds"][c]["S4_success"].values())[j]
            cells.append(f"{d['diff_pts']:+.1f} [{d['ci_pts'][0]:+.1f}, {d['ci_pts'][1]:+.1f}]")
        L.append(f"| success: {k.replace(MX, 'ref')} (descr.) | " + " | ".join(cells) + " |")
    L += ["", "## Tracker quality (medians of per-episode medians; movers within 4 m unless noted)", "",
          "| arm | metric | " + " | ".join(CONDS) + " |", "|---" * (len(CONDS) + 2) + "|"]
    for a in (OBS, PA):
        for k, nm in (("trk_recall_2m", "recall < 2 m"), ("trk_pos_med", "pos err (m)"),
                      ("trk_vel_med_conf", "vel err, confirmed (m/s)"), ("trk_close_err_med_2m",
                                                                         "abs closing err < 2 m (m/s)"),
                      ("ms_per_dec", "ms / decision"), ("range_mismatch_m", "max abs(recast − obs) (m)")):
            cells = []
            for c in CONDS:
                v = res["conds"][c]["tracker"].get(a, {}).get(k)
                cells.append("–" if v is None else f"{v:.3g}")
            L.append(f"| {a} | {nm} | " + " | ".join(cells) + " |")
    L += ["", "## Episode level (descriptive): of the env episodes where Frozen (any net) hit a mover, % where the arm"
          " did not end in a moving collision", "", "| arm | " + " | ".join(CONDS) + " |",
          "|---" * (len(CONDS) + 1) + "|"]
    for a in (MX, MT, MP, OBS, PA, VIS):
        cells = []
        for c in CONDS:
            d = res["conds"][c]["episode_level"].get(a)
            cells.append("–" if d is None else f"{d['not_moving_pct']:.0f} (n {d['n']})")
        L.append(f"| {a} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
