"""S4': apply the pre-registered screening rules (preregistration.json) to the screening runs.

  python scripts/s4_choose.py gate   -> gate_choice.json + screening_gate.md
  python scripts/s4_choose.py asd    -> asd_choice.json  + screening_asd.md
Refuses to overwrite an existing choice file (the choice is made once).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S4 = ROOT / "archive" / "S4_homeostatic_gate"
RNG = np.random.default_rng(0)


def load(exp):
    df = pd.read_csv(S4 / "runs" / exp / f"episodes_{exp}.csv")
    df["unit"] = df.net.astype(str) + "_" + df.seed.astype(str)
    return df


def unit_means(df):
    return df.groupby(["controller", "unit"]).reached.mean().unstack(0)


def delta(U, arm, ref):
    d = (U[arm] - U[ref]).dropna().values
    bs = d[RNG.integers(0, len(d), (10000, len(d)))].mean(1)
    return 100 * d.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5), len(d)


def table(tasks, arms, ref):
    rows, S = [], {}
    for t in tasks:
        U = unit_means(load(t))
        for a in arms:
            if a not in U:
                raise SystemExit(f"{t}: arm {a} missing")
        full = U[arms].dropna()
        if len(full) < 12:
            raise SystemExit(f"{t}: only {len(full)} complete units")
        for a in arms:
            S[(t, a)] = 100 * full[a].mean()
            if a == ref:
                rows.append(f"| {t} | {a} | {S[(t, a)]:.1f}% | — |")
            else:
                m, lo, hi, n = delta(full, a, ref)
                S[(t, a, "d")] = m
                rows.append(f"| {t} | {a} | {S[(t, a)]:.1f}% | {m:+.1f} [{lo:+.1f}, {hi:+.1f}] (n={n}) |")
    return S, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=("gate", "asd"))
    args = ap.parse_args()
    pr = json.loads((S4 / "preregistration.json").read_text())
    sha = hashlib.sha256((S4 / "preregistration.json").read_bytes()).hexdigest()
    if sha != (S4 / "preregistration.sha256").read_text().split()[0]:
        raise SystemExit("preregistration.json changed")
    if args.which == "gate":
        out = S4 / "gate_choice.json"
        if out.exists():
            raise SystemExit(f"{out} exists (the choice is made once)")
        ref, ta = "Frozen SNNv2", "ThreshAdapt SNNv2"
        variants = {f"ThreshAdapt gated SNNv2@{k.split('@')[1]}": v for k, v in pr["gate"]["screen_variants"].items()}
        arms = [ref, ta, *variants]
        tasks = ["scr_trap", "scr_lat", "scr_steer", "scr_none"]
        S, rows = table(tasks, arms, ref)
        log = []
        cand = [v for v in variants if S[("scr_none", v)] >= S[("scr_none", ref)] - 5]
        log.append(f"not excluded by scr_none (>= Frozen - 5): {cand}")
        ok = [v for v in cand if S[("scr_steer", v)] >= S[("scr_steer", ref)] - 5]
        log.append(f"remove the steer loss on screening (scr_steer >= Frozen - 5): {ok}")
        flag = None
        if ok:
            score = {v: 0.5 * (S[("scr_trap", v, "d")] + S[("scr_lat", v, "d")]) for v in ok}
            log.append("objective mean(trap delta, latency delta): " + ", ".join(f"{v}: {s:+.2f}" for v, s in score.items()))
            best = max(score.values())
            tied = [v for v in ok if score[v] == best]
            pick = next((v for v in tied if v.endswith("lo0.3")), tied[0])
        else:
            pool = cand or list(variants)
            pick = max(pool, key=lambda v: S[("scr_steer", v)])
            flag = "screening did not remove the steer loss"
        log.append(f"CHOICE: {pick}" + (f"  FLAG: {flag}" if flag else ""))
        params = {"eta": pr["eta_threshadapt"], **pr["gate"]["fixed"],
                  **variants[pick]}
        res = {"variant": pick, "arm": "ThreshAdapt gated SNNv2", "params": params, "flag": flag,
               "prereg_sha256": sha, "screening": {f"{k[0]}|{k[1]}" + ("|delta" if len(k) == 3 else ""): v
                                                   for k, v in S.items()}, "log": log}
        md = ["# S4' gate screening (screening units only; rule in preregistration.json)\n",
              "15 episodes per unit, 12 units per task, state carried across episodes. Δ = paired over units, bootstrap 95% CI.\n",
              "| task | arm | success | Δ vs Frozen [95% CI] |", "|---|---|---|---|", *rows, "", *[f"* {l}" for l in log]]
        (S4 / "screening_gate.md").write_text("\n".join(md) + "\n")
    else:
        out = S4 / "asd_choice.json"
        if out.exists():
            raise SystemExit(f"{out} exists (the choice is made once)")
        ref = "Frozen ASD SNNv2@a1"
        variants = {f"Frozen ASD SNNv2@{k.split('@')[1]}": v for k, v in pr["encoder_arm"]["screen_variants"].items()}
        arms = [ref, *variants]
        S, rows = table(["scr_asd_yaw", "scr_asd_none"], arms, ref)
        log = []
        cand = [v for v in variants if S[("scr_asd_none", v)] >= S[("scr_asd_none", ref)] - 5]
        log.append(f"not excluded by scr_asd_none: {cand}")
        pool = cand or list(variants)
        best = max(S[("scr_asd_yaw", v)] for v in pool)
        tied = [v for v in pool if S[("scr_asd_yaw", v)] == best]
        pick = min(tied, key=lambda v: variants[v]["a"])
        flag = None if cand else "all variants excluded by the no-shift rule"
        log.append(f"CHOICE: {pick}" + (f"  FLAG: {flag}" if flag else ""))
        # events per decision from the weight logs
        ev = []
        for t in ("scr_asd_yaw", "scr_asd_none"):
            wl = S4 / "runs" / t / "weightlog"
            for a in arms:
                fs = sorted(wl.glob(f"{a.replace(' ', '_')}_net*_seed*.csv"))
                if fs:
                    v = pd.concat([pd.read_csv(f) for f in fs])
                    ev.append(f"| {t} | {a} | {v.input_events_per_decision.mean():.2f} | {v.theta_rel_mean.mean():.3f} |")
        params = {**pr["encoder_arm"]["fixed"], **variants[pick]}
        res = {"variant": pick, "arm": "Frozen ASD SNNv2", "params": params, "flag": flag, "prereg_sha256": sha,
               "screening": {f"{k[0]}|{k[1]}" + ("|delta" if len(k) == 3 else ""): v for k, v in S.items()},
               "log": log}
        md = ["# S4' adaptive sigma-delta encoder screening (screening units only)\n",
              "| task | arm | success | Δ vs a = 1 [95% CI] |", "|---|---|---|---|", *rows, "",
              "| task | arm | input events / decision | mean θ/θ0 |", "|---|---|---|---|", *ev, "",
              *[f"* {l}" for l in log]]
        (S4 / "screening_asd.md").write_text("\n".join(md) + "\n")
    out.write_text(json.dumps(res, indent=1))
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    (out.with_suffix(".sha256")).write_text(f"{h}  {out.name}\n")
    print("\n".join(res["log"]))
    print(f"-> {out} sha256 {h}")


if __name__ == "__main__":
    main()
