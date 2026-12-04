"""E4: apply the pre-registered severity rule to the screening rows -> choice.json + choice.sha256.

  .venv/bin/python scripts/e4_choose.py            # after --exp screen (and screen2 if the rule asks for it)
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import e4_runner as R  # noqa: E402

LO, HI, MID = 20.0, 60.0, 40.0


def load(exp):
    p = R.OUT / "runs" / exp / f"episodes_{exp}.csv"
    return pd.read_csv(p) if p.exists() else None


def table(df):
    out = {}
    for (sh, sev), g in df.groupby(["shift", "severity"]):
        u = g.groupby(["net", "seed"]).size()
        if len(u) != 24 or (u != R.EPS).any():
            raise SystemExit(f"screening incomplete for {sh}={sev}: {len(u)} units")
        dyn = (g.collision_kind == "dynamic") & (g.reached == 0)
        out[(sh, float(sev))] = {"n_eps": int(len(g)), "success": round(100 * g.reached.mean(), 2),
                                 "moving_coll": round(100 * dyn.mean(), 2),
                                 "static_coll": round(100 * ((g.collision_kind == "static") & (g.reached == 0)).mean(), 2),
                                 "timeout": round(100 * ((g.reached == 0) & (g.collision == 0) & (g.fell == 0)).mean(), 2),
                                 "fall": round(100 * ((g.reached == 0) & (g.collision == 0) & (g.fell == 1)).mean(), 2),
                                 "moving_per_100s_exposed": round(100 * dyn.sum() / g.t_exposed.sum(), 3)
                                 if g.t_exposed.sum() > 0 else None}
    return out


def pick(cands, S):
    inb = [c for c in cands if LO <= S[c] <= HI]
    if inb:
        return min(inb, key=lambda c: (abs(S[c] - MID), cands.index(c))), "in band"
    if all(S[c] > HI for c in cands):
        return None, "all above band"
    if all(S[c] < LO for c in cands):
        return cands[0], "floor-side"
    dist = {c: (LO - S[c]) if S[c] < LO else (S[c] - HI) for c in cands}
    return min(cands, key=lambda c: (dist[c], cands.index(c))), "no in-band candidate"


def main():
    pr = R.prereg()
    s1 = load("screen")
    t1 = table(s1)
    s2 = load("screen2")
    t2 = table(s2) if s2 is not None else {}
    chosen, need2 = {}, []
    for fam, cands in R.SCREEN_CANDIDATES.items():
        S = {c: t1[(fam, float(c))]["success"] for c in cands}
        c, why = pick(cands, S)
        if c is None:
            c2 = pr["screening"]["round2_candidates_used"][fam]
            if not all((fam, float(x)) in t2 for x in c2):
                need2.append(fam)
                continue
            S2 = {x: t2[(fam, float(x))]["success"] for x in c2}
            c, why = pick(c2, S2)
            if c is None:
                c, why = c2[-1], "ceiling-side (round 2)"
            else:
                why += " (round 2)"
            S = S2
        chosen[fam] = {"severity": float(c), "frozen_screen_success": S[c], "flag": why}
    if need2:
        print("round 2 required for:", need2, "-> run --exp screen2 (it screens every round-2 family; "
              "only the families listed here are used)")
        (R.OUT / "screen_round2_needed.json").write_text(json.dumps({"families": need2,
                                                                     "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}))
        return
    res = {"written": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prereg_sha256": R.sha(R.PREREG),
           "rule": pr["screening"]["rule"], "chosen": chosen,
           "screening_table_round1": {f"{k[0]}={k[1]:g}": v for k, v in t1.items()},
           "screening_table_round2": {f"{k[0]}={k[1]:g}": v for k, v in t2.items()}}
    txt = json.dumps(res, indent=1)
    R.CHOICE.write_text(txt)
    h = hashlib.sha256(txt.encode()).hexdigest()
    R.CHOICE_SHA.write_text(f"{h}  choice.json\n")
    print(json.dumps(chosen, indent=1))
    print(h, res["written"])


if __name__ == "__main__":
    main()
