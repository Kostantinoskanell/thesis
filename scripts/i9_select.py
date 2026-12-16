"""I9 Step 3 tuning-seed selection (PLAN.md section 3.2): picks the EMA beta (arm a) and the PI gains (arm b) from the
tuning-seed run (tag i9tune_9102) with the pre-registered rule, and writes choice.json for the main evaluation.

Rule (per family, EMA and PI separately):
  1. exclude a configuration if its total falls > S_star's + 2, or its pooled planar error > 1.15 x S_star's;
  2. maximise the number of passing C1 cells (flat + rough_04 x 13 commands; planar and yaw-rate error <= 1.5 x the
     teacher's on the same seed, fall rate <= 1/16);
  3. ties: lowest pooled no-turn yaw-rate error (EMA) / lowest pooled yaw-rate error over all 13 commands (PI);
     remaining ties: the smaller beta / the smaller kp, then ki.

  python scripts/i9_select.py --csv assets/t1_terrain/i9/tune/tune.csv --out assets/t1_terrain/i9/choice.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

NOTURN = ["fwd03", "fwd06", "fwd10", "bwd03", "bwd06", "latp03", "latm03"]


def c1_cells(df, arm, ref="teacher", cells=("flat", "rough_04"), fall_max=0.05 + 1e-9):
    """per-cell C1 bar of `arm` against `ref` (same tag). Returns DataFrame with ratios and pass flags."""
    rows = []
    for cell in cells:
        for cmd in sorted(df.cmd.unique()):
            ga = df[(df.arm == arm) & (df.cell == cell) & (df.cmd == cmd)]
            gr = df[(df.arm == ref) & (df.cell == cell) & (df.cmd == cmd)]
            ma, mr = ga[ga.n_meas > 0], gr[gr.n_meas > 0]
            if len(ga) == 0 or len(gr) == 0:
                continue
            rv = ma.err_vxy.mean() / mr.err_vxy.mean()
            rw = ma.err_wz.mean() / mr.err_wz.mean()
            fr = ga.fall.mean()
            rows.append(dict(cell=cell, cmd=cmd, err_vxy=ma.err_vxy.mean(), err_wz=ma.err_wz.mean(),
                             ref_vxy=mr.err_vxy.mean(), ref_wz=mr.err_wz.mean(), ratio_vxy=rv, ratio_wz=rw,
                             fall_rate=fr, pass_vxy=rv <= 1.5, pass_wz=rw <= 1.5, pass_fall=fr <= fall_max,
                             pass_cell=(rv <= 1.5) and (rw <= 1.5) and (fr <= fall_max)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--tag", default="i9tune_9102")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    df = df[(df.tag == a.tag) & df.cell.isin(["flat", "rough_04"])]
    m = df[df.n_meas > 0]
    base_falls = int(df[df.arm == "S_star"].fall.sum())
    base_exy = m[m.arm == "S_star"].err_vxy.mean()
    summary, choice = {}, {}
    for fam, prefix in (("ema", "S_ema_"), ("pi", "S_pi_")):
        cands = []
        for arm in sorted(df.arm.unique()):
            if not arm.startswith(prefix):
                continue
            g, gm = df[df.arm == arm], m[m.arm == arm]
            cc = c1_cells(df, arm, fall_max=1 / 16 + 1e-9)
            r = dict(arm=arm, spec=str(g.kind.iloc[0]), falls=int(g.fall.sum()), exy=float(gm.err_vxy.mean()),
                     cells_pass=int(cc.pass_cell.sum()), wz_noturn=float(gm[gm.cmd.isin(NOTURN)].err_wz.mean()),
                     wz_all=float(gm.err_wz.mean()))
            r["excluded"] = bool(r["falls"] > base_falls + 2 or r["exy"] > 1.15 * base_exy)
            cands.append(r)
        summary[fam] = cands
        ok = [c for c in cands if not c["excluded"]]
        key = (lambda c: (-c["cells_pass"], c["wz_noturn"])) if fam == "ema" else (lambda c: (-c["cells_pass"], c["wz_all"]))
        ok.sort(key=lambda c: (key(c), c["arm"]))
        choice[fam] = ok[0]["arm"] if ok else None
    base_cc = c1_cells(df, "S_star", fall_max=1 / 16 + 1e-9)
    out = dict(tag=a.tag, rule="PLAN.md section 3.2", S_star=dict(falls=base_falls, exy=float(base_exy),
               cells_pass=int(base_cc.pass_cell.sum())), candidates=summary, choice=choice)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
