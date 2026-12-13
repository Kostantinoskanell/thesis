"""V3.1 screening choice (rule fixed in preregistration.json -> "choice_rule"; mechanical).

  python scripts/v31_choose.py   -> choice.json + choice.sha256 (refuses to overwrite an existing choice.json)

For each gated arm G in {CL-Heur-G, CL-SNN-G} with its open-loop parent O (Heuristic-Paths, ReS-RMA-v2), on the
screening seeds 66000-66009 (30 units x 4 eps per cell):
  harm(c)  = mean over {none, steer_pos, steer_neg} of [success_O(cond) - success_{G:c}(cond)]       (pts)
  score(c) = mean success of G:c over the 6 out-of-range yaw conditions (oor6) - 2 * max(0, harm(c))
Highest score wins; ties (within 0.5 pts of the best) go to the lowest config index.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from v31_runner import (CHOICE, GRID_HEUR, GRID_SNN, HARM_CONDS, N_EPS, NETS, OOR6, OUT, PARENT, RES,  # noqa: E402
                        SCREEN, check_prereg)


def main():
    check_prereg()
    if CHOICE.exists():
        raise SystemExit("choice.json already exists (locked)")
    p = RES / "screen.csv"
    df = pd.read_csv(p, keep_default_na=False).drop_duplicates(["arm", "cond", "net", "seed", "ep"])
    s0, s1 = SCREEN["seeds"]
    need = len(NETS) * (s1 - s0 + 1) * N_EPS
    cnt = df.groupby(["arm", "cond"]).size()
    for a in SCREEN["arms"]:
        for c in SCREEN["conds"]:
            if cnt.get((a, c), 0) != need:
                raise SystemExit(f"screen incomplete: {a} {c} {cnt.get((a, c), 0)}/{need}")
    rate = df.groupby(["arm", "cond"]).reached.mean().mul(100).unstack()
    out = {"experiment": "V3.1", "written": time.strftime("%Y-%m-%d %H:%M:%S"), "params": {}, "chosen": {},
           "tables": {}, "parents_screen": {}}
    for arm, par in PARENT.items():
        grid = GRID_HEUR if arm == "CL-Heur-G" else GRID_SNN
        out["parents_screen"][par] = {"oor6": float(rate.loc[par, OOR6].mean()),
                                      "harm3": float(rate.loc[par, HARM_CONDS].mean()),
                                      "per_cond": {c: float(rate.loc[par, c]) for c in SCREEN["conds"]}}
        table = {}
        for k in grid:
            a = f"{arm}:{k}"
            harm = float((rate.loc[par, HARM_CONDS] - rate.loc[a, HARM_CONDS]).mean())
            oor6 = float(rate.loc[a, OOR6].mean())
            table[k] = {"score": oor6 - 2.0 * max(0.0, harm), "oor6": oor6, "harm_vs_parent": harm,
                        "none": float(rate.loc[a, "none"]), "steer2": float(rate.loc[a, ["steer_pos", "steer_neg"]].mean()),
                        "per_cond": {c: float(rate.loc[a, c]) for c in SCREEN["conds"]}}
        best = max(v["score"] for v in table.values())
        chosen = [k for k in grid if table[k]["score"] >= best - 0.5][0]
        out["chosen"][arm] = chosen
        out["params"][arm] = grid[chosen]
        out["tables"][arm] = table
    out["source"] = str(p.relative_to(ROOT)).replace("\\", "/")
    out["source_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    out["n_rows"] = int(len(df))
    CHOICE.write_text(json.dumps(out, indent=1))
    h = hashlib.sha256(CHOICE.read_bytes()).hexdigest()
    (OUT / "choice.sha256").write_text(f"{h}  choice.json\n")
    for arm, par in PARENT.items():
        ps = out["parents_screen"][par]
        print(f"{arm}: parent {par} oor6 {ps['oor6']:.1f} none/steer mean {ps['harm3']:.1f}")
        for k, v in out["tables"][arm].items():
            print(f"  {k} {(GRID_HEUR if arm == 'CL-Heur-G' else GRID_SNN)[k]}: score {v['score']:.1f} oor6 "
                  f"{v['oor6']:.1f} harm {v['harm_vs_parent']:+.1f} none {v['none']:.1f} steer2 {v['steer2']:.1f}"
                  + ("  <- chosen" if k == out["chosen"][arm] else ""))
    print("sha256", h)


if __name__ == "__main__":
    main()
