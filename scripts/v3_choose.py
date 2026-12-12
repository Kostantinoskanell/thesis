"""V3 screening choice (rule fixed in preregistration.json -> "choice_rule"; mechanical).

  python scripts/v3_choose.py   -> choice.json + choice.sha256 (refuses to overwrite an existing choice.json)

For each closed-loop arm A in {CL-Heur, CL-SNN} separately, with its open-loop parent O (Heuristic-Paths, ReS-RMA-v2)
run on the same screening seeds:
  score(c) = mean screening success over the 10 yaw conditions (6 out-of-range + 4 D42 yaw)
             - 2 * max(0, success_O(none) - success_{A:c}(none))            [pts]
Pick the highest score; ties (within 0.5 pts of the best) go to the lowest config index (c0 < c1 < ...; i.e. the
smallest k_i first). Screening rows: results/screen.csv, deduplicated on (arm, cond, net, seed, ep); every cell must
be complete.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from v3_runner import CHOICE, CL_GRID, D42_YAW4, N_EPS, NETS, OOR6, OUT, RES, SCREEN, check_prereg  # noqa: E402

YAW10 = OOR6 + D42_YAW4
PARENT = {"CL-Heur": "Heuristic-Paths", "CL-SNN": "ReS-RMA-v2"}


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
    out = {"experiment": "V3", "written": time.strftime("%Y-%m-%d %H:%M:%S"), "params": {}, "chosen": {},
           "tables": {}, "parents_screen": {}}
    for arm, par in PARENT.items():
        o_none = float(rate.loc[par, "none"])
        out["parents_screen"][par] = {"none": o_none, "yaw10": float(rate.loc[par, YAW10].mean()),
                                      "oor6": float(rate.loc[par, OOR6].mean()),
                                      "per_cond": {c: float(rate.loc[par, c]) for c in SCREEN["conds"]}}
        table = {}
        for k in CL_GRID:
            a = f"{arm}:{k}"
            yaw10 = float(rate.loc[a, YAW10].mean())
            drop = max(0.0, o_none - float(rate.loc[a, "none"]))
            table[k] = {"score": yaw10 - 2.0 * drop, "yaw10": yaw10, "oor6": float(rate.loc[a, OOR6].mean()),
                        "d42yaw4": float(rate.loc[a, D42_YAW4].mean()), "none": float(rate.loc[a, "none"]),
                        "none_drop_vs_parent": drop, "per_cond": {c: float(rate.loc[a, c]) for c in SCREEN["conds"]}}
        best = max(v["score"] for v in table.values())
        chosen = [k for k in CL_GRID if table[k]["score"] >= best - 0.5][0]
        out["chosen"][arm] = chosen
        out["params"][arm] = CL_GRID[chosen]
        out["tables"][arm] = table
    out["source"] = str(p.relative_to(ROOT))
    out["source_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    out["n_rows"] = int(len(df))
    CHOICE.write_text(json.dumps(out, indent=1))
    h = hashlib.sha256(CHOICE.read_bytes()).hexdigest()
    (OUT / "choice.sha256").write_text(f"{h}  choice.json\n")
    for arm, par in PARENT.items():
        ps = out["parents_screen"][par]
        print(f"{arm}: parent {par} none {ps['none']:.1f} yaw10 {ps['yaw10']:.1f} oor6 {ps['oor6']:.1f}")
        for k, v in out["tables"][arm].items():
            print(f"  {k} {CL_GRID[k]}: score {v['score']:.1f} yaw10 {v['yaw10']:.1f} oor6 {v['oor6']:.1f} "
                  f"none {v['none']:.1f} drop {v['none_drop_vs_parent']:.1f}" + ("  <- chosen" if k == out["chosen"][arm] else ""))
    print("sha256", h)


if __name__ == "__main__":
    main()
