"""X3 screening choice (rule fixed in preregistration.json -> "choice_rule"; mechanical).

  python scripts/x3_choose.py   -> choice.json + choice.sha256 (refuses to overwrite an existing choice.json)

1. Eligible: screening success on `none` >= Frozen's screening `none` success - 5 pts.
2. Among eligible configs, pick the highest mean success over the 13 shifts.
3. Ties (within 0.5 pts of the best) go to the lowest config index (c0 < c1 < ...).
   If no config is eligible: the config with the highest `none` success (flagged).
Screening rows: results/screen.csv, deduplicated on (arm, cond, net, seed, ep); every cell must be complete.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from x3_runner import CHOICE, COND14, N_EPS, NETS, OUT, RES, SCREEN, SCREEN_GRID, check_prereg  # noqa: E402

SHIFTS13 = [c for c in COND14 if c != "none"]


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
        for c in COND14:
            if cnt.get((a, c), 0) != need:
                raise SystemExit(f"screen incomplete: {a} {c} {cnt.get((a, c), 0)}/{need}")
    rate = df.groupby(["arm", "cond"]).reached.mean().mul(100).unstack()
    f0 = float(rate.loc["Frozen", "none"])
    table = {}
    for k in SCREEN_GRID:
        a = f"H:{k}"
        table[k] = {"none": float(rate.loc[a, "none"]), "mean13": float(rate.loc[a, SHIFTS13].mean()),
                    "eligible": bool(rate.loc[a, "none"] >= f0 - 5.0),
                    "per_cond": {c: float(rate.loc[a, c]) for c in COND14}}
    elig = [k for k in SCREEN_GRID if table[k]["eligible"]]
    flag = None
    if elig:
        best = max(table[k]["mean13"] for k in elig)
        chosen = [k for k in elig if table[k]["mean13"] >= best - 0.5][0]
    else:
        chosen = max(SCREEN_GRID, key=lambda k: table[k]["none"])
        flag = "no eligible config; fallback = highest none success"
    out = {"experiment": "X3", "written": time.strftime("%Y-%m-%d %H:%M:%S"), "chosen": chosen,
           "params": SCREEN_GRID[chosen], "flag": flag,
           "frozen_screen": {"none": f0, "mean13": float(rate.loc["Frozen", SHIFTS13].mean()),
                             "per_cond": {c: float(rate.loc["Frozen", c]) for c in COND14}},
           "table": table, "source": str(p.relative_to(ROOT)),
           "source_sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n_rows": int(len(df))}
    CHOICE.write_text(json.dumps(out, indent=1))
    h = hashlib.sha256(CHOICE.read_bytes()).hexdigest()
    (OUT / "choice.sha256").write_text(f"{h}  choice.json\n")
    print(json.dumps({k: v for k, v in out.items() if k != "table"}, indent=1))
    for k, v in table.items():
        print(f"{k}: none {v['none']:.1f} mean13 {v['mean13']:.1f} eligible {v['eligible']}")
    print("sha256", h)


if __name__ == "__main__":
    main()
