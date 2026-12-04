"""Gate for the amendment-2 chain: A1 re-run rows (with the new reversal counter) must equal the
archived A1 rows, and the tier-1 / P1 units must be 30/30 vs tier 1. Exit 1 otherwise."""
import json, sys
from pathlib import Path
import pandas as pd
D = Path(__file__).resolve().parent
C = ["reached", "collision", "collision_kind", "fell", "steps"]
a = pd.read_csv(D / "a1_rerun/episodes_a1_rerun.csv", keep_default_na=False)
r = pd.read_csv(D.parent / "episodes_da2.csv", keep_default_na=False)
out, ok = [], True
for (n, s), x in a.groupby(["net", "seed"]):
    y = r[(r.controller == x.controller.iloc[0]) & (r.net == n) & (r.seed == s)].sort_values("ep")
    x = x.sort_values("ep")
    m = int((x[C].astype(str).values == y[C].astype(str).values).all(1).sum())
    out.append({"arm": x.controller.iloc[0], "net": int(n), "seed": int(s), "vs_episodes_da2": f"{m}/{len(y)}"})
    ok &= (m == 30 and len(y) == 30)
b = json.loads((D / "bitcheck/bitcheck_amend2.json").read_text())
for u in b:
    out.append(u)
    ok &= (u["tier1_PC2"] == "30/30")
(D / "bitcheck/bitcheck_amend2_summary.json").write_text(json.dumps({"all_identical": bool(ok), "units": out}, indent=1))
print(json.dumps(out, indent=1), "\nALL IDENTICAL" if ok else "\nMISMATCH")
sys.exit(0 if ok else 1)
