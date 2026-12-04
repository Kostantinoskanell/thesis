"""Gate for the amendment-3 chain (exit 1 on any mismatch)."""
import json, sys
from pathlib import Path
import pandas as pd
D = Path(__file__).resolve().parent
P = D.parent
C = ["reached", "collision", "collision_kind", "fell", "steps"]
b = json.loads((D / "bitcheck/bitcheck_amend3.json").read_text())
new = pd.read_csv(D / "bitcheck/bitcheck_amend3_rerun_rows.csv", keep_default_na=False)
own = {"e-prop dev L16 nl2 s2 d5 acc12 SNN": P / "episodes_da2.csv",
       "e-prop dev L16 nl2 s2 d5 acc12 th1 SNN": P / "amend2/episodes_amend2.csv"}
ok, out = True, []
for u in b:
    if u["arm"] in own:
        ref = pd.read_csv(own[u["arm"]], keep_default_na=False)
        y = ref[(ref.controller == u["arm"]) & (ref.net == u["net"]) & (ref.seed == u["seed"])].sort_values("ep")
        x = new[(new.controller == u["arm"]) & (new.net == u["net"]) & (new.seed == u["seed"])].sort_values("ep")
        m = int((x[C].astype(str).values == y[C].astype(str).values).all(1).sum())
        u["vs_own_rows"] = f"{m}/{len(y)}"
        ok &= m == 30
    else:
        ok &= u["tier1_PC2"] == "30/30"
    out.append(u)
(D / "bitcheck/bitcheck_amend3_summary.json").write_text(json.dumps({"all_identical": bool(ok), "units": out}, indent=1))
print(json.dumps(out, indent=1), "\nALL IDENTICAL" if ok else "\nMISMATCH")
sys.exit(0 if ok else 1)
