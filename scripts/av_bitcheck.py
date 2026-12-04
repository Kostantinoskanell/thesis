"""AV: compare Frozen SNN v2 rows produced by scripts/av_runner.py (bitcheck, or any experiment) with E4's
archived rows of the same (net, seed, ep, condition), field by field over all E4 columns.
  .venv/bin/python scripts/av_bitcheck.py [exp]   -> archive/AV_avoidability/bitcheck/bitcheck_<exp>.json"""
import json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e4_runner as E4
exp = sys.argv[1] if len(sys.argv) > 1 else "bitcheck"
arm = sys.argv[2] if len(sys.argv) > 2 else E4.F
mine = pd.read_csv(ROOT / f"archive/AV_avoidability/runs/{exp}/episodes_{exp}.csv", keep_default_na=False, dtype=str)
mine = mine[mine.controller == arm]
res, n, n_ok, bad = {}, 0, 0, []
for cond in sorted(mine["shift"].unique()):
    ref = pd.read_csv(E4.OUT / f"runs/ev_{cond}/episodes_ev_{cond}.csv", keep_default_na=False, dtype=str)
    ref = ref[ref.controller == E4.F].set_index(["net", "seed", "ep"])
    m = mine[mine["shift"] == cond]
    ok = 0
    for _, r in m.iterrows():
        k = (r["net"], r["seed"], r["ep"])
        if k not in ref.index:
            bad.append({"cond": cond, "key": k, "why": "no ref row"}); continue
        b = ref.loc[k]
        diff = [c for c in E4.FIELDS if c not in ("controller", "net", "seed", "ep") and str(r[c]) != str(b[c])]
        if diff:
            bad.append({"cond": cond, "key": k, "fields": diff[:6]})
        else:
            ok += 1
    res[cond] = {"rows": len(m), "identical": ok}
    n += len(m); n_ok += ok
out = {"exp": exp, "arm": arm, "n_rows": n, "n_identical": n_ok, "all_ok": n == n_ok, "per_cond": res,
       "fields_compared": [c for c in E4.FIELDS if c != "controller"], "mismatches": bad[:30]}
od = ROOT / "archive/AV_avoidability/bitcheck"; od.mkdir(parents=True, exist_ok=True)
(od / f"bitcheck_{exp}.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps({k: v for k, v in out.items() if k != "fields_compared"}, indent=1, default=str))
