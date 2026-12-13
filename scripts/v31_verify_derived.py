"""V3.1 post-hoc correction of the derived-rows verification printed by `v31_safety.py analyze`.

`v31_safety.py analyze` compares the re-run untriggered safe-arm rows (safety_safe_d42.csv) with the main-evaluation
G rows by casting every column to str. In the concatenated main-evaluation frame, `sat_any` / `satres_any` are float
(the parent arms leave them empty -> NaN after to_numeric), so an identical 0 prints as '0.0' there and as '0' in the
safe_d42 frame; the check therefore reported 0 identical rows although every value is equal. This script repeats the
check value by value (numeric columns compared as float64 with NaN == NaN, other columns as str), with the same unit
selection (untriggered units of the main evaluation, all compared columns except the key, safe_overrides, dodge_steps).
It does not change any hashed file or any result; output: results/derived_rows_verification.json.

  python scripts/v31_verify_derived.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import v31_safety as S  # noqa: E402

V, RES, KEY = S.V, S.RES, S.KEY
UK = ["cond", "net", "seed", "ep"]


def main():
    rd = lambda n: pd.read_csv(RES / n, keep_default_na=False).drop_duplicates(KEY)  # noqa: E731
    ev = rd("eval_d42.csv")
    sd = rd("safety_safe_d42.csv")
    cols = [c for c in V.FIELDS if c not in KEY + ["safe_overrides", "dodge_steps"]]
    out = {}
    for g in S.G_ARMS:
        trig, untrig = S.triggered_units(g)
        ug = set(untrig)
        e = ev[ev.arm == g].set_index(UK)
        for m in ("Stop", "Evade"):
            a = f"{g}-{m}"
            s = sd[sd.arm == a]
            s = s[[(c, n, x) in ug for c, n, x in zip(s.cond, s.net, s.seed)]].set_index(UK)
            idx = s.index.intersection(e.index)
            same = np.ones(len(idx), bool)
            bad_cols = {}
            for c in cols:
                x, y = s.loc[idx, c], e.loc[idx, c]
                xn, yn = pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")
                if xn.notna().any() or yn.notna().any():
                    eq = (xn.values == yn.values) | (xn.isna().values & yn.isna().values)
                    # non-numeric strings (e.g. collision_kind) fall back to str equality
                    strs = xn.isna().values & (x.astype(str).values != "")
                    eq = np.where(strs, x.astype(str).values == y.astype(str).values, eq)
                else:
                    eq = x.astype(str).values == y.astype(str).values
                if (~eq).any():
                    bad_cols[c] = int((~eq).sum())
                same &= eq
            out[a] = {"rows_compared": int(len(idx)), "identical": int(same.sum()), "differing_columns": bad_cols,
                      "triggered_units": len(trig), "untriggered_units": len(untrig)}
    ok = all(v["rows_compared"] > 0 and v["rows_compared"] == v["identical"] for v in out.values())
    res = {"note": "value-level re-check of v31_safety.py analyze's derived-rows verification (its str cast "
                   "compared '0' with '0.0' for sat_any/satres_any)", "verification": out, "derived_rows_ok": ok}
    (RES / "derived_rows_verification.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
