"""D-A2: bit-identity / reproducibility check after the accumulate-then-write change.

Re-runs selected (arm, net, seed) units with scripts/powered_retest.run_task on this PC and
compares every episode row (reached, collision, collision_kind, fell, steps) with the archived
PC-2 rows (tier-1 grid CSV) and, for the float arms, also reports the PC-1 P1 CSV agreement.

Run: python scripts/da2_bitcheck.py --workers 4 --out archive/DA2_accumulate_write/bitcheck
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd

from powered_retest import run_task

T1 = ROOT / "archive/DA_device_plasticity/grid_t1/episodes_grid_t1.csv"
P1 = ROOT / "archive/P1_powered_retest/episodes_sensor_0.2_P1core.csv"
COLS = ["reached", "collision", "collision_kind", "fell", "steps"]
UNITS = [
    # changed-module learning path (default tokens): one tier-1 unit
    ("e-prop dev L16 nl2 s2 d5 SNN", 0, 7000),
    # P1-protocol units (float arms; PC-2 baseline = tier-1 re-run)
    ("e-prop SNN", 0, 7000),
    ("Frozen SNN", 0, 7000),
    # matched-baseline reuse check: Frozen dev arms on three units, one per net
    ("Frozen dev L16 nl2 s2 d5 SNN", 0, 7000),
    ("Frozen dev L16 nl2 s2 d5 SNN", 1, 7013),
    ("Frozen dev L16 nl2 s2 d5 SNN", 2, 7027),
    ("Frozen dev L8 nl3 s5 d5 SNN", 0, 7000),
    ("Frozen dev L8 nl3 s5 d5 SNN", 1, 7013),
    ("Frozen dev L8 nl3 s5 d5 SNN", 2, 7027),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--units", default="", help="override: 'arm|net|seed;arm|net|seed'")
    ap.add_argument("--name", default="bitcheck", help="output stem")
    args = ap.parse_args()
    global UNITS
    if args.units:
        UNITS = [(a, int(n), int(s)) for a, n, s in (u.split("|") for u in args.units.split(";"))]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t1, p1 = pd.read_csv(T1, keep_default_na=False), pd.read_csv(P1, keep_default_na=False)
    rows = []
    with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(run_task, c, n, s, "sensor", 0.20, 30): (c, n, s) for c, n, s in UNITS}
        for f in concurrent.futures.as_completed(futs):
            rows += f.result()
            print("done", futs[f], flush=True)
    new = pd.DataFrame(rows)
    new["collision_kind"] = new["collision_kind"].fillna("")
    new.to_csv(out / f"{args.name}_rerun_rows.csv", index=False)
    res = []
    for c, n, s in UNITS:
        a = new[(new.controller == c) & (new.net == n) & (new.seed == s)].sort_values("ep")
        r = {"arm": c, "net": n, "seed": s}
        for tag, ref in (("tier1_PC2", t1), ("P1_PC1", p1)):
            b = ref[(ref.controller == c) & (ref.net == n) & (ref.seed == s)].sort_values("ep")
            if len(b) == 0:
                r[tag] = None
                continue
            eq = (a[COLS].astype(str).values == b[COLS].astype(str).values).all(axis=1)
            r[tag] = f"{int(eq.sum())}/{len(eq)}"
        res.append(r)
        print(r, flush=True)
    (out / f"{args.name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
