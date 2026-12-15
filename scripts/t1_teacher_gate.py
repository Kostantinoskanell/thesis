"""T1 teacher acceptance gate (PLAN §2.1) on the SCREENING eval + training curve.

Gate: (1) upright on flat: mean height above scan >= 0.25 m and 0 falls (feet stepping: checked in a GIF);
      (2) mean training terrain level over the last 50 iterations >= 5;
      (3) stairs_up_10 success >= 0.8.
Also writes a per-cell table (success with Wilson 95 % CI, falls, vel err, height, CoT) as MD + JSON.

  python scripts/t1_teacher_gate.py --csv screen_eval.csv --curve curve.csv --arm teacher --out archive/.../results/teacher_gate
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict

import numpy as np


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--curve", default="")
    ap.add_argument("--arm", default="teacher")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.csv)) if r["arm"] == a.arm]
    by = defaultdict(list)
    for r in rows:
        by[r["cell"]].append(r)
    table = {}
    for c, rs in by.items():
        k = sum(int(r["success"]) for r in rs)
        n = len(rs)
        lo, hi = wilson(k, n)
        mean = lambda key: (lambda v: float(np.mean(v)) if v else None)([fnum(r[key]) for r in rs if fnum(r[key]) is not None])
        table[c] = dict(family=rs[0]["family"], level=float(rs[0]["level"]), n=n, success=k / n, ci=[lo, hi],
                        falls=sum(int(r["fall"]) for r in rs), vel_err=mean("vel_err"), height=mean("height"),
                        cot=mean("cot"), max_prog=mean("max_prog"))
    level = None
    if a.curve:
        cur = list(csv.DictReader(open(a.curve)))
        level = float(np.mean([float(r["terrain_level"]) for r in cur[-50:]]))
    flat = table.get("flat", {})
    g1 = bool(flat) and (flat["height"] or 0) >= 0.25 and flat["falls"] == 0
    g2 = level is not None and level >= 5.0
    g3 = table.get("stairs_up_10", {}).get("success", 0) >= 0.8
    gate = dict(upright_flat=g1, train_level_ge5=g2, train_level=level, stairs_up_10_ge80=g3,
                stairs_up_10=table.get("stairs_up_10", {}).get("success"), PASS=bool(g1 and g2 and g3),
                note="feet stepping on flat must also be confirmed in the flat GIF")
    json.dump({"gate": gate, "cells": table}, open(a.out + ".json", "w"), indent=1)
    lines = [f"# Teacher gate ({a.arm}, {a.csv})", "", "| check | value | pass |", "|---|---|---|",
             f"| upright on flat (height ≥ 0.25 m, 0 falls) | h={flat.get('height')} falls={flat.get('falls')} | {g1} |",
             f"| mean training terrain level (last 50 it) ≥ 5 | {level} | {g2} |",
             f"| stairs_up_10 success ≥ 0.8 | {gate['stairs_up_10']} | {g3} |", f"| **GATE** | | **{gate['PASS']}** |", "",
             "| cell | n | success [95 % Wilson] | falls | vel err | height | CoT | mean max progress (m) |",
             "|---|---|---|---|---|---|---|---|"]
    f2 = lambda v, d=3: "–" if v is None else f"{v:.{d}f}"
    for c in sorted(table, key=lambda c: (table[c]["family"], table[c]["level"])):
        t = table[c]
        lines.append(f"| {c} | {t['n']} | {t['success']:.2f} [{t['ci'][0]:.2f}, {t['ci'][1]:.2f}] | {t['falls']} | "
                     f"{f2(t['vel_err'])} | {f2(t['height'])} | {f2(t['cot'], 2)} | {f2(t['max_prog'], 2)} |")
    open(a.out + ".md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines[:9]))


if __name__ == "__main__":
    main()
