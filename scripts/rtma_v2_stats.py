"""Paired statistical analysis for RTMA v2 Heavy Suite (26,880 primary + 5,760 dose episodes).

Computes:
  - Per-condition arm success %, collision breakdown, spike rates, e_mae
  - Paired Delta vs Frozen (95% CI, two-sided permutation p, Holm p, +-5 pt TOST)
  - Mechanistic head-to-head contrasts:
      * INT8 FPGA parity: ReS-RMA-v2-INT8 - ReS-RMA-v2 (TOST +-5 pts!)
      * True shift ID: ReS-RMA-v2 - ReS-RMA-v2-Shuf
      * Vs prior thesis best: ReS-RMA-v2 - D34-Integral, Re-SMA-v2 - D34-Integral
      * Spiking RMA vs 3-factor SMA: ReS-RMA-v2 - Re-SMA-v2
      * Spiking RMA vs non-spiking CNN: ReS-RMA-v2 - CNN-RMA
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def paired_stats(a: np.ndarray, b: np.ndarray, rng: np.random.Generator,
                 n_boot: int = 10000, n_perm: int = 20000, tost_margin: float = 5.0) -> dict:
    d = (a - b) * 100.0
    n = len(d)
    mean_d = float(np.mean(d))
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = d[idx].mean(axis=1)
    ci95 = [float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))]
    ci90 = [float(np.percentile(bmeans, 5.0)), float(np.percentile(bmeans, 95.0))]
    tost = bool(ci90[0] > -tost_margin and ci90[1] < tost_margin)
    if np.all(np.abs(d) < 1e-12):
        p_perm = 1.0
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
        pmeans = (signs * d[None, :]).mean(axis=1)
        p_perm = float((np.sum(np.abs(pmeans) >= abs(mean_d) - 1e-12) + 1) / (n_perm + 1))
    return {
        "mean_a": round(float(np.mean(a) * 100.0), 2),
        "mean_b": round(float(np.mean(b) * 100.0), 2),
        "delta": round(mean_d, 2),
        "ci95": [round(ci95[0], 2), round(ci95[1], 2)],
        "ci90": [round(ci90[0], 2), round(ci90[1], 2)],
        "tost_5pt": tost,
        "p_perm": p_perm,
        "n_units": n,
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, pvals[idx] * (m - rank)))
        adj[idx] = val
        prev = val
    return [float(x) for x in adj]


def load_csv(paths: list[Path]) -> list[dict]:
    rows = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csvs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = load_csv([ROOT / p if not Path(p).is_absolute() else Path(p) for p in args.csvs])
    rng = np.random.default_rng(20261204)

    # Group by (cond, arm, net, seed) -> mean reached
    unit_map: dict[tuple, list[float]] = defaultdict(list)
    meta_map: dict[tuple, dict] = defaultdict(lambda: defaultdict(list))
    conds_seen, arms_seen = [], []
    for r in rows:
        c, a = r["cond"], r["arm"]
        if c not in conds_seen:
            conds_seen.append(c)
        if a not in arms_seen:
            arms_seen.append(a)
        key = (c, a, int(r["net"]), int(r["seed"]))
        unit_map[key].append(float(r["reached"]))
        meta_map[(c, a)]["adapter_rate"].append(float(r["adapter_rate"]))
        meta_map[(c, a)]["snn_spikes"].append(float(r["snn_spikes_per_dec"]))
        meta_map[(c, a)]["e_mae"].append(float(r["e_mae"]))
        meta_map[(c, a)]["static_col"].append(1.0 if r["collision_kind"] == "static" else 0.0)
        meta_map[(c, a)]["dyn_col"].append(1.0 if r["collision_kind"] == "dynamic" else 0.0)
        meta_map[(c, a)]["fell"].append(float(r["fell"]))

    out = {"n_rows": len(rows), "conds": conds_seen, "arms": arms_seen,
           "vs_frozen": {}, "contrasts": {}, "meta": {}, "per_net": {}}

    for (c, a), d in meta_map.items():
        out["meta"].setdefault(c, {})[a] = {
            "adapter_rate": round(float(np.mean(d["adapter_rate"])), 5),
            "snn_spikes_per_dec": round(float(np.mean(d["snn_spikes"])), 2),
            "e_mae": round(float(np.mean(d["e_mae"])), 4),
            "static_col_pct": round(100.0 * float(np.mean(d["static_col"])), 1),
            "dyn_col_pct": round(100.0 * float(np.mean(d["dyn_col"])), 1),
            "fell_pct": round(100.0 * float(np.mean(d["fell"])), 1),
        }

    def get_paired_vec(cond: str, arm_a: str, arm_b: str):
        keys = sorted({(n, s) for (c, a, n, s) in unit_map if c == cond and a == arm_a}
                      & {(n, s) for (c, a, n, s) in unit_map if c == cond and a == arm_b})
        va = np.array([np.mean(unit_map[(cond, arm_a, n, s)]) for n, s in keys], dtype=np.float64)
        vb = np.array([np.mean(unit_map[(cond, arm_b, n, s)]) for n, s in keys], dtype=np.float64)
        return va, vb, keys

    # 1. Every arm vs Frozen per condition (Holm-corrected within condition)
    for cond in conds_seen:
        res_c = {}
        p_keys, p_vals = [], []
        for arm in arms_seen:
            if arm == "Frozen":
                continue
            va, vb, keys = get_paired_vec(cond, arm, "Frozen")
            if len(va) == 0:
                continue
            st = paired_stats(va, vb, rng)
            # Per-net deltas
            pn = {}
            for nid in (0, 1, 2):
                m = [i for i, (n, _) in enumerate(keys) if n == nid]
                if m:
                    pn[str(nid)] = round(float(np.mean(va[m] - vb[m]) * 100.0), 2)
            st["per_net_delta"] = pn
            res_c[arm] = st
            p_keys.append(arm)
            p_vals.append(st["p_perm"])
        if p_vals:
            for k, ph in zip(p_keys, holm_adjust(p_vals)):
                res_c[k]["p_holm"] = round(ph, 6)
        out["vs_frozen"][cond] = res_c

    # 2. Mechanistic head-to-head contrasts
    pairs = [
        ("INT8_vs_Float", "ReS-RMA-v2-INT8", "ReS-RMA-v2"),
        ("ReSRMAv2_vs_Shuf", "ReS-RMA-v2", "ReS-RMA-v2-Shuf"),
        ("ReSRMAv2_vs_D34", "ReS-RMA-v2", "D34-Integral"),
        ("ReSMAv2_vs_D34", "Re-SMA-v2", "D34-Integral"),
        ("ReSRMAv2_vs_ReSMAv2", "ReS-RMA-v2", "Re-SMA-v2"),
        ("ReSRMAv2_vs_CNN", "ReS-RMA-v2", "CNN-RMA"),
    ]
    for pname, aa, bb in pairs:
        out["contrasts"][pname] = {}
        ckeys, pvals = [], []
        for cond in conds_seen:
            va, vb, _ = get_paired_vec(cond, aa, bb)
            if len(va) == 0:
                continue
            st = paired_stats(va, vb, rng)
            out["contrasts"][pname][cond] = st
            ckeys.append(cond)
            pvals.append(st["p_perm"])
        if pvals:
            for c, ph in zip(ckeys, holm_adjust(pvals)):
                out["contrasts"][pname][c]["p_holm"] = round(ph, 6)

    # 3. Pooled INT8 vs Float parity across ALL 14 conditions
    va_all, vb_all = [], []
    for cond in conds_seen:
        va, vb, _ = get_paired_vec(cond, "ReS-RMA-v2-INT8", "ReS-RMA-v2")
        if len(va):
            va_all.append(va); vb_all.append(vb)
    if va_all:
        out["pooled_int8_vs_float"] = paired_stats(
            np.concatenate(va_all), np.concatenate(vb_all), rng, tost_margin=2.0
        )

    out_path = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Pretty console table
    print(f"Saved {out_path} ({len(rows)} rows)\n")
    hdr = f"{'Condition':19s} {'Frozen':>6s} " + " ".join(f"{a[:11]:>12s}" for a in arms_seen if a != "Frozen")
    print(hdr)
    print("-" * len(hdr))
    for cond in conds_seen:
        fr = next((v["mean_b"] for v in out["vs_frozen"][cond].values()), 0.0)
        line = f"{cond:19s} {fr:6.1f} "
        for arm in arms_seen:
            if arm == "Frozen":
                continue
            v = out["vs_frozen"][cond].get(arm)
            if v is None:
                line += f"{'—':>12s} "
            else:
                ph = v.get("p_holm", 1.0)
                st = "***" if ph < 0.001 else "**" if ph < 0.01 else "*" if ph < 0.05 else ("=" if v["tost_5pt"] else "")
                line += f"{v['mean_a']:5.1f}({v['delta']:+5.1f}{st:3s})"[:12].rjust(12) + " "
        print(line)
    if "pooled_int8_vs_float" in out:
        pi = out["pooled_int8_vs_float"]
        print(f"\nPOOLED INT8 vs Float ({pi['n_units']} paired units): "
              f"delta={pi['delta']:+.2f} pts 95%CI={pi['ci95']} 90%CI={pi['ci90']} TOST(+-2pt)={pi['tost_5pt']}")


if __name__ == "__main__":
    main()
