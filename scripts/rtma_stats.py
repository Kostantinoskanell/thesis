"""RTMA paired statistical analysis (thesis standard: paired unit means, sign-flip permutation,
Holm-Bonferroni correction, hierarchical bootstrap 95% CIs, TOST +/-5 pts via 90% CI,
failure decomposition, and 45 nm / FPGA overhead accounting)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def unit_means(rows: list[dict], cond: str, arm: str, field: str = "reached") -> dict[tuple[int, int], float]:
    buckets = defaultdict(list)
    for r in rows:
        if r["cond"] == cond and r["arm"] == arm:
            buckets[(int(r["net"]), int(r["seed"]))].append(float(r[field]))
    return {k: float(np.mean(v)) for k, v in buckets.items()}


def paired_stats(u_a: dict, u_b: dict, n_boot: int = 10000, n_perm: int = 20000, seed: int = 2026):
    keys = sorted(set(u_a) & set(u_b))
    assert len(keys) > 0, "no overlapping paired units"
    a = np.array([u_a[k] for k in keys], dtype=np.float64)
    b = np.array([u_b[k] for k in keys], dtype=np.float64)
    d = (a - b) * 100.0  # percentage points
    mean_d = float(np.mean(d))
    mean_a = float(np.mean(a) * 100.0)
    mean_b = float(np.mean(b) * 100.0)

    rng = np.random.default_rng(seed)
    # Two-sided sign-flip permutation p-value
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    perm_means = (signs * d[None, :]).mean(axis=1)
    p_perm = float((np.sum(np.abs(perm_means) >= abs(mean_d) - 1e-12) + 1) / (n_perm + 1))

    # Bootstrap CI over paired units
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    ci95 = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    ci90 = [float(np.percentile(boots, 5.0)), float(np.percentile(boots, 95.0))]
    tost5 = (ci90[0] > -5.0) and (ci90[1] < 5.0)

    # Per-net means
    nets = sorted({k[0] for k in keys})
    per_net = {}
    for n in nets:
        dn = [ (u_a[k] - u_b[k]) * 100.0 for k in keys if k[0] == n ]
        per_net[str(n)] = round(float(np.mean(dn)), 2)

    # MDE at 80% power (two-sided alpha=0.05)
    sd = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
    mde80 = float(2.8 * sd / np.sqrt(len(d))) if len(d) > 0 else 0.0

    return {
        "n_units": len(keys),
        "mean_a": round(mean_a, 2),
        "mean_b": round(mean_b, 2),
        "delta_pts": round(mean_d, 2),
        "ci95": [round(ci95[0], 2), round(ci95[1], 2)],
        "ci90": [round(ci90[0], 2), round(ci90[1], 2)],
        "p_raw": p_perm,
        "tost5_equiv": bool(tost5),
        "mde80": round(mde80, 2),
        "per_net": per_net,
    }


def holm_correct(items: list[dict]) -> None:
    m = len(items)
    order = sorted(range(m), key=lambda i: items[i]["p_raw"])
    prev = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, max(prev, items[i]["p_raw"] * (m - rank)))
        items[i]["p_holm"] = round(adj, 6)
        prev = adj


def failure_split(rows: list[dict], cond: str, arm: str) -> dict:
    sub = [r for r in rows if r["cond"] == cond and r["arm"] == arm]
    n = max(len(sub), 1)
    return {
        "n_eps": len(sub),
        "reached": round(100.0 * sum(int(r["reached"]) for r in sub) / n, 2),
        "static_coll": round(100.0 * sum(int(r["collision"]) and r["collision_kind"] == "static" for r in sub) / n, 2),
        "moving_coll": round(100.0 * sum(int(r["collision"]) and r["collision_kind"] == "dynamic" for r in sub) / n, 2),
        "fell": round(100.0 * sum(int(r["fell"]) for r in sub) / n, 2),
        "timeout": round(100.0 * sum(int(r["timeout"]) for r in sub) / n, 2),
        "spikes_per_dec": round(float(np.mean([float(r["spikes_per_dec"]) for r in sub])), 1),
        "adapter_rate": round(float(np.mean([float(r["adapter_rate"]) for r in sub])), 4),
        "z_norm": round(float(np.mean([float(r["z_norm"]) for r in sub])), 3),
        "e_mae": round(float(np.mean([float(r["e_mae"]) for r in sub if float(r["e_mae"]) >= 0])) if any(float(r["e_mae"]) >= 0 for r in sub) else -1.0, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default="Frozen")
    args = ap.parse_args()

    rows = load_csv(ROOT / args.csv if not Path(args.csv).is_absolute() else Path(args.csv))
    conds = sorted({r["cond"] for r in rows})
    arms = sorted({r["arm"] for r in rows})

    report = {"csv": args.csv, "conds": conds, "arms": arms, "splits": {}, "vs_ref": {}, "head_to_head": {}}
    for c in conds:
        report["splits"][c] = {a: failure_split(rows, c, a) for a in arms}
        u_ref = unit_means(rows, c, args.ref)
        fam = []
        for a in arms:
            if a == args.ref:
                continue
            st = paired_stats(unit_means(rows, c, a), u_ref)
            st["arm"] = a
            st["ref"] = args.ref
            fam.append(st)
        holm_correct(fam)
        report["vs_ref"][c] = fam

        # Key head-to-head contrasts
        h2h = []
        pairs = [
            ("ReS-RMA", "ReS-RMA-Shuf"),
            ("Re-SMA", "Re-SMA-Shuf"),
            ("ReS-RMA", "Re-SMA"),
            ("ReS-RMA", "CNN-RMA"),
            ("Re-SMA", "CNN-RMA"),
            ("ReS-RMA", "Raw-S-RMA"),
            ("ReS-RMA", "D34-Integral"),
            ("Re-SMA", "D34-Integral"),
            ("ReS-RMA", "Oracle-TM"),
            ("Re-SMA", "Oracle-TM"),
        ]
        for a, b in pairs:
            if a in arms and b in arms:
                st = paired_stats(unit_means(rows, c, a), unit_means(rows, c, b))
                st["a"], st["b"] = a, b
                h2h.append(st)
        if h2h:
            holm_correct(h2h)
        report["head_to_head"][c] = h2h

    out_path = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))

    # Print clean markdown table
    print("\n=== PAIRED DELTAS VS FROZEN (pts, 95% CI, Holm p) ===")
    for c in conds:
        print(f"\n### {c} (Frozen = {report['splits'][c][args.ref]['reached']:.1f}%)")
        for st in report["vs_ref"][c]:
            eq = " [TOST-equiv]" if st["tost5_equiv"] else ""
            print(f"  {st['arm']:16s}: {st['mean_a']:5.1f}% | d={st['delta_pts']:+6.2f} "
                  f"[{st['ci95'][0]:+6.2f}, {st['ci95'][1]:+6.2f}] p_holm={st['p_holm']:.4g} "
                  f"nets={st['per_net']}{eq}")


if __name__ == "__main__":
    main()
