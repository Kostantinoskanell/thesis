"""Paired statistical analysis for L-RTMA Locomotion & Full-Stack Navigation Suite."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def paired_stats(a: np.ndarray, b: np.ndarray, rng: np.random.Generator,
                 scale: float = 100.0, n_boot: int = 10000, n_perm: int = 20000,
                 tost_margin: float = 5.0) -> dict:
    d = (a - b) * scale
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
        "mean_a": round(float(np.mean(a) * scale), 2),
        "mean_b": round(float(np.mean(b) * scale), 2),
        "delta": round(mean_d, 2),
        "ci95": [round(ci95[0], 2), round(ci95[1], 2)],
        "ci90": [round(ci90[0], 2), round(ci90[1], 2)],
        "tost": tost,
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


def analyze_loco(csv_path: Path, rng: np.random.Generator) -> dict:
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    conds, arms = [], []
    by_unit = {}
    meta = defaultdict(lambda: defaultdict(list))
    for r in rows:
        c, a = r["cond"], r["arm"]
        if c not in conds:
            conds.append(c)
        if a not in arms:
            arms.append(a)
        k = (c, a, int(r["walker_seed"]), r["cmd_tag"], int(r["ep_seed"]))
        by_unit[k] = r
        meta[(c, a)]["task_fail"].append(float(r["task_fail"]))
        meta[(c, a)]["fell"].append(float(r["fell"]))
        meta[(c, a)]["adapter_rate"].append(float(r["adapter_rate"]))
        meta[(c, a)]["e_mae"].append(float(r["e_mae"]))
        if int(r["steps"]) > 100 and float(r["xy_err"]) < 5.0:
            meta[(c, a)]["xy_err"].append(float(r["xy_err"]))
            meta[(c, a)]["wz_err"].append(float(r["wz_err"]))
            if r["cmd_tag"] in ("fwd0.3", "fwd0.6", "fwd1.0", "fwd0.8"):
                meta[(c, a)]["fwd_drift"].append(abs(float(r["wz_signed"])))

    out = {"n_rows": len(rows), "conds": conds, "arms": arms,
           "task_fail_vs_frozen": {}, "fell_vs_frozen": {}, "contrasts": {}, "meta": {}}
    for (c, a), d in meta.items():
        out["meta"].setdefault(c, {})[a] = {
            "task_fail_pct": round(100.0 * float(np.mean(d["task_fail"])), 2),
            "fell_pct": round(100.0 * float(np.mean(d["fell"])), 2),
            "xy_err": round(float(np.mean(d["xy_err"])) if d["xy_err"] else 9.99, 4),
            "wz_err": round(float(np.mean(d["wz_err"])) if d["wz_err"] else 9.99, 4),
            "fwd_drift": round(float(np.mean(d["fwd_drift"])) if d["fwd_drift"] else 9.99, 4),
            "e_mae": round(float(np.mean(d["e_mae"])), 4),
            "adapter_rate": round(float(np.mean(d["adapter_rate"])), 5),
        }

    def get_pair(cond, aa, bb, field="task_fail"):
        ka = {(ws, tag, es) for (c, a, ws, tag, es) in by_unit if c == cond and a == aa}
        kb = {(ws, tag, es) for (c, a, ws, tag, es) in by_unit if c == cond and a == bb}
        keys = sorted(ka & kb)
        va = np.array([float(by_unit[(cond, aa, *k)][field]) for k in keys], dtype=np.float64)
        vb = np.array([float(by_unit[(cond, bb, *k)][field]) for k in keys], dtype=np.float64)
        return va, vb

    for field, bucket in (("task_fail", "task_fail_vs_frozen"), ("fell", "fell_vs_frozen")):
        for c in conds:
            res_c, pks, pvs = {}, [], []
            for a in arms:
                if a == "Frozen":
                    continue
                va, vb = get_pair(c, a, "Frozen", field)
                if len(va) == 0:
                    continue
                st = paired_stats(va, vb, rng, scale=100.0, tost_margin=5.0)
                res_c[a] = st
                pks.append(a); pvs.append(st["p_perm"])
            for k, ph in zip(pks, holm_adjust(pvs)):
                res_c[k]["p_holm"] = round(ph, 6)
            out[bucket][c] = res_c

    for cname, aa, bb in [
        ("INT8_vs_Float", "L-ReS-RMA-INT8", "L-ReS-RMA"),
        ("ReSRMA_vs_Shuf", "L-ReS-RMA", "L-ReS-RMA-Shuf"),
        ("ReSRMA_vs_Raw", "L-ReS-RMA", "L-Raw-S-RMA"),
        ("ReSRMA_vs_RSTDP", "L-ReS-RMA", "L-RSTDP"),
        ("ReSMA_vs_RSTDP", "L-Re-SMA", "L-RSTDP"),
        ("ReSRMA_vs_CNN", "L-ReS-RMA", "L-CNN-RMA"),
    ]:
        out["contrasts"][cname] = {}
        cks, pvs = [], []
        for c in conds:
            va, vb = get_pair(c, aa, bb, "task_fail")
            if len(va) == 0:
                continue
            st = paired_stats(va, vb, rng, scale=100.0, tost_margin=5.0)
            out["contrasts"][cname][c] = st
            cks.append(c); pvs.append(st["p_perm"])
        if pvs:
            for c, ph in zip(cks, holm_adjust(pvs)):
                out["contrasts"][cname][c]["p_holm"] = round(ph, 6)

    # Pooled INT8 vs Float parity across all 10 conditions (960 paired episodes!)
    va_all, vb_all = [], []
    for c in conds:
        va, vb = get_pair(c, "L-ReS-RMA-INT8", "L-ReS-RMA", "task_fail")
        if len(va):
            va_all.append(va); vb_all.append(vb)
    if va_all:
        out["pooled_int8_vs_float"] = paired_stats(
            np.concatenate(va_all), np.concatenate(vb_all), rng, scale=100.0, tost_margin=2.0
        )
    return out


def analyze_fullstack(csv_path: Path, rng: np.random.Generator) -> dict:
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    conds, arms = [], []
    unit_map = defaultdict(list)
    fell_map = defaultdict(list)
    for r in rows:
        c, a = r["cond"], r["arm"]
        if c not in conds:
            conds.append(c)
        if a not in arms:
            arms.append(a)
        k = (c, a, int(r["net"]), int(r["seed"]))
        unit_map[k].append(float(r["reached"]))
        fell_map[k].append(float(r["fell"]))

    out = {"n_rows": len(rows), "conds": conds, "arms": arms, "reached_vs_frozen": {}, "fell_vs_frozen": {}}
    for c in conds:
        res_r, res_f, pks, pvs_r, pvs_f = {}, {}, [], [], []
        for a in arms:
            if a == "Frozen":
                continue
            ka = {(n, s) for (cc, aa, n, s) in unit_map if cc == c and aa == a}
            kb = {(n, s) for (cc, aa, n, s) in unit_map if cc == c and aa == "Frozen"}
            keys = sorted(ka & kb)
            if not keys:
                continue
            vr_a = np.array([np.mean(unit_map[(c, a, *k)]) for k in keys])
            vr_b = np.array([np.mean(unit_map[(c, "Frozen", *k)]) for k in keys])
            vf_a = np.array([np.mean(fell_map[(c, a, *k)]) for k in keys])
            vf_b = np.array([np.mean(fell_map[(c, "Frozen", *k)]) for k in keys])
            sr = paired_stats(vr_a, vr_b, rng)
            sf = paired_stats(vf_a, vf_b, rng)
            res_r[a] = sr; res_f[a] = sf
            pks.append(a); pvs_r.append(sr["p_perm"]); pvs_f.append(sf["p_perm"])
        for k, pr, pf in zip(pks, holm_adjust(pvs_r), holm_adjust(pvs_f)):
            res_r[k]["p_holm"] = round(pr, 6)
            res_f[k]["p_holm"] = round(pf, 6)
        out["reached_vs_frozen"][c] = res_r
        out["fell_vs_frozen"][c] = res_f
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loco-csv", required=True)
    ap.add_argument("--fullstack-csv", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(20261205)
    res = {"loco": analyze_loco(ROOT / args.loco_csv, rng)}
    if args.fullstack_csv and (ROOT / args.fullstack_csv).exists():
        res["fullstack"] = analyze_fullstack(ROOT / args.fullstack_csv, rng)

    out_p = ROOT / args.out
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # Console summary
    lo = res["loco"]
    print(f"Saved {out_p} (loco={lo['n_rows']} rows)\n")
    print("=== LOCOMOTION TASK FAILURE % (lower is better; Delta vs Frozen) ===")
    for c in lo["conds"]:
        fr = lo["meta"][c]["Frozen"]["task_fail_pct"]
        parts = []
        for a in lo["arms"]:
            if a == "Frozen":
                continue
            v = lo["task_fail_vs_frozen"][c][a]
            ph = v["p_holm"]
            st = "***" if ph < 0.001 else "**" if ph < 0.01 else "*" if ph < 0.05 else ("=" if v["tost"] else "")
            parts.append(f"{a}={v['mean_a']:4.1f}({v['delta']:+5.1f}{st})")
        print(f"  {c:18s} FR={fr:4.1f} | " + " | ".join(parts))
    sh = [c for c in lo["conds"] if c != "none"]
    print("\nMean Delta Task Failure across 9 shifts (negative = better):")
    for a in lo["arms"]:
        if a == "Frozen":
            continue
        md = np.mean([lo["task_fail_vs_frozen"][c][a]["delta"] for c in sh])
        mf = np.mean([lo["fell_vs_frozen"][c][a]["delta"] for c in sh])
        print(f"  {a:16s}: fail {md:+6.2f} pts | fell {mf:+6.2f} pts")
    if "pooled_int8_vs_float" in lo:
        pi = lo["pooled_int8_vs_float"]
        print(f"\nPOOLED LOCO INT8 vs Float ({pi['n_units']} paired eps): "
              f"delta={pi['delta']:+.2f} pts 95%CI={pi['ci95']} 90%CI={pi['ci90']} TOST(+-2pt)={pi['tost']}")
    if "fullstack" in res:
        fs = res["fullstack"]
        print("\n=== FULL-STACK NAVIGATION (SNN v2 + L-RTMA Walker): Reached % / Fell % ===")
        for c in fs["conds"]:
            fr_r = next(iter(fs["reached_vs_frozen"][c].values()))["mean_b"]
            fr_f = next(iter(fs["fell_vs_frozen"][c].values()))["mean_b"]
            parts = []
            for a in fs["arms"]:
                if a == "Frozen":
                    continue
                vr = fs["reached_vs_frozen"][c][a]
                vf = fs["fell_vs_frozen"][c][a]
                st = "***" if vr["p_holm"] < 0.001 else "**" if vr["p_holm"] < 0.01 else "*" if vr["p_holm"] < 0.05 else ""
                parts.append(f"{a}={vr['mean_a']:4.1f}({vr['delta']:+5.1f}{st},f={vf['mean_a']:.1f}%)")
            print(f"  {c:18s} FR={fr_r:4.1f}(f={fr_f:.1f}%) | " + " | ".join(parts))


if __name__ == "__main__":
    main()
