"""I11 secondary / exploratory analysis (not part of the locked PLAN's bar; written after the lock, before test data
was scored). Reuses i11_eval.cluster_sums (same masks and clusters).

1. rho of SNN / MLP against EACH heuristic separately and against the best heuristic chosen on validation for the
   same SUBSET (the primary uses the mover-ray choice for every subset; for "all" rays that is the blob tracker,
   which was tuned on mover rays only and is worse than persistence there).
2. MAE on mover rays, SNN / MLP vs the best heuristic, with cluster-bootstrap CI (hedging check, PLAN §9).
3. Primary-metric rho per condition (cluster bootstrap within condition).

  PYTHONPATH=src python scripts/i11_extra.py --split test --boot 2000
Output: archive/I11_spiking_range_forecaster/analysis/extra_<split>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from i11_eval import HEUR, SEEDS, SUBS, cluster_sums  # noqa: E402
from nmc.forecast.data import CONDS  # noqa: E402

ARCH = ROOT / "archive" / "I11_spiking_range_forecaster"


def pooled(res, N, key, stat, w, conds=slice(None)):
    """(H, S) pooled stat over clusters (weights w) and the selected conditions; stat 'SSE' -> RMSE, 'SAE' -> MAE."""
    s = np.tensordot(w, res[key][stat][:, conds].sum(1), 1)
    n = np.tensordot(w, N[:, conds].sum(1), 1)
    return np.sqrt(s / n) if stat == "SSE" else s / n


def group(res, N, g, stat, w, conds=slice(None)):
    return np.mean([pooled(res, N, f"{g}_s{s}", stat, w, conds) for s in SEEDS], 0)


def ci(a, p):
    a = np.array(a)
    return {"point": np.asarray(p).tolist(), "lo": np.percentile(a, 2.5, 0).tolist(),
            "hi": np.percentile(a, 97.5, 0).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    res, N, clusters = cluster_sums(a.split)
    nC = len(clusters)
    val = json.loads((ARCH / "analysis" / "eval_val.json").read_text())["rmse"]
    best_sub = {sub: [min(HEUR, key=lambda k: val[k][hi][si]) for hi in range(3)] for si, sub in enumerate(SUBS)}
    one = np.ones(nC)
    rng = np.random.default_rng(1)
    W = [np.bincount(rng.integers(0, nC, nC), minlength=nC).astype(float) for _ in range(a.boot)]

    def stats(w, stat="SSE", conds=slice(None)):
        h = {k: pooled(res, N, k, stat, w, conds) for k in HEUR}
        g = {k: group(res, N, k, stat, w, conds) for k in ("snn", "mlp")}
        return h, g
    out = {"best_heuristic_per_subset_from_val": best_sub}
    h0, g0 = stats(one)
    rows = {}
    for g in ("snn", "mlp"):
        for k in HEUR:
            rows[f"{g}_vs_{k}"] = [1 - g0[g] / h0[k]]
        rows[f"{g}_vs_best_per_subset"] = [1 - g0[g] / np.array([[h0[best_sub[s][hi]][hi, si] for si, s in
                                                                 enumerate(SUBS)] for hi in range(3)])]
    mh0, mg0 = stats(one, "SAE")
    bm = json.loads((ARCH / "results" / "best_heuristic.json").read_text())["best"]
    mae_rows = {g: [1 - mg0[g][:, 1] / np.array([mh0[bm[hn]][hi, 1] for hi, hn in enumerate(("0.5s", "1s", "2s"))])]
                for g in ("snn", "mlp")}
    cond_rows = {c: {g: [] for g in ("snn", "mlp")} for c in CONDS}
    cond_pt = {}
    for ci_, c in enumerate(CONDS):
        hc, gc = stats(one, "SSE", slice(ci_, ci_ + 1))
        cond_pt[c] = {g: float(1 - gc[g][1, 1] / hc[bm["1s"]][1, 1]) for g in ("snn", "mlp")}
    boots = {k: [] for k in rows}
    for w in W:
        h, g = stats(w)
        for gg in ("snn", "mlp"):
            for k in HEUR:
                boots[f"{gg}_vs_{k}"].append(1 - g[gg] / h[k])
            boots[f"{gg}_vs_best_per_subset"].append(1 - g[gg] / np.array(
                [[h[best_sub[s][hi]][hi, si] for si, s in enumerate(SUBS)] for hi in range(3)]))
        mh, mg = stats(w, "SAE")
        for gg in ("snn", "mlp"):
            mae_rows[gg].append(1 - mg[gg][:, 1] / np.array([mh[bm[hn]][hi, 1] for hi, hn in
                                                              enumerate(("0.5s", "1s", "2s"))]))
        for ci_, c in enumerate(CONDS):
            hc, gc = stats(w, "SSE", slice(ci_, ci_ + 1))
            for gg in ("snn", "mlp"):
                cond_rows[c][gg].append(1 - gc[gg][1, 1] / hc[bm["1s"]][1, 1])
    out["rho"] = {k: ci(v, rows[k][0]) for k, v in boots.items()}
    out["mae_reduction_mover_vs_best"] = {g: ci(v[1:], v[0]) for g, v in mae_rows.items()}
    out["rho_mover_1s_per_condition"] = {c: {g: ci(v, cond_pt[c][g]) for g, v in d.items()} for c, d in
                                         cond_rows.items()}
    out["mae_mover"] = {**{k: mh0[k][:, 1].tolist() for k in HEUR}, **{g: mg0[g][:, 1].tolist() for g in mg0}}
    out["note"] = "subsets order " + ",".join(SUBS) + "; horizons 0.5s,1s,2s; arrays (H, S) unless stated"
    (ARCH / "analysis" / f"extra_{a.split}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"best_sub": best_sub, "mae": out["mae_reduction_mover_vs_best"],
                      "per_cond": out["rho_mover_1s_per_condition"]}, indent=1)[:4000])


if __name__ == "__main__":
    main()
