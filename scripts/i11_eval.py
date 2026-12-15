"""I11: metrics + cluster bootstrap (PLAN §5-6) from data/i11/preds_<split>/*.npy and data/i11/feat_<split>.

  PYTHONPATH=src python scripts/i11_eval.py --split val            # best-heuristic choice (writes best_heuristic.json)
  PYTHONPATH=src python scripts/i11_eval.py --split test --boot 10000
Output: archive/I11_spiking_range_forecaster/analysis/eval_<split>.json (+ .md tables).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from nmc.forecast.data import CONDS, DATA  # noqa: E402
from nmc.forecast.range_forecast import HNAMES  # noqa: E402

ARCH = ROOT / "archive" / "I11_spiking_range_forecaster"
HEUR = ("persistence", "cv", "kalman", "blob")
SEEDS = (0, 1, 2)
SUBS = ("all", "mover", "mover_now", "mover_future", "near")


def load(split):
    d = DATA / f"feat_{split}"
    z = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ("Y", "R", "valid", "mover", "K0", "Ykind", "meta")}
    return z


def methods(split):
    p = DATA / f"preds_{split}"
    out = {k: p / f"{k}.npy" for k in HEUR if (p / f"{k}.npy").exists()}
    for k in ("snn", "mlp", "snnq"):
        for s in SEEDS:
            f = p / f"{k}_s{s}.npy"
            if f.exists():
                out[f"{k}_s{s}"] = f
    return out


def cluster_sums(split):
    """Per method: SSE, SAE, N per (cluster, cond, horizon, subset) + hazard counts on mover rays."""
    z = load(split)
    meta = np.asarray(z["meta"])
    clusters, cid = np.unique(meta[:, 1], return_inverse=True)
    cond = meta[:, 2]
    Y = np.asarray(z["Y"]); V = np.asarray(z["valid"]); M = np.asarray(z["mover"])
    K0 = np.asarray(z["K0"]); Yk = np.asarray(z["Ykind"])
    masks = {"all": np.broadcast_to(V[:, :, None], Y.shape),
             "mover": V[:, :, None] & M,
             "mover_now": V[:, :, None] & (K0[:, None, :] == 2),
             "mover_future": V[:, :, None] & (Yk == 2),
             "near": V[:, :, None] & (Y < 3.0)}
    nC, nK, nH, nS = len(clusters), len(CONDS), 3, len(SUBS)
    key = cid * nK + cond
    res = {}
    N = np.zeros((nC * nK, nH, nS))
    for si, s in enumerate(SUBS):
        for hi in range(nH):
            N[:, hi, si] = np.bincount(key, weights=masks[s][:, hi].sum(1), minlength=nC * nK)
    for name, f in methods(split).items():
        P = np.load(f)
        E = P - Y
        SSE = np.zeros((nC * nK, nH, nS)); SAE = np.zeros_like(SSE)
        for si, s in enumerate(SUBS):
            for hi in range(nH):
                m = masks[s][:, hi]
                SSE[:, hi, si] = np.bincount(key, weights=(E[:, hi] ** 2 * m).sum(1), minlength=nC * nK)
                SAE[:, hi, si] = np.bincount(key, weights=(np.abs(E[:, hi]) * m).sum(1), minlength=nC * nK)
        # hazard detection on mover rays: TP, FP, FN for thresholds 1 m and 2 m
        HZ = np.zeros((nC * nK, nH, 2, 3))
        for hi in range(nH):
            m = masks["mover"][:, hi]
            for ti, thr in enumerate((1.0, 2.0)):
                pt, yt = P[:, hi] < thr, Y[:, hi] < thr
                for j, arr in enumerate((pt & yt, pt & ~yt, ~pt & yt)):
                    HZ[:, hi, ti, j] = np.bincount(key, weights=(arr & m).sum(1), minlength=nC * nK)
        res[name] = {"SSE": SSE.reshape(nC, nK, nH, nS), "SAE": SAE.reshape(nC, nK, nH, nS),
                     "HZ": HZ.reshape(nC, nK, nH, 2, 3)}
        del P, E
    return res, N.reshape(nC, nK, nH, nS), clusters


def rmse(r, N, w=None):
    """RMSE pooled over clusters (weights w = bootstrap counts) and conditions -> (H, S)."""
    w = np.ones(r["SSE"].shape[0]) if w is None else w
    sse = np.tensordot(w, r["SSE"].sum(1), 1)
    n = np.tensordot(w, N.sum(1), 1)
    return np.sqrt(sse / n)


def group_rmse(res, N, prefix, w=None):
    return np.mean([rmse(res[f"{prefix}_s{s}"], N, w) for s in SEEDS if f"{prefix}_s{s}" in res], axis=0)


def summary(res, N, w=None):
    out = {k: rmse(v, N, w) for k, v in res.items() if k in HEUR}
    for g in ("snn", "mlp", "snnq"):
        if any(k.startswith(g + "_s") for k in res):
            out[g] = group_rmse(res, N, g, w)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--boot", type=int, default=0)
    a = ap.parse_args()
    res, N, clusters = cluster_sums(a.split)
    S = summary(res, N)
    out = {"split": a.split, "n_clusters": len(clusters), "subsets": SUBS, "horizons": HNAMES,
           "counts": N.sum((0, 1)).tolist(), "rmse": {k: v.tolist() for k, v in S.items()}}
    # per-seed and per-condition
    out["rmse_per_seed"] = {k: rmse(v, N).tolist() for k, v in res.items()}
    pc = {}
    for ci, c in enumerate(CONDS):
        Nc = N[:, ci:ci + 1]
        pc[c] = {}
        for k, v in res.items():
            vc = {kk: vv[:, ci:ci + 1] for kk, vv in v.items()}
            pc[c][k] = rmse(vc, Nc)[:, 1].tolist()         # mover subset, per horizon
    out["mover_rmse_per_condition"] = pc
    out["mae_mover"] = {k: (np.tensordot(np.ones(len(clusters)), v["SAE"].sum(1), 1)[:, 1]
                            / N.sum((0, 1))[:, 1]).tolist() for k, v in res.items()}
    hz = {}
    for k, v in res.items():
        t = v["HZ"].sum((0, 1))                   # (H, 2, 3)
        tp, fp, fn = t[..., 0], t[..., 1], t[..., 2]
        prec = tp / np.maximum(tp + fp, 1); rec = tp / np.maximum(tp + fn, 1)
        hz[k] = {"precision": prec.tolist(), "recall": rec.tolist(),
                 "f1": (2 * prec * rec / np.maximum(prec + rec, 1e-9)).tolist()}
    out["hazard_mover_rays_thr_1m_2m"] = hz
    # best heuristic per horizon (validation decides; on test it is read from best_heuristic.json)
    bh_path = ARCH / "results" / "best_heuristic.json"
    if a.split == "val":
        best = {hn: min(HEUR, key=lambda k: S[k][hi, 1]) for hi, hn in enumerate(HNAMES) if all(k in S for k in HEUR)}
        bh_path.write_text(json.dumps({"rule": "lowest validation mover-ray RMSE per horizon (PLAN 4.5)",
                                       "best": best, "val_mover_rmse": {k: S[k][:, 1].tolist() for k in HEUR}},
                                      indent=1))
        out["best_heuristic"] = best
    else:
        best = json.loads(bh_path.read_text())["best"]
        out["best_heuristic"] = best
    if a.boot:
        rng = np.random.default_rng(0)
        nC = len(clusters)
        rho = {g: [] for g in ("snn", "mlp", "snnq")}
        rho_all = {g: [] for g in ("snn", "mlp")}
        d_sm = []
        rho_each = {f"snn_s{s}": [] for s in SEEDS}
        boot_rmse = {k: [] for k in list(S)}
        for b in range(a.boot):
            w = np.bincount(rng.integers(0, nC, nC), minlength=nC).astype(float)
            Sb = summary(res, N, w)
            for k in Sb:
                boot_rmse[k].append(Sb[k])
            rb = np.array([[Sb[best[hn]][hi, si] for si in range(len(SUBS))] for hi, hn in enumerate(HNAMES)])
            for g in rho:
                if g in Sb:
                    rho[g].append(1 - Sb[g] / rb)
            for s in SEEDS:
                if f"snn_s{s}" in res:
                    rho_each[f"snn_s{s}"].append(1 - rmse(res[f"snn_s{s}"], N, w) / rb)
            if "snn" in Sb and "mlp" in Sb:
                d_sm.append(Sb["snn"] / Sb["mlp"] - 1)
        rb0 = np.array([[S[best[hn]][hi, si] for si in range(len(SUBS))] for hi, hn in enumerate(HNAMES)])

        def ci(arr, point):
            arr = np.array(arr)
            return {"point": np.asarray(point).tolist(), "lo": np.percentile(arr, 2.5, 0).tolist(),
                    "hi": np.percentile(arr, 97.5, 0).tolist()}
        out["boot"] = {"n": a.boot,
                       "rho_vs_best_heuristic": {g: ci(v, 1 - S[g] / rb0) for g, v in rho.items() if v},
                       "rho_per_seed": {k: ci(v, 1 - rmse(res[k], N) / rb0) for k, v in rho_each.items() if v},
                       "snn_over_mlp_minus_1": ci(d_sm, S["snn"] / S["mlp"] - 1) if d_sm else None,
                       "rmse_ci": {k: ci(v, S[k]) for k, v in boot_rmse.items()}}
        r = out["boot"]["rho_vs_best_heuristic"].get("snn")
        if r:
            p, lo = r["point"][1][1], r["lo"][1][1]
            verdict = ("PASS" if p >= 0.15 and lo > 0 else "better but below the bar" if lo > 0
                       else "worse" if r["hi"][1][1] < 0 else "no difference")
            out["H1"] = {"rho": p, "ci": [lo, r["hi"][1][1]], "verdict": verdict}
    (ARCH / "analysis").mkdir(parents=True, exist_ok=True)
    (ARCH / "analysis" / f"eval_{a.split}.json").write_text(json.dumps(out, indent=1))
    lines = [f"# I11 eval ({a.split}), RMSE m (all / mover) per horizon\n", "| method | " +
             " | ".join(f"{h} all | {h} mover" for h in HNAMES) + " |", "|---|" + "---|" * 6]
    for k, v in S.items():
        lines.append(f"| {k} | " + " | ".join(f"{v[hi, 0]:.3f} | {v[hi, 1]:.3f}" for hi in range(3)) + " |")
    (ARCH / "analysis" / f"eval_{a.split}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("best heuristic", best)
    if "H1" in out:
        print("H1", out["H1"])


if __name__ == "__main__":
    main()
