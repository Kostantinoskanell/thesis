"""I11: tune the hand-made forecasters on TRAINING episodes (PLAN §4). Objective per horizon = RMSE on mover-bearing
rays (the primary metric), so each heuristic gets its own best setting per horizon.

  (b) cv    : grid over warp {point, loom} x lag x jump x neighbour-agreement x gain x hcap
  (c) kalman: grid over q x rm x gate x pv0 (filter) x gain x hcap x base {posterior, measured} (rollout)
  (d) blob  : two passes of coordinate descent from a hand-set start over seg, max_rays, gate, q, rm, vmin, rad,
              off, gain, hcap
Tuning set: train unit seeds 67000-67007 (all 4 conditions, 3 nets, 10 eps = 960 episodes); blob: 67000-67003.

  PYTHONPATH=src python scripts/i11_tune.py --which cv,kalman,blob --workers 5
Output: archive/I11_spiking_range_forecaster/results/tune_<which>.json (full table + chosen per horizon).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from nmc.forecast import range_forecast as F  # noqa: E402
from nmc.forecast.data import load_episodes  # noqa: E402

ARCH = ROOT / "archive" / "I11_spiking_range_forecaster"
TUNE_SEEDS = list(range(67000, 67008))
BLOB_SEEDS = list(range(67000, 67004))   # blob tracker is ~10x slower: half the tuning set (480 episodes)
HS = [h * F.DT for h in F.HORIZONS]

CV_GRID = {"warp": ["point", "loom"], "lag": [1, 2, 3, 4, 6, 8, 12, 16], "jump": [0.15, 0.3, 0.6, 1.2],
           "nb": [0, 1], "gain": [0.25, 0.5, 0.75, 1.0], "hcap": [0.25, 0.5, 1.0, 2.0]}
KF_FILTER = {"q": [0.1, 1.0, 10.0], "rm": [1e-4, 1e-3, 1e-2], "gate": [0.2, 0.4, 0.8], "pv0": [0.04, 0.25]}
KF_ROLL = {"gain": [0.25, 0.5, 0.75, 1.0], "hcap": [0.5, 1.0, 2.0], "use_post": [0, 1]}
BLOB_START = {"seg": 0.5, "max_rays": 3, "gate": 0.6, "q": 1.0, "rm": 1e-3, "vmin": 0.15, "rad": 0.4,
              "off": 0.25, "gain": 1.0, "hcap": 2.0}
BLOB_AXES = {"seg": [0.3, 0.5, 0.8], "max_rays": [2, 3, 4], "gate": [0.4, 0.6, 1.0], "q": [0.3, 1.0, 3.0],
             "rm": [1e-4, 1e-3, 1e-2], "vmin": [0.1, 0.15, 0.25, 0.4], "rad": [0.3, 0.4, 0.5],
             "off": [0.1, 0.25, 0.4], "gain": [0.5, 0.75, 1.0], "hcap": [0.5, 1.0, 2.0]}

_EPS = None


def _load():
    global _EPS
    if _EPS is None:
        eps = load_episodes("train", seeds=TUNE_SEEDS)
        for d in eps:
            d["Rf"] = d["R"].astype(np.float64)
            d["odo"] = F.odometry(d["v"].astype(np.float64), d["w"].astype(np.float64))
            for k in ("pose", "Yidx", "spawn", "scan_err"):
                d.pop(k, None)
        _EPS = eps
    return _EPS


def score(preds_by_ep, eps, hi):
    """(mover RMSE, all RMSE) at horizon index hi; preds_by_ep: list of (T, 32) forecasts."""
    se_m = n_m = se_a = n_a = 0.0
    for p, d in zip(preds_by_ep, eps):
        v = d["valid"][:, hi][:, None]
        e = (p - d["Y"][:, hi]) ** 2
        m = v & d["mover"][:, hi]
        se_m += e[m].sum(); n_m += m.sum()
        va = np.broadcast_to(v, e.shape)
        se_a += e[va].sum(); n_a += va.sum()
    return float(np.sqrt(se_m / n_m)), float(np.sqrt(se_a / n_a))


def tune_cv():
    eps = _load()
    rows = []
    Rc = np.concatenate([d["Rf"] for d in eps])
    Yc = np.concatenate([d["Y"] for d in eps])
    Vc = np.concatenate([d["valid"] for d in eps])
    Mc = np.concatenate([d["mover"] for d in eps])
    for warp, lag in itertools.product(CV_GRID["warp"], CV_GRID["lag"]):
        Rw = np.concatenate([F.warp_lag(d["Rf"], *d["odo"], lag) if warp == "point"
                             else F.warp_loom(d["Rf"], d["v"], d["w"], lag) for d in eps])
        seen = set()
        for jump, nb, gain, hcap in itertools.product(CV_GRID["jump"], CV_GRID["nb"], CV_GRID["gain"],
                                                      CV_GRID["hcap"]):
            for hi, h in enumerate(HS):
                key = (jump, nb, gain, round(min(h, hcap), 4), hi)
                if key in seen:
                    continue                    # hcap >= h are all identical
                seen.add(key)
                p = F.cv_forecast(Rc, Rw, lag, h, gain, jump, nb, hcap)
                e = (p - Yc[:, hi]) ** 2
                va = np.broadcast_to(Vc[:, hi][:, None], e.shape)
                m = va & Mc[:, hi]
                sm, sa = float(np.sqrt(e[m].mean())), float(np.sqrt(e[va].mean()))
                rows.append({"warp": warp, "lag": lag, "jump": jump, "nb": nb, "gain": gain, "hcap": hcap,
                             "h": hi, "mover": sm, "all": sa})
        print("cv", warp, lag, time.strftime("%H:%M:%S"), flush=True)
    return rows


def _kf_job(cfg):
    eps = _load()
    st = [F.kalman_state(d["Rf"], *d["odo"], cfg["q"], cfg["rm"], cfg["gate"], cfg["pv0"]) for d in eps]
    rows = []
    for gain, hcap, up in itertools.product(KF_ROLL["gain"], KF_ROLL["hcap"], KF_ROLL["use_post"]):
        for hi, h in enumerate(HS):
            preds = [F.kalman_rollout(d["Rf"], kr, krd, h, gain, hcap, up) for d, (kr, krd) in zip(eps, st)]
            sm, sa = score(preds, eps, hi)
            rows.append({**cfg, "gain": gain, "hcap": hcap, "use_post": up, "h": hi, "mover": sm, "all": sa})
    return rows


def _blob_job(cfg):
    eps = [d for d in _load() if d["seed"] in BLOB_SEEDS]
    preds = [F.blob_forecast(d["Rf"], *d["odo"], HS, **cfg) for d in eps]
    return [{**cfg, "h": hi, **dict(zip(("mover", "all"), score([p[:, hi] for p in preds], eps, hi)))}
            for hi in range(len(HS))]


def best_per_h(rows, keys):
    out = {}
    for hi in range(len(HS)):
        r = min((x for x in rows if x["h"] == hi), key=lambda x: x["mover"])
        out[F.HNAMES[hi]] = {"params": {k: r[k] for k in keys}, "mover_rmse": r["mover"], "all_rmse": r["all"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="cv,kalman,blob")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    res_dir = ARCH / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    W = min(a.workers, 5)
    for which in a.which.split(","):
        t0 = time.time()
        if which == "persistence":
            eps = _load()
            rows = [{"h": hi, **dict(zip(("mover", "all"), score([d["Rf"] for d in eps], eps, hi)))}
                    for hi in range(len(HS))]
            chosen = {F.HNAMES[r["h"]]: {"params": {}, "mover_rmse": r["mover"], "all_rmse": r["all"]} for r in rows}
        elif which == "cv":
            rows = tune_cv()
            chosen = best_per_h(rows, list(CV_GRID))
        elif which == "kalman":
            cfgs = [dict(zip(KF_FILTER, v)) for v in itertools.product(*KF_FILTER.values())]
            rows = []
            with concurrent.futures.ProcessPoolExecutor(W) as ex:
                for i, r in enumerate(ex.map(_kf_job, cfgs)):
                    rows += r
                    print("kalman", i + 1, len(cfgs), time.strftime("%H:%M:%S"), flush=True)
            chosen = best_per_h(rows, list(KF_FILTER) + list(KF_ROLL))
        elif which == "blob":
            rows = []
            chosen = {}
            with concurrent.futures.ProcessPoolExecutor(W) as ex:
                for hi in range(len(HS)):
                    cur = dict(BLOB_START)
                    for _pass in range(2):
                        for ax, vals in BLOB_AXES.items():
                            cfgs = [{**cur, ax: v} for v in vals]
                            res = list(ex.map(_blob_job, cfgs))
                            for r in res:
                                rows += r
                            sc = [r[hi]["mover"] for r in res]
                            cur = cfgs[int(np.argmin(sc))]
                            print("blob", F.HNAMES[hi], _pass, ax, cur[ax], round(min(sc), 4),
                                  time.strftime("%H:%M:%S"), flush=True)
                    r = min((x for x in rows if x["h"] == hi and all(x[k] == cur[k] for k in cur)),
                            key=lambda x: x["mover"])
                    chosen[F.HNAMES[hi]] = {"params": cur, "mover_rmse": r["mover"], "all_rmse": r["all"]}
        else:
            raise SystemExit(which)
        (res_dir / f"tune_{which}.json").write_text(json.dumps(
            {"tune_seeds": TUNE_SEEDS, "objective": "train mover-ray RMSE per horizon", "chosen": chosen,
             "n_rows": len(rows), "rows": rows, "minutes": round((time.time() - t0) / 60, 1)}, indent=0))
        print(which, json.dumps(chosen), flush=True)


if __name__ == "__main__":
    main()
