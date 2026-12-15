"""I11: forecasts of every method on a split, saved frame-aligned with data/i11/feat_<split> (same episode order).

  heuristics: persistence, cv, kalman, blob with the per-horizon parameters chosen in results/tune_<h>.json
  learned   : data/i11/models/{snn,mlp}_s{0,1,2}.pt (+ snn int8 fake-quant "snnq_s*"); spike counts recorded

  PYTHONPATH=src python scripts/i11_predict.py --split val --what heur --workers 5
  PYTHONPATH=src python scripts/i11_predict.py --split test --what all --workers 5
Output: data/i11/preds_<split>/<method>.npy (F, 3, 32) float32, + spikes_<model>.json (per-layer rates).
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from nmc.forecast import range_forecast as F  # noqa: E402
from nmc.forecast.data import DATA, unit_files  # noqa: E402

ARCH = ROOT / "archive" / "I11_spiking_range_forecaster"
HEUR = ("persistence", "cv", "kalman", "blob")
HS = [h * F.DT for h in F.HORIZONS]


def chosen(name):
    return json.loads((ARCH / "results" / f"tune_{name}.json").read_text())["chosen"]


def heur_unit(fpath):
    """All heuristic forecasts for the episodes of one unit file (episode order as in load_episodes)."""
    z = np.load(fpath)
    ch = {k: chosen(k) for k in ("cv", "kalman", "blob")}
    out = {k: [] for k in HEUR}
    for row in z["eps"]:
        sel = z["ep"] == int(row[0])
        R = z["R"][sel].astype(np.float64)
        v, w = z["v"][sel].astype(np.float64), z["w"][sel].astype(np.float64)
        odo = F.odometry(v, w)
        T = len(R)
        out["persistence"].append(np.repeat(R[:, None], 3, 1))
        p = np.empty((T, 3, F.N))
        for hi, hn in enumerate(F.HNAMES):
            c = ch["cv"][hn]["params"]
            Rw = F.warp_lag(R, *odo, c["lag"]) if c["warp"] == "point" else F.warp_loom(R, v, w, c["lag"])
            p[:, hi] = F.cv_forecast(R, Rw, c["lag"], HS[hi], c["gain"], c["jump"], c["nb"], c["hcap"])
        out["cv"].append(p)
        p = np.empty((T, 3, F.N))
        for hi, hn in enumerate(F.HNAMES):
            c = ch["kalman"][hn]["params"]
            kr, krd = F.kalman_state(R, *odo, c["q"], c["rm"], c["gate"], c["pv0"])
            p[:, hi] = F.kalman_rollout(R, kr, krd, HS[hi], c["gain"], c["hcap"], c["use_post"])
        out["kalman"].append(p)
        p = np.empty((T, 3, F.N))
        for hi, hn in enumerate(F.HNAMES):
            c = ch["blob"][hn]["params"]
            p[:, hi] = F.blob_forecast(R, *odo, HS, **c)[:, hi]
        out["blob"].append(p)
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}


def quantize_int8(model):
    """Per-layer symmetric int8 fake quantisation of every Linear weight (biases kept; leaks / thresholds kept)."""
    import torch
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.Linear):
                s = m.weight.abs().max() / 127.0
                m.weight.copy_(torch.round(m.weight / s).clamp(-127, 127) * s)
    return model


def learned(split, out_dir):
    import torch
    from i11_train import build, load_split
    torch.set_num_threads(4)
    z = load_split(split)
    X, R = z["X"], z["R"]
    for kind in ("snn", "mlp"):
        for s in (0, 1, 2):
            p = DATA / "models" / f"{kind}_s{s}.pt"
            if not p.exists():
                print("missing", p)
                continue
            ck = torch.load(p, weights_only=False)
            variants = [(kind, False)] + ([("snnq", True)] if kind == "snn" else [])
            for name, q in variants:
                m = build(kind)
                m.load_state_dict(ck["state"])
                if q:
                    quantize_int8(m)
                m.eval()
                mu, sd = ck["mu"], ck["sd"]
                pred = np.empty((len(X), 3, 32), np.float32)
                counts = None
                n = 0
                with torch.no_grad():
                    for i in range(0, len(X), 8192):
                        x = (torch.from_numpy(np.asarray(X[i:i + 8192], np.float32)) - mu) / sd
                        if kind == "snn":
                            a, c = m(x, record=True)
                            counts = np.array(c) if counts is None else counts + np.array(c)
                        else:
                            a = m(x)
                        n += len(x)
                        a = a.numpy().reshape(-1, 3, 32)
                        pred[i:i + 8192] = np.clip(np.asarray(R[i:i + 8192])[:, None] + F.OUT_SCALE * a, 0, F.RMAX)
                np.save(out_dir / f"{name}_s{s}.npy", pred)
                if counts is not None:
                    sizes = m.net.layer_sizes()
                    rates = (counts / (n * m.net.T * np.array(sizes))).tolist()
                    (out_dir / f"spikes_{name}_s{s}.json").write_text(json.dumps(
                        {"rates_per_tick": rates, "sizes": sizes, "T": m.net.T, "frames": n}))
                print("saved", name, s, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--what", default="all", choices=("all", "heur", "learned"))
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    out_dir = DATA / f"preds_{a.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.what in ("all", "heur"):
        files = [f for f, *_ in unit_files(a.split)]
        with concurrent.futures.ProcessPoolExecutor(min(a.workers, 5)) as ex:
            res = list(ex.map(heur_unit, files))
        for k in HEUR:
            np.save(out_dir / f"{k}.npy", np.concatenate([r[k] for r in res]))
        print("heuristics saved", flush=True)
    if a.what in ("all", "learned"):
        learned(a.split, out_dir)


if __name__ == "__main__":
    main()
