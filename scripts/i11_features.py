"""I11: build the learned forecasters' feature / target arrays for one split (memory-mappable .npy files).

  PYTHONPATH=src python scripts/i11_features.py --split train
Output data/i11/feat_<split>/: X.npy (F, 198) float16, R.npy (F, 32) float32 (current scan, m), Y.npy (F, 3, 32)
float32 (world-forecast labels, m), valid.npy (F, 3) bool, mover.npy (F, 3, 32) bool, near.npy, meta.npy
(F, 4) int64 = (episode index, env_seed, cond index, t), and episodes.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from nmc.forecast.data import CONDS, DATA, load_episodes  # noqa: E402
from nmc.forecast.range_forecast import features  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    a = ap.parse_args()
    eps = load_episodes(a.split)
    out = DATA / f"feat_{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    X, R, Y, V, M, K0, Yk, meta, info = [], [], [], [], [], [], [], [], []
    for i, d in enumerate(eps):
        X.append(features(d["R"].astype(np.float64), d["v"].astype(np.float64), d["w"].astype(np.float64),
                          d["act"]).astype(np.float16))
        R.append(d["R"]); Y.append(d["Y"]); V.append(d["valid"]); M.append(d["mover"])
        K0.append(d["K0"]); Yk.append(d["Ykind"])
        T = len(d["R"])
        meta.append(np.stack([np.full(T, i), np.full(T, d["env_seed"]), np.full(T, CONDS.index(d["cond"])),
                              d["t"].astype(np.int64)], 1))
        info.append({k: d[k] for k in ("cond", "net", "seed", "ep", "env_seed", "reached", "collision", "coll_kind")})
    for k, v in (("X", X), ("R", R), ("Y", Y), ("valid", V), ("mover", M), ("K0", K0), ("Ykind", Yk),
                 ("meta", meta)):
        np.save(out / f"{k}.npy", np.concatenate(v))
    (out / "episodes.json").write_text(json.dumps(info))
    print(a.split, len(eps), "episodes", sum(len(x) for x in X), "frames")


if __name__ == "__main__":
    main()
