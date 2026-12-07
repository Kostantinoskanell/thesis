"""Re-extract upgraded LocoReafferenceExtractor features onto existing shift_r*.npz datasets."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from nmc.locomotion.lrtma import E_BODY_DIM, extract_batch_reafference


def main():
    files = ["data/lrtma/shift_r0.npz", "data/lrtma/shift_r1.npz", "data/lrtma/shift_r2_dag.npz"]
    for rel in files:
        p = ROOT / rel
        t0 = time.time()
        z = np.load(p)
        obs, first = z["obs"], z["first"]
        reaff, raw = extract_batch_reafference(obs, first)
        np.savez_compressed(
            p, obs=obs, reaff=reaff, raw=raw, label=z["label"], e_body=z["e_body"],
            first=first, meta=z["meta"],
        )
        # Quick linear ridge R2 diagnostic on post-settling frames
        X = reaff[80:].reshape(-1, reaff.shape[-1])
        Y = z["e_body"][80:].reshape(-1, E_BODY_DIM)
        idx = np.random.default_rng(0).choice(len(X), min(50000, len(X)), replace=False)
        Xs, Ys = X[idx], Y[idx]
        W = np.linalg.solve(Xs.T @ Xs + 10.0 * np.eye(Xs.shape[1]), Xs.T @ Ys)
        P = Xs @ W
        r2 = {nm: round(1.0 - float(np.mean((Ys[:, j] - P[:, j]) ** 2)) / max(float(np.var(Ys[:, j])), 1e-6), 3)
              for j, nm in enumerate(("FR", "FL", "RR", "RL", "ice", "pay"))}
        print(f"Re-extracted {rel} in {time.time()-t0:.1f}s | linear R2={r2}", flush=True)


if __name__ == "__main__":
    main()
