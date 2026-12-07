"""Re-extract upgraded multi-hypothesis predictive-coding reafference features on existing
data/rtma/train_r*.npz datasets without re-running MuJoCo (recovers lidar, v, omega losslessly
from snn_in[:, :41])."""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmc.controllers.rtma import extract_episode_reafference


def _proc_ep(args):
    snn_ep, ax_ep = args
    L = len(snn_ep)
    obs = np.zeros((L, 37), dtype=np.float32)
    obs[:, :32] = np.clip(1.0 - snn_ep[:, :32], 0.0, 1.0)
    obs[:, 35] = snn_ep[:, 38] * 0.8
    obs[:, 36] = (snn_ep[:, 39] - snn_ep[:, 40]) * 1.5
    return extract_episode_reafference(obs, ax_ep)


def reextract(path: Path, workers: int = 8):
    t0 = time.time()
    z = dict(np.load(path))
    offs = z["offsets"]
    snn_in, ax = z["snn_in"], z["a_exec"]
    jobs = [(snn_in[int(offs[i]):int(offs[i + 1])], ax[int(offs[i]):int(offs[i + 1])])
            for i in range(len(offs) - 1)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_proc_ep, jobs))
    z["reaff"] = np.concatenate([r[0] for r in res], axis=0)
    z["raw"] = np.concatenate([r[1] for r in res], axis=0)
    np.savez_compressed(path, **z)
    print(f"Updated {path.name}: {len(jobs)} eps, reaff={z['reaff'].shape} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        reextract(ROOT / p if not Path(p).is_absolute() else Path(p))
