"""L-C4 candidate Y2 (yaw-weighted distillation): re-weight the L-C2 navigator-driven DAgger data by the walker's yaw-rate
deficit at each visited state.

  w = mask * (1 + clip((|c_wz| - w_z * sign(c_wz)) / DW, 0, WMAX - 1))   on turn ticks (|c_wz| > 0.5)
  w = mask                                                               otherwise
c_wz = obs[..., 47] (commanded yaw rate), w_z = obs[..., 5] (gyro yaw rate), DW = 0.25 rad/s, WMAX = 5.
scripts/l9_distill.py reads `mask` as the per-sample label weight. Same layout as scripts/lc3_weight_data.py.
Run: .venv/bin/python scripts/lc4_weight_data.py data/lc2_data/r1_s0.npz data/lc4_data/yw_r1_s0.npz
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

DW, WMAX = 0.25, 5.0


def yaw_weights(obs: np.ndarray, mask: np.ndarray, dw: float = DW, wmax: float = WMAX) -> np.ndarray:
    cw, wz = obs[..., 47], obs[..., 5]
    turn = np.abs(cw) > 0.5
    w = 1.0 + np.clip((np.abs(cw) - wz * np.sign(cw)) / dw, 0.0, wmax - 1.0)
    return (mask * np.where(turn, w, 1.0)).astype(np.float32)


def main(src, dst):
    if os.path.exists(dst):
        raise SystemExit(f"refusing to overwrite {dst}")
    d = np.load(src)
    w = yaw_weights(d["obs"], d["mask"].astype(np.float32))
    meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
    m = d["mask"] > 0
    meta.update(lc4_src=src, lc4_dw=DW, lc4_wmax=WMAX, lc4_mean_weight=float(w[m].mean()),
                lc4_frac_upweighted=float((w[m] > 1.0).mean()))
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    np.savez_compressed(dst, obs=d["obs"], label=d["label"], first=d["first"], mask=w, meta=json.dumps(meta))
    print(json.dumps({k: meta[k] for k in ("lc4_src", "lc4_mean_weight", "lc4_frac_upweighted")}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
