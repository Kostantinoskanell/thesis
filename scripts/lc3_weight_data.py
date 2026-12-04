"""L-C3 candidate S3 (speed-weighted distillation): re-weight the L-C2 navigator-driven DAgger data by the walker's
forward-speed deficit at each visited state.

Input: an L-C2 collection file (data/lc2_data/r{1,2}_s{k}.npz; obs, teacher label, mask, first; L9 format).
Output: the same arrays with mask replaced by a per-tick loss weight
    w = mask * (1 + clip((c_x - v_x) / DV, 0, WMAX - 1))   where c_x > 0 (forward command component),
    w = mask                                               otherwise,
c_x = obs[..., 45] (forward command), v_x = obs[..., 0] (body-frame forward velocity), DV = 0.1 m/s, WMAX = 5.
scripts/l9_distill.py reads `mask` as the per-sample label weight (weighted mean over the batch at each step), so
the distillation loss is unchanged except that states where the walker was slower than commanded count up to 5x.

Run: .venv/bin/python scripts/lc3_weight_data.py data/lc2_data/r1_s0.npz data/lc3_data/sw_r1_s0.npz
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

DV, WMAX = 0.1, 5.0


def speed_weights(obs: np.ndarray, mask: np.ndarray, dv: float = DV, wmax: float = WMAX) -> np.ndarray:
    cx, vx = obs[..., 45], obs[..., 0]
    w = 1.0 + np.clip((cx - vx) / dv, 0.0, wmax - 1.0)
    w = np.where(cx > 0, w, 1.0)
    return (mask * w).astype(np.float32)


def main(src: str, dst: str):
    if os.path.exists(dst):
        raise SystemExit(f"refusing to overwrite {dst}")
    d = np.load(src)
    w = speed_weights(d["obs"], d["mask"].astype(np.float32))
    meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
    m = d["mask"] > 0
    meta.update(lc3_src=src, lc3_dv=DV, lc3_wmax=WMAX, lc3_mean_weight=float(w[m].mean()),
                lc3_frac_upweighted=float((w[m] > 1.0).mean()))
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    np.savez_compressed(dst, obs=d["obs"], label=d["label"], first=d["first"], mask=w, meta=json.dumps(meta))
    print(json.dumps({k: meta[k] for k in ("lc3_src", "lc3_mean_weight", "lc3_frac_upweighted")}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
