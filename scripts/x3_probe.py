"""X3 exploratory feature probe (BEFORE the pre-registration; seeds 64900-64901, disjoint from D42's
63000-63019 / 63100-63109 and from the X3 screening seeds 64000-64009).

Drives the D42 ReS-RMA-v2 controller (behaviour policy) on the D42 conditions and logs, per decision,
the ReafferenceExtractor's hand-crafted state (b_hat_w, yaw_ema[4], lat_ema[5]), the trained adapter's
e_hat and the oracle e. Used only to fix sign conventions and to centre the screening grid.

  python scripts/x3_probe.py --workers 14
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402

OUT = ROOT / "archive" / "X3_nav_heuristic_control" / "design"
CONDS = ["none", "steer_pos", "steer_neg", "steer_extreme", "lidar_yaw_pos", "lidar_yaw_neg", "lidar_yaw_45",
         "cmd_latency", "compound_sb_lat", "compound_sb_yaw", "triple_shift", "steer_flip", "yaw_flip",
         "onset_offset_onset"]


def run(task):
    from rtma_v2_eval import build_controller, build_env, oracle_e_phys
    cond, net, seed, n_eps = task
    env = build_env(cond)
    ctrl = build_controller("ReS-RMA-v2", net, seed, env, cond)
    out = []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=100 * seed + ep)
        ctrl.reset_episode()
        rec = {k: [] for k in ("t", "b_hat_w", "yaw_ema", "lat_ema", "e_ad", "e_true", "v")}
        done = False
        while not done:
            a = ctrl.act(obs)
            x = ctrl.reaff_ext
            rec["t"].append(env.t)
            rec["b_hat_w"].append(x.b_hat_w)
            rec["yaw_ema"].append(x.yaw_ema.copy())
            rec["lat_ema"].append(x.lat_ema.copy())
            rec["e_ad"].append(ctrl.last_e_hat.copy())
            rec["e_true"].append(oracle_e_phys(cond, env))
            rec["v"].append(float(obs[35]))
            obs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, obs, term or trunc)
            done = bool(term or trunc)
        out.append({"cond": cond, "net": net, "seed": seed, "ep": ep, "reached": int(bool(info.get("reached"))),
                    **{k: np.asarray(v, dtype=np.float32) for k, v in rec.items()}})
    env.close()
    del ctrl, env
    gc.collect()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(c, n, s, 2) for c in CONDS for n in (0, 1, 2) for s in (64900, 64901)]
    with ProcessPoolExecutor(max_workers=min(a.workers, 14)) as ex:
        res = [e for r in ex.map(run, tasks) for e in r]
    arrs = {}
    for i, e in enumerate(res):
        for k, v in e.items():
            arrs[f"{i}/{k}"] = np.asarray(v)
    np.savez_compressed(OUT / "feature_probe.npz", **arrs)
    print(f"saved {len(res)} episodes -> {OUT / 'feature_probe.npz'}")


if __name__ == "__main__":
    main()
