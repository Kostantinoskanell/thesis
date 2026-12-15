"""I11 data access: episodes logged by scripts/i11_collect.py (data/i11/<split>/<cond>_net<n>_seed<s>.npz)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from nmc.forecast.range_forecast import HORIZONS

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "i11"
WARM = 16                 # first decisions without a full lag-16 history are not scored
STALE_M = 0.05            # |measured - analytic| scan mismatch that marks a stale-scan frame (PLAN §2)
CONDS = ("none", "fast_movers", "pursuer", "crowd")


def unit_files(split, seeds=None):
    fs = sorted((DATA / split).glob("*_net*_seed*.npz"))
    out = []
    for f in fs:
        m = re.match(r"(.+)_net(\d)_seed(\d+)\.npz", f.name)
        c, n, s = m.group(1), int(m.group(2)), int(m.group(3))
        if seeds is None or s in seeds:
            out.append((f, c, n, s))
    return out


def load_episodes(split, seeds=None, keep_movers=False):
    """List of episode dicts. Masks per (frame, horizon):
         valid[t, h] = t >= WARM, the current scan is not stale, and no mover was spawned in (t, t + h]
         mover[t, h, i] = ray i hits a mover now (K0 == 2) or at t + h (Ykind == 2)."""
    eps = []
    for f, c, n, s in unit_files(split, seeds):
        z = np.load(f)
        info = z["eps"]
        for row in info:
            ep, es = int(row[0]), int(row[1])
            sel = z["ep"] == ep
            d = {k: z[k][sel] for k in ("R", "v", "w", "act", "pose", "Y", "Ykind", "Yidx", "K0", "spawn", "t",
                                         "scan_err")}
            T = len(d["R"])
            d.update(cond=c, net=n, seed=s, ep=ep, env_seed=es, reached=int(row[3]), collision=int(row[4]),
                     coll_kind=int(row[5]))
            valid = (d["t"][:, None] >= WARM) & (d["scan_err"][:, None] < STALE_M) & (~d["spawn"])
            d["valid"] = valid
            d["mover"] = (d["K0"][:, None, :] == 2) | (d["Ykind"] == 2)
            if keep_movers:
                d["movers"] = z["movers"][ep]
                st = z["statics"]
                d["statics"] = st[st[:, 0] == ep][:, 1:]
            eps.append(d)
    return eps


SUBSETS = ("all", "mover", "mover_now", "mover_future", "near")


def subset_masks(d):
    """(T, H, 32) boolean masks for each reporting subset (all on valid frames)."""
    v = d["valid"][:, :, None] & np.ones((1, 1, 32), bool)
    return {"all": v,
            "mover": v & d["mover"],
            "mover_now": v & (d["K0"][:, None, :] == 2),
            "mover_future": v & (d["Ykind"] == 2),
            "near": v & (d["Y"] < 3.0)}
