"""E4: numerical sanity check of the world shifts (does each shift do what it claims?).

Same reset seed + scripted actions as 'none'; reports per shift: decision at which observations first
differ from 'none' (must be the onset, t = 3 s -> decision 75), mover speeds before/after the onset,
number of active movers, pursuer-robot distance and heading error of the pursuer velocity.
  OMP_NUM_THREADS=1 .venv/bin/python scripts/e4_shift_sanity.py --out archive/E4_world_shifts/shift_sanity.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402
from p2_shifts import make_env, make_env_cfg  # noqa: E402

CASES = [("fast_movers", 1.5), ("fast_movers", 2.0), ("fast_movers", 3.0), ("pursuer", 0.2), ("pursuer", 0.3),
         ("pursuer", 0.45), ("crowd", 3), ("crowd", 6), ("crowd", 9)]


def roll(shift, sev, seed, n=200, act=3):
    env = make_env(shift, make_env_cfg(shift, sev, 3.0))
    obs, _ = env.reset(seed=seed)
    O, spd, nmov, pdist, pang = [obs], [], [], [], []
    for k in range(n):
        obs, r, term, trunc, info = env.step(act)
        O.append(obs)
        v = [float(np.linalg.norm(d["vel"])) for d in env._active_d if "pursue" not in d]
        spd.append(float(np.mean(v)) if v else 0.0)
        nmov.append(len(env._active_d))
        pu = [d for d in env._active_d if "pursue" in d]
        if pu:
            rp, _ = env._robot_pose()
            p = env.data.mocap_pos[env._mocap[pu[0]["name"]]][:2]
            pdist.append(float(np.linalg.norm(rp - p)))
            u = (rp - p) / max(1e-9, np.linalg.norm(rp - p))
            vv = pu[0]["vel"] / max(1e-9, np.linalg.norm(pu[0]["vel"]))
            pang.append(float(np.degrees(np.arccos(np.clip(u @ vv, -1, 1)))))
        if term or trunc:
            break
    env.close()
    return np.array(O), spd, nmov, pdist, pang, info, k + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--seeds", default="5200900,5200901,5200902")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    res = {}
    for seed in seeds:
        O0, s0, m0, _, _, i0, k0 = roll("none", 0, seed)
        for sh, sev in CASES:
            O, s, m, pd, pa, info, k = roll(sh, sev, seed)
            L = min(len(O), len(O0))
            diff = [i for i in range(L) if not np.array_equal(O[i], O0[i])]
            r = {"first_obs_diff_decision": diff[0] if diff else None, "steps": k, "steps_none": k0,
                 "end": {kk: info[kk] for kk in ("reached", "collision", "collision_kind", "fell")},
                 "mean_mover_speed_pre": round(float(np.mean(s[:70])), 4),
                 "mean_mover_speed_post": round(float(np.mean(s[76:])), 4) if len(s) > 76 else None,
                 "speed_ratio": round(float(np.mean(s[76:]) / np.mean(s[:70])), 4) if len(s) > 76 else None,
                 "n_movers_pre": m[70] if len(m) > 70 else None, "n_movers_post": m[-1]}
            if pd:
                r["pursuer_dist_first"] = round(pd[0], 3)
                r["pursuer_dist_last"] = round(pd[-1], 3)
                r["pursuer_closing_m_s"] = round((pd[0] - pd[-1]) / max(1e-9, (len(pd) - 1) * 0.04), 4)
                r["pursuer_heading_err_deg_max"] = round(max(pa[1:]) if len(pa) > 1 else 0.0, 3)
            res[f"{sh}={sev}|{seed}"] = r
            print(f"{sh}={sev} seed {seed}: {r}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
