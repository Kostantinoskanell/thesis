"""E5 replay GIF (pre-registered selection rule, archive/E56_dose_onset/preregistration.json).

  python scripts/e56_figures.py pick                 -> unit chosen by the rule
  python scripts/e56_figures.py replay <net> <seed> <ep0>
Re-drives sequence A episodes 0..ep0 (state carried, env per segment as scripts/e56_runner.run_block),
checks every episode's (reached, steps) against runs/e5/episodes_e5.csv, renders episode ep0 for the
three arms side by side (scripts/r4_shift_gifs.save_gif) -> archive/E56_dose_onset/gif_e5_A_net<n>_seed<s>_ep<ep0+1>.gif
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import torch  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = ROOT / "archive" / "E56_dose_onset"
F, TA, G = "Frozen SNNv2", "ThreshAdapt SNNv2", "ThreshAdapt gated SNNv2"


def rows():
    d = pd.read_csv(OUT / "runs" / "e5" / "episodes_e5.csv")
    return d[d.seq == "A"]


def pick(ep0=20):
    d = rows()
    for seed in sorted(d.seed.unique()):
        for net in (0, 1, 2):
            u = d[(d.seed == seed) & (d.net == net) & (d.ep == ep0)].set_index("controller").reached
            if len(u) == 3 and u[F] != u[TA]:
                print(f"rule -> net {net} seed {seed} episode index {ep0}: F {u[F]} TA {u[TA]} G {u[G]}")
                return net, int(seed)
    print("no unit -> seed 9600 net 0")
    return 0, 9600


def record(arm, params, net, seed, segs, upto):
    from p2_shifts import make_env_cfg, make_env
    from nmc.controllers.snn_v2 import build_controller, snn_v2_path
    ctrl = build_controller(arm, snn_v2_path(net), seed=seed, **params)
    outc, rec, ep = [], None, 0
    for w in segs:
        cfg = make_env_cfg(w["shift"], w["severity"], 3.0)
        env = make_env(w["shift"], cfg)
        for _ in range(w["n_eps"]):
            if ep > upto:
                break
            obs, _ = env.reset(seed=seed * 100 + ep)
            ctrl.reset_episode()
            keep = ep == upto
            frames = []
            stat = [env.data.mocap_pos[env._mocap[n]][:2].copy() for n in env._active_s] if keep else None
            steps = 0
            while True:
                if keep:
                    pos, yaw = env._robot_pose()
                    frames.append(dict(t=env.t, pos=pos.copy(), yaw=yaw, lidar=obs[:32].copy(), true=None,
                                       dyn=[env.data.mocap_pos[env._mocap[d["name"]]][:2].copy() for d in env._active_d],
                                       shifted=bool(env._shifted)))
                a = ctrl.act(obs)
                nobs, r, term, trunc, info = env.step(a)
                ctrl.observe(r, nobs, term or trunc)
                obs = nobs
                steps += 1
                if term or trunc:
                    break
            outc.append((int(info["reached"]), steps))
            if keep:
                kind = "goal" if info["reached"] else (info.get("collision_kind") or "timeout") + \
                    (" collision" if info.get("collision") else "")
                rec = (frames, dict(static=stat, walls=getattr(env, "_wall_xy", np.zeros((0, 2))).copy(),
                                    wall_r=getattr(env, "_wall_r", 0.0), goal=env.goal.copy(), info=info,
                                    onset=3.0), kind)
                dth = float(np.mean(np.abs(ctrl.dth[0]))) if hasattr(ctrl, "dth") else 0.0
                rec = rec + (dth,)
            ep += 1
        env.close()
    return rec, outc


def replay(net, seed, ep0):
    from r4_shift_gifs import save_gif
    pr = json.loads((OUT / "preregistration.json").read_text())
    segs = pr["E5"]["sequences"]["A"]
    d = rows()
    panels, ok = [], True
    for arm in (F, TA, G):
        (fr, sc, kind, dth), outc = record(arm, pr["arms"][arm], net, seed, segs, ep0)
        ref = d[(d.controller == arm) & (d.net == net) & (d.seed == seed)].sort_values("ep")
        exp = [(int(a), int(b)) for a, b in zip(ref.reached, ref.steps)][:ep0 + 1]
        ok &= exp == outc
        print(f"{arm}: replay matches CSV for episodes 0..{ep0}: {exp == outc} ({kind}); "
              f"mean |dth| L0 at end {dth:.4f}", flush=True)
        lab = {F: "Frozen", TA: "ThreshAdapt", G: "ThreshAdapt + gate"}[arm]
        panels.append((fr, sc, f"{lab}: {kind}", False))
    p = OUT / f"gif_e5_A_net{net}_seed{seed}_ep{ep0 + 1}.gif"
    save_gif(panels, p, ncols=3, step=10, size=2.8, fps=10, max_kb=380,
             suptitle=f"E5 seq. A, episode {ep0 + 1}: first no-shift episode after 10 steer_bias episodes "
                      f"(thresholds carried); net {net}, unit seed {seed}")
    print(p, "all replays match:", ok)


if __name__ == "__main__":
    if sys.argv[1] == "pick":
        pick()
    else:
        replay(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
