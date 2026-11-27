"""S4' replay GIFs: the same unit / episode driven by Frozen, ThreshAdapt and the gated arm.

  python scripts/s4_figures.py replay steer_bias <net> <seed> <ep> [--csv runs/ev_steer_bias/...]
Re-drives the controllers for episodes 0..ep (state carried, exactly as the runner) and checks every
episode's (reached, steps) against the evaluation CSV rows (gated: runs/ev_<shift>/; Frozen /
ThreshAdapt: the PC-2 reference rows), then draws a top-down replay of episode `ep` side by side
(scripts/r4_shift_gifs.save_gif; red trail = after onset).
-> archive/S4_homeostatic_gate/gif_<shift>_<net>_<seed>_ep<ep>.gif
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

S4 = ROOT / "archive" / "S4_homeostatic_gate"
REF = ROOT / "archive" / "P4_dr_ceiling" / "ref_pc2"
F, TA, G = "Frozen SNNv2", "ThreshAdapt SNNv2", "ThreshAdapt gated SNNv2"


def record(arm, params, net, seed, shift, upto, layout=None):
    from p2_shifts import make_env_cfg, make_env, R4_CHOSEN
    from nmc.controllers.snn_v2 import build_controller, snn_v2_path
    if shift == "e1":                      # E1: fixed trap layout, no mid-episode shift
        cfg = make_env_cfg("trap", float(layout), 3.0)
        env = make_env("trap", cfg)
    else:
        cfg = make_env_cfg(shift, R4_CHOSEN.get(shift, 0.0), 3.0)
        env = make_env(shift, cfg)
    ctrl = build_controller(arm.split("@")[0], snn_v2_path(net), seed=seed, **params)
    outc, rec = [], None
    for ep in range(upto + 1):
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
            pos, yaw = env._robot_pose()
            frames.append(dict(t=env.t, pos=pos.copy(), yaw=yaw, lidar=obs[:32].copy(), true=None,
                               dyn=[env.data.mocap_pos[env._mocap[d["name"]]][:2].copy() for d in env._active_d],
                               shifted=bool(env._shifted)))
            kind = "goal" if info["reached"] else (info.get("collision_kind") or "timeout") + (" collision" if info.get("collision") else "")
            rec = (frames, dict(static=stat, walls=getattr(env, "_wall_xy", np.zeros((0, 2))).copy(),
                                wall_r=getattr(env, "_wall_r", 0.0), goal=env.goal.copy(), info=info,
                                onset=3.0), kind)
    env.close()
    return rec, outc


def main():
    from r4_shift_gifs import save_gif
    shift, net, seed, ep = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    gc = json.loads((S4 / "gate_choice.json").read_text())
    params = {F: {}, TA: {"eta": gc["params"]["eta"]}, G: gc["params"]}
    rows = pd.concat([pd.read_csv(S4 / "runs" / f"ev_{shift}" / f"episodes_ev_{shift}.csv"),
                      pd.read_csv(REF / shift / f"episodes_{shift}.csv")])
    panels = []
    layout = None
    if shift == "e1":
        layout = int(rows[(rows.net == net) & (rows.seed == seed)].severity.iloc[0])
    for arm in (F, TA, G):
        (fr, sc, kind), outc = record(arm, params[arm], net, seed, shift, ep, layout)
        ref = rows[(rows.controller == arm) & (rows.net == net) & (rows.seed == seed)].sort_values("ep")
        exp = [(int(a), int(b)) for a, b in zip(ref.reached, ref.steps)][:ep + 1]
        print(f"{arm}: replay matches CSV for episodes 0..{ep}: {exp == outc} ({kind})", flush=True)
        lab = {F: "Frozen", TA: "ThreshAdapt", G: "ThreshAdapt + gate"}[arm]
        panels.append((fr, sc, f"{lab}: {kind}", False))
    p = S4 / f"gif_{shift}_net{net}_seed{seed}_ep{ep + 1}.gif"
    save_gif(panels, p, ncols=3, step=10, size=2.8, fps=10, max_kb=380,
             suptitle=(f"E1 trap layout {layout}, net {net}, unit seed {seed}, episode {ep + 1} (thresholds carried)"
                       if shift == "e1" else
                       f"{shift} 0.7 rad/s from 3 s (red trail), net {net}, unit seed {seed}, episode {ep + 1}"))


if __name__ == "__main__":
    if sys.argv[1] == "replay":
        main()
