"""D-A2 episode replay GIFs: Frozen dev vs accumulate-then-write e-prop on the SAME unit and episode.

A plastic controller's behaviour in episode k depends on episodes 0..k-1 (weights carry over), so each
controller is run from episode 0 exactly as in scripts/powered_retest.run_task, and only the target
episodes are recorded. The recorded outcome/steps are checked against the evaluation CSV rows (the
overlay raycast restores the env RNG, so recording must not change the trajectory).

Drawn (top-down, r4_shift_gifs.draw_panel): obstacles, goal, trail (red after the fault onset t = 0.5 s),
the LiDAR as the navigator sees it (red polygon: dead beams 8-13 read max range = 'free') over the true
scan (grey).

Run: python scripts/da2_replay_gifs.py --net 0 --seed 7002 --eps 21,22
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd
import torch

D = ROOT / "archive/DA2_accumulate_write"
ARMS = [("Frozen dev L16 nl2 s2 d5 SNN", ROOT / "archive/DA_device_plasticity/grid_t1/episodes_grid_t1.csv"),
        ("e-prop dev L16 nl2 s2 d5 acc12 SNN", D / "episodes_da2.csv")]


def run(name, net, seed, eps):
    torch.set_num_threads(1)
    import powered_retest as pr
    env = pr.Go2NavEnv(pr.env_cfg("sensor", 0.20))
    ctrl = pr.build(name, net, seed)
    rec = {}
    for ep in range(max(eps) + 1):
        obs, _ = env.reset(seed=seed * 100 + ep)
        want = ep in eps
        frames, steps, coll, kind = [], 0, False, ""
        stat = [env.data.mocap_pos[env._mocap[n]][:2].copy() for n in env._active_s] if want else None
        while True:
            if want:
                pos, yaw = env._robot_pose()
                true = None
                if env._dead_beams is not None:      # true scan for the overlay only
                    db, st = env._dead_beams, env.rng.bit_generator.state
                    env._dead_beams = None
                    true = env._raycast_lidar()
                    env.rng.bit_generator.state, env._dead_beams = st, db
                frames.append(dict(t=env.t, pos=pos.copy(), yaw=yaw, lidar=obs[:32].copy(), true=true,
                                   dyn=[env.data.mocap_pos[env._mocap[d["name"]]][:2].copy() for d in env._active_d],
                                   shifted=env._shifted))
            a = ctrl.act(obs)
            nobs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, nobs, term or trunc)
            obs = nobs
            steps += 1
            if info.get("collision"):
                coll, kind = True, info.get("collision_kind") or ""
            if term or trunc:
                break
        if want:
            pos, yaw = env._robot_pose()
            frames.append(dict(t=env.t, pos=pos.copy(), yaw=yaw, lidar=obs[:32].copy(), true=None,
                               dyn=[env.data.mocap_pos[env._mocap[d["name"]]][:2].copy() for d in env._active_d],
                               shifted=env._shifted))
            info = dict(info); info["collision"] = coll; info["collision_kind"] = kind
            rec[ep] = (frames, dict(static=stat, walls=env._wall_xy.copy(), wall_r=env._wall_r,
                                    goal=env.goal.copy(), info=info, onset=0.5),
                       dict(reached=int(info["reached"]), collision=int(coll), steps=steps))
    env.close()
    return rec


def select_amend2(net=0, seed=7002):
    """Pre-registered rule (preregistration_amendment2.json, 'gifs'): episodes 20-29 of (net, seed);
    (a) latest episode where A1 and A7 outcomes differ, (b) latest episode where A7 fails."""
    a = pd.concat([pd.read_csv(D / "episodes_da2.csv", keep_default_na=False),
                   pd.read_csv(D / "amend2/episodes_amend2.csv", keep_default_na=False)])
    a = a[(a.net == net) & (a.seed == seed) & (a.ep >= 20)]
    oc = lambda r: "reached" if r.reached else ("fell" if r.fell else (f"collision_{r.collision_kind}" if r.collision else "timeout"))
    A1 = {r.ep: oc(r) for r in a[a.controller == AM2[1][0]].itertuples()}
    A7 = {r.ep: oc(r) for r in a[a.controller == AM2[2][0]].itertuples()}
    div = [e for e in sorted(A7) if A7[e] != A1[e]]
    fail = [e for e in sorted(A7) if A7[e] != "reached"]
    return (div[-1] if div else None), (fail[-1] if fail else None), A1, A7


AM2 = [("Frozen dev L16 nl2 s2 d5 SNN", ROOT / "archive/DA_device_plasticity/grid_t1/episodes_grid_t1.csv"),
       ("e-prop dev L16 nl2 s2 d5 acc12 SNN", D / "episodes_da2.csv"),
       ("e-prop dev L16 nl2 s2 d5 acc12 th1 SNN", D / "amend2/episodes_amend2.csv")]


def main_amend2(net=0, seed=7002):
    e_div, e_fail, A1, A7 = select_amend2(net, seed)
    eps = sorted({e for e in (e_div, e_fail) if e is not None})
    print(f"selection: divergent ep {e_div} (A1 {A1.get(e_div)}, A7 {A7.get(e_div)}), failure ep {e_fail} "
          f"(A7 {A7.get(e_fail)})", flush=True)
    with concurrent.futures.ProcessPoolExecutor(3) as ex:
        futs = [ex.submit(run, n, net, seed, eps) for n, _ in AM2]
        recs = [f.result() for f in futs]
    from r4_shift_gifs import save_gif
    for (name, csv), rec in zip(AM2, recs):
        ref = pd.read_csv(csv, keep_default_na=False)
        for ep in eps:
            row = ref[(ref.controller == name) & (ref.net == net) & (ref.seed == seed) & (ref.ep == ep)].iloc[0]
            got = rec[ep][2]
            ok = all(int(row[k]) == got[k] for k in ("reached", "collision", "steps"))
            print(f"{name} ep{ep}: replay {got} vs CSV reached={row.reached} collision={row.collision} "
                  f"steps={row.steps} -> {'MATCH' if ok else 'MISMATCH'}", flush=True)
    short = ["Frozen dev L16", "A1: acc12, theta 1/2", "A7: acc12, theta 1 (hysteresis)"]
    for ep, tag in ((e_div, "divergent"), (e_fail, "failure")):
        if ep is None:
            continue
        panels = [(recs[i][ep][0], recs[i][ep][1], short[i], True) for i in range(3)]
        save_gif(panels, D / "amend2" / f"gif_amend2_{tag}_net{net}_seed{seed}_ep{ep}.gif", ncols=3, step=6,
                 fps=12, size=3.0, max_kb=390,
                 suptitle=f"L16 nl2 s2 d5, net {net} seed {seed}, ep {ep}/30 ({tag})\n"
                          f"beams 8-13 dead from 0.5 s: red = what the net sees, grey = true scan")


def main_amend3(net=0, seed=7002):
    """Pre-registered rule (preregistration_amendment3.json, 'gifs'): episodes 20-29, Frozen dev | A1 |
    A10; (a) latest episode where A1 and A10 differ, (b) latest A10 failure."""
    import json
    k = json.loads((D / "amend3/screening/k_choice.json").read_text())["chosen_k"]
    arms = [AM2[0], AM2[1], (f"e-prop dev L16 nl2 s2 d5 acc12 cs{k} SNN", D / "amend3/episodes_amend3.csv")]
    a = pd.concat([pd.read_csv(D / "episodes_da2.csv", keep_default_na=False),
                   pd.read_csv(D / "amend3/episodes_amend3.csv", keep_default_na=False)])
    a = a[(a.net == net) & (a.seed == seed) & (a.ep >= 20)]
    oc = lambda r: "reached" if r.reached else ("fell" if r.fell else (f"collision_{r.collision_kind}" if r.collision else "timeout"))
    A1o = {r.ep: oc(r) for r in a[a.controller == arms[1][0]].itertuples()}
    A10o = {r.ep: oc(r) for r in a[a.controller == arms[2][0]].itertuples()}
    div = [e for e in sorted(A10o) if A10o[e] != A1o[e]]
    fail = [e for e in sorted(A10o) if A10o[e] != "reached"]
    e_div, e_fail = (div[-1] if div else None), (fail[-1] if fail else None)
    eps = sorted({e for e in (e_div, e_fail) if e is not None})
    print(f"k = {k}; selection: divergent ep {e_div} (A1 {A1o.get(e_div)}, A10 {A10o.get(e_div)}), "
          f"failure ep {e_fail} (A10 {A10o.get(e_fail)})", flush=True)
    with concurrent.futures.ProcessPoolExecutor(3) as ex:
        recs = [f.result() for f in [ex.submit(run, n, net, seed, eps) for n, _ in arms]]
    from r4_shift_gifs import save_gif
    for (name, csv), rec in zip(arms, recs):
        ref = pd.read_csv(csv, keep_default_na=False)
        for ep in eps:
            row = ref[(ref.controller == name) & (ref.net == net) & (ref.seed == seed) & (ref.ep == ep)].iloc[0]
            got = rec[ep][2]
            ok = all(int(row[c]) == got[c] for c in ("reached", "collision", "steps"))
            print(f"{name} ep{ep}: replay {got} vs CSV reached={row.reached} collision={row.collision} "
                  f"steps={row.steps} -> {'MATCH' if ok else 'MISMATCH'}", flush=True)
    short = ["Frozen dev L16", "A1: acc12, theta 1/2", f"A10: A1 + cancel suppression k={k}"]
    for ep, tag in ((e_div, "divergent"), (e_fail, "failure")):
        if ep is None:
            continue
        panels = [(recs[i][ep][0], recs[i][ep][1], short[i], True) for i in range(3)]
        save_gif(panels, D / "amend3" / f"gif_amend3_{tag}_net{net}_seed{seed}_ep{ep}.gif", ncols=3, step=6,
                 fps=12, size=3.0, max_kb=390,
                 suptitle=f"L16 nl2 s2 d5, net {net} seed {seed}, ep {ep}/30 ({tag})\n"
                          f"beams 8-13 dead from 0.5 s: red = what the net sees, grey = true scan")


def main():
    if "--amend3" in sys.argv:
        return main_amend3()
    if "--amend2" in sys.argv:
        return main_amend2()
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7002)
    ap.add_argument("--eps", default="21,22")
    args = ap.parse_args()
    eps = [int(e) for e in args.eps.split(",")]
    with concurrent.futures.ProcessPoolExecutor(2) as ex:
        futs = [ex.submit(run, n, args.net, args.seed, eps) for n, _ in ARMS]
        recs = [f.result() for f in futs]
    import pickle
    (D / "replay_cache").mkdir(exist_ok=True)
    (D / "replay_cache" / f"net{args.net}_seed{args.seed}.pkl").write_bytes(pickle.dumps(recs))
    from r4_shift_gifs import save_gif
    for (name, csv), rec in zip(ARMS, recs):
        ref = pd.read_csv(csv, keep_default_na=False)
        for ep in eps:
            row = ref[(ref.controller == name) & (ref.net == args.net) & (ref.seed == args.seed) & (ref.ep == ep)].iloc[0]
            got = rec[ep][2]
            ok = all(int(row[k]) == got[k] for k in ("reached", "collision", "steps"))
            print(f"{name} ep{ep}: replay {got} vs CSV reached={row.reached} collision={row.collision} "
                  f"steps={row.steps} -> {'MATCH' if ok else 'MISMATCH'}", flush=True)
    short = ["Frozen dev L16 (programmed, no learning)", "e-prop + 12-bit accumulate-then-write L16"]
    for ep in eps:
        panels = [(recs[i][ep][0], recs[i][ep][1], short[i], True) for i in range(2)]
        save_gif(panels, D / f"gif_replay_net{args.net}_seed{args.seed}_ep{ep}.gif", ncols=2, step=6, fps=12,
                 size=3.6, max_kb=390,
                 suptitle=f"L16 nl2 s2 d5, net {args.net} seed {args.seed}, ep {ep}/30\n"
                          f"beams 8-13 dead from 0.5 s: red = what the net sees, grey = true scan")


if __name__ == "__main__":
    main()
