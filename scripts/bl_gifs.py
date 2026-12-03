"""BL GIFs: the same episode, Frozen vs escape vs noise vs plastic arm, top-down with trails.

Each arm is replayed from episode 0 of its unit (plastic state and breaker RNG carried, exactly as
scripts/bl_runner.run_task) and episode `ep` is rendered; the replayed outcome is checked against the
logged CSV row (BL eval rows for breaker arms, archived PC-2 rows for Frozen / plastic) ->
gifs/replay_check.json.  Picks are listed in gifs/picks.json (chosen after seeing the rows: exploratory).
  MUJOCO_GL=egl .venv/bin/python scripts/bl_gifs.py <exp> <net> <seed> <ep> <name>
"""
from __future__ import annotations

import csv
import gc
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from PIL import Image

import bl_runner as BR
from au_gifs import TopDown, label, save_gif, strip, outcome_of
from bl_analysis import REF

D = ROOT / "archive" / "BL_deadlock_baselines"
OUT = D / "gifs"
COLS = [[0.15, 0.45, 0.9, 1], [0.0, 0.65, 0.3, 1], [0.6, 0.2, 0.7, 1], [0.9, 0.3, 0.1, 1]]


def arms_for(exp):
    ch = json.loads((D / "choice.json").read_text())["choice"]
    v2 = exp != "drop"
    fr = "Frozen SNNv2" if v2 else "Frozen SNN"
    pl = ("ThreshAdapt SNNv2", {"eta": 2.0 ** -10}) if v2 else ("e-prop SNN", {})
    return [(fr, fr, {}, {"mode": "none"}),
            (fr + "+escape", fr, {}, ch["esc"]["breaker"]),
            (fr + "+noise", fr, {}, ch["noise"]["breaker"]),
            (pl[0], pl[0], pl[1], {"mode": "none"})]


def logged(exp, arm, net, seed, ep):
    for p in (D / "eval" / exp / f"episodes_{exp}.csv", ROOT / "archive" / REF[exp]):
        if not p.exists():
            continue
        for r in csv.DictReader(open(p)):
            if r["controller"] == arm and int(r["net"]) == net and int(r["seed"]) == seed and int(r["ep"]) == ep:
                return r
    return None


def replay(exp, arm, net, seed, ep, col, stride=5, w=210):
    import torch
    torch.set_num_threads(1)
    name, base, params, bcfg = arm
    spec = [u for u in BR.units(exp) if u[1] == net and u[2] == seed][0][3]
    if exp == "drop":
        import powered_retest as PR
        from nmc.envs.go2_nav_env import Go2NavEnv
        env = Go2NavEnv(PR.env_cfg(spec["shift"], spec["severity"]))
        ctrl = PR.build(base, net, seed); reset_ctrl = False
        es_of = lambda e: seed * 100 + e
    else:
        from p2_shifts import make_env_cfg, make_env
        from p2_runner import env_seed_of
        from nmc.controllers.snn_v2 import build_controller, snn_v2_path
        env = make_env(spec["shift"], make_env_cfg(spec["shift"], spec["severity"], spec["onset_s"], **spec["params"]))
        ctrl = build_controller(base, snn_v2_path(net), seed=seed, **params); reset_ctrl = True
        es_of = lambda e: env_seed_of(seed, e, spec["layout"], spec["layout_id"], spec["layout_map"])
    brk, trk = BR.DeadlockBreaker(ctrl, bcfg, env.dt, net, seed), BR.StillTracker(env.dt)
    frames = []
    for e in range(ep + 1):
        obs, _ = env.reset(seed=es_of(e))
        if reset_ctrl:
            ctrl.reset_episode()
        brk.new_episode(); trk.reset(obs)
        td = TopDown(env, w, col) if e == ep else None
        steps, coll, kind = 0, False, ""
        while True:
            q0 = len(brk.queue) if hasattr(brk, "queue") else 0
            n0 = brk.n_override
            a = brk.act(obs)
            over = brk.n_override > n0
            obs, r, term, trunc, info = env.step(a)
            brk.observe(r, obs, term or trunc)
            trk.step(obs)
            steps += 1
            if info.get("collision"):
                coll, kind = True, info.get("collision_kind") or ""
            if td is not None:
                td.add(env)
                if steps % stride == 0 or steps == 1 or term or trunc or over:
                    if steps % stride == 0 or steps == 1 or term or trunc:
                        lines = [name.replace("SNNv2", "").replace(" SNN", "").strip(),
                                 f"t={env.t:4.1f}s act={'FLRB'[a]}" + (" OVERRIDE" if over else ""),
                                 f"still {trk.n * env.dt:4.1f}s esc={brk.n_escape}"]
                        if term or trunc:
                            lines.append(outcome_of(info, coll, kind))
                        frames.append(label(td(env), lines))
            if term or trunc:
                break
        if e == ep:
            res = {"reached": int(info["reached"]), "collision": int(coll), "collision_kind": kind,
                   "fell": int(info.get("fell", False)), "steps": steps}
            td.close()
    env.close()
    del ctrl, env, brk
    gc.collect()
    return frames, res


def main():
    exp, net, seed, ep, name = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    OUT.mkdir(parents=True, exist_ok=True)
    panels, checks = [], []
    for i, arm in enumerate(arms_for(exp)):
        fr, res = replay(exp, arm, net, seed, ep, COLS[i])
        lg = logged(exp, arm[0], net, seed, ep)
        ok = lg is not None and all(str(res[k]) == lg[k] for k in res)
        checks.append({"gif": name, "arm": arm[0], "replay": res,
                       "logged": {k: lg[k] for k in res} if lg else None, "match": ok})
        panels.append(fr)
        print(arm[0], res, "match" if ok else f"MISMATCH {lg and {k: lg[k] for k in res}}", flush=True)
    n = max(len(p) for p in panels)
    panels = [p + [p[-1]] * (n - len(p)) for p in panels]
    frames = [np.concatenate([p[k] for p in panels], axis=1) for k in range(n)]
    size = save_gif(frames, OUT / f"{name}.gif", dur=100)
    strip(frames, OUT / f"{name}_strip.png", k=7)
    print(f"{name}.gif {size / 1e3:.0f} KB, {n} frames")
    cp = OUT / "replay_check.json"
    allc = json.loads(cp.read_text()) if cp.exists() else []
    allc = [c for c in allc if c["gif"] != name] + checks
    cp.write_text(json.dumps(allc, indent=1))


if __name__ == "__main__":
    main()
