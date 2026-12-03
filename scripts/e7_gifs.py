"""E7 GIFs: one held-out-family (steer_bias) episode, every arm side by side, top-down with trails.

Each arm is replayed from episode 0 of the unit (plastic state carried, exactly as scripts/e7_runner.run_task)
and episode `ep` is rendered; the replayed outcome is checked against the logged E7 row -> gifs/replay_check.json.
Picks are made after seeing the rows (exploratory).
  MUJOCO_GL=egl .venv/bin/python scripts/e7_gifs.py <net> <seed> <ep> <name> [arm,arm,...]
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

import e7_runner as ER
from au_gifs import TopDown, label, save_gif, strip, outcome_of

D = ROOT / "archive" / "E7_heldout_family"
OUT = D / "gifs"
SHORT = {"Frozen SNNv2": "Frozen", "Frozen SNNv2@DR3": "DR3-frozen", "Meta SNNv2@DR3": "M10 rule on DR3",
         "ThreshAdapt SNNv2": "ThreshAdapt", "ThreshAdapt gated SNNv2": "D30 gated",
         "Frozen SNNv2@ceil": "ceiling", "Frozen SNNv2@DR4": "DR4 (saw steer)"}
COLS = [[0.15, 0.45, 0.9, 1], [0.0, 0.65, 0.3, 1], [0.9, 0.3, 0.1, 1], [0.6, 0.2, 0.7, 1],
        [0.8, 0.6, 0.0, 1], [0.1, 0.1, 0.1, 1], [0.5, 0.5, 0.5, 1]]


def logged(arm, net, seed, ep):
    for r in csv.DictReader(open(D / "eval" / "episodes_steer_bias.csv")):
        if r["controller"] == arm and int(r["net"]) == net and int(r["seed"]) == seed and int(r["ep"]) == ep:
            return r
    return None


def replay(arm, a, net, seed, ep, col, stride, w=200):
    import torch
    torch.set_num_threads(1)
    from p2_shifts import make_env_cfg, make_env
    from p2_runner import env_seed_of
    from nmc.controllers.snn_v2 import build_controller, snn_v2_path
    from nmc.controllers.meta_plastic_v2 import register
    register()
    spec = [u for u in ER.units("steer_bias") if u[0] == net and u[1] == seed][0][2]
    params = dict(a.get("params", {}))
    if "theta_file" in params:
        params["theta"] = json.loads((ROOT / params.pop("theta_file")).read_text())["theta"]
    ck = a.get("ckpt")
    ckpt = snn_v2_path(net) if ck is None else ROOT / ck.format(net=net)
    env = make_env(spec["shift"], make_env_cfg(spec["shift"], spec["severity"], spec["onset_s"], **spec["params"]))
    ctrl = build_controller(a["base"], ckpt, seed=seed, **params)
    frames, res = [], None
    for e in range(ep + 1):
        obs, _ = env.reset(seed=env_seed_of(seed, e, spec["layout"], spec["layout_id"], spec["layout_map"]))
        ctrl.reset_episode()
        td = TopDown(env, w, col) if e == ep else None
        steps, coll, kind = 0, False, ""
        while True:
            act = ctrl.act(obs)
            obs, r, term, trunc, info = env.step(act)
            ctrl.observe(r, obs, term or trunc)
            steps += 1
            if info.get("collision"):
                coll, kind = True, info.get("collision_kind") or ""
            if td is not None:
                td.add(env)
                if steps % stride == 0 or steps == 1 or term or trunc:
                    lines = [SHORT.get(arm, arm), f"t={env.t:4.1f}s act={'FLRB'[act]}" + (" bias ON" if env._shifted else "")]
                    if hasattr(ctrl, "drift"):
                        lines.append(f"dW/W0={ctrl.drift():.3f}")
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
    del ctrl, env
    gc.collect()
    return frames, res


def main():
    net, seed, ep, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    arms = json.loads((D / "eval_arms.json").read_text())
    want = sys.argv[5].split(",") if len(sys.argv) > 5 else list(arms)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {k: logged(k, net, seed, ep) for k in want}
    stride = max(2, int(np.ceil(max(int(r["steps"]) for r in rows.values() if r) / 80)))
    panels, checks = [], []
    for i, k in enumerate(want):
        fr, res = replay(k, arms[k], net, seed, ep, COLS[i % len(COLS)], stride)
        lg = rows[k]
        ok = lg is not None and all(str(res[q]) == lg[q] for q in res)
        checks.append({"gif": name, "arm": k, "replay": res, "logged": {q: lg[q] for q in res} if lg else None, "match": ok})
        panels.append(fr)
        print(k, res, "match" if ok else "MISMATCH", flush=True)
    n = max(len(p) for p in panels)
    panels = [p + [p[-1]] * (n - len(p)) for p in panels]
    frames = [np.concatenate([p[j] for p in panels], axis=1) for j in range(n)]
    size = save_gif(frames, OUT / f"{name}.gif", dur=110)
    strip(frames, OUT / f"{name}_strip.png", k=6)
    print(f"{name}.gif {size / 1e3:.0f} KB, {n} frames")
    cp = OUT / "replay_check.json"
    allc = json.loads(cp.read_text()) if cp.exists() else []
    allc = [c for c in allc if c["gif"] != name] + checks
    cp.write_text(json.dumps(allc, indent=1))


if __name__ == "__main__":
    main()
