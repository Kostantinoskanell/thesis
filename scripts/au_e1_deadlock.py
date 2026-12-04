"""AU audit: what is an E1 timeout? Replays Frozen SNN v2 E1 timeout episodes (episode 0 of each unit,
PC-2 reference rows archive/P4_dr_ceiling/ref_pc2/e1) and measures how long the robot stands still
(displacement over the last 20 s, fraction of 'brake' actions, longest run of identical actions).
  .venv/bin/python scripts/au_e1_deadlock.py
"""
import csv, gc, json, os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from p2_shifts import make_env_cfg, make_env
from nmc.controllers.snn_v2 import build_controller, snn_v2_path

rows = [r for r in csv.DictReader(open(ROOT / "archive/P4_dr_ceiling/ref_pc2/e1/episodes_e1.csv"))
        if r["controller"] == "Frozen SNNv2" and int(r["ep"]) == 0
        and not (int(r["reached"]) or int(r["collision"]) or int(r["fell"]))]
res = []
for r in rows:
    net, seed, L = int(r["net"]), int(r["seed"]), int(float(r["severity"]))
    env = make_env("trap", make_env_cfg("trap", L, 3.0))
    ctrl = build_controller("Frozen SNNv2", snn_v2_path(net), seed=seed)
    obs, _ = env.reset(seed=seed * 100); ctrl.reset_episode()
    acts, xy = [], []
    while True:
        a = ctrl.act(obs); obs, rew, term, trunc, info = env.step(a); ctrl.observe(rew, obs, term or trunc)
        acts.append(a); xy.append(env._robot_pose()[0].copy())
        if term or trunc:
            break
    acts, xy = np.array(acts), np.array(xy)
    last = slice(len(acts) - 500, None)                     # last 20 s
    run, best = 1, 1
    for i in range(1, len(acts)):
        run = run + 1 if acts[i] == acts[i - 1] else 1; best = max(best, run)
    d = {"net": net, "seed": seed, "layout": L, "steps": len(acts), "replay_timeout": bool(not (info["reached"] or info["collision"] or info["fell"])),
         "disp_last20s_m": float(np.linalg.norm(xy[-1] - xy[-500])), "path_last20s_m": float(np.sum(np.linalg.norm(np.diff(xy[last], axis=0), axis=1))),
         "brake_frac_last20s": float(np.mean(acts[last] == 3)), "act_hist_last20s": np.bincount(acts[last], minlength=4).tolist(),
         "longest_same_action_s": best * 0.04, "final_goal_dist": float(env._goal_distance())}
    res.append(d); print(json.dumps(d), flush=True)
    env.close(); del env, ctrl; gc.collect()
stuck = [d for d in res if d["path_last20s_m"] < 0.5]
summ = {"n": len(res), "replay_timeouts": sum(d["replay_timeout"] for d in res),
        "standstill_last20s(path<0.5m)": len(stuck), "brake_frac_last20s_mean": float(np.mean([d["brake_frac_last20s"] for d in res]))}
print(summ)
(ROOT / "archive/AU_experiment_audit/e1_timeouts.json").write_text(json.dumps({"summary": summ, "rows": res}, indent=0))
