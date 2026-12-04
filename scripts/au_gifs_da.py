"""AU audit: D-A tier-1 GIF (P1 setting: old nets, LiDAR dropout 0.20 = beams 8-13 dead from t = 0.5 s).
Float Frozen vs 'Frozen dev L8' (8-level linear programming, no learning) vs 'e-prop dev L8', net 2, unit seed
7000, episode 0, replayed with scripts/powered_retest (build, env_cfg) and checked against grid_t1 rows.
  MUJOCO_GL=egl .venv/bin/python scripts/au_gifs_da.py
"""
import csv, json, math, os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, torch
from au_gifs import TopDown, label, save_gif, strip, compose, OUT
import powered_retest as pr
from nmc.envs.go2_nav_env import Go2NavEnv

NET, SEED, EP = 2, 7000, 0
ARMS = [("Frozen SNN", [0.15, 0.45, 0.9, 1]), ("Frozen dev L8 SNN", [0.69, 0.49, 0.0, 1]), ("e-prop dev L8 SNN", [0.9, 0.3, 0.1, 1])]
rows = {(r["controller"], int(r["net"]), int(r["seed"]), int(r["ep"])): r
        for r in csv.DictReader(open(ROOT / "archive/DA_device_plasticity/grid_t1/episodes_grid_t1.csv"))}
torch.set_num_threads(1)
stride = max(2, math.ceil(max(int(rows[(a, NET, SEED, EP)]["steps"]) for a, _ in ARMS) / 90))
per, checks = [], {}
for name, col in ARMS:
    env = Go2NavEnv(pr.env_cfg("sensor", 0.2)); ctrl = pr.build(name, NET, SEED)
    obs, _ = env.reset(seed=SEED * 100 + EP); td = TopDown(env, 250, col); fr = []
    steps, coll, kind = 0, False, ""
    while True:
        a = ctrl.act(obs); obs, r, term, trunc, info = env.step(a); ctrl.observe(r, obs, term or trunc)
        steps += 1; td.add(env)
        if info.get("collision"):
            coll, kind = True, info.get("collision_kind") or ""
        if steps % stride == 0 or steps == 1 or term or trunc:
            ln = [name, f"t={env.t:4.1f}s act={'FLRB'[a]}" + (" dropout ON" if env._dead_beams is not None else "")]
            if term or trunc:
                ln.append("REACHED" if info["reached"] else (f"COLLISION ({kind})" if coll else ("FELL" if info["fell"] else "TIMEOUT")))
            fr.append(label(td(env), ln))
        if term or trunc:
            break
    res = {"reached": int(info["reached"]), "collision": int(coll), "collision_kind": kind, "fell": int(info["fell"]), "steps": steps}
    lg = rows[(name, NET, SEED, EP)]
    want = {k: (lg[k] if k == "collision_kind" else int(lg[k])) for k in res}
    checks[name] = {"replayed": res, "logged": want, "match": res == want}
    print(name, res, "MATCH" if res == want else f"MISMATCH {want}", flush=True)
    td.close(); env.close(); per.append(fr)
od = OUT / "DA_device_plasticity"; od.mkdir(parents=True, exist_ok=True)
frames = compose(per)
s = save_gif(frames, od / "da_frozen_vs_dev_L8_net2_seed7000_ep0.gif"); strip(frames, od / "da_frozen_vs_dev_L8_net2_seed7000_ep0_strip.png")
print(s)
(OUT / "replay_check_da.json").write_text(json.dumps(checks, indent=1))
