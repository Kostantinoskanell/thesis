"""AV pre-registration sanity of the looming reflex (throw-away env seeds 5,990,000-5,990,009, Frozen SNN v2
net 0, reflex in SHADOW mode: threats computed, Frozen action executed). Per config: fraction of decisions with
a threat, and how many moving collisions had a threat 2.0-0.2 s before impact. Worlds: no movers / base / fast x5.
Output printed; archived as archive/AV_avoidability/reflex_sanity.json."""
import sys, json
sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
import numpy as np, torch
torch.set_num_threads(1)
import e4_runner as E4
from p2_shifts import make_env, make_env_cfg
from nmc.controllers.looming_reflex import LoomingReflex
cfgs = {f"k{k}_e{e}_t{t}": {"response": "brake", "ttc_s": t, "e_thr": e, "k": k} for k in (3, 6) for e in (0.15, 0.3, 0.5) for t in (1.0, 2.0)}
res = {}
for nd, sh, sev in ((0, "none", 0), (3, "none", 0), (3, "fast_movers", 5.0)):
    cfg = make_env_cfg(sh, sev, 3.0); cfg.n_dynamic_obstacles = nd
    env = make_env(sh, cfg)
    ctrl, _, _ = E4.build(E4.F, {}, 0, 59900, env)
    rfs = {n: LoomingReflex(ctrl, c, env.dt) for n, c in cfgs.items()}
    trig = {n: 0 for n in cfgs}; pre = {n: 0 for n in cfgs}; steps = 0; nmc = 0
    for ep in range(10):
        obs, _ = env.reset(seed=5_990_000 + ep); ctrl.reset_episode(); [r.new_episode() for r in rfs.values()]
        hist = []
        while True:
            a = ctrl.act(obs)
            th = {n: r.threat(obs) is not None for n, r in rfs.items()}
            hist.append(th)
            obs, r, te, tr, info = env.step(a); ctrl.observe(r, obs, te or tr); steps += 1
            if te or tr: break
        for h in hist:
            for n in cfgs: trig[n] += h[n]
        if info.get("collision_kind") == "dynamic":
            nmc += 1
            for n in cfgs: pre[n] += any(h[n] for h in hist[-50:-5])   # threat in the 2 s .. 0.2 s before impact
    res[f"{sh}_nd{nd}"] = {"steps": steps, "n_moving_coll": nmc, **{n: [round(trig[n] / steps, 3), pre[n]] for n in cfgs}}
    env.close()
from pathlib import Path
Path("archive/AV_avoidability/reflex_sanity.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
