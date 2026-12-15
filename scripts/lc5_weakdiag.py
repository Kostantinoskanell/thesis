"""L-C5 weak-leg diagnostic (descriptive): S_star walking fwd 0.6 m/s for 10 s, nominal vs RL x0.6. Reports the
fraction of RL-joint torque samples at the (scaled) limit, mean |RL torque| and forward speed.
Writes archive/LC5_terrain_walker_stack/results/weakdiag.json."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import lc5_core as L
from nmc.locomotion import terrain_mujoco as TM

out = {}
for cond in ("nominal", "weakRL"):
    env = L.make_sstar_env("floor", cond)
    b = env.bot
    b.reset(); b.set_command(0.6, 0, 0)
    rl = [i for i, n in enumerate(TM.MJ_JOINTS) if n.startswith("RL_")]
    sat, tau_abs, vx = [], [], []
    for t in range(500):
        b.step()
        tau = b.d.ctrl[rl]
        qd = np.clip(b.d.qvel[b.vadr][rl], -TM.VLIM, TM.VLIM)
        hi = np.minimum(b.sat[rl] * (1 - qd / TM.VLIM), b.elim[rl]); lo = np.maximum(b.sat[rl] * (-1 - qd / TM.VLIM), -b.elim[rl])
        sat.append(np.mean((tau >= hi - 1e-6) | (tau <= lo + 1e-6))); tau_abs.append(np.abs(tau).mean())
        if t >= 100: vx.append(b.base_state()["vx"])
    out[cond] = dict(rl_sat_frac=float(np.mean(sat)), rl_mean_abs_tau=float(np.mean(tau_abs)), vx=float(np.mean(vx)),
                     rl_limit_nm=float(b.elim[rl][0]), rl_kp=float(b.kp[rl][0]))
    print(cond, out[cond])
json.dump(out, open(os.path.join(ROOT, "archive", "LC5_terrain_walker_stack", "results", "weakdiag.json"), "w"), indent=1)
