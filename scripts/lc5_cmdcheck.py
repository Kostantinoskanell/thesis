"""L-C5 command-interface check: each navigator action (env ACTIONS table) held for 4 s on open flat floor,
S_star (SStarBot, arena, obstacles parked) vs L9 t2c_sp (Go2RLWalker). Reports mean body vx and yaw rate over the
last 2 s and the sign of the yaw change. Writes archive/LC5_terrain_walker_stack/results/cmdcheck.json."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import lc5_core as L
from nmc.envs.go2_nav_env import ACTIONS


def run(bot, cmd, n=200):
    bot.reset()
    bot.set_command(*cmd)
    vx, wz, yaw0 = [], [], bot.base_state()["yaw"]
    yaws = [yaw0]
    for t in range(n):
        s = bot.step()
        yaws.append(s["yaw"])
        if t >= n // 2:
            vx.append(s["vx"]); wz.append(s["yaw_rate"])
    dyaw = float(np.sum(np.angle(np.exp(1j * np.diff(yaws)))))
    return dict(vx=float(np.mean(vx)), wz=float(np.mean(wz)), dyaw_total=dyaw, z=float(s["height"]))


def main():
    out = {}
    for scan in ("floor",):
        env = L.make_sstar_env(scan, "nominal")
        for a, cmd in ACTIONS.items():
            out[f"sstar|{a}"] = dict(cmd=cmd, **run(env.bot, cmd))
            print("sstar", a, cmd, out[f"sstar|{a}"], flush=True)
        env.close()
    from nmc.locomotion.l9_io import load_policy
    env = L.make_l9_env("nominal")
    pol = load_policy(L.L9_CKPT.format(k=0))
    import lc_core
    env.bot.policy = lc_core.WalkerAdapter(pol)
    for a, cmd in ACTIONS.items():
        pol.reset(1)
        out[f"l9|{a}"] = dict(cmd=cmd, **run(env.bot, cmd))
        print("l9", a, cmd, out[f"l9|{a}"], flush=True)
    json.dump(out, open(os.path.join(ROOT, "archive", "LC5_terrain_walker_stack", "results", "cmdcheck.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
