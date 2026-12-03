"""AU audit: are moving-obstacle collisions avoidable?

A) spawn test: for every env seed, the kinematic robot (L-C arm a) holds ONE constant action
   (forward / left / right / brake) from t = 0; we record the first collision time per action.
   If all four collide within 2 s, the episode is 'unavoidable from spawn' for the 4-action set.
B) counterfactual: replay logged L-C arm-a (kinematic, perfect tracking) episodes that ended in a
   dynamic collision (frozen SNN v2 navigator, lc_core semantics), check the replay reproduces the
   logged outcome, then from L seconds before the contact try 16 two-phase action sequences
   (a1 for 0.5 s, then a2) and ask whether any survives until 1.5 s after the original contact time.
   Also logs the contact geometry (obstacle bearing in the robot frame, closing speeds).
  .venv/bin/python scripts/au_dyn_collision.py spawn --seeds 14000-16999
  .venv/bin/python scripts/au_dyn_collision.py cf --max 120
"""
import gc, json, os, sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
OUT = ROOT / "archive" / "AU_experiment_audit"


def make_kin_env():
    from p2_shifts import make_env, make_env_cfg
    from lc_core import install_kinematic
    env = make_env("none", make_env_cfg("none", 0.0))
    install_kinematic(env)
    return env


def snapshot(env):
    d = env.data
    return {"qpos": d.qpos.copy(), "qvel": d.qvel.copy(), "mocap": d.mocap_pos.copy(), "time": d.time,
            "t": env.t, "vel": [x["vel"].copy() for x in env._active_d], "pgd": env._prev_goal_dist,
            "cmd": np.array(env.bot.cmd).copy()}


def restore(env, s):
    import mujoco
    d = env.data
    d.qpos[:] = s["qpos"]; d.qvel[:] = s["qvel"]; d.mocap_pos[:] = s["mocap"]; d.time = s["time"]
    env.t = s["t"]; env._prev_goal_dist = s["pgd"]
    for x, v in zip(env._active_d, s["vel"]):
        x["vel"] = v.copy()
    env.bot.set_command(*s["cmd"])
    mujoco.mj_forward(env.model, d)


def roll(env, seq, n_steps):
    """returns (outcome, steps) ; outcome in collision_static/collision_dynamic/reached/alive"""
    for k in range(n_steps):
        a = seq(k)
        _, _, term, trunc, info = env.step(a)
        if info["collision"]:
            return "coll_" + (info["collision_kind"] or ""), k + 1
        if info["reached"]:
            return "reached", k + 1
        if trunc:
            return "alive", k + 1
    return "alive", n_steps


def spawn(args):
    a, b = map(int, args.seeds.split("-"))
    env = make_kin_env()
    rows = []
    for s in range(a, b + 1):
        r = {"seed": s}
        for act in range(4):
            env.reset(seed=s)
            out, k = roll(env, lambda _: act, 100)        # 4 s
            r[f"a{act}"] = (out, round(k * 0.04, 2))
        rows.append(r)
        if s % 250 == 0:
            print(s, flush=True)
    env.close()
    early = lambda r, T: all(r[f"a{i}"][0].startswith("coll_dyn") and r[f"a{i}"][1] <= T for i in range(4))
    summ = {"n": len(rows), "brake_hit_dyn_le2s": sum(r["a3"][0] == "coll_dynamic" and r["a3"][1] <= 2 for r in rows),
            "brake_hit_dyn_le4s": sum(r["a3"][0] == "coll_dynamic" for r in rows),
            "all4_hit_dyn_le2s": sum(early(r, 2.0) for r in rows),
            "all4_hit_dyn_le3s": sum(early(r, 3.0) for r in rows),
            "all4_hit_any_le4s": sum(all(r[f"a{i}"][0].startswith("coll") for i in range(4)) for r in rows)}
    print(summ)
    (OUT / f"dyn_spawn_{args.seeds}.json").write_text(json.dumps({"summary": summ, "rows": rows}))


SEQS = [(a1, a2) for a1 in range(4) for a2 in range(4)]
LOOKBACK = [0.4, 0.8, 1.2, 1.6, 2.0, 3.0]


def cf(args):
    import torch
    torch.set_num_threads(1)
    from nmc.controllers.snn_v2 import SNNv2Controller, snn_v2_path
    rows = [json.loads(l) for l in open(ROOT / "archive/LC_full_stack/results/episodes.jsonl")]
    sel = [r for r in rows if r["arm"] == "a_kin" and r["collision"] and r["kind"] == "dynamic"]
    sel = sel[:: max(1, len(sel) // args.max)][: args.max]
    env = make_kin_env()
    res = []
    for r in sel:
        net, seed = r["net"], r["seed"]
        obs, _ = env.reset(seed=seed)
        ctrl = SNNv2Controller(snn_v2_path(net), seed=seed); ctrl.reset_episode()
        snaps, k = [snapshot(env)], 0
        while True:
            a = ctrl.act(obs)
            obs, rew, term, trunc, info = env.step(a)
            ctrl.observe(rew, obs, term or trunc)
            k += 1
            if term or trunc:
                break
            snaps.append(snapshot(env))
        ok = (int(info["collision"]) == r["collision"] and (info["collision_kind"] or "") == r["kind"]
              and k == r["decisions"])
        # contact geometry
        pos, yaw = env._robot_pose()
        best = None
        for x in env._active_d:
            p = env.data.mocap_pos[env._mocap[x["name"]]][:2]
            dd = np.linalg.norm(p - pos)
            if best is None or dd < best[0]:
                best = (dd, p.copy(), x["vel"].copy())
        dd, po, vo = best
        u = (pos - po) / max(dd, 1e-9)                       # obstacle -> robot
        bearing = float(np.degrees(np.arctan2(*(np.array([np.sin(-yaw), np.cos(-yaw)]) * 0 + 0))))  # placeholder
        rel = po - pos
        bearing = float(np.degrees(np.arctan2(rel[1], rel[0]) - yaw))
        bearing = (bearing + 180) % 360 - 180
        vr = np.array([env.data.qvel[0], env.data.qvel[1]])
        g = {"dist": float(dd), "bearing_deg": bearing, "obst_closing": float(vo @ u),
             "robot_closing": float(vr @ (-u)), "robot_speed": float(np.linalg.norm(vr))}
        esc = {}
        for L in LOOKBACK:
            k0 = k - int(round(L / 0.04))
            if k0 < 0:
                esc[str(L)] = None
                continue
            horizon = (k - k0) + int(1.5 / 0.04)
            found = None
            for a1, a2 in SEQS:
                restore(env, snaps[k0])
                out, _ = roll(env, lambda j: a1 if j < 12 else a2, horizon)
                if out in ("alive", "reached"):
                    found = [a1, a2]
                    break
            esc[str(L)] = found
        res.append({"net": net, "seed": seed, "t": r["t"], "replay_ok": ok, "geom": g, "escape": esc})
        print(net, seed, r["t"], ok, {k2: v for k2, v in esc.items()}, json.dumps(g), flush=True)
        del ctrl; gc.collect()
    env.close()
    (OUT / "dyn_counterfactual.json").write_text(json.dumps(res, indent=0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode"); ap.add_argument("--seeds", default="14000-16999"); ap.add_argument("--max", type=int, default=120)
    a = ap.parse_args()
    {"spawn": spawn, "cf": cf}[a.mode](a)
