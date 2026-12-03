"""AU audit: does every R4 shift change dynamics/observations as documented, and from the documented onset?

For each registered shift at its R4_CHOSEN severity (onset 3 s) we run the env with a fixed scripted
action sequence and the same reset seed as a 'none' run, and report: first decision index where the
observation differs from 'none' (should be the onset decision, 75/76), effect sizes after onset
(yaw rate under 'forward', forward speed, trunk height, lidar change, executed-command lag), and for
terrain the friction coefficient of the actual foot-floor contacts. Read-only; new file.
  .venv/bin/python scripts/au_shift_sanity.py
"""
import os, sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from p2_shifts import make_env_cfg, make_env, R4_CHOSEN

SEED = 4242
N = 200                                    # 8 s; onset 3 s = decision 75
# scripted: forward 0-99, left 100-124, right 125-149, brake 150-174, forward 175-199
ACTS = [0] * 100 + [1] * 25 + [2] * 25 + [3] * 25 + [0] * 25


def run(shift, sev, params=None):
    env = make_env(shift, make_env_cfg(shift, sev, 3.0, **(params or {})))
    obs, _ = env.reset(seed=SEED)
    rec = {"obs": [], "yaw_rate": [], "vx": [], "h": [], "cmd": [], "fric": [], "fell": None, "coll": None}
    for k, a in enumerate(ACTS):
        obs, r, term, trunc, info = env.step(a)
        s = env.bot.base_state()
        rec["obs"].append(obs.copy()); rec["yaw_rate"].append(s["yaw_rate"]); rec["vx"].append(s["vx"])
        rec["h"].append(s["height"]); rec["cmd"].append(np.array(env.bot.cmd).copy())
        fr = [env.data.contact[i].friction[0] for i in range(env.data.ncon)
              if env._floor_geom in (env.data.contact[i].geom1, env.data.contact[i].geom2)]
        rec["fric"].append(np.mean(fr) if fr else np.nan)
        if term or trunc:
            rec["fell"], rec["coll"] = info["fell"], info["collision"]
            rec["end"] = k
            break
    env.close()
    for k in rec:
        if isinstance(rec[k], list):
            rec[k] = np.array(rec[k])
    return rec


def main():
    base = run("none", 0.0)
    out = {}
    shifts = ["steer_bias", "cmd_latency", "lidar_yaw", "range_noise", "lidar_stale", "scan_rate",
              "actuator_asym", "torque_loss", "payload", "terrain", "sensor_bias", "sensor"]
    sev = dict(R4_CHOSEN); sev.update({"sensor_bias": 1.5, "sensor": 0.2})
    for sh in shifts:
        r = run(sh, sev[sh])
        n = min(len(r["obs"]), len(base["obs"]))
        d = np.abs(r["obs"][:n] - base["obs"][:n]).max(axis=1)
        first = int(np.argmax(d > 0)) if (d > 0).any() else None
        dc = np.abs(r["cmd"][:n] - base["cmd"][:n]).max(axis=1)
        firstc = int(np.argmax(dc > 0)) if (dc > 0).any() else None
        post = slice(80, min(n, 100))           # forward segment after onset
        lid = np.abs(r["obs"][76:n, :32] - base["obs"][76:n, :32]).mean()
        res = {"severity": sev[sh], "first_obs_diff_decision": first, "first_cmd_diff_decision": firstc,
               "yaw_rate_fwd_post": float(np.mean(r["yaw_rate"][post])), "yaw_rate_fwd_post_none": float(np.mean(base["yaw_rate"][post])),
               "vx_fwd_post": float(np.mean(r["vx"][post])), "vx_fwd_post_none": float(np.mean(base["vx"][post])),
               "height_post": float(np.mean(r["h"][80:n])), "height_post_none": float(np.mean(base["h"][80:n])),
               "lidar_absdiff_post": float(lid), "contact_fric_pre": float(np.nanmean(r["fric"][10:70])),
               "contact_fric_post": float(np.nanmean(r["fric"][80:n])), "ended_at": r.get("end"),
               "fell": r["fell"], "coll": r["coll"],
               "yaw_rate_left_seg": float(np.mean(r["yaw_rate"][105:min(n, 125)])) if n > 110 else None,
               "yaw_rate_left_seg_none": float(np.mean(base["yaw_rate"][105:125])),
               "yaw_rate_right_seg": float(np.mean(r["yaw_rate"][130:min(n, 150)])) if n > 135 else None,
               "yaw_rate_right_seg_none": float(np.mean(base["yaw_rate"][130:150])),
               "yaw_rate_brake_seg": float(np.mean(r["yaw_rate"][155:min(n, 175)])) if n > 160 else None}
        if sh == "cmd_latency":   # lag of the executed command vs the issued action
            cmds = r["cmd"][:n, 2]
            iss = np.array([{0: 0, 1: 1, 2: -1, 3: 0}[a] for a in ACTS[:n]], float)
            # first decision with executed omega=+1 after the left segment starts at 100
            ex = np.where(np.isclose(cmds, 1.0))[0]
            res["first_left_executed"] = int(ex[0]) if len(ex) else None
        out[sh] = res
        print(sh, json.dumps(res), flush=True)
    od = ROOT / "archive" / "AU_experiment_audit"; od.mkdir(parents=True, exist_ok=True)
    (od / "shift_sanity.json").write_text(json.dumps(out, indent=1))
    # walker yaw-rate tracking at the commands steer_bias produces (vx, wz) for 3 s each
    env = make_env("none", make_env_cfg("none", 0.0)); env.reset(seed=SEED)
    trk = {}
    for vx, wz in [(0.6, 0.7), (0.3, 1.7), (0.3, 1.0), (0.3, -0.3), (0.0, 0.7), (0.6, 0.0)]:
        env.reset(seed=SEED)
        ys = []
        for k in range(75):
            env.bot.set_command(vx, 0.0, wz)
            for _ in range(env._ticks_per_step):
                env.bot.step()
            ys.append(env.bot.base_state()["yaw_rate"])
        trk[f"vx{vx}_wz{wz}"] = float(np.mean(ys[25:]))
    env.close()
    print("walker yaw tracking (cmd -> measured):", trk)
    out["walker_yaw_tracking"] = trk
    (od / "shift_sanity.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
