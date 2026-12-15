"""T1C video-gate helper: is the robot stepping or sliding? For one recorded episode (same selection as t1c_clips.py),
per foot from the kinematic replay: clearance percentiles above the tile, the fraction of time the foot is PLANTED
(horizontal foot speed < 0.15 m/s; on a walking gait feet alternate planted / swinging, on a shuffle or a skid they
slide continuously), lift-offs per second (planted -> moving transitions lasting >= 3 ticks), and the median foot speed
while planted. Also renders a close-up strip of 8 consecutive frames (0.08 s apart) from mid-clip, so foot lifts are
visible (the 6-frame overview strips are too coarse for that).

  python scripts/t1c_footcheck.py --dir assets/t1_terrain/t1c/c1 --tag c1_7101 --arms S_star,teacher \
     --cells flat__bwd06 --out archive/T1C_walker_checks/clips
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
FEET = ("FL", "FR", "RL", "RR")


def one(job):
    import mujoco
    from PIL import Image, ImageDraw
    from nmc.locomotion.terrain_mujoco import I2M, build_model, load_tiles
    from t1_gait import FOOT_R, ground
    from t1_render import font
    traj_path, tiles_path, cell, k, label, out = job
    traj = np.load(traj_path, allow_pickle=False)
    tile = load_tiles(tiles_path)[cell]
    idx = [j for j, c in enumerate(traj["cells"]) if str(c) == cell]
    i = idx[min(k, len(idx) - 1)]
    on = traj["ep_on"][i]
    n_live = int(on.sum()) if not on.all() else len(on)
    dt = float(traj["dt"])
    tc = float(traj["t_cross"][i])
    end = min(n_live, int(tc / dt) + int(1.0 / dt)) if tc > 0 else n_live
    m = build_model(tile["h"], tile["x0"], tile["y0"], tile["res"], physics=False, offwidth=640, offheight=480)
    d = mujoco.MjData(m)
    gid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f) for f in FEET]
    fp = np.zeros((end, 4, 3))
    for t in range(end):
        d.qpos[0:3] = traj["pos"][i, t]; d.qpos[3:7] = traj["quat"][i, t]; d.qpos[7:19] = traj["q"][i, t][I2M]
        mujoco.mj_kinematics(m, d)
        fp[t] = d.geom_xpos[gid]
    clear = fp[:, :, 2] - FOOT_R - ground(tile, fp[:, :, 0], fp[:, :, 1])
    sp = np.zeros((end, 4))
    sp[1:] = np.linalg.norm(fp[1:, :, :2] - fp[:-1, :, :2], axis=-1) / dt
    S = slice(min(100, end // 4), end)
    planted = sp[S] < 0.15
    res = {}
    dur = (end - S.start) * dt
    for f in range(4):
        p = planted[:, f]
        # lift-offs: planted -> moving runs of >= 3 ticks
        lifts, run = 0, 0
        for t in range(1, len(p)):
            if not p[t]:
                run += 1
                if run == 3 and p[t - 3]:
                    lifts += 1
            else:
                run = 0
        res[FEET[f]] = dict(clear_p50_cm=round(float(np.percentile(clear[S, f], 50) * 100), 1),
                            clear_p95_cm=round(float(np.percentile(clear[S, f], 95) * 100), 1),
                            planted_frac=round(float(p.mean()), 2), liftoffs_hz=round(lifts / dur, 2),
                            planted_speed_ms=round(float(np.median(sp[S, f][p])) if p.any() else float("nan"), 3),
                            mean_speed_ms=round(float(sp[S, f].mean()), 3))
    # close-up strip: 8 consecutive frames, 4 ticks apart, from the middle of the analysed span
    r = mujoco.Renderer(m, height=270, width=360)
    t0 = max(S.start, (S.start + end) // 2 - 16)
    yaw0 = None
    frames = []
    f2 = font(13)
    for n in range(8):
        t = min(end - 1, t0 + 4 * n)
        d.qpos[0:3] = traj["pos"][i, t]; d.qpos[3:7] = traj["quat"][i, t]; d.qpos[7:19] = traj["q"][i, t][I2M]
        mujoco.mj_forward(m, d)
        q = traj["quat"][i, t]
        yaw = np.degrees(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
        if yaw0 is None:
            yaw0 = yaw
        cam = mujoco.MjvCamera()
        cam.lookat[:] = d.qpos[0:3] + np.array([0, 0, -0.15])
        cam.distance, cam.azimuth, cam.elevation = 1.3, yaw0 + 90.0, -8   # side view of the robot at the strip start
        r.update_scene(d, camera=cam)
        im = Image.fromarray(r.render())
        ImageDraw.Draw(im).text((6, 4), f"{label} {cell} t={t*dt:.2f}s", fill=(255, 255, 255), font=f2)
        frames.append(im)
    r.close()
    strip = Image.new("RGB", (360 * 4, 270 * 2))
    for n, im in enumerate(frames):
        strip.paste(im, ((n % 4) * 360, (n // 4) * 270))
    path = os.path.join(out, f"closeup_{os.path.basename(traj_path)[:-4]}_{cell}.png")
    strip.save(path)
    return dict(arm=label, cell=cell, env=int(traj["envs"][i]), closeup=os.path.basename(path), feet=res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    tiles = os.path.join(a.dir, f"tiles_{a.tag}.npz")
    jobs = [(os.path.join(a.dir, "traj", f"{a.tag}_{arm}.npz"), tiles, c, a.k, arm, a.out)
            for arm in a.arms.split(",") for c in a.cells.split(",")]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, jobs))
    json.dump(res, open(os.path.join(a.out, f"footcheck_{a.tag}.json"), "w"), indent=1)
    for r_ in res:
        print(r_["arm"], r_["cell"], " ".join(
            f"{f}: clr50/95 {v['clear_p50_cm']}/{v['clear_p95_cm']} pl {v['planted_frac']} lift {v['liftoffs_hz']}Hz "
            f"v_pl {v['planted_speed_ms']}" for f, v in r_["feet"].items()))


if __name__ == "__main__":
    main()
