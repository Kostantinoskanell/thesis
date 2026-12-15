"""T1C C1 video gate: MuJoCo kinematic replay of recorded Isaac episodes (t1c_eval --record) for command cells
(<terrain>__<command>), GIF + 6-frame strip + gait diagnostics, and an index with VERDICT placeholders (written by
hand after viewing). Selection rule (fixed in PLAN before viewing): recorded episode k (default 0 = the first
recorded episode of the cell). The GIF status line shows the commanded vs achieved body-frame velocity.

  python scripts/t1c_clips.py --dir assets/t1_terrain/t1c/c1 --tag c1_7101 --arms S_star,teacher \
     --cells flat__yawp10,flat__bwd06 --out archive/T1C_walker_checks/clips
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


def quat_yaw(q):  # Isaac (w, x, y, z)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def body_vel(traj, i, T):
    dt = float(traj["dt"])
    p = traj["pos"][i, :T]
    yaw = np.unwrap(quat_yaw(traj["quat"][i, :T]))
    v = np.gradient(p[:, :2], dt, axis=0)
    c, s = np.cos(yaw), np.sin(yaw)
    vb = np.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]], 1)
    wz = np.gradient(yaw, dt)
    return vb, wz, yaw


def render_one(job):
    import mujoco
    from PIL import Image, ImageDraw
    from nmc.locomotion.terrain_mujoco import I2M, ISAAC_JOINTS, build_model, load_tiles
    from t1_gait import analyse
    from t1_render import font

    traj_path, tiles_path, cell, k, label, out, w, h, stride = job
    traj = np.load(traj_path, allow_pickle=False)
    tile = load_tiles(tiles_path)[cell]
    idx = [j for j, c in enumerate(traj["cells"]) if str(c) == cell]
    i = idx[min(k, len(idx) - 1)]
    assert [str(n) for n in traj["joint_names"]] == ISAAC_JOINTS
    on = traj["ep_on"][i]
    n_live = int(on.sum()) if not on.all() else len(on)
    dt = float(traj["dt"])
    tc = float(traj["t_cross"][i])            # here: time the base left the 3.25 m scoring window (-1 = never)
    end = min(n_live, int(tc / dt) + int(1.0 / dt)) if tc > 0 else n_live
    cmd = traj["cmd"][i]
    vb, wz, yaw = body_vel(traj, i, end)
    S = slice(min(100, end // 4), end)
    ach = dict(vx=float(vb[S, 0].mean()), vy=float(vb[S, 1].mean()), wz=float(wz[S].mean()),
               yaw_total_deg=float(np.degrees(yaw[end - 1] - yaw[0])),
               disp_m=float(np.linalg.norm(traj["pos"][i, end - 1, :2] - traj["pos"][i, 0, :2])))
    met, contact, clear, base_h, prog, _ = analyse(traj, i, tile)
    m = build_model(tile["h"], tile["x0"], tile["y0"], tile["res"], physics=False, offwidth=640, offheight=480)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, height=h, width=w)
    f1, f2 = font(max(14, w // 34)), font(max(12, w // 42))
    fell = bool(traj["fall"][i])
    frames = []
    for t in range(0, max(end, 1), stride):
        d.qpos[0:3] = traj["pos"][i, t]
        d.qpos[3:7] = traj["quat"][i, t]
        d.qpos[7:19] = traj["q"][i, t][I2M]
        mujoco.mj_forward(m, d)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = d.qpos[0:3] + np.array([0.0, 0, -0.05])
        cam.distance, cam.azimuth, cam.elevation = 2.6, 100.0, -22
        r.update_scene(d, camera=cam)
        im = Image.fromarray(r.render())
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, w, 44 if h >= 300 else 34], fill=(0, 0, 0))
        dr.text((8, 3), f"{label} | {cell}", fill=(255, 255, 255), font=f1)
        tt = min(t, end - 1)
        st = (f"t={t*dt:4.1f}s cmd({cmd[0]:+.1f},{cmd[1]:+.1f},{cmd[2]:+.1f}) "
              f"v({vb[tt, 0]:+.2f},{vb[tt, 1]:+.2f},{wz[tt]:+.2f})")
        if fell and t + stride >= end:
            st += " FELL"
        dr.text((8, 24 if h >= 300 else 18), st, fill=(255, 120, 120) if fell else (120, 255, 120), font=f2)
        frames.append(im)
    r.close()
    pal = frames[0].quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(out, save_all=True, append_images=q[1:], duration=int(1000 * dt * stride), loop=0, optimize=True)
    sel = np.linspace(0, len(frames) - 1, 6).astype(int)
    strip = Image.new("RGB", (w * 3, h * 2))
    for n, j in enumerate(sel):
        strip.paste(frames[j], ((n % 3) * w, (n // 3) * h))
    strip.save(out.replace(".gif", "_strip.png"))
    swing_cm = [round(float(np.percentile(clear[S, f][~contact[S, f]], 90) * 100), 1) if (~contact[S, f]).any() else 0.0
                for f in range(4)]
    return dict(gif=os.path.basename(out), arm=label, cell=cell, env=int(traj["envs"][i]), fell=fell,
                t_window_end=round(tc, 2), cmd=[float(x) for x in cmd],
                achieved={k_: round(v, 3) for k_, v in ach.items()}, duty=met["duty"], stride_hz=met["stride_hz"],
                swing_clear_p90_cm=swing_cm, base_h_median=met["base_h_median"], stance_slip_ms=met["stance_slip_ms"],
                diag_agree=met["diag_agree"], lateral_agree=met["lateral_agree"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--tiles", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--w", type=int, default=360)
    ap.add_argument("--h", type=int, default=270)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tiles = a.tiles or os.path.join(a.dir, f"tiles_{a.tag}.npz")
    jobs = []
    for arm in a.arms.split(","):
        for c in a.cells.split(","):
            jobs.append((os.path.join(a.dir, "traj", f"{a.tag}_{arm}.npz"), tiles, c, a.k, arm,
                         os.path.join(a.out, f"{a.tag}_{arm}_{c}.gif"), a.w, a.h, a.stride))
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(render_one, jobs))
    json.dump(res, open(os.path.join(a.out, f"clips_{a.tag}.json"), "w"), indent=1)
    L = [f"# T1C C1 video gate clips `{a.tag}`", "",
         "MuJoCo kinematic replay of Isaac episodes; recorded episode k = %d of each cell (rule fixed in PLAN.md)." % a.k,
         "Achieved = body-frame mean over the clip after 2 s; duty / touch-down Hz per foot FL, FR, RL, RR; swing = 90th "
         "percentile foot clearance in swing.", "",
         "| gif | cmd (vx, vy, wz) | achieved (vx, vy, wz) | yaw turned | duty | touch-down Hz | swing cm | base h | fell | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r_ in res:
        A = r_["achieved"]
        L.append(f"| {r_['gif']} | {tuple(round(x, 2) for x in r_['cmd'])} | ({A['vx']:+.2f}, {A['vy']:+.2f}, {A['wz']:+.2f}) | "
                 f"{A['yaw_total_deg']:.0f} deg | {r_['duty']} | {r_['stride_hz']} | {r_['swing_clear_p90_cm']} | "
                 f"{r_['base_h_median']} | {r_['fell']} | VERDICT |")
    open(os.path.join(a.out, f"index_{a.tag}.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
