"""I9 video evidence: MuJoCo kinematic replay of recorded Isaac episodes (i9_probe --record) for several drivers on the
SAME spawn (seed, cell, episode k).

* side view: scripts/t1c_clips.render_one (GIF + 6-frame strip + gait numbers), unchanged;
* top-down view (this file): fixed overhead camera over the episode's path, the base trail drawn into the scene
  (small spheres every 2 steps) and a heading arrow; status line with the yaw rate. GIF + 6-frame strip;
* one trail figure per cell: base path (lateral axis magnified), heading and yaw rate vs time, all drivers overlaid.

  python scripts/i9_clips.py --dir assets/t1_terrain/i9/s2 --tag i9s2_9101 --arms S_star,teacher,p_mlp_ref \
     --cells flat__fwd06,flat__yawp05 --out archive/I9_yaw_wobble/clips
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

from t1c_clips import body_vel, quat_yaw, render_one  # noqa: E402

COLS = {"S_star": (37, 125, 224), "teacher": (244, 114, 48), "p_mlp_ref": (0, 184, 148)}


def episode(traj, cell, k):
    idx = [j for j, c in enumerate(traj["cells"]) if str(c) == cell]
    i = idx[min(k, len(idx) - 1)]
    on = traj["ep_on"][i]
    n_live = int(on.sum()) if not on.all() else len(on)
    dt = float(traj["dt"])
    tc = float(traj["t_cross"][i])
    end = min(n_live, int(tc / dt) + int(1.0 / dt)) if tc > 0 else n_live
    return i, end, dt


def render_topdown(job):
    import mujoco
    from PIL import Image, ImageDraw
    from nmc.locomotion.terrain_mujoco import I2M, build_model, load_tiles
    from t1_render import font

    traj_path, tiles_path, cell, k, label, out, w, h, stride = job
    traj = np.load(traj_path, allow_pickle=False)
    tile = load_tiles(tiles_path)[cell]
    i, end, dt = episode(traj, cell, k)
    vb, wz, yaw = body_vel(traj, i, end)
    P = traj["pos"][i, :end]
    m = build_model(tile["h"], tile["x0"], tile["y0"], tile["res"], physics=False, offwidth=640, offheight=480)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, height=h, width=w, max_geom=4000)
    f1, f2 = font(max(14, w // 34)), font(max(12, w // 42))
    lo, hi = P[:, :2].min(0), P[:, :2].max(0)
    centre = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, float(P[:, 2].min()) - 0.3])
    extent = max(hi[0] - lo[0], hi[1] - lo[1], 1.2) + 1.2
    rgba = np.array([*[c / 255 for c in COLS.get(label, (230, 30, 30))], 1.0], dtype=np.float32)
    frames = []
    cmd = traj["cmd"][i]
    for t in range(0, max(end, 1), stride):
        d.qpos[0:3] = traj["pos"][i, t]
        d.qpos[3:7] = traj["quat"][i, t]
        d.qpos[7:19] = traj["q"][i, t][I2M]
        mujoco.mj_forward(m, d)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = centre
        cam.distance, cam.azimuth, cam.elevation = extent / (2 * np.tan(np.radians(45 / 2))), 90.0, -89.9
        r.update_scene(d, camera=cam)
        sc = r.scene
        for tt in range(0, t + 1, 2):
            if sc.ngeom >= sc.maxgeom - 2:
                break
            p = traj["pos"][i, tt].copy(); p[2] += 0.12
            mujoco.mjv_initGeom(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.012, 0, 0]), p,
                                np.eye(3).flatten(), rgba)
            sc.ngeom += 1
        p0 = traj["pos"][i, t].copy(); p0[2] += 0.25
        yy = quat_yaw(traj["quat"][i, t])
        p1 = p0 + np.array([0.45 * np.cos(yy), 0.45 * np.sin(yy), 0.0])
        if sc.ngeom < sc.maxgeom:
            g = sc.geoms[sc.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                                np.array([1.0, 0.85, 0.1, 1.0], dtype=np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.02, p0, p1)
            sc.ngeom += 1
        im = Image.fromarray(r.render())
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, w, 44 if h >= 300 else 34], fill=(0, 0, 0))
        dr.text((8, 3), f"{label} | {cell} | top-down, trail + heading", fill=(255, 255, 255), font=f1)
        tt_ = min(t, end - 1)
        dr.text((8, 24 if h >= 300 else 18),
                f"t={t*dt:4.1f}s cmd wz {cmd[2]:+.1f}  wz {wz[tt_]:+.2f}  heading {np.degrees(yaw[tt_] - yaw[0]):+5.1f} deg",
                fill=(120, 255, 120), font=f2)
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
    S = slice(min(100, end // 4), end)
    return dict(gif=os.path.basename(out), arm=label, cell=cell, env=int(traj["envs"][i]), fell=bool(traj["fall"][i]),
                wz_mean=float(wz[S].mean()), wz_rms_err=float(np.sqrt(((wz[S] - cmd[2]) ** 2).mean())),
                heading_range_deg=float(np.degrees(np.ptp(yaw[S] - np.linspace(yaw[S][0], yaw[S][-1], len(yaw[S]))))),
                yaw_total_deg=float(np.degrees(yaw[end - 1] - yaw[0])), t_end=round(end * dt, 2))


def trail_figure(trajs, cell, k, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hexcol = {"S_star": "#257de0", "teacher": "#f47230", "p_mlp_ref": "#00b894"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for lab, traj in trajs.items():
        i, end, dt = episode(traj, cell, k)
        vb, wz, yaw = body_vel(traj, i, end)
        P = traj["pos"][i, :end, :2] - traj["pos"][i, 0, :2]
        c = hexcol.get(lab, None)
        ls = "-" if lab in hexcol else "--"
        ax[0].plot(P[:, 0], P[:, 1], color=c, lw=1.6, ls=ls, label=lab)
        tt = np.arange(end) * dt
        ax[1].plot(tt, np.degrees(yaw - yaw[0]), color=c, lw=1.4, ls=ls, label=lab)
        ax[2].plot(tt, wz, color=c, lw=1.0, ls=ls, label=lab)
    ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("y (m)")
    ax[0].set_title(f"{cell}: base path (axes not equal: lateral magnified)", fontsize=10)
    ax[1].set_xlabel("t (s)"); ax[1].set_ylabel("heading change (deg)"); ax[1].set_title("heading", fontsize=10)
    ax[2].set_xlabel("t (s)"); ax[2].set_ylabel("yaw rate (rad/s)"); ax[2].set_title("yaw rate", fontsize=10)
    for a in ax:
        a.grid(alpha=0.25); a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--w", type=int, default=360)
    ap.add_argument("--h", type=int, default=270)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--no-side", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tiles = os.path.join(a.dir, f"tiles_{a.tag}.npz")
    jobs_td, jobs_side = [], []
    for arm in a.arms.split(","):
        tp = os.path.join(a.dir, "traj", f"{a.tag}_{arm}.npz")
        for c in a.cells.split(","):
            jobs_td.append((tp, tiles, c, a.k, arm, os.path.join(a.out, f"{a.tag}_{arm}_{c}_top.gif"), a.w, a.h, a.stride))
            jobs_side.append((tp, tiles, c, a.k, arm, os.path.join(a.out, f"{a.tag}_{arm}_{c}.gif"), a.w, a.h, a.stride))
    with ProcessPoolExecutor(a.workers) as ex:
        res_td = list(ex.map(render_topdown, jobs_td))
        res_side = [] if a.no_side else list(ex.map(render_one, jobs_side))
    trajs = {arm: np.load(os.path.join(a.dir, "traj", f"{a.tag}_{arm}.npz"), allow_pickle=False)
             for arm in a.arms.split(",")}
    for c in a.cells.split(","):
        trail_figure(trajs, c, a.k, os.path.join(a.out, f"{a.tag}_{c}_trails.png"))
    js = os.path.join(a.out, f"clips_{a.tag}.json")
    old = json.load(open(js)) if os.path.exists(js) else {"top": [], "side": []}
    keep = lambda L, new: [x for x in L if x["gif"] not in {n["gif"] for n in new}] + new  # noqa: E731
    json.dump({"top": keep(old["top"], res_td), "side": keep(old["side"], res_side)}, open(js, "w"), indent=1)
    for r_ in res_td:
        print(f"{r_['gif']}: wz mean {r_['wz_mean']:+.3f} rms err {r_['wz_rms_err']:.3f} detrended heading range "
              f"{r_['heading_range_deg']:.1f} deg, total {r_['yaw_total_deg']:.0f} deg, fell {r_['fell']}")
    for r_ in res_side:
        print(f"{r_['gif']}: achieved {r_['achieved']} duty {r_['duty']} td Hz {r_['stride_hz']} swing cm "
              f"{r_['swing_clear_p90_cm']} fell {r_['fell']}")


if __name__ == "__main__":
    main()
