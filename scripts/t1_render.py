"""T1 kinematic replay of Isaac rollouts in MuJoCo on the same terrain tile (Isaac's renderer does not
work on the headless WSL box; L4 method). Each panel = one recorded episode, labelled; several panels
are placed side by side (same frame clock).

Selection rule (PLAN §3, no cherry-picking): a panel is (traj file, cell, k) with k = index among the
recorded episodes of that cell (k = 0 = the first recorded env of the cell, row-0 tile). For failure GIFs
use --pick fail: the first recorded episode of that cell that is NOT a success.

  python scripts/t1_render.py --tiles assets/t1_terrain/terrain/screen_tiles.npz \
     --panel assets/t1_terrain/traj/screen_teacher.npz:stairs_up_10:0:teacher \
     --panel assets/t1_terrain/traj/screen_p_snn_s0.npz:stairs_up_10:0:P-SNN --out archive/T1_terrain_walker/gifs/x.gif
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import mujoco  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from nmc.locomotion.terrain_mujoco import I2M, ISAAC_JOINTS, build_model, load_tiles  # noqa: E402


def font(sz):
    for f in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def select(traj, cell, k, pick):
    idx = [i for i, c in enumerate(traj["cells"]) if str(c) == cell]
    if not idx:
        raise SystemExit(f"cell {cell} not recorded")
    if pick == "fail":
        idx = [i for i in idx if not traj["success"][i]]
        if not idx:
            return None
    if pick == "minprog":  # the recorded episode with the lowest forward progress (video-gate rule)
        return min(idx, key=lambda i: progress(traj, i))
    return idx[min(k, len(idx) - 1)]


def progress(traj, i):
    """max forward (x) progress from the env origin over the live part of the episode (m)."""
    on = traj["ep_on"][i] if "ep_on" in traj.files else np.ones(traj["pos"].shape[1], bool)
    x = traj["pos"][i, :, 0][on] - traj["origin"][i, 0]
    return float(x.max()) if x.size else 0.0


def frames_for(traj, i, tile, label, w, h, stride, tail_s, az, dist):
    names = [str(n) for n in traj["joint_names"]]
    assert names == ISAAC_JOINTS, f"unexpected Isaac joint order {names}"
    m = build_model(tile["h"], tile["x0"], tile["y0"], tile["res"], physics=False, offwidth=max(w, 640),
                    offheight=max(h, 480))
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, height=h, width=w)
    opt = mujoco.MjvOption()
    ep_on = traj["ep_on"][i] if "ep_on" in traj.files else np.ones(traj["pos"].shape[1], bool)
    n_live = int(ep_on.sum()) if not ep_on.all() else len(ep_on)
    dt = float(traj["dt"])
    tc = float(traj["t_cross"][i]) if "t_cross" in traj.files else -1
    end = n_live
    if tc > 0:
        end = min(n_live, int(tc / dt) + int(tail_s / dt))
    succ, fall = bool(traj["success"][i]), bool(traj["fall"][i])
    verdict = "CROSSED" if succ else ("FELL" if fall else "STUCK / did not cross")
    out = []
    f1, f2 = font(max(14, w // 34)), font(max(12, w // 42))
    for t in range(0, max(end, 1), stride):
        d.qpos[0:3] = traj["pos"][i, t]
        d.qpos[3:7] = traj["quat"][i, t]
        d.qpos[7:19] = traj["q"][i, t][I2M]
        mujoco.mj_forward(m, d)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = d.qpos[0:3] + np.array([0.3, 0, -0.05])
        cam.distance, cam.azimuth, cam.elevation = dist, az, -18
        r.update_scene(d, camera=cam, scene_option=opt)
        im = Image.fromarray(r.render())
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, w, 44 if h >= 300 else 34], fill=(0, 0, 0))
        dr.text((8, 3), label, fill=(255, 255, 255), font=f1)
        last = t + stride >= end
        status = f"t={t*dt:4.1f}s" + (f"   {verdict}" if last or (tc > 0 and t * dt >= tc) or not ep_on[min(t + stride, len(ep_on) - 1)] else "")
        col = (120, 255, 120) if succ else ((255, 120, 120) if fall else (255, 220, 120))
        dr.text((8, 24 if h >= 300 else 18), status, fill=col, font=f2)
        out.append(im)
    r.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", required=True)
    ap.add_argument("--panel", action="append", required=True, help="traj.npz:cell:k:label")
    ap.add_argument("--pick", default="first", choices=["first", "fail", "minprog"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--w", type=int, default=480)
    ap.add_argument("--h", type=int, default=360)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--tail", type=float, default=1.0)
    ap.add_argument("--az", type=float, default=100.0)
    ap.add_argument("--dist", type=float, default=2.6)
    args = ap.parse_args()
    tiles = load_tiles(args.tiles)
    panels = []
    for spec in args.panel:
        path, cell, k, label = spec.rsplit(":", 3)
        traj = np.load(path, allow_pickle=False)
        i = select(traj, cell, int(k), args.pick)
        if i is None:
            print(f"[t1_render] no failed episode for {label} in {cell}; panel skipped")
            continue
        fr = frames_for(traj, i, tiles[cell], f"{label} | {cell}", args.w, args.h, args.stride, args.tail,
                        args.az, args.dist)
        panels.append(fr)
        print(f"[t1_render] {label} {cell} env#{int(traj['envs'][i])}: success={bool(traj['success'][i])} "
              f"fall={bool(traj['fall'][i])} frames={len(fr)}")
    if not panels:
        raise SystemExit("no panels")
    n = max(len(p) for p in panels)
    frames, pal = [], None
    for t in range(n):
        ims = [p[min(t, len(p) - 1)] for p in panels]
        canvas = Image.new("RGB", (sum(im.width for im in ims), ims[0].height))
        x = 0
        for im in ims:
            canvas.paste(im, (x, 0))
            x += im.width
        # one global 64-colour palette, no dithering: ~5x smaller GIFs than per-frame median-cut palettes
        if pal is None:
            pal = canvas.quantize(colors=64, method=Image.Quantize.MEDIANCUT)
        frames.append(canvas.quantize(palette=pal, dither=Image.Dither.NONE))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=int(1000 * 0.02 * args.stride), loop=0,
                   optimize=True)
    # strip of 6 frames for documentation / frame-by-frame checks
    idx = np.linspace(0, n - 1, 6).astype(int)
    strip = Image.new("RGB", (frames[0].width, frames[0].height * 0 + frames[0].height))
    sw = frames[0].width
    strip = Image.new("RGB", (sw * 3, frames[0].height * 2))
    for k, j in enumerate(idx):
        im = frames[j].convert("RGB")
        strip.paste(im.resize((sw, im.height)), ((k % 3) * sw, (k // 3) * im.height))
    strip.thumbnail((2400, 1200))
    strip.save(args.out.replace(".gif", "_strip.png"))
    print(f"[t1_render] wrote {args.out} ({n} frames) + strip")


if __name__ == "__main__":
    main()
