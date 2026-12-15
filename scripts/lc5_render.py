"""L-C5 GIF + strip renderer: re-runs one (arm, net, seed) episode through lc5_core.run_episode with a frame
callback (deterministic replay; the replayed row is returned and compared with the logged row by the caller).

Frame = chase camera (360 x 220) over a top-down arena view (360 x 300); label with arm, t, last command.
Strip = 6 frames evenly spaced over the episode (incl. the last), side by side, written as PNG.

  python scripts/lc5_render.py --arm c_sstar --net 0 --seed 179900 --out archive/LC5_terrain_walker_stack/smoke/x.gif
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "src"))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import lc5_core as L  # noqa: E402

W, H_CH, H_TD = 360, 220, 300
TD_DIST = 13.0
ACT_NAME = {0: "fwd", 1: "left", 2: "right", 3: "brake"}


class Recorder:
    def __init__(self, label, every=2):
        self.label, self.every = label, every
        self.frames, self.r_ch, self.r_td = [], None, None
        self.trail = []

    def __call__(self, env, k):
        p = env.data.qpos[:3].copy()
        self.trail.append(p[:2].copy())
        if k % self.every:
            return
        if self.r_ch is None:
            self.r_ch = mujoco.Renderer(env.model, height=H_CH, width=W)
            self.r_td = mujoco.Renderer(env.model, height=H_TD, width=W)
        opt = mujoco.MjvOption()
        opt.geomgroup[4] = 1
        cam = mujoco.MjvCamera()
        cam.lookat[:] = p
        w, x, y, z = env.data.qpos[3:7]
        yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        cam.distance, cam.azimuth, cam.elevation = 2.2, yaw + 180 - 35, -22
        self.r_ch.update_scene(env.data, camera=cam, scene_option=opt)
        ch = self.r_ch.render()
        cam2 = mujoco.MjvCamera()
        cam2.lookat[:] = [0, 0, 0]
        cam2.distance, cam2.azimuth, cam2.elevation = TD_DIST, 90, -90
        self.r_td.update_scene(env.data, camera=cam2, scene_option=opt)
        td = self.r_td.render()
        img = Image.fromarray(np.concatenate([ch, td], 0))
        d = ImageDraw.Draw(img)
        # trail (red) on the top-down view: pinhole projection, camera straight down, image up = +y, right = +x
        f = (H_TD / 2) / np.tan(np.radians(env.model.vis.global_.fovy) / 2)
        pts = [(W / 2 + f * x / TD_DIST, H_CH + H_TD / 2 - f * y / TD_DIST) for x, y in self.trail]
        if len(pts) > 1:
            d.line(pts, fill=(220, 20, 20), width=2)
        gx, gy = env.goal
        u, v = W / 2 + f * gx / TD_DIST, H_CH + H_TD / 2 - f * gy / TD_DIST
        d.ellipse([u - 4, v - 4, u + 4, v + 4], outline=(0, 140, 0), width=2)
        cmd = env.bot.cmd
        d.rectangle([0, 0, W, 14], fill=(255, 255, 255))
        d.text((3, 1), f"{self.label}  t={env.t:5.2f}s  cmd vx={cmd[0]:.1f} wz={cmd[2]:+.1f}", fill=(20, 20, 20))
        self.frames.append(img)

    def close(self):
        for r in (self.r_ch, self.r_td):
            if r is not None:
                r.close()


def save(frames, out, fps=12.5, strip_n=6, final_text=""):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    if final_text:
        last = frames[-1].copy()
        d = ImageDraw.Draw(last)
        d.rectangle([0, H_CH - 16, W, H_CH], fill=(255, 255, 200))
        d.text((3, H_CH - 14), final_text, fill=(150, 0, 0))
        frames = frames + [last] * int(fps * 1.5)
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=96) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=int(1000 / fps), loop=0, optimize=True)
    n = len(frames)
    idx = sorted(set(np.linspace(0, n - 1, strip_n).round().astype(int).tolist()))
    strip = Image.new("RGB", (W * len(idx), H_CH + H_TD), "white")
    for j, i in enumerate(idx):
        strip.paste(frames[i], (W * j, 0))
    sp = out[:-4] + "_strip.png"
    strip.save(sp)
    return sp


def render(arm, net, seed, out, every=2):
    rec = Recorder(f"{L.ARM_LABEL[arm]} n{net} s{seed}", every)
    row = L.run_episode(arm, net, seed, frame_cb=rec)
    outc = "REACHED" if row["reached"] else ("FELL" if row["fell"] else (f"COLLISION ({row['kind']})" if row["collision"] else "TIMEOUT"))
    sp = save(rec.frames, out, fps=25.0 / every, final_text=f"{outc} at t={row['t']:.2f}s")
    rec.close()
    return row, sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--net", type=int, default=0)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=2)
    a = ap.parse_args()
    row, sp = render(a.arm, a.net, a.seed, a.out, a.every)
    keep = {k: row[k] for k in ("arm", "net", "seed", "reached", "collision", "kind", "fell", "t", "decisions", "path_m",
                                "track_xy", "track_wz")}
    print(json.dumps(keep))
    with open(a.out[:-4] + "_row.json", "w") as f:
        json.dump(keep, f)


if __name__ == "__main__":
    main()
