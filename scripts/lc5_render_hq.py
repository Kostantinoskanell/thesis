"""High-quality re-render of chosen LC5 full-stack episodes (user favourites, 15 Dec).
Same episode, same seed, same code path as lc5_render (lc5_core.run_episode), only the camera output differs:
1280x720 chase camera + 720x720 top-down map side by side, every decision (25 fps), with annotations:
navigator command (forward speed + turn arrow), moving cylinders circled with velocity arrows, live distance
to the nearest mover, trail, goal, legend and outcome banner. Writes an MP4 (media/, git-ignored) and a
smaller GIF + 6-frame strip into archive/LC5_terrain_walker_stack/mover_scan/hq/."""
from __future__ import annotations
import argparse, os, subprocess, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "src"))
import mujoco  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
import lc5_core as L  # noqa: E402

WC, HC, S = 1280, 720, 720          # chase cam, top-down square
TD_DIST = 13.0
R_OBS, R_BOT = 0.4, 0.35
F = "C:/Windows/Fonts/"
def font(n, b=False):
    return ImageFont.truetype(F + ("segoeuib.ttf" if b else "segoeui.ttf"), n)
F_T, F_B, F_S, F_BIG = font(26, True), font(24), font(20), font(44, True)
WALKER = {"c_sstar": "spiking terrain walker (T1)", "b_l9": "old spiking flat walker (L9)"}


class HQ:
    def __init__(self, arm, seed):
        self.arm, self.seed, self.frames, self.trail, self.r = arm, seed, [], [], None

    def proj(self, env, x, y):
        f = (S / 2) / np.tan(np.radians(env.model.vis.global_.fovy) / 2)
        return WC + S / 2 + f * x / TD_DIST, S / 2 - f * y / TD_DIST, f

    def __call__(self, env, k):
        p = env.data.qpos[:3].copy()
        self.trail.append(p[:2].copy())
        if self.r is None:
            g = env.model.vis.global_
            g.offwidth, g.offheight = max(g.offwidth, WC), max(g.offheight, HC)
            self.r = (mujoco.Renderer(env.model, height=HC, width=WC), mujoco.Renderer(env.model, height=S, width=S))
        opt = mujoco.MjvOption(); opt.geomgroup[4] = 1
        cam = mujoco.MjvCamera(); cam.lookat[:] = p
        w, x, y, z = env.data.qpos[3:7]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        cam.distance, cam.azimuth, cam.elevation = 2.6, np.degrees(yaw) + 180 - 35, -22
        self.r[0].update_scene(env.data, camera=cam, scene_option=opt); ch = self.r[0].render()
        c2 = mujoco.MjvCamera(); c2.lookat[:] = [0, 0, 0]; c2.distance, c2.azimuth, c2.elevation = TD_DIST, 90, -90
        self.r[1].update_scene(env.data, camera=c2, scene_option=opt); td = self.r[1].render()
        img = Image.new("RGB", (WC + S, HC + 60), (250, 250, 250))
        img.paste(Image.fromarray(ch), (0, 60)); img.paste(Image.fromarray(td), (WC, 60))
        d = ImageDraw.Draw(img)
        off = 60
        # trail + goal
        pts = [self.proj(env, a, b)[:2] for a, b in self.trail]
        pts = [(u, v + off) for u, v in pts]
        if len(pts) > 1:
            d.line(pts, fill=(220, 20, 20), width=4)
        gu, gv, f = self.proj(env, *env.goal)
        rg = f * 0.5 / TD_DIST
        d.ellipse([gu - rg, gv + off - rg, gu + rg, gv + off + rg], outline=(0, 150, 0), width=4)
        # movers: ring + velocity arrow (2 s ahead) + nearest distance line
        ru, rv, _ = self.proj(env, *p[:2]); rv += off
        best = None
        for dd in env._active_d:
            q = env.data.mocap_pos[env._mocap[dd["name"]]][:2]
            u, v, _ = self.proj(env, *q); v += off
            ro = f * R_OBS / TD_DIST + 5
            d.ellipse([u - ro, v - ro, u + ro, v + ro], outline=(230, 110, 0), width=4)
            u2, v2, _ = self.proj(env, *(q + 3.0 * dd["vel"])); v2 += off
            d.line([(u, v), (u2, v2)], fill=(230, 110, 0), width=4)
            a = np.arctan2(v2 - v, u2 - u)
            d.polygon([(u2, v2), (u2 - 14 * np.cos(a - 0.4), v2 - 14 * np.sin(a - 0.4)),
                       (u2 - 14 * np.cos(a + 0.4), v2 - 14 * np.sin(a + 0.4))], fill=(230, 110, 0))
            dist = float(np.linalg.norm(q - p[:2])) - R_OBS - R_BOT
            if best is None or dist < best[0]:
                best = (dist, u, v)
        dist, bu, bv = best
        col = (200, 0, 0) if dist < 0.5 else ((220, 140, 0) if dist < 1.0 else (90, 90, 90))
        d.line([(ru, rv), (bu, bv)], fill=col, width=3)
        d.text(((ru + bu) / 2 + 8, (rv + bv) / 2 - 12), f"{max(dist, 0):.2f} m", font=F_S, fill=col)
        # header
        cmd = env.bot.cmd
        d.text((14, 14), f"Spiking navigator (SNN v2) + {WALKER.get(self.arm, self.arm)}   |   MuJoCo   |   seed {self.seed}",
               font=F_T, fill=(20, 20, 20))
        d.text((WC + 14, 16), f"t = {env.t:5.2f} s", font=F_B, fill=(20, 20, 20))
        # command panel on the chase view
        bx, by = 20, off + 20
        d.rounded_rectangle([bx, by, bx + 370, by + 150], 12, fill=(255, 255, 255), outline=(60, 60, 60), width=2)
        d.text((bx + 14, by + 8), "Navigator command", font=F_B, fill=(20, 20, 20))
        d.text((bx + 14, by + 44), f"forward  vx = {cmd[0]:.1f} m/s", font=F_B, fill=(20, 20, 20))
        turn = "left" if cmd[2] > 0.05 else ("right" if cmd[2] < -0.05 else "straight")
        d.text((bx + 14, by + 78), f"turn     wz = {cmd[2]:+.1f} rad/s ({turn})", font=F_B, fill=(20, 20, 20))
        d.text((bx + 14, by + 112), f"nearest mover {max(dist, 0):.2f} m", font=F_B, fill=col)
        # legend on the map
        lx, ly = WC + 14, off + S - 70
        d.rectangle([lx, ly - 4, lx + 430, ly + 54], fill=(255, 255, 255), outline=(120, 120, 120))
        d.text((lx + 8, ly), "blue = static cylinder   red = robot path", font=F_S, fill=(30, 30, 30))
        d.text((lx + 8, ly + 26), "orange ring = moving (arrow: where in 3 s)", font=F_S, fill=(200, 95, 0))
        self.frames.append(img)

    def close(self):
        if self.r:
            for r in self.r:
                r.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="c_sstar"); ap.add_argument("--net", type=int, default=0)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--name", required=True)
    a = ap.parse_args()
    rec = HQ(a.arm, a.seed)
    row = L.run_episode(a.arm, a.net, a.seed, frame_cb=rec)
    rec.close()
    out = "REACHED the goal" if row["reached"] else ("FELL" if row["fell"] else
          ("HIT by a moving cylinder" if row.get("kind") == "dynamic" else ("COLLISION" if row["collision"] else "TIMEOUT")))
    last = rec.frames[-1].copy(); d = ImageDraw.Draw(last)
    d.rounded_rectangle([WC / 2 - 330, 60 + HC / 2 - 50, WC / 2 + 330, 60 + HC / 2 + 50], 16, fill=(255, 255, 210), outline=(120, 0, 0), width=3)
    d.text((WC / 2 - 300, 60 + HC / 2 - 30), f"{out} at t = {row['t']:.2f} s", font=F_BIG, fill=(140, 0, 0))
    frames = rec.frames + [last] * 50
    vdir = os.path.join(ROOT, "media", "hq_clips"); os.makedirs(vdir, exist_ok=True)
    mp4 = os.path.join(vdir, f"{a.name}.mp4")
    import imageio_ffmpeg
    Wf, Hf = frames[0].size
    pr = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{Wf}x{Hf}", "-r", "25", "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "slow",
                           "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", mp4], stdin=subprocess.PIPE)
    for fr in frames:
        pr.stdin.write(np.asarray(fr, dtype=np.uint8).tobytes())
    pr.stdin.close(); pr.wait()
    adir = os.path.join(ROOT, "archive", "LC5_terrain_walker_stack", "mover_scan", "hq"); os.makedirs(adir, exist_ok=True)
    small = [fr.resize((Wf * 2 // 5, Hf * 2 // 5), Image.LANCZOS) for fr in frames[::2]]
    pal = [s.convert("P", palette=Image.ADAPTIVE, colors=96) for s in small]
    pal[0].save(os.path.join(adir, f"{a.name}.gif"), save_all=True, append_images=pal[1:], duration=80, loop=0, optimize=True)
    idx = np.linspace(0, len(rec.frames) - 1, 6).round().astype(int)
    st = Image.new("RGB", (Wf // 2 * 3, Hf // 2 * 2), "white")
    for j, i in enumerate(idx):
        st.paste(rec.frames[i].resize((Wf // 2, Hf // 2), Image.LANCZOS), ((j % 3) * Wf // 2, (j // 3) * Hf // 2))
    st.save(os.path.join(adir, f"{a.name}_strip.png"))
    print(a.name, a.arm, a.seed, "reached", row["reached"], "kind", row.get("kind"), "t", row["t"], mp4, flush=True)


if __name__ == "__main__":
    main()
