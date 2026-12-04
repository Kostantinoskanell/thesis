"""L-B: side-by-side GIF + PNG strip of one evaluation episode for several arms, with replay check.

For each arm, the WHOLE evaluation job (arm, walker seed, shift, all blocks of the set) is re-run with
lb_run.build_arm, exactly as in the evaluation, through episodes 0..ep (learned state carries); frames of
env `block` are captured during episode `ep` only. The replayed per-episode row must equal the logged
row (every numeric field); the check is written to <out>_replay.json.
Each panel: tracking camera + an inset of the trunk's xy path in the frame of the start pose (red =
actual, grey = path the command asks for), so heading drift / speed loss are visible.
Run: OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/lb_render.py --arms frozen,rm,dr,rstdp --wseed 0 \
        --block 3 --ep 15 --shift '{"weak_leg":"RL","weak_gain":0.6}' --log archive/LB_weak_leg/results/eval_RL06.jsonl \
        --hp archive/LB_weak_leg/choice.json --out archive/LB_weak_leg/gifs/x.gif
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np
from PIL import Image, ImageDraw

import lb_run
from nmc.locomotion.mujoco_walker import Shift, run_episodes

LABEL = dict(frozen="frozen t2c_sp", rm="per-leg RM (rm)", rm_noise="noise ctrl", rstdp="R-STDP", ta="ThreshAdapt",
             dr="DR walker", nomft="nominal FT", cpg_frozen="CPG frozen", cpg_rm="CPG amp/phase RM", cpg_noise="CPG noise")
NUM_FIELDS = ["steps", "fell", "fall_step", "height_mean", "xy_err", "wz_err", "vx_body", "vy_body", "wz_mean", "path_m",
              "disp_m", "mech_power_w", "action_jitter"]


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def ideal_path(cmd, n, dt=0.02):
    x = y = th = 0.0
    out = [(0.0, 0.0)]
    for _ in range(n):
        vx, vy, wz = cmd
        x += (vx * math.cos(th) - vy * math.sin(th)) * dt
        y += (vx * math.sin(th) + vy * math.cos(th)) * dt
        th += wz * dt
        out.append((x, y))
    return np.array(out)


def draw_inset(img, path, ideal, size=90, scale=None):
    dr = ImageDraw.Draw(img)
    W, H = img.size
    x0, y0 = W - size - 4, H - size - 4
    dr.rectangle([x0, y0, x0 + size, y0 + size], fill=(255, 255, 255), outline=(0, 0, 0))
    pts = np.concatenate([path, ideal])
    R = max(1.0, float(np.abs(pts).max())) if scale is None else scale
    cx, cy = x0 + size / 2, y0 + size / 2

    def tr(p):            # forward (x) up, left (y) left
        return (cx - p[1] / R * size * 0.45, cy - p[0] / R * size * 0.45)
    if len(ideal) > 1:
        dr.line([tr(p) for p in ideal], fill=(160, 160, 160), width=1)
    if len(path) > 1:
        dr.line([tr(p) for p in path], fill=(220, 0, 0), width=2)
    dr.text((x0 + 2, y0 + 1), f"{R:.0f} m", fill=(0, 0, 0))


def render_arm(arm, k, block, ep, shift_kw, set_name, n_blocks, hp, every, w, h):
    import mujoco
    pol = lb_run.build_arm(arm, k, list(range(n_blocks)), set_name, hp)
    shift = Shift(**shift_kw) if shift_kw else None
    for j in range(ep):
        run_episodes(pol, lb_run.episodes_for(set_name, list(range(n_blocks)), j), shift=shift)
        gc.collect()
    eps = lb_run.episodes_for(set_name, list(range(n_blocks)), ep)
    frames, xy, st = [], [], {}

    def cb(env, t):
        d = env.datas[block]
        if t == 0:
            st["p0"] = d.qpos[:2].copy(); st["yaw0"] = yaw_of(d.qpos[3:7])
        dp = d.qpos[:2] - st["p0"]
        c, s = math.cos(-st["yaw0"]), math.sin(-st["yaw0"])
        xy.append((c * dp[0] - s * dp[1], s * dp[0] + c * dp[1]))
        if t % every:
            return
        if not env.alive[block] and "dead_frame" in st:
            return
        if "r" not in st:
            st["r"] = mujoco.Renderer(env.model, height=h, width=w)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = d.qpos[:3]; cam.lookat[2] = 0.25
        cam.distance, cam.azimuth, cam.elevation = 1.8, 135, -20
        st["r"].update_scene(d, camera=cam)
        img = Image.fromarray(st["r"].render())
        dr = ImageDraw.Draw(img)
        dr.rectangle([0, 0, w, 30], fill=(255, 255, 255))
        dr.text((4, 2), f"{LABEL.get(arm, arm)} s{k} | blk {block} ep {ep}", fill=(0, 0, 0))
        cs = ", ".join("%g" % float(x) for x in env.cmd[block])
        dr.text((4, 15), f"cmd ({cs}) t={t * 0.02:.1f}s h={d.qpos[2]:.2f}m", fill=(0, 0, 0))
        frames.append((t, img))
    res, _ = run_episodes(pol, eps, shift=shift, frames_cb=cb)
    row = res[block]
    path = np.array(xy)
    ideal = ideal_path(eps[block].cmd, len(path) - 1)
    out = []
    R = max(1.0, float(np.abs(np.concatenate([path, ideal])).max()))
    for t, img in frames:
        if row["fell"] and t > row["fall_step"]:
            break
        im = img.copy()
        draw_inset(im, path[: t + 2], ideal[: t + 2], scale=R)
        out.append(np.asarray(im))
    if row["fell"]:
        im = Image.fromarray(out[-1].copy())
        ImageDraw.Draw(im).text((w // 2 - 20, h // 2), "FELL", fill=(255, 0, 0))
        out[-1] = np.asarray(im)
    del pol
    gc.collect()
    return out, row


def logged_row(log_rows, arm, k, block, ep, shift_name):
    for r in log_rows:
        if r["arm"] == arm and r["wseed"] == k and r["block"] == block and r["ep"] == ep and r["shift"] == shift_name:
            return r
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True)
    ap.add_argument("--wseed", type=int, required=True)
    ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--ep", type=int, required=True)
    ap.add_argument("--shift", default='{"weak_leg":"RL","weak_gain":0.6}')
    ap.add_argument("--set", default="eval")
    ap.add_argument("--blocks", type=int, default=40)
    ap.add_argument("--hp", default="archive/LB_weak_leg/choice.json")
    ap.add_argument("--log", action="append", required=True)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--w", type=int, default=260)
    ap.add_argument("--h", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"refusing to overwrite {args.out}")
    from lb_stats import load_rows
    from nmc.locomotion.mujoco_walker import Shift as _S
    shift_kw = json.loads(args.shift)
    shift_name = _S(**shift_kw).name() if shift_kw else "none"
    hpj = json.load(open(args.hp))
    hp = json.loads(json.dumps(lb_run.DEFAULT_HP)); hp.update(hpj.get("hp", hpj))
    log_rows = load_rows(args.log)
    panels, checks = [], []
    for arm in args.arms.split(","):
        fr, row = render_arm(arm, args.wseed, args.block, args.ep, shift_kw, args.set, args.blocks, hp, args.every,
                             args.w, args.h)
        lr = logged_row(log_rows, arm, args.wseed, args.block, args.ep, shift_name)
        diff = {f: (row[f], lr[f]) for f in NUM_FIELDS if lr is not None and not (
            row[f] == lr[f] or (isinstance(row[f], float) and math.isnan(row[f]) and math.isnan(lr[f])))}
        checks.append(dict(arm=arm, logged_found=lr is not None, identical=(lr is not None and not diff), diff=diff,
                           row={f: row[f] for f in NUM_FIELDS + ["tag", "seed", "touchdown_hz"]}))
        print(f"  {arm}: fell {row['fell']} (step {row['fall_step']}) xy_err {row['xy_err']:.3f} wz_mean {row['wz_mean']:+.3f} "
              f"vx {row['vx_body']:+.3f} td {np.round(row['touchdown_hz'], 1)} | replay==log: {checks[-1]['identical']}", flush=True)
        panels.append(fr)
    n = max(len(p) for p in panels)
    panels = [p + [p[-1]] * (n - len(p)) for p in panels]
    frames = [np.concatenate([p[i] for p in panels], 1) for i in range(n)]
    imgs = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=64) for f in frames]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    imgs[0].save(args.out, save_all=True, append_images=imgs[1:], duration=int(1000 * 0.02 * args.every / 2), loop=0,
                 optimize=True)
    idx = np.linspace(0, n - 1, 6).astype(int)
    Image.fromarray(np.concatenate([frames[i] for i in idx], 0)).save(os.path.splitext(args.out)[0] + "_strip.png")
    json.dump(dict(args=vars(args), checks=checks), open(os.path.splitext(args.out)[0] + "_replay.json", "w"), indent=1,
              default=float)
    print(f"{args.out}: {n} frames, {os.path.getsize(args.out) / 1024:.0f} KB; strip frames {idx.tolist()}")


if __name__ == "__main__":
    main()
