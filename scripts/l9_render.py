"""L9: render walk-test episodes side by side (GIF < 400 KB + PNG filmstrip for checking frames).

Each policy runs the same episode (same reset seed and command) in its own Go2Batch(1); frames
from a tracking camera every --every control steps, steps [--t0, --t1). Panels are labelled
with the policy name, command, step and trunk height.
Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/l9_render.py --spec teacher=teacher --spec x=data/l9_final/x_s0.pt \
        --cmd 0.6,0,0 --seed 9000 --out archive/L9_.../walk_fwd.gif
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np
from PIL import Image, ImageDraw

from nmc.locomotion.mujoco_walker import Episode, Shift, run_episodes


def frames_for(spec, ep, n_steps, every, t0, t1, w, h, shift, variant):
    from l9_walktest import build_policy
    name, path = spec.split("=", 1)
    pol, _ = build_policy(name, path, variant)
    import mujoco
    out = []
    state = {}

    def cb(env, t):
        if t0 <= t < t1 and (t - t0) % every == 0:
            if "r" not in state:
                state["r"] = mujoco.Renderer(env.model, height=h, width=w)
                state["opt"] = mujoco.MjvOption()
            d = env.datas[0]
            cam = mujoco.MjvCamera()
            cam.lookat[:] = d.qpos[:3]; cam.lookat[2] = 0.25
            cam.distance, cam.azimuth, cam.elevation = 1.6, 135, -18
            state["r"].update_scene(d, camera=cam, scene_option=state["opt"])
            img = Image.fromarray(state["r"].render())
            dr = ImageDraw.Draw(img)
            dr.rectangle([0, 0, w, 30], fill=(255, 255, 255))
            dr.text((4, 2), f"{name}{'/' + variant if variant else ''}", fill=(0, 0, 0))
            cs = ", ".join("%g" % float(x) for x in env.cmd[0])
            dr.text((4, 15), f"cmd ({cs}) t={t * 0.02:.1f}s h={d.qpos[2]:.2f}m",
                    fill=(0, 0, 0))
            out.append(np.asarray(img))
    res, _ = run_episodes(pol, [ep], n_steps=n_steps, frames_cb=cb, shift=shift)
    return out, res[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", action="append", required=True)
    ap.add_argument("--variant", default="")
    ap.add_argument("--cmd", default="0.6,0,0")
    ap.add_argument("--schedule", default="", help="'switch' for the held-out switch schedule")
    ap.add_argument("--seed", type=int, default=9000)
    ap.add_argument("--t0", type=int, default=200)
    ap.add_argument("--t1", type=int, default=300)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--h", type=int, default=180)
    ap.add_argument("--shift", default="", help="json dict for Shift")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"refusing to overwrite {args.out}")
    import json
    from nmc.locomotion.l9_protocol import SWITCH
    cmd = tuple(float(x) for x in args.cmd.split(","))
    ep = Episode(cmd=cmd, seed=args.seed, tag="render", schedule=SWITCH if args.schedule == "switch" else None)
    shift = Shift(**json.loads(args.shift)) if args.shift else None
    panels, infos = [], []
    for s in args.spec:
        f, r = frames_for(s, ep, args.t1, args.every, args.t0, args.t1, args.w, args.h, shift, args.variant)
        panels.append(f); infos.append((s.split("=")[0], r))
    n = min(len(p) for p in panels)
    frames = [np.concatenate([p[i] for p in panels], 1) for i in range(n)]
    imgs = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=64) for f in frames]
    imgs[0].save(args.out, save_all=True, append_images=imgs[1:], duration=int(1000 * 0.02 * args.every), loop=0,
                 optimize=True)
    strip_idx = np.linspace(0, n - 1, 6).astype(int)
    strip = np.concatenate([frames[i] for i in strip_idx], 0)
    Image.fromarray(strip).save(os.path.splitext(args.out)[0] + "_strip.png")
    kb = os.path.getsize(args.out) / 1024
    print(f"{args.out}: {n} frames, {kb:.0f} KB")
    for nm, r in infos:
        print(f"  {nm}: fell {r['fell']} h {r['height_mean']:.3f} xy_err {r['xy_err']:.3f} td {np.round(r['touchdown_hz'], 1)}")


if __name__ == "__main__":
    main()
