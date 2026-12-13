"""F5: GIF of the integer (FPGA-equivalent, bit-exact with walker_infer) walker next to the float t2c_sp walker.

Episode rule (fixed before rendering, not cherry-picked): walker s0 (assets/lrtma/t2c_sp_s0.pt); the FIRST episode of
the F5 validation set for each schedule: (a) the held-out command switch schedule, seed 95150 (fwd -> turn -> back
...), all 1000 steps, a frame every 8 control steps; (b) forward 0.6 m/s, seed 95000, steps 200-350, every 3.
Both panels run the same episode (same reset seed and command) in their own Go2Batch(1), exactly as
scripts/f5_validate.py does; the panels diverge slowly because the two networks are not bit-identical (see the
agreement table in the README).
Optional (c) --adapter: integer walker + integer L-ReS-RMA (IntStack in scripts/f5_adapter.py) vs the integer walker
alone, rear-left leg at 0.6 gain (weak_RL_0.6), fwd 0.6, seed 95400 (the first adapter-validation seed).
Run: python scripts/f5_render.py [--adapter]
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np
from PIL import Image, ImageDraw

OUT = os.path.join(ROOT, "archive", "F5_walker_fpga")


def render(pol, label, ep, n_steps, every, t0, t1, w=240, h=180, cond=None):
    import mujoco
    out, state = [], {}
    from nmc.locomotion.mujoco_walker import FALL_HEIGHT, FALL_UPZ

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
            dr.text((4, 2), label, fill=(0, 0, 0))
            cs = ", ".join("%g" % float(x) for x in env.cmd[0])
            dr.text((4, 15), f"cmd ({cs}) t={t * 0.02:.1f}s h={d.qpos[2]:.2f}m", fill=(0, 0, 0))
            out.append(np.asarray(img))

    if cond is None:
        from nmc.locomotion.mujoco_walker import run_episodes
        res, _ = run_episodes(pol, [ep], n_steps=n_steps, frames_cb=cb)
        return out, dict(fell=bool(res[0]["fell"]), xy_err=float(res[0]["xy_err"]))
    # adapter: the lrtma_eval body-shift batch (weak leg) with the frames callback
    from lrtma_collect import PerEnvBodyShiftBatch
    from lrtma_eval import apply_cond_to_batch
    env = PerEnvBodyShiftBatch(1)
    env.reset_env(0, np.random.default_rng(ep.seed), randomize=True)
    env.cmd[0] = ep.cmd
    pol.reset(1)
    fell = False
    for t in range(n_steps):
        apply_cond_to_batch(env, cond, t)
        act = pol.act(env.obs())
        env.step(act, active=np.array([True]))
        cb(env, t)
        hgt, upz, _, _, _ = env.base_quantities()
        if upz[0] < FALL_UPZ or hgt[0] < FALL_HEIGHT:
            fell = True
            break
    return out, dict(fell=fell)


def save(panels, out, every):
    n = max(len(p) for p in panels)
    pad = [p + [p[-1]] * (n - len(p)) for p in panels]          # a fallen panel holds its last frame
    frames = [np.concatenate([p[i] for p in pad], 1) for i in range(n)]
    imgs = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=64) for f in frames]
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=int(1000 * 0.02 * every), loop=0, optimize=True)
    idx = np.linspace(0, n - 1, 6).astype(int)
    Image.fromarray(np.concatenate([frames[i] for i in idx], 0)).save(os.path.splitext(out)[0] + "_strip.png")
    print(f"{out}: {n} frames, {os.path.getsize(out) / 1024:.0f} KB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", action="store_true")
    ap.add_argument("--only", default="", help="render only the GIF whose name contains this")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    from nmc.fpga.walker_int import WalkerInt, build_params
    from nmc.locomotion.l9_io import load_policy
    from nmc.locomotion.l9_protocol import SWITCH
    from nmc.locomotion.mujoco_walker import Episode
    ck = os.path.join(ROOT, "assets", "lrtma", "t2c_sp_s0.pt")
    if a.adapter:
        from f5_adapter import IntStack
        ep = Episode(cmd=(0.6, 0.0, 0.0), seed=95400, tag="fwd0.6")
        pans = []
        for pol, lab in [(IntStack(0, adapter=False), "int walker, no adapter (RL leg x0.6)"),
                         (IntStack(0, adapter=True), "int walker + int L-ReS-RMA (RL leg x0.6)")]:
            f, r = render(pol, lab, ep, 500, 4, 0, 500, cond="weak_RL_0.6")
            pans.append(f); print(lab, r)
        save(pans, os.path.join(OUT, "f5_adapter_weakRL_fwd06_s0_seed95400.gif"), 4)
        return
    jobs = [("f5_walk_switch_s0_seed95150.gif", Episode(cmd=SWITCH[0][1], seed=95150, tag="switch", schedule=SWITCH),
             1000, 8, 0, 1000),
            ("f5_walk_fwd06_s0_seed95000.gif", Episode(cmd=(0.6, 0.0, 0.0), seed=95000, tag="fwd0.6"), 350, 3, 200, 350)]
    for name, ep, n, every, t0, t1 in jobs:
        if a.only and a.only not in name:
            continue
        pans = []
        for pol, lab in [(load_policy(ck), "float t2c_sp (PyTorch)"),
                         (WalkerInt(build_params(load_policy(ck)), name="int"), "integer = FPGA walker_infer")]:
            f, r = render(pol, lab, ep, n, every, t0, t1)
            pans.append(f); print(name, lab, r, flush=True)
        save(pans, os.path.join(OUT, name), every)


if __name__ == "__main__":
    main()
