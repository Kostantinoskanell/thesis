"""I3 stage 1: side-by-side chase-cam GIF + PNG strip of ONE confirmation-set episode for several controllers, with
a replay check (X2 method). For each arm the WHOLE confirmation job (arm, fault, walker, seeds 78100-78107, 1000
steps) is re-run through deadleg_core.run_cell(record=...), qpos of every env is recorded, and the chosen env is
rendered offline (kinematic replay). The replayed row must equal the logged row (written to <out>_replay.json).

Episode selection (fixed rules, documented in the README):
  --pick gate  : the criterion's video-gate rule for --gate-arm: the first episode in order walker 0 -> 2,
                 block 0 -> 7 on fwd0.6 where the gate arm has success_up = 1; else the same on fwd0.3;
                 else (documentation only) walker 0, block 0, fwd0.6.
  --pick fixed : walker 0, block 0, fwd0.6 (not chosen by outcome).
Panel: faulty leg tinted red; status line; inset = trunk path in the start frame (red actual, grey command).
Run: python scripts/i3_render.py --fault RL_0 --arms Frozen,Heuristic-A,Cross-c1@RL_0 --pick fixed --out ...gif
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from nmc.locomotion.deadleg_core import FAULTS, DeadLegBatch, load_rows, run_cell  # noqa: E402
from i3_run import BASELINE, CONFIRM_BLOCKS, CONFIRM_SEED  # noqa: E402

ARCH = ROOT / "archive/I3_dead_leg"
FIELDS = ["fell", "fall_step", "steps", "task_fail", "success_up", "xy_err", "h_mean", "belly_frac", "fwd_dist"]
ORDER = ["fwd0.3", "fwd0.6", "fwd1.0", "back0.5", "yawL0.8", "yawR0.8", "latL0.4", "latR0.4", "arc0.6", "stop",
         "fwd0.8", "back0.3", "diag0.4/0.3", "arcR0.3", "backarc", "latyaw"]


def all_specs():
    sp = dict(BASELINE)
    for p in sorted((ARCH / "results/specs").glob("*.json")):
        for k, v in json.load(open(p)).items():
            sp[k] = {kk: vv for kk, vv in v.items() if kk != "_faults"}
    return sp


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


def draw_inset(img, path, ideal, R, size=70):
    dr = ImageDraw.Draw(img)
    W, H = img.size
    x0, y0 = W - size - 3, H - size - 3
    dr.rectangle([x0, y0, x0 + size, y0 + size], fill=(255, 255, 255), outline=(0, 0, 0))
    cx, cy = x0 + size / 2, y0 + size / 2
    tr = lambda p: (cx - p[1] / R * size * 0.45, cy - p[0] / R * size * 0.45)
    if len(ideal) > 1:
        dr.line([tr(p) for p in ideal], fill=(160, 160, 160), width=1)
    if len(path) > 1:
        dr.line([tr(p) for p in path], fill=(220, 0, 0), width=2)
    dr.text((x0 + 2, y0 + 1), f"{R:.0f} m", fill=(0, 0, 0))


def render_env(arm, rec, row, idx, fault, ws, every, w, h, n_frames):
    import mujoco
    env = DeadLegBatch(1)
    m, d = env.model, env.datas[0]
    fs = FAULTS[fault]
    if fs["mu"] < 0.59:
        m.geom_rgba[env.floor_id] = [0.75, 0.88, 1.0, 1.0]
    if fs["leg"]:
        for g in range(m.ngeom):
            if m.body(m.geom_bodyid[g]).name.startswith(fs["leg"]):
                m.geom_rgba[g] = [0.9, 0.1, 0.1, 1.0]
    r = mujoco.Renderer(m, height=h, width=w)
    eps = rec["eps"]
    L = row["steps"]
    qp = np.array([q[idx] for q in rec["qpos"]], np.float64)
    p0 = qp[0, :2].copy()
    yaw0 = yaw_of(qp[0, 3:7])
    c, s = math.cos(-yaw0), math.sin(-yaw0)
    path = np.array([(c * (q[0] - p0[0]) - s * (q[1] - p0[1]), s * (q[0] - p0[0]) + c * (q[1] - p0[1])) for q in qp[:L]])
    ideal = ideal_path(eps[idx].cmd, L - 1)
    R = max(1.0, float(np.abs(np.concatenate([path, ideal])).max()))
    frames, yaw_s = [], None
    for t in range(0, n_frames * every, every):
        tt = min(t, L - 1)
        q = qp[tt]
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        yw = yaw_of(q[3:7])
        if yaw_s is None:
            yaw_s = yw
        else:
            yaw_s += 0.3 * math.atan2(math.sin(yw - yaw_s), math.cos(yw - yaw_s))
        cam = mujoco.MjvCamera()
        cam.lookat[:] = q[:3]
        cam.lookat[2] = 0.2
        cam.distance, cam.azimuth, cam.elevation = 1.5, math.degrees(yaw_s) + 125.0, -15
        r.update_scene(d, camera=cam)
        img = Image.fromarray(r.render())
        dr = ImageDraw.Draw(img)
        dr.rectangle([0, 0, w, 30], fill=(255, 255, 255))
        dr.text((4, 2), f"{arm}", fill=(0, 0, 0))
        dr.text((4, 15), f"{fault} w{ws} {eps[idx].tag} t={tt * 0.02:4.1f}s h={q[2]:.2f}", fill=(0, 0, 0))
        draw_inset(img, path[: tt + 1], ideal[: tt + 1], R)
        if t >= L - 1:
            msg = (f"FELL {L * 0.02:.1f}s" if row["fell"] else
                   ("TASK FAIL xy=%.2f" % row["xy_err"] if row["task_fail"] else
                    ("OK xy=%.2f" % row["xy_err"] if row["success_up"] else "LOW/BELLY h=%.2f" % row["h_mean"])))
            dr.rectangle([4, h - 22, 150, h - 6], fill=(255, 255, 255))
            dr.text((8, h - 20), msg, fill=(220, 0, 0) if not row["success_up"] else (0, 140, 0))
        frames.append(np.asarray(img))
    r.close()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fault", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--pick", choices=["gate", "fixed"], default="fixed")
    ap.add_argument("--gate-arm", default="")
    ap.add_argument("--tag", default="fwd0.6", help="--pick fixed: command")
    ap.add_argument("--ws", type=int, default=0, help="--pick fixed: walker")
    ap.add_argument("--blk", type=int, default=0, help="--pick fixed: block")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--w", type=int, default=260)
    ap.add_argument("--h", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = a.arms.split(",")
    specs = all_specs()
    logged = {(r["arm"], r["fault"], r["walker_seed"], r["block"], r["cmd_tag"]): r
              for p in sorted((ARCH / "results").glob("confirm*.jsonl")) for r in load_rows(str(p))}
    if a.pick == "fixed":
        ws, blk, tag = a.ws, a.blk, a.tag
    else:
        ga = a.gate_arm or arms[-1]
        pick = None
        for tag in ("fwd0.6", "fwd0.3"):
            for ws in (0, 1, 2):
                for blk in range(CONFIRM_BLOCKS):
                    r = logged.get((ga, a.fault, ws, blk, tag))
                    if r is not None and r["success_up"] == 1 and pick is None:
                        pick = (ws, blk, tag)
        ws, blk, tag = pick if pick else (0, 0, "fwd0.6")
        print(f"gate pick ({ga}): {pick}", flush=True)
    panels, replay = [], {"fault": a.fault, "walker": ws, "block": blk, "seed": CONFIRM_SEED + blk, "cmd": tag,
                          "pick": a.pick, "arms": {}}
    n_frames = 1000 // a.every
    for arm in arms:
        rec = {}
        rows = run_cell(specs[arm], a.fault, ws, CONFIRM_SEED, CONFIRM_BLOCKS, 1000, arm=arm, record=rec)
        idx = next(i for i, ep in enumerate(rec["eps"]) if ep.tag == tag and ep.seed == CONFIRM_SEED + blk)
        row = rows[idx]
        lg = logged.get((arm, a.fault, ws, blk, tag))
        match = None if lg is None else all(lg[k] == row[k] for k in FIELDS)
        replay["arms"][arm] = {"replayed": {k: row[k] for k in FIELDS},
                               "logged": None if lg is None else {k: lg[k] for k in FIELDS}, "match": match}
        print(arm, "match" if match else f"MISMATCH/{match}", {k: row[k] for k in FIELDS}, flush=True)
        panels.append(render_env(arm, rec, row, idx, a.fault, ws, a.every, a.w, a.h, n_frames))
        del rec
    frames = [np.concatenate([p[t] for p in panels], axis=1) for t in range(n_frames)]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ims = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=64) for f in frames[::2]]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=200, loop=0, optimize=True)
    strip_t = list(range(0, n_frames, max(1, n_frames // 8)))[:8]
    strip = np.concatenate([frames[t] for t in strip_t], axis=0)
    Image.fromarray(strip).save(out.with_name(out.stem + "_strip.png"))
    json.dump(replay, open(out.with_name(out.stem + "_replay.json"), "w"), indent=1)
    print("wrote", out, os.path.getsize(out) // 1024, "KB", flush=True)


if __name__ == "__main__":
    main()
