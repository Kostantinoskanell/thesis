"""X2: side-by-side chase-cam GIF + PNG strip of ONE evaluation episode for several arms, with replay check.

For each arm the WHOLE 20-block evaluation job (arm, cond, walker seed, chunk seed_start) is re-run through
x2_pathwayA.run_job(record=...) exactly as in the evaluation (same batch, same seeds); qpos of every env is
recorded per step and the chosen env is rendered offline (kinematic replay of qpos). The replayed row must
equal the logged row on every outcome field (written to <out>_replay.json).
Panel: chase camera behind/beside the trunk (smoothed heading), weak-leg geoms tinted red, e-vector bars
(FR FL RR RL ice; white tick = true value), inset of trunk xy path in the start frame (red actual, grey command).
Episode selection (pre-registered, mechanical): --pick rescue|allfail scans the eval log for the given cond in
order walker 0,1,2 -> block 0..39 -> command order (CANONICAL+NOVEL).
Run: MUJOCO_GL=egl OMP_NUM_THREADS=1 .venv/bin/python scripts/x2_render.py --cond weak_FR_0.5 --pick rescue --out ...gif
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw

from x2_pathwayA import ROOT, run_job, LOCO_CONDS
from x2_launch import ARCH, EVAL_START, EVAL_CHUNK, N_STEPS, eval_specs
from lrtma_eval import build_loco_episodes
from lrtma_collect import PerEnvBodyShiftBatch

ARMS = ["Frozen-TM", "Heuristic-A", "Constant-A", "Oracle-A"]
FIELDS = ["fell", "task_fail", "steps", "xy_err", "wz_err", "wz_signed", "e_mean", "boost_on_frac", "ice_on_frac",
          "da_mean"]
LEGS = ["FR", "FL", "RR", "RL"]


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def ideal_path(cmd, n, dt=0.02):
    x = y = th = 0.0; out = [(0.0, 0.0)]
    for _ in range(n):
        vx, vy, wz = cmd
        x += (vx * math.cos(th) - vy * math.sin(th)) * dt; y += (vx * math.sin(th) + vy * math.cos(th)) * dt
        th += wz * dt; out.append((x, y))
    return np.array(out)


def draw_inset(img, path, ideal, R, size=80):
    dr = ImageDraw.Draw(img); W, H = img.size
    x0, y0 = W - size - 3, H - size - 3
    dr.rectangle([x0, y0, x0 + size, y0 + size], fill=(255, 255, 255), outline=(0, 0, 0))
    cx, cy = x0 + size / 2, y0 + size / 2
    tr = lambda p: (cx - p[1] / R * size * 0.45, cy - p[0] / R * size * 0.45)
    if len(ideal) > 1:
        dr.line([tr(p) for p in ideal], fill=(160, 160, 160), width=1)
    if len(path) > 1:
        dr.line([tr(p) for p in path], fill=(220, 0, 0), width=2)
    dr.text((x0 + 2, y0 + 1), f"{R:.0f} m", fill=(0, 0, 0))


def draw_ebars(img, e, e_true, x0=4, y0=34, bw=10, hmax=40):
    dr = ImageDraw.Draw(img)
    names = LEGS + ["ice"]
    dr.rectangle([x0 - 2, y0 - 2, x0 + 5 * (bw + 4) + 2, y0 + hmax + 14], fill=(255, 255, 255))
    for j in range(5):
        x = x0 + j * (bw + 4)
        v = float(np.clip(e[j], 0, 1)); tv = float(np.clip(e_true[j], 0, 1))
        dr.rectangle([x, y0, x + bw, y0 + hmax], outline=(120, 120, 120))
        on = (e[j] >= 0.14) if j < 4 else (e[j] >= 0.30)
        dr.rectangle([x, y0 + hmax - v * hmax, x + bw, y0 + hmax], fill=(230, 120, 0) if on else (180, 180, 180))
        dr.line([x - 1, y0 + hmax - tv * hmax, x + bw + 1, y0 + hmax - tv * hmax], fill=(0, 0, 200), width=2)
        dr.text((x, y0 + hmax + 2), names[j][:2], fill=(0, 0, 0))


def true_e(cond, t):
    from nmc.locomotion.lrtma import shift_to_e_body
    sp = LOCO_CONDS[cond]
    if sp.get("dynamic"):
        g = [1, 1, 1, 1] if t < 250 else ([1, 1, 1, 0.5] if t < 600 else [0.5, 1, 1, 1])
        return shift_to_e_body(np.array(g, np.float32), 0.6, 0.0)
    return shift_to_e_body(np.array(sp["gains"], np.float32), sp["mu"], sp["pay"])


def weak_legs(cond, t):
    sp = LOCO_CONDS[cond]
    if sp.get("dynamic"):
        g = [1, 1, 1, 1] if t < 250 else ([1, 1, 1, 0.5] if t < 600 else [0.5, 1, 1, 1])
    else:
        g = sp["gains"]
    return [LEGS[i] for i in range(4) if g[i] < 1.0]


def render_panel(arm, rec, row, idx, cond, ws, every, w, h):
    import mujoco
    env = PerEnvBodyShiftBatch(1); m = env.model; d = env.datas[0]
    if LOCO_CONDS[cond].get("mu", 0.6) < 0.59:
        m.geom_rgba[env.floor_id] = [0.75, 0.88, 1.0, 1.0]
    leg_geoms = {L: [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(L)] for L in LEGS}
    rgba0 = m.geom_rgba.copy()
    r = mujoco.Renderer(m, height=h, width=w)
    eps = rec["eps"]; L = row["steps"]
    qp = np.array([q[idx] for q in rec["qpos"]])
    p0 = qp[0, :2].copy(); yaw0 = yaw_of(qp[0, 3:7])
    c, s = math.cos(-yaw0), math.sin(-yaw0)
    path = np.array([(c * (q[0] - p0[0]) - s * (q[1] - p0[1]), s * (q[0] - p0[0]) + c * (q[1] - p0[1])) for q in qp[:L]])
    ideal = ideal_path(eps[idx].cmd, L - 1)
    R = max(1.0, float(np.abs(np.concatenate([path, ideal])).max()))
    frames = []; yaw_s = None
    for t in range(0, L, every):
        q = qp[t]; d.qpos[:] = q; mujoco.mj_forward(m, d)
        yw = yaw_of(q[3:7])
        if yaw_s is None:
            yaw_s = yw
        else:
            dy = math.atan2(math.sin(yw - yaw_s), math.cos(yw - yaw_s)); yaw_s += 0.3 * dy
        m.geom_rgba[:] = rgba0
        for Lg in weak_legs(cond, t):
            for g in leg_geoms[Lg]:
                m.geom_rgba[g] = [0.9, 0.1, 0.1, 1.0]
        cam = mujoco.MjvCamera(); cam.lookat[:] = q[:3]; cam.lookat[2] = 0.22
        cam.distance, cam.azimuth, cam.elevation = 1.6, math.degrees(yaw_s) + 35.0, -18
        r.update_scene(d, camera=cam)
        img = Image.fromarray(r.render()); dr = ImageDraw.Draw(img)
        dr.rectangle([0, 0, w, 30], fill=(255, 255, 255))
        dr.text((4, 2), f"{arm}  w{ws} seed {eps[idx].seed} {eps[idx].tag}", fill=(0, 0, 0))
        dr.text((4, 15), f"{cond} t={t*0.02:4.1f}s h={q[2]:.2f}m", fill=(0, 0, 0))
        draw_ebars(img, rec["e"][t][idx], true_e(cond, t))
        draw_inset(img, path[: t + 1], ideal[: t + 1], R)
        frames.append(np.asarray(img))
    im = Image.fromarray(frames[-1].copy()); dr = ImageDraw.Draw(im)
    msg = (f"FELL {L*0.02:.1f}s" if row["fell"] else ("TASK FAIL xy=%.2f" % row["xy_err"] if row["task_fail"]
                                                      else "OK xy=%.2f" % row["xy_err"]))
    dr.rectangle([w // 2 - 60, h // 2 - 8, w // 2 + 60, h // 2 + 8], fill=(255, 255, 255))
    dr.text((w // 2 - 56, h // 2 - 6), msg, fill=(220, 0, 0) if row["task_fail"] else (0, 140, 0))
    frames[-1] = np.asarray(im)
    r.close(); del env
    return frames


def pick_episode(log_rows, cond, mode):
    from nmc.locomotion.l9_protocol import CANONICAL, NOVEL
    order = list({**CANONICAL, **NOVEL})
    idx = {}
    for rr in log_rows:
        if rr["cond"] == cond and rr["arm"] in ARMS:
            idx[(rr["arm"], rr["walker_seed"], rr["ep_seed"], rr["cmd_tag"])] = rr
    for ws in (0, 1, 2):
        for b in range(40):
            for tag in order:
                rs = {a: idx[(a, ws, EVAL_START + b, tag)] for a in ARMS}
                if mode == "rescue" and rs["Frozen-TM"]["fell"] == 1 and rs["Heuristic-A"]["fell"] == 0:
                    return ws, EVAL_START + b, tag
                if mode == "allfail" and all(rs[a]["task_fail"] == 1 for a in ARMS):
                    return ws, EVAL_START + b, tag
    raise SystemExit("no episode matches")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True)
    ap.add_argument("--pick", choices=["rescue", "allfail"], required=True)
    ap.add_argument("--log", default=str(ARCH / "results/eval.jsonl"))
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--w", type=int, default=280)
    ap.add_argument("--h", type=int, default=210)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"refusing to overwrite {args.out}")
    log_rows = [json.loads(l) for l in open(args.log)]
    ws, seed, tag = pick_episode(log_rows, args.cond, args.pick)
    chunk = EVAL_START + ((seed - EVAL_START) // EVAL_CHUNK) * EVAL_CHUNK
    print(f"picked {args.pick}: walker {ws} seed {seed} cmd {tag} (chunk {chunk})", flush=True)
    specs = dict(eval_specs())
    panels, checks = [], []
    for arm in ARMS:
        rec = {}
        rows = run_job((arm, specs[arm], args.cond, ws, chunk, EVAL_CHUNK, N_STEPS), record=rec)
        i = next(k for k, ep in enumerate(rec["eps"]) if ep.seed == seed and ep.tag == tag)
        row = rows[i]
        lr = next(r for r in log_rows if r["arm"] == arm and r["cond"] == args.cond and r["walker_seed"] == ws
                  and r["ep_seed"] == seed and r["cmd_tag"] == tag)
        diff = {f: (row[f], lr[f]) for f in FIELDS if row[f] != lr[f]}
        checks.append(dict(arm=arm, identical=not diff, diff=diff, row={f: row[f] for f in FIELDS}))
        print(f"  {arm}: fell {row['fell']} steps {row['steps']} task_fail {row['task_fail']} xy {row['xy_err']:.3f} "
              f"wz {row['wz_signed']:+.3f} e {row['e_mean']} | replay==log {not diff}", flush=True)
        panels.append(render_panel(arm, rec, row, i, args.cond, ws, args.every, args.w, args.h))
        del rec; gc.collect()
    n = max(len(p) for p in panels)
    panels = [p + [p[-1]] * (n - len(p)) for p in panels]
    frames = [np.concatenate([p[k] for p in panels], 1) for k in range(n)]
    imgs = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=96) for f in frames]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    imgs[0].save(args.out, save_all=True, append_images=imgs[1:], duration=int(1000 * 0.02 * args.every / 1.5),
                 loop=0, optimize=True)
    idx = np.linspace(0, n - 1, 6).astype(int)
    Image.fromarray(np.concatenate([frames[k] for k in idx], 0)).save(os.path.splitext(args.out)[0] + "_strip.png")
    json.dump(dict(args=vars(args), walker=ws, seed=seed, cmd=tag, checks=checks),
              open(os.path.splitext(args.out)[0] + "_replay.json", "w"), indent=1, default=float)
    print(f"{args.out}: {n} frames, {os.path.getsize(args.out)/1024:.0f} KB; strip frames {idx.tolist()}")


if __name__ == "__main__":
    main()
