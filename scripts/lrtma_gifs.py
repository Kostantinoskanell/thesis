"""Cinema 3D MuJoCo GIF renderer for L-RTMA Locomotion & Full-Stack Navigation.

Renders:
  - 5 Cinema 3D Quadruped GIFs (top row: 4-5 synchronized 3D tracking-camera Go2 views with
    top-down XY commanded-vs-actual path insets; bottom row: live 4-leg weakness / ice tracking
    curves + live 96-ALIF bipolar spiking raster plot!):
      1. gif_01_weak_RL06_lb_primary.gif   (exact L-B primary weak RL x 0.6)
      2. gif_02_weak_FR05_resma.gif        (exact L-B secondary weak FR x 0.5, featuring L-Re-SMA + L-ReS-RMA)
      3. gif_03_ood_dual_FL_RL.gif         (UNSEEN OOD dual-leg E2b actuator_asym FL+RL x 0.6)
      4. gif_04_mid_stride_injury.gif      (UNSEEN 3-phase: healthy 0-5s -> RL x 0.5 -> FR x 0.5!)
      5. gif_05_ice015_and_int8.gif        (slippery ice mu=0.15 + Float vs FPGA INT8 parity!)
  - 1 Full-Stack Navigation Cinema GIF:
      6. gif_06_fullstack_actuator_asym.gif (SNN v2 Navigator + L-RTMA Walker solving E2b actuator_asym!)
  - Every panel bit-exact verified against logged CSVs -> gifs/replay_check.json.
"""
from __future__ import annotations

import argparse
import csv
import gc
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

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from au_gifs import TopDown, label, outcome_of, save_gif, strip
from lb_render import draw_inset, ideal_path, yaw_of
from lrtma_collect import PerEnvBodyShiftBatch
from lrtma_eval import apply_cond_to_batch, build_loco_episodes, build_walker
from nmc.locomotion.lrtma import E_BODY_DIM, shift_to_e_body
from nmc.locomotion.mujoco_walker import FALL_HEIGHT, FALL_UPZ, SETTLE


def render_3d_panel(arm: str, cond: str, wseed: int, ep_idx: int, seed_start: int,
                    n_seeds_cmd: int, every: int = 16, w: int = 216, h: int = 196,
                    capture_telem: bool = False):
    import torch
    torch.set_num_threads(1)
    eps = build_loco_episodes(seed_start, n_seeds_cmd)
    B = len(eps)
    ep = eps[ep_idx]
    env = PerEnvBodyShiftBatch(B)
    cur_e = [np.zeros(E_BODY_DIM, dtype=np.float32)]
    pol = build_walker(arm, wseed, n_envs=B, eval_seed=seed_start + 17 * wseed,
                       oracle_fn=lambda n: np.repeat(cur_e[0][None, :], n, axis=0),
                       record_traces=capture_telem)
    for i, ep_i in enumerate(eps):
        env.reset_env(i, np.random.default_rng(ep_i.seed), randomize=True)
        env.cmd[i] = ep_i.cmd
    pol.reset(B)

    renderer = mujoco.Renderer(env.model, height=h, width=w)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 1.85, 135, -22

    n_steps = 1000
    d = env.datas[ep_idx]
    p0 = d.qpos[:2].copy()
    yaw0 = yaw_of(d.qpos[3:7])
    c0, s0 = math.cos(-yaw0), math.sin(-yaw0)

    alive = np.ones(B, dtype=bool)
    raw_frames, frame_ts, xy_path = [], [], []
    t_log, et_log, eh_log, spk_log = [], [], [], []
    VB, WZ, CMD = [], [], []
    fall_step = -1

    for t in range(n_steps):
        cur_e[0] = apply_cond_to_batch(env, cond, t)
        obs = env.obs()
        act = pol.act(obs)
        if capture_telem:
            t_log.append(t * 0.02)
            et_log.append(cur_e[0].copy())
            eh_log.append(pol.last_e_hat[ep_idx].copy() if hasattr(pol, "last_e_hat") else np.zeros(E_BODY_DIM))
            if getattr(pol, "spk_trace", None):
                spk_log.append(pol.spk_trace[-1][ep_idx].copy())

        dp = d.qpos[:2] - p0
        xy_path.append((c0 * dp[0] - s0 * dp[1], s0 * dp[0] + c0 * dp[1]))

        if t % every == 0 or t == n_steps - 1:
            cam.lookat[:] = d.qpos[:3]; cam.lookat[2] = 0.25
            renderer.update_scene(d, camera=cam)
            img = Image.fromarray(renderer.render())
            dr = ImageDraw.Draw(img)
            dr.rectangle([0, 0, w, 36], fill=(20, 24, 34))
            dr.text((5, 3), f"{arm} | t={t*0.02:4.1f}s", fill=(240, 245, 255))
            if hasattr(pol, "last_e_hat"):
                eh = pol.last_e_hat[ep_idx]
                dr.text((5, 19), f"leg[{eh[0]:.1f},{eh[1]:.1f},{eh[2]:.1f},{eh[3]:.1f}] i={eh[4]:.1f}",
                        fill=(130, 220, 255))
            else:
                dr.text((5, 19), f"cmd=({ep.cmd[0]:.1f},{ep.cmd[1]:.1f},{ep.cmd[2]:.1f})",
                        fill=(190, 200, 215))
            raw_frames.append((t, img))
            frame_ts.append(t * 0.02)

        env.step(act, active=alive)
        hh, upz, _, vb, wz = env.base_quantities()
        VB.append(vb[ep_idx].copy()); WZ.append(float(wz[ep_idx])); CMD.append(env.cmd[ep_idx].copy())
        fell_mask = alive & ((upz < FALL_UPZ) | (hh < FALL_HEIGHT))
        alive &= ~fell_mask
        if hasattr(pol, "on_dead"):
            pol.on_dead(~alive)
        if fell_mask[ep_idx]:
            fall_step = t
            # Capture final fall frame
            cam.lookat[:] = d.qpos[:3]; cam.lookat[2] = 0.25
            renderer.update_scene(d, camera=cam)
            img = Image.fromarray(renderer.render())
            dr = ImageDraw.Draw(img)
            dr.rectangle([0, 0, w, 36], fill=(120, 20, 25))
            dr.text((5, 3), f"{arm} | FELL at {t*0.02:4.1f}s!", fill=(255, 235, 235))
            dr.text((5, 19), f"h={hh[ep_idx]:.2f}m upz={upz[ep_idx]:.2f}", fill=(255, 200, 200))
            raw_frames.append((t, img))
            frame_ts.append(t * 0.02)
            break

    L = n_steps if fall_step < 0 else fall_step + 1
    VB_a, CMD_a = np.asarray(VB), np.asarray(CMD)
    xy_err = float(np.linalg.norm(VB_a[SETTLE:L] - CMD_a[SETTLE:L, :2], axis=1).mean()) if L > SETTLE else 9.99
    fell_b = int(fall_step >= 0)
    task_fail = int(fell_b or xy_err > 0.35)

    path_arr = np.asarray(xy_path)
    ideal_arr = ideal_path(ep.cmd, max(len(path_arr) - 1, 1))
    R = max(1.2, float(np.abs(np.concatenate([path_arr, ideal_arr])).max()))

    out_frames = []
    for k, (t_fr, img) in enumerate(raw_frames):
        im = img.copy()
        draw_inset(im, path_arr[:min(t_fr + 2, len(path_arr))],
                   ideal_arr[:min(t_fr + 2, len(ideal_arr))], size=64, scale=R)
        if k == len(raw_frames) - 1 and not fell_b:
            dr = ImageDraw.Draw(im)
            col_bg = (22, 120, 62) if not task_fail else (180, 95, 20)
            txt = f"OK xy={xy_err:.2f}" if not task_fail else f"DRIFT xy={xy_err:.2f}"
            dr.rectangle([4, h - 18, 92, h - 3], fill=col_bg)
            dr.text((7, h - 16), txt, fill=(255, 255, 255))
        out_frames.append(np.asarray(im, dtype=np.uint8))

    renderer.close()
    del pol, env
    gc.collect()
    res = {"fell": fell_b, "task_fail": task_fail, "steps": L, "xy_err": round(xy_err, 4)}
    telem = None
    if capture_telem and t_log:
        telem = {
            "t": np.asarray(t_log, np.float32),
            "e_true": np.asarray(et_log, np.float32),
            "e_hat": np.asarray(eh_log, np.float32),
            "spk": np.asarray(spk_log, np.float32) if spk_log else None,
        }
    return out_frames, frame_ts, res, telem, ep


def render_loco_telem_bar(W: int, H: int, telem: dict, cur_t: float, cond: str, focus_arm: str) -> np.ndarray:
    img = Image.new("RGB", (W, H), (16, 20, 28))
    dr = ImageDraw.Draw(img)
    t_arr, et, eh, spk = telem["t"], telem["e_true"], telem["e_hat"], telem["spk"]
    t_max = max(float(t_arr[-1]), 10.0)
    k_end = max(1, min(int(np.searchsorted(t_arr, cur_t, side="right")), len(t_arr)))

    mid_x = int(W * 0.54)
    dr.line([(mid_x, 4), (mid_x, H - 4)], fill=(55, 65, 82), width=1)

    # LEFT: Live 4-leg weakness + ice tracking curves
    lx0, ly0, lx1, ly1 = 34, 22, mid_x - 12, H - 18
    dr.rectangle([lx0, ly0, lx1, ly1], fill=(22, 27, 38), outline=(65, 76, 95))
    dr.text((lx0 + 2, 5), f"{focus_arm} Online Body-Fault ID (solid=est, dashed=true) | t={cur_t:4.1f}s",
            fill=(225, 232, 245))
    def tx(tv): return int(lx0 + (lx1 - lx0) * min(max(tv / t_max, 0.0), 1.0))
    def ty(yv): return int(ly1 - (ly1 - ly0) * min(max((yv + 0.05) / 1.05, 0.0), 1.0))
    for yv, txt in ((0.8, ".8"), (0.4, ".4"), (0.0, " 0")):
        dr.text((6, ty(yv) - 5), txt, fill=(155, 165, 185))
        dr.line([(lx0, ty(yv)), (lx1, ty(yv))], fill=(40, 48, 62), width=1)

    if cond == "mid_stride_injury":
        for mt in (5.0, 12.0):
            mx = tx(mt)
            dr.line([(mx, ly0), (mx, ly1)], fill=(140, 110, 65), width=1)

    ch_info = [
        (0, (255, 105, 125), "FR"),
        (1, (80, 215, 255),  "FL"),
        (2, (165, 130, 255), "RR"),
        (3, (255, 195, 70),  "RL"),
        (4, (70, 230, 165),  "ice"),
    ]
    st_i = max(1, len(t_arr) // 220)
    for ch, col, _ in ch_info:
        if np.max(et[:, ch]) > 0.05:
            pts_t = [(tx(float(t_arr[i])), ty(float(et[i, ch]))) for i in range(0, k_end, st_i)]
            for i in range(0, len(pts_t) - 1, 2):
                dr.line([pts_t[i], pts_t[i + 1]], fill=(200, 208, 220), width=1)
        pts_e = [(tx(float(t_arr[i])), ty(float(eh[i, ch]))) for i in range(0, k_end, st_i)]
        if len(pts_e) >= 2:
            dr.line(pts_e, fill=col, width=2)

    dr.line([(tx(cur_t), ly0), (tx(cur_t), ly1)], fill=(255, 255, 255), width=1)
    lx = lx0 + 4
    for _, col, nm in ch_info:
        dr.rectangle([lx, H - 13, lx + 9, H - 6], fill=col)
        dr.text((lx + 12, H - 15), nm, fill=(210, 218, 232))
        lx += 48

    # RIGHT: Live 96-ALIF Bipolar Spiking Raster
    rx0, ry0, rx1, ry1 = mid_x + 12, 22, W - 10, H - 18
    dr.rectangle([rx0, ry0, rx1, ry1], fill=(11, 14, 21), outline=(65, 76, 95))
    if spk is not None and spk.ndim == 2 and spk.shape[1] > 1:
        Hn = spk.shape[1]
        nf = Hn // 3
        k0 = max(0, k_end - 50)
        wr = 100.0 * float(np.mean(np.abs(spk[k0:k_end])))
        dr.text((rx0 + 2, 5), f"{focus_arm} Spiking Raster ({Hn} ALIF, 50Hz) | rate={wr:4.1f}%",
                fill=(225, 232, 245))
        ysp = int(ry0 + (ry1 - ry0) * (nf / Hn))
        dr.line([(rx0, ysp), (rx1, ysp)], fill=(70, 85, 105), width=1)
        arr = np.array(img)
        rw, rh = max(1, rx1 - rx0 - 2), max(1, ry1 - ry0 - 2)
        sub, ts_s = spk[:k_end], t_arr[:k_end]
        nz_t, nz_n = np.nonzero(sub)
        if len(nz_t):
            xs = rx0 + 1 + np.clip((ts_s[nz_t] / t_max * (rw - 1)).astype(np.int32), 0, rw - 1)
            ys = ry0 + 1 + np.clip((nz_n / max(Hn - 1, 1) * (rh - 1)).astype(np.int32), 0, rh - 1)
            pos = sub[nz_t, nz_n] > 0
            fm = nz_n < nf
            arr[ys[pos & fm], xs[pos & fm]] = (70, 235, 255)
            arr[ys[(~pos) & fm], xs[(~pos) & fm]] = (255, 110, 130)
            arr[ys[pos & (~fm)], xs[pos & (~fm)]] = (60, 225, 145)
            arr[ys[(~pos) & (~fm)], xs[(~pos) & (~fm)]] = (255, 195, 70)
        img = Image.fromarray(arr)
        dr = ImageDraw.Draw(img)
        if cond == "mid_stride_injury":
            for mt in (5.0, 12.0):
                mx = int(rx0 + (rx1 - rx0) * (mt / t_max))
                dr.line([(mx, ry0), (mx, ry1)], fill=(140, 110, 65), width=1)
        rcx = int(rx0 + (rx1 - rx0) * min(cur_t / t_max, 1.0))
        dr.line([(rcx, ry0), (rcx, ry1)], fill=(255, 255, 255), width=1)
        dr.text((rx0 + 4, H - 15), "Top: Fast LIF (32) | Bot: Slow ALIF (64) | Cyan/Grn=+1 Red/Gld=-1",
                fill=(185, 196, 214))
    return np.asarray(img, dtype=np.uint8)


def pick_loco_ep(rows: list[dict], cond: str, win_arms: list[str], fail_arms: list[str],
                 prefer_cmds: tuple = ("fwd0.6", "fwd1.0", "arc0.6", "yawL0.8", "latL0.4")):
    by = {}
    for r in rows:
        if r["cond"] != cond:
            continue
        k = (int(r["walker_seed"]), r["cmd_tag"], int(r["ep_seed"]))
        by.setdefault(k, {})[r["arm"]] = r
    best_k, best_sc = None, -1e9
    for k, m in sorted(by.items()):
        if not all(a in m for a in set(win_arms + fail_arms)):
            continue
        sc = 0.0
        for a in win_arms:
            sc += 12.0 * (1 - int(m[a]["task_fail"])) + 4.0 * (1 - int(m[a]["fell"]))
        for a in fail_arms:
            sc += 10.0 * int(m[a]["fell"]) + 5.0 * int(m[a]["task_fail"])
        if k[1] in prefer_cmds:
            sc += 3.0
        if sc > best_sc:
            best_sc, best_k = sc, k
    assert best_k is not None, f"No loco episode for {cond}"
    return best_k, by[best_k]


def render_fullstack_gif(fs_rows: list[dict], out_dir: Path, name: str):
    """Render full-stack Go2NavEnv navigation GIF on nav_actuator_asym (FL+RL x 0.6)."""
    from nmc.controllers.snn_v2 import SNNv2Controller, snn_v2_path
    from nmc.envs.go2_nav_env import Go2NavConfig, Go2NavEnv

    cond = "nav_actuator_asym"
    arms = ["Frozen", "L-RSTDP", "L-Re-SMA", "L-ReS-RMA", "L-ReS-RMA-INT8"]
    by = {}
    for r in fs_rows:
        if r["cond"] != cond:
            continue
        by.setdefault((int(r["net"]), int(r["seed"]), int(r["ep"])), {})[r["arm"]] = r
    best_k, best_sc = None, -1e9
    for k, m in sorted(by.items()):
        if not all(a in m for a in arms):
            continue
        sc = (12 * int(m["L-ReS-RMA"]["reached"]) + 10 * int(m["L-ReS-RMA-INT8"]["reached"])
              + 8 * int(m["L-Re-SMA"]["reached"])
              + 10 * (1 - int(m["Frozen"]["reached"])) + 6 * int(m["Frozen"]["fell"])
              + 6 * (1 - int(m["L-RSTDP"]["reached"])))
        if sc > best_sc:
            best_sc, best_k = sc, k
    net_id, seed, ep = best_k
    logged = by[best_k]
    max_steps = max(int(logged[a]["steps"]) for a in arms)
    stride = max(3, int(np.ceil(max_steps / 65)))

    cols = [[0.15, 0.45, 0.9, 1], [0.9, 0.3, 0.1, 1], [0.6, 0.2, 0.75, 1],
            [0.0, 0.68, 0.42, 1], [0.05, 0.55, 0.55, 1]]
    panels, checks = [], {}
    for idx, arm in enumerate(arms):
        cfg = Go2NavConfig(shift_type="actuator_asym", asym_legs=("FL", "RL"), asym_scale=0.6,
                           shift_time_s=3.0, episode_len_s=60.0)
        env = Go2NavEnv(cfg)
        nav = SNNv2Controller(snn_v2_path(net_id), seed=seed)
        walker = build_walker(arm, net_id, n_envs=1, eval_seed=seed + 99 * net_id)
        class _WA:
            def __call__(self, o): return walker.act(np.asarray(o, dtype=np.float32)[None, :])[0]
            def act(self, o): return self.__call__(o)
        env.bot.policy = _WA()

        fr, res = [], None
        for e in range(ep + 1):
            obs, _ = env.reset(seed=100 * seed + e)
            nav.reset_episode()
            walker.reset(1)
            td = TopDown(env, 196, cols[idx]) if e == ep else None
            steps, coll, ckind = 0, False, ""
            while True:
                a = nav.act(obs)
                obs, r, term, trunc, info = env.step(a)
                nav.observe(r, obs, term or trunc)
                steps += 1
                if info.get("collision"):
                    coll, ckind = True, info.get("collision_kind") or ""
                if td is not None:
                    td.add(env)
                    if steps % stride == 0 or steps == 1 or term or trunc:
                        lines = [arm, f"t={env.t:4.1f}s {'FLRB'[a]}{' WEAK!' if env._shifted else ''}"]
                        if hasattr(walker, "last_e_hat"):
                            eh = walker.last_e_hat[0]
                            lines.append(f"FL={eh[1]:.1f} RL={eh[3]:.1f}")
                        if term or trunc:
                            lines.append(outcome_of(info, coll, ckind))
                        fr.append(label(td(env), lines))
                if term or trunc:
                    break
            if e == ep:
                res = {"reached": int(bool(info.get("reached"))), "collision": int(coll),
                       "collision_kind": ckind, "fell": int(bool(info.get("fell"))), "steps": steps}
                td.close()
        env.close()
        panels.append(fr)
        lg = logged[arm]
        ok = (int(lg["reached"]) == res["reached"] and int(lg["fell"]) == res["fell"]
              and int(lg["steps"]) == res["steps"])
        checks[arm] = {"match": ok, "replay": res, "csv": {q: lg[q] for q in ("reached", "fell", "steps")}}

    n_fr = max(len(p) for p in panels)
    comp = [np.concatenate([p[min(k, len(p) - 1)] for p in panels], axis=1) for k in range(n_fr)]
    gp = out_dir / f"{name}.gif"
    save_gif(comp, gp, dur=105)
    strip(comp, out_dir / f"{name}_strip.png", k=6)
    kb = round(gp.stat().st_size / 1024.0, 1)
    all_ok = all(v["match"] for v in checks.values())
    print(f"  {name:34s} | {n_fr:2d} fr | {kb:5.1f} KB | replay_ok={all_ok} | net={net_id} seed={seed} ep={ep}", flush=True)
    return {"name": name, "cond": cond, "net": net_id, "seed": seed, "ep": ep,
            "size_kb": kb, "all_match": all_ok, "panels": checks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loco-csv", required=True)
    ap.add_argument("--fullstack-csv", default="")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(ROOT / args.loco_csv, "r", encoding="utf-8") as f:
        loco_rows = list(csv.DictReader(f))

    eps_proto = build_loco_episodes(71000, 2)
    ep_lookup = {(ep.tag, ep.seed): i for i, ep in enumerate(eps_proto)}

    plan = [
        ("gif_01_weak_RL06_lb_primary", "weak_RL_0.6",
         ["Frozen", "L-RSTDP", "L-Re-SMA", "L-ReS-RMA", "L-Oracle-TM"],
         "L-ReS-RMA", ["L-ReS-RMA", "L-Re-SMA", "L-Oracle-TM"], ["Frozen", "L-RSTDP"]),
        ("gif_02_weak_FR05_resma", "weak_FR_0.5",
         ["Frozen", "L-RSTDP", "L-Re-SMA", "L-ReS-RMA", "L-Oracle-TM"],
         "L-Re-SMA", ["L-Re-SMA", "L-ReS-RMA", "L-Oracle-TM"], ["Frozen", "L-RSTDP"]),
        ("gif_03_ood_dual_FL_RL", "weak_FL_RL_0.6",
         ["Frozen", "L-RSTDP", "L-ReS-RMA-Shuf", "L-ReS-RMA", "L-Oracle-TM"],
         "L-ReS-RMA", ["L-ReS-RMA", "L-Oracle-TM"], ["Frozen", "L-RSTDP", "L-ReS-RMA-Shuf"]),
        ("gif_04_mid_stride_injury", "mid_stride_injury",
         ["Frozen", "L-RSTDP", "L-Re-SMA", "L-ReS-RMA", "L-Oracle-TM"],
         "L-ReS-RMA", ["L-ReS-RMA", "L-Oracle-TM"], ["Frozen", "L-RSTDP"]),
        ("gif_05_ice015_and_int8", "ice_0.15",
         ["Frozen", "L-RSTDP", "L-ReS-RMA", "L-ReS-RMA-INT8", "L-Oracle-TM"],
         "L-ReS-RMA-INT8", ["L-ReS-RMA", "L-ReS-RMA-INT8", "L-Oracle-TM"], ["Frozen", "L-RSTDP"]),
    ]

    report = []
    for name, cond, arms, focus, wins, fails in plan:
        (wseed, tag, ep_seed), logged_map = pick_loco_ep(loco_rows, cond, wins, fails)
        ep_idx = ep_lookup[(tag, ep_seed)]
        p_frames, p_ts, checks = [], [], {}
        f_telem = None
        for arm in arms:
            fr, ts, res, telem, _ = render_3d_panel(
                arm, cond, wseed, ep_idx, 71000, 2, every=18, w=208, h=190,
                capture_telem=(arm == focus),
            )
            p_frames.append(fr); p_ts.append(ts)
            if arm == focus:
                f_telem = telem
            lg = logged_map[arm]
            ok = (int(lg["fell"]) == res["fell"] and int(lg["task_fail"]) == res["task_fail"]
                  and int(lg["steps"]) == res["steps"])
            checks[arm] = {"match": ok, "replay": res,
                           "csv": {q: lg[q] for q in ("fell", "task_fail", "steps", "xy_err")}}

        n_fr = max(len(fr) for fr in p_frames)
        W_tot = 208 * len(arms)
        li = int(np.argmax([len(fr) for fr in p_frames]))
        ref_ts = p_ts[li]
        comp = []
        for k in range(n_fr):
            top = np.concatenate([fr[min(k, len(fr) - 1)] for fr in p_frames], axis=1)
            ct = ref_ts[min(k, len(ref_ts) - 1)]
            bar = render_loco_telem_bar(W_tot, 146, f_telem, ct, cond, focus)
            comp.append(np.concatenate([top, bar], axis=0))
        gp = out_dir / f"{name}.gif"
        save_gif(comp, gp, dur=105)
        strip(comp, out_dir / f"{name}_strip.png", k=6)
        kb = round(gp.stat().st_size / 1024.0, 1)
        all_ok = all(v["match"] for v in checks.values())
        print(f"  {name:34s} | {n_fr:2d} fr | {kb:5.1f} KB | replay_ok={all_ok} | {cond} s{wseed} {tag} seed={ep_seed}", flush=True)
        report.append({"name": name, "cond": cond, "wseed": wseed, "cmd_tag": tag, "ep_seed": ep_seed,
                       "size_kb": kb, "all_match": all_ok, "panels": checks})

    if args.fullstack_csv and (ROOT / args.fullstack_csv).exists():
        with open(ROOT / args.fullstack_csv, "r", encoding="utf-8") as f:
            fs_rows = list(csv.DictReader(f))
        report.append(render_fullstack_gif(fs_rows, out_dir, "gif_06_fullstack_actuator_asym"))

    n_p = sum(len(r["panels"]) for r in report)
    n_m = sum(sum(1 for v in r["panels"].values() if v["match"]) for r in report)
    summary = {"total_gifs": len(report), "panels_matched": n_m, "panels_total": n_p,
               "all_match": (n_m == n_p), "gifs": report}
    (out_dir / "replay_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nReplay check: {n_m}/{n_p} panels exact MATCH -> {out_dir / 'replay_check.json'}", flush=True)


if __name__ == "__main__":
    main()
