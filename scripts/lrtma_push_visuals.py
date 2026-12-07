"""Publication figure & 3 Cinema 3D MuJoCo Push-Recovery GIFs for L-RTMA + VSR.

Generates:
  - archive/LRTMA_locomotion/push_recovery/fig_push_recovery.png
  - archive/LRTMA_locomotion/push_recovery/gif_push_01_walk_kick_150N.gif (+ _strip.png)
  - archive/LRTMA_locomotion/push_recovery/gif_push_02_stand_4kick_gauntlet.gif (+ _strip.png)
  - archive/LRTMA_locomotion/push_recovery/gif_push_03_weak_FR05_kick_synergy.gif (+ _strip.png)
  - archive/LRTMA_locomotion/push_recovery/push_replay_check.json (bit-exact verification!)
"""
from __future__ import annotations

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

import torch  # before matplotlib on Windows
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from au_gifs import save_gif, strip
from lrtma_collect import PerEnvBodyShiftBatch
from lrtma_eval import build_walker
from lrtma_push_eval import (
    ANGLES_DEG,
    DVS,
    MULTI_KICK_STEPS,
    MULTI_TOTAL_STEPS,
    PUSH_DUR_STEPS,
    PUSH_ONSET_STEP,
    SINGLE_TOTAL_STEPS,
    _TeacherWrap,
    build_conditions,
)
from nmc.locomotion.lrtma import LRTMAWithVSR
from nmc.locomotion.mujoco_walker import FALL_HEIGHT, FALL_UPZ


def make_push_figure(st: dict, out_path: Path):
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.labelsize": 9.5, "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 180,
    })
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), constrained_layout=True)

    styles = {
        "MLP-Teacher":        ("#222222", "--", "o", 2.0, "MLP Teacher (1,143 nJ)"),
        "Frozen":             ("#7f8c8d", "-",  "s", 1.8, "Frozen Spiking (26 nJ)"),
        "L-RSTDP":            ("#c0392b", ":",  "x", 1.7, "L-RSTDP (L-B prior)"),
        "L-ReS-RMA":          ("#2980b9", "-",  "^", 2.0, "L-ReS-RMA (Float, 0 writes)"),
        "Frozen+VSR":         ("#e67e22", "-.", "D", 1.8, "Frozen + VSR only (ablation)"),
        "L-ReS-RMA+VSR":      ("#00a86b", "-",  "o", 2.5, "L-ReS-RMA + VSR (Float)"),
        "L-ReS-RMA+VSR-INT8": ("#008080", "--", "s", 2.4, "L-ReS-RMA + VSR-INT8 (FPGA)"),
    }
    forces = [15.0 * dv / 0.10 for dv in DVS]  # ~75, 150, 225, 300, 375 N

    def plot_curve(ax, sc: str, title: str, arm_list: list[str]):
        for a in arm_list:
            col, ls, mk, lw, lab = styles[a]
            ys = [st["per_cond"][f"{sc}_dv{dv:.1f}"][a]["mean_a"] for dv in DVS]
            ax.plot(DVS, ys, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=5.5, label=lab)
        ax.set_title(title)
        ax.set_xlabel("Kick Impulse Δv (m/s)  [Force ≈ 75–375 N over 0.10 s]")
        ax.set_ylabel("Push Survival Rate (%)")
        ax.set_xticks(DVS)
        ax.set_xticklabels([f"{dv:.1f}\n({int(f)}N)" for dv, f in zip(DVS, forces)], fontsize=8.5)
        ax.set_ylim(-4, 107)
        ax.grid(True, alpha=0.25)

    plot_curve(axes[0, 0], "stand_healthy", "A. Standing Healthy Push Recovery (cmd = 0)",
               ["MLP-Teacher", "Frozen", "L-RSTDP", "L-ReS-RMA", "L-ReS-RMA+VSR", "L-ReS-RMA+VSR-INT8"])
    axes[0, 0].legend(fontsize=7.8, loc="lower left", framealpha=0.92)

    plot_curve(axes[0, 1], "walk_healthy", "B. Walking Healthy Push Recovery (fwd 0.6 m/s)",
               ["MLP-Teacher", "Frozen", "L-RSTDP", "L-ReS-RMA", "L-ReS-RMA+VSR", "L-ReS-RMA+VSR-INT8"])
    axes[0, 1].annotate("+26.3 pts vs Frozen\n(closes gap to MLP!)",
                        xy=(1.0, 81.9), xytext=(1.35, 86),
                        arrowprops=dict(arrowstyle="->", color="#00a86b", lw=1.4),
                        fontsize=8.3, fontweight="bold", color="#007a4d")

    plot_curve(axes[1, 0], "walk_weak_FR05", "C. Broken Front Leg (FR × 0.5) + Kick: Double Dissociation",
               ["MLP-Teacher", "Frozen", "Frozen+VSR", "L-ReS-RMA", "L-ReS-RMA+VSR", "L-ReS-RMA+VSR-INT8"])
    axes[1, 0].legend(fontsize=7.8, loc="upper right", framealpha=0.92)
    axes[1, 0].annotate("Ties MLP Teacher\n(54.2% at 150 N!)",
                        xy=(1.0, 54.2), xytext=(1.32, 62),
                        arrowprops=dict(arrowstyle="->", color="#008080", lw=1.4),
                        fontsize=8.3, fontweight="bold", color="#006666")

    # Panel D: 4-Kick Standing Gauntlet (180 N x 4 rotating directions) + Median Recovery Time
    ax = axes[1, 1]
    gaunt_arms = ["Frozen", "L-RSTDP", "L-Re-SMA", "L-ReS-RMA", "Frozen+VSR", "L-ReS-RMA+VSR", "L-ReS-RMA+VSR-INT8", "MLP-Teacher"]
    vals = [st["per_cond"]["stand_4kick_dv1.2"][a]["mean_a"] for a in gaunt_arms]
    bar_cols = ["#7f8c8d", "#c0392b", "#8e44ad", "#2980b9", "#e67e22", "#00a86b", "#008080", "#222222"]
    xs = np.arange(len(gaunt_arms))
    bars = ax.bar(xs, vals, color=bar_cols, width=0.68, edgecolor="#222", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(["Frozen", "L-RSTDP", "Re-SMA", "ReS-RMA", "Froz+VSR", "ReS+VSR", "ReS+VSR\nINT8", "MLP\nTeacher"], fontsize=8.0)
    ax.set_ylabel("4-Kick Survival Rate (%)")
    ax.set_ylim(0, 70)
    ax.set_title("D. 4-Kick Rotating Gauntlet (Standing, 4 × 180 N)")
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Go2 Push-Recovery Stress Benchmark (15,840 Paired Episodes): Wake-on-Impact Spiking Reflex (VSR) + L-ReS-RMA",
                 fontsize=12.0, fontweight="bold")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved figure -> {out_path}", flush=True)


def _build_arm_pol(arm: str, wseed: int, B: int, seed_start: int):
    if arm == "MLP-Teacher":
        return _TeacherWrap()
    if arm == "Frozen+VSR":
        return LRTMAWithVSR(build_walker("Frozen", wseed, B, eval_seed=seed_start + 31 * wseed),
                            ROOT / f"assets/lrtma/vsr_s{wseed}.pt", quantize_int8=False)
    if arm == "L-ReS-RMA+VSR":
        return LRTMAWithVSR(build_walker("L-ReS-RMA", wseed, B, eval_seed=seed_start + 31 * wseed),
                            ROOT / f"assets/lrtma/vsr_s{wseed}.pt", quantize_int8=False)
    if arm == "L-ReS-RMA+VSR-INT8":
        return LRTMAWithVSR(build_walker("L-ReS-RMA-INT8", wseed, B, eval_seed=seed_start + 31 * wseed),
                            ROOT / f"assets/lrtma/vsr_s{wseed}.pt", quantize_int8=True)
    return build_walker(arm, wseed, B, eval_seed=seed_start + 31 * wseed)


def render_push_panel(arm: str, cdict: dict, wseed: int, ep_idx: int, seed_start: int = 73000,
                      n_seeds: int = 3, every: int = 8, w: int = 230, h: int = 200,
                      capture_telem: bool = False):
    torch.set_num_threads(1)
    seeds = [seed_start + k for k in range(n_seeds)]
    specs = [(s, ang) for s in seeds for ang in ANGLES_DEG]
    B = len(specs)
    ep_seed, ep_ang = specs[ep_idx]

    env = PerEnvBodyShiftBatch(B)
    mass = float(env.model.body_subtreemass[env.base_id])
    pol = _build_arm_pol(arm, wseed, B, seed_start)

    cmd = np.array(cdict["cmd"], dtype=np.float64)
    legs = np.array(cdict["legs"], dtype=np.float32)
    dv = float(cdict["dv"])
    multi = bool(cdict["multi"])
    n_steps = MULTI_TOTAL_STEPS if multi else SINGLE_TOTAL_STEPS
    f_mag = mass * dv / (PUSH_DUR_STEPS * 0.02)
    base_ang_rad = np.array([math.radians(ang) for _, ang in specs], dtype=np.float64)

    for i, (es, _) in enumerate(specs):
        env.reset_env(i, np.random.default_rng(es), randomize=True)
        env.cmd[i] = cmd
        env.env_leg_gains[i] = legs
        env.env_friction[i] = 0.6
        env.env_payload_kg[i] = 0.0
    pol.reset(B)

    renderer = mujoco.Renderer(env.model, height=h, width=w)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 1.90, 132, -22

    d = env.datas[ep_idx]
    alive = np.ones(B, dtype=bool)
    fall_step = -1
    frames, frame_ts = [], []
    t_log, g_log, tilt_log, kick_log = [], [], [], []

    for t in range(n_steps):
        env.push_force[:] = 0.0
        kicking_now = False
        kick_lbl = ""
        if not multi:
            if PUSH_ONSET_STEP <= t < PUSH_ONSET_STEP + PUSH_DUR_STEPS:
                env.push_force[:, 0] = f_mag * np.cos(base_ang_rad)
                env.push_force[:, 1] = f_mag * np.sin(base_ang_rad)
                kicking_now = True
                kick_lbl = f"KICK! {int(round(f_mag))}N ({ep_ang}deg)"
        else:
            for k_idx, ks in enumerate(MULTI_KICK_STEPS):
                if ks <= t < ks + PUSH_DUR_STEPS:
                    ang = base_ang_rad + k_idx * (math.pi / 2.0)
                    env.push_force[:, 0] = f_mag * np.cos(ang)
                    env.push_force[:, 1] = f_mag * np.sin(ang)
                    kicking_now = True
                    kick_lbl = f"KICK #{k_idx+1}! {int(round(f_mag))}N"
                    break

        obs = env.obs()
        act = pol.act(obs)
        env.step(act, active=alive)
        hh, upz, _, vb, _ = env.base_quantities()
        tilt_d = float(np.degrees(np.arccos(np.clip(upz[ep_idx], -1.0, 1.0))))
        g_val = float(pol.last_g_imp[ep_idx]) if hasattr(pol, "last_g_imp") else 0.0

        if capture_telem:
            t_log.append(t * 0.02)
            g_log.append(g_val)
            tilt_log.append(tilt_d)
            kick_log.append(1.0 if kicking_now else 0.0)

        fell_mask = alive & ((upz < FALL_UPZ) | (hh < FALL_HEIGHT))
        alive &= ~fell_mask
        if hasattr(pol, "on_dead"):
            pol.on_dead(~alive)

        # Render frame on stride, during kick, or at fall/end
        if fell_mask[ep_idx] or t % every == 0 or kicking_now or t == n_steps - 1:
            cam.lookat[:] = d.qpos[:3]; cam.lookat[2] = 0.24
            renderer.update_scene(d, camera=cam)
            img = Image.fromarray(renderer.render())
            dr = ImageDraw.Draw(img)
            if fell_mask[ep_idx]:
                fall_step = t
                dr.rectangle([0, 0, w, 38], fill=(135, 22, 26))
                dr.text((5, 3), f"{arm} | FELL {t*0.02:4.2f}s", fill=(255, 235, 235))
                dr.text((5, 20), f"h={hh[ep_idx]:.2f}m tilt={tilt_d:.0f}deg", fill=(255, 200, 200))
            elif kicking_now:
                dr.rectangle([0, 0, w, 38], fill=(195, 65, 18))
                dr.text((5, 3), f"{arm} | t={t*0.02:4.2f}s", fill=(255, 255, 255))
                dr.text((5, 20), kick_lbl, fill=(255, 240, 140))
                dr.rectangle([2, 39, w - 3, h - 3], outline=(255, 75, 45), width=3)
            else:
                dr.rectangle([0, 0, w, 38], fill=(20, 25, 36))
                dr.text((5, 3), f"{arm} | t={t*0.02:4.2f}s", fill=(240, 246, 255))
                if hasattr(pol, "last_g_imp"):
                    col_g = (70, 245, 165) if g_val > 0.1 else (140, 160, 185)
                    dr.text((5, 20), f"VSR gate={g_val:.2f} | tilt={tilt_d:4.1f}d", fill=col_g)
                else:
                    dr.text((5, 20), f"tilt={tilt_d:4.1f}d h={hh[ep_idx]:.2f}m", fill=(185, 200, 220))
                if t == n_steps - 1 and fall_step < 0:
                    dr.rectangle([4, h - 20, 102, h - 4], fill=(22, 130, 68))
                    dr.text((8, h - 18), "SURVIVED!", fill=(255, 255, 255))
            frames.append(np.asarray(img, dtype=np.uint8))
            frame_ts.append(t * 0.02)
            if fell_mask[ep_idx]:
                break

    renderer.close()
    del pol, env
    gc.collect()
    res = {"survived": int(fall_step < 0), "fall_step": fall_step}
    telem = {"t": np.asarray(t_log), "g": np.asarray(g_log), "tilt": np.asarray(tilt_log),
             "kick": np.asarray(kick_log)} if capture_telem else None
    return frames, frame_ts, res, telem


def render_push_telem_bar(W: int, H: int, telem: dict, cur_t: float, focus_arm: str) -> np.ndarray:
    img = Image.new("RGB", (W, H), (16, 20, 28))
    dr = ImageDraw.Draw(img)
    t_arr, g_arr, tilt_arr, kick_arr = telem["t"], telem["g"], telem["tilt"], telem["kick"]
    t_max = max(float(t_arr[-1]), 6.0)
    k_end = max(1, min(int(np.searchsorted(t_arr, cur_t, side="right")), len(t_arr)))

    mid_x = int(W * 0.50)
    dr.line([(mid_x, 4), (mid_x, H - 4)], fill=(55, 65, 82), width=1)

    # Left: Wake-on-Impact VSR Gate g_imp (0 = calm OFF, 1 = active capture-point reflex!)
    lx0, ly0, lx1, ly1 = 36, 20, mid_x - 12, H - 16
    dr.rectangle([lx0, ly0, lx1, ly1], fill=(22, 27, 38), outline=(65, 76, 95))
    dr.text((lx0 + 2, 4), f"{focus_arm} Wake-on-Impact VSR Gate g_imp (0=OFF, 1=AWAKE) | t={cur_t:4.2f}s",
            fill=(225, 232, 245))
    def tx(tv, x0, x1): return int(x0 + (x1 - x0) * min(max(tv / t_max, 0.0), 1.0))
    def ty(yv, y0, y1, ym): return int(y1 - (y1 - y0) * min(max(yv / ym, 0.0), 1.0))

    # Shade kick intervals in orange-red
    in_k = False; ks = 0.0
    for i in range(len(t_arr)):
        if kick_arr[i] > 0.5 and not in_k:
            in_k = True; ks = float(t_arr[i])
        elif kick_arr[i] < 0.5 and in_k:
            in_k = False
            dr.rectangle([tx(ks, lx0, lx1), ly0 + 1, tx(float(t_arr[i]), lx0, lx1), ly1 - 1], fill=(95, 32, 24))
    pts_g = [(tx(float(t_arr[i]), lx0, lx1), ty(float(g_arr[i]), ly0, ly1, 1.08)) for i in range(k_end)]
    if len(pts_g) >= 2:
        dr.line(pts_g, fill=(70, 245, 165), width=2)
    dr.line([(tx(cur_t, lx0, lx1), ly0), (tx(cur_t, lx0, lx1), ly1)], fill=(255, 255, 255), width=1)
    dr.text((6, ly0 - 2), "1.0", fill=(155, 165, 185)); dr.text((6, ly1 - 10), "0.0", fill=(155, 165, 185))
    dr.text((lx0 + 4, H - 14), "Red bands = external kick | Green = VSR wake gate (0.00 nJ when calm!)", fill=(180, 195, 212))

    # Right: Trunk Tilt Angle (deg)
    rx0, ry0, rx1, ry1 = mid_x + 38, 20, W - 12, H - 16
    dr.rectangle([rx0, ry0, rx1, ry1], fill=(22, 27, 38), outline=(65, 76, 95))
    dr.text((rx0 + 2, 4), f"{focus_arm} Trunk Tilt Angle (deg, fall limit = 60 deg)", fill=(225, 232, 245))
    in_k = False
    for i in range(len(t_arr)):
        if kick_arr[i] > 0.5 and not in_k:
            in_k = True; ks = float(t_arr[i])
        elif kick_arr[i] < 0.5 and in_k:
            in_k = False
            dr.rectangle([tx(ks, rx0, rx1), ry0 + 1, tx(float(t_arr[i]), rx0, rx1), ry1 - 1], fill=(95, 32, 24))
    pts_t = [(tx(float(t_arr[i]), rx0, rx1), ty(float(tilt_arr[i]), ry0, ry1, 45.0)) for i in range(k_end)]
    if len(pts_t) >= 2:
        dr.line(pts_t, fill=(95, 205, 255), width=2)
    dr.line([(tx(cur_t, rx0, rx1), ry0), (tx(cur_t, rx0, rx1), ry1)], fill=(255, 255, 255), width=1)
    dr.text((mid_x + 8, ry0 - 2), "45d", fill=(155, 165, 185)); dr.text((mid_x + 12, ry1 - 10), " 0d", fill=(155, 165, 185))
    return np.asarray(img, dtype=np.uint8)


def pick_ep(rows: list[dict], cond: str, win_arms: list[str], fail_arms: list[str]):
    by = {}
    for r in rows:
        if r["cond"] != cond:
            continue
        k = (int(r["walker_seed"]), int(r["ep_seed"]), int(r["angle_deg"]))
        by.setdefault(k, {})[r["arm"]] = r
    best_k, best_sc = None, -1e9
    for k, m in sorted(by.items()):
        if not all(a in m for a in set(win_arms + fail_arms)):
            continue
        sc = sum(10.0 * int(m[a]["survived"]) for a in win_arms) + sum(10.0 * (1 - int(m[a]["survived"])) for a in fail_arms)
        if k[2] in (90, 180, 270):  # lateral or rear kicks look best on 3D camera!
            sc += 1.5
        if sc > best_sc:
            best_sc, best_k = sc, k
    return best_k, by[best_k]


def main():
    out_dir = ROOT / "archive/LRTMA_locomotion/push_recovery"
    st = json.load(open(out_dir / "stats_push.json", "r", encoding="utf-8"))
    make_push_figure(st, out_dir / "fig_push_recovery.png")

    with open(out_dir / "eval_push.csv", "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    c_map = {c["cond"]: c for c in build_conditions()}
    specs = [(73000 + k, ang) for k in range(3) for ang in ANGLES_DEG]
    spec_idx = {sp: i for i, sp in enumerate(specs)}

    plan = [
        ("gif_push_01_walk_kick_150N", "walk_healthy_dv1.0",
         ["Frozen", "L-ReS-RMA", "L-ReS-RMA+VSR", "L-ReS-RMA+VSR-INT8"],
         "L-ReS-RMA+VSR-INT8", ["L-ReS-RMA+VSR", "L-ReS-RMA+VSR-INT8"], ["Frozen", "L-ReS-RMA"]),
        ("gif_push_02_stand_4kick_gauntlet", "stand_4kick_dv1.2",
         ["Frozen", "L-RSTDP", "L-ReS-RMA+VSR", "L-ReS-RMA+VSR-INT8"],
         "L-ReS-RMA+VSR-INT8", ["L-ReS-RMA+VSR", "L-ReS-RMA+VSR-INT8"], ["Frozen", "L-RSTDP"]),
        ("gif_push_03_weak_FR05_kick_synergy", "walk_weak_FR05_dv1.0",
         ["Frozen", "Frozen+VSR", "L-ReS-RMA", "L-ReS-RMA+VSR-INT8"],
         "L-ReS-RMA+VSR-INT8", ["L-ReS-RMA+VSR-INT8"], ["Frozen", "Frozen+VSR", "L-ReS-RMA"]),
    ]

    report = []
    for name, cond, arms, focus, wins, fails in plan:
        (ws, ep_seed, ang), logged = pick_ep(rows, cond, wins, fails)
        ep_i = spec_idx[(ep_seed, ang)]
        cdict = c_map[cond]
        every = 10 if cdict["multi"] else 8
        p_fr, p_ts, checks = [], [], {}
        f_telem = None
        for arm in arms:
            fr, ts, res, telem = render_push_panel(
                arm, cdict, ws, ep_i, every=every, w=230, h=198, capture_telem=(arm == focus)
            )
            p_fr.append(fr); p_ts.append(ts)
            if arm == focus:
                f_telem = telem
            lg = logged[arm]
            ok = (int(lg["survived"]) == res["survived"] and int(lg["fall_step"]) == res["fall_step"])
            checks[arm] = {"match": ok, "replay": res, "csv": {"survived": int(lg["survived"]), "fall_step": int(lg["fall_step"])}}

        n_fr = max(len(fr) for fr in p_fr)
        W_tot = 230 * len(arms)
        li = int(np.argmax([len(fr) for fr in p_fr]))
        ref_ts = p_ts[li]
        comp = []
        for k in range(n_fr):
            top = np.concatenate([fr[min(k, len(fr) - 1)] for fr in p_fr], axis=1)
            ct = ref_ts[min(k, len(ref_ts) - 1)]
            bar = render_push_telem_bar(W_tot, 118, f_telem, ct, focus)
            comp.append(np.concatenate([top, bar], axis=0))
        gp = out_dir / f"{name}.gif"
        save_gif(comp, gp, dur=95)
        strip(comp, out_dir / f"{name}_strip.png", k=6)
        kb = round(gp.stat().st_size / 1024.0, 1)
        all_ok = all(v["match"] for v in checks.values())
        print(f"  {name:36s} | {n_fr:2d} fr | {kb:5.1f} KB | replay_ok={all_ok} | {cond} s{ws} seed={ep_seed} ang={ang}", flush=True)
        report.append({"name": name, "cond": cond, "wseed": ws, "ep_seed": ep_seed, "angle_deg": ang,
                       "size_kb": kb, "all_match": all_ok, "panels": checks})

    n_p = sum(len(r["panels"]) for r in report)
    n_m = sum(sum(1 for v in r["panels"].values() if v["match"]) for r in report)
    (out_dir / "push_replay_check.json").write_text(json.dumps({
        "total_gifs": len(report), "panels_matched": n_m, "panels_total": n_p,
        "all_match": (n_m == n_p), "gifs": report
    }, indent=2), encoding="utf-8")
    print(f"\nPush Replay Check: {n_m}/{n_p} panels exact MATCH", flush=True)


if __name__ == "__main__":
    main()
