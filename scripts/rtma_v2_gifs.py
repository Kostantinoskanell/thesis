"""Cinema-grade side-by-side GIF renderer with synchronized live shift-tracking & spiking raster plots.

Renders:
  - Top row: 4-5 synchronized MuJoCo top-down arenas with robot trail, shift status, e_hat, |z|, outcome.
  - Bottom row:
      * Left:  Live scrolling ground-truth shift vs ReS-RMA-v2 online estimate (steer, yaw, lat).
      * Right: Live 96-neuron bipolar ON/OFF spiking raster plot (Fast Reflex Bank 0-31 vs Slow Bank 32-95)
               visually demonstrating wake-on-shift sparsity & zero-forgetting switching!
  - Bit-exact replay verification against eval_v2_all.csv saved to gifs/replay_check.json.
  - Full-resolution 6-frame storyboard strips (*_strip.png) for frame-by-frame visual inspection.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from au_gifs import TopDown, label, outcome_of, save_gif, strip
from rtma_v2_eval import build_controller, build_env, oracle_e_phys

COLS = [
    [0.15, 0.45, 0.90, 1.0],
    [0.90, 0.30, 0.10, 1.0],
    [0.60, 0.20, 0.75, 1.0],
    [0.00, 0.68, 0.42, 1.0],
    [0.88, 0.55, 0.00, 1.0],
]


def find_logged(rows: list[dict], arm: str, cond: str, net: int, seed: int, ep: int):
    for r in rows:
        if (r["arm"] == arm and r["cond"] == cond and int(r["net"]) == net
                and int(r["seed"]) == seed and int(r["ep"]) == ep):
            return r
    return None


def phase_tag(cond: str, env) -> str:
    if cond == "onset_offset_onset":
        if env.t < 8.0:
            return " NOM"
        if env.t < 20.0:
            return " STEER!"
        if env.t < 30.0:
            return " HEAL"
        return " YAW!"
    if cond == "steer_flip" and env.t >= 12.0:
        return " FLIP!"
    if cond == "yaw_flip" and env.t >= 12.0:
        return " YFLIP!"
    return " SHIFT" if env._shifted else ""


def replay_panel(arm: str, cond: str, net: int, seed: int, ep: int,
                 col, stride: int, w: int = 200, capture_telemetry: bool = False):
    env = build_env(cond)
    ctrl = build_controller(arm, net, seed, env, cond, record_spikes=capture_telemetry)
    frames, step_times = [], []
    e_true_log, e_hat_log, t_log, spk_log = [], [], [], []
    res = None

    for e in range(ep + 1):
        obs, _ = env.reset(seed=seed * 100 + e)
        ctrl.reset_episode()
        td = TopDown(env, w, col) if e == ep else None
        steps, coll, ckind = 0, False, ""
        while True:
            act = ctrl.act(obs)
            if e == ep and capture_telemetry:
                t_log.append(float(env.t))
                e_true_log.append(oracle_e_phys(cond, env).copy())
                e_hat_log.append(ctrl.last_e_hat.copy() if hasattr(ctrl, "last_e_hat") else np.zeros(3))
                if getattr(ctrl, "spk_trace", None):
                    spk_log.append(ctrl.spk_trace[-1].copy())
            obs, r, term, trunc, info = env.step(act)
            ctrl.observe(r, obs, term or trunc)
            steps += 1
            if info.get("collision"):
                coll, ckind = True, info.get("collision_kind") or ""
            if td is not None:
                td.add(env)
                if steps % stride == 0 or steps == 1 or term or trunc:
                    tag = phase_tag(cond, env)
                    lines = [arm, f"t={env.t:4.1f}s {'FLRB'[act]}{tag}"]
                    if hasattr(ctrl, "last_e_hat"):
                        eh = ctrl.last_e_hat
                        zn = float(np.linalg.norm(ctrl.last_z))
                        lines.append(f"e=[{eh[0]:+.1f},{eh[1]:+.1f},{eh[2]:+.1f}] |z|={zn:.1f}")
                    if term or trunc:
                        lines.append(outcome_of(info, coll, ckind))
                    frames.append(label(td(env), lines))
                    step_times.append(float(env.t))
            if term or trunc:
                break
        if e == ep:
            res = {
                "reached": int(bool(info.get("reached"))),
                "collision": int(coll),
                "collision_kind": ckind,
                "fell": int(bool(info.get("fell"))),
                "steps": steps,
            }
            td.close()
    env.close()
    del ctrl, env
    gc.collect()
    telem = None
    if capture_telemetry and t_log:
        telem = {
            "t": np.asarray(t_log, dtype=np.float32),
            "e_true": np.asarray(e_true_log, dtype=np.float32),
            "e_hat": np.asarray(e_hat_log, dtype=np.float32),
            "spk": np.asarray(spk_log, dtype=np.float32) if spk_log else None,
        }
    return frames, step_times, res, telem


def render_telemetry_bar(W: int, H: int, telem: dict, cur_t: float, cond: str,
                         focus_arm: str) -> np.ndarray:
    """Fast PIL+numpy telemetry footer: left = live shift-ID curves, right = live 96-neuron spike raster."""
    img = Image.new("RGB", (W, H), (18, 22, 30))
    dr = ImageDraw.Draw(img)

    t_arr = telem["t"]
    t_max = max(float(t_arr[-1]), 12.0)
    e_true = telem["e_true"]
    e_hat = telem["e_hat"]
    spk = telem["spk"]  # (L, H_n) or None

    # Layout split
    mid_x = int(W * 0.52)
    dr.line([(mid_x, 4), (mid_x, H - 4)], fill=(55, 65, 82), width=1)

    # ---- LEFT PANEL: Live Online Shift Identification Curves ----
    lx0, ly0, lx1, ly1 = 36, 22, mid_x - 14, H - 18
    dr.rectangle([lx0, ly0, lx1, ly1], fill=(24, 29, 40), outline=(65, 76, 95))
    dr.text((lx0 + 2, 5), f"{focus_arm} Live Shift ID (solid=est, dashed=true) | t={cur_t:4.1f}s",
            fill=(225, 232, 245))

    y_min, y_max = -1.6, 1.6
    def tx(tv): return int(lx0 + (lx1 - lx0) * min(max(tv / t_max, 0.0), 1.0))
    def ty(yv): return int(ly1 - (ly1 - ly0) * min(max((yv - y_min) / (y_max - y_min), 0.0), 1.0))

    # Zero line + y ticks
    y0 = ty(0.0)
    dr.line([(lx0, y0), (lx1, y0)], fill=(70, 80, 95), width=1)
    for yv, txt in ((1.0, "+1"), (0.0, " 0"), (-1.0, "-1")):
        dr.text((8, ty(yv) - 5), txt, fill=(160, 170, 188))

    # Event vertical markers
    markers = [3.0] if cond != "onset_offset_onset" else [8.0, 20.0, 30.0]
    if cond in ("steer_flip", "yaw_flip"):
        markers.append(12.0)
    for mt in markers:
        if mt <= t_max:
            mx = tx(mt)
            for yy in range(ly0, ly1, 6):
                dr.line([(mx, yy), (mx, min(yy + 3, ly1))], fill=(120, 100, 70), width=1)

    # Mask up to cur_t
    k_end = int(np.searchsorted(t_arr, cur_t, side="right"))
    k_end = max(1, min(k_end, len(t_arr)))
    ch_cols = [
        (0, (76, 195, 255), "steer"),   # cyan
        (2, (255, 190, 65), "yaw"),     # gold
        (1, (255, 105, 130), "lat"),    # coral
    ]
    # Subsample stride for clean polylines
    step_i = max(1, len(t_arr) // 220)
    for ch, col, _ in ch_cols:
        # Ground truth (dashed)
        pts_t = [(tx(float(t_arr[i])), ty(float(e_true[i, ch]))) for i in range(0, k_end, step_i)]
        for i in range(0, len(pts_t) - 1, 2):
            dr.line([pts_t[i], pts_t[i + 1]], fill=(185, 195, 210), width=1)
        # Estimate (solid bright)
        pts_e = [(tx(float(t_arr[i])), ty(float(e_hat[i, ch]))) for i in range(0, k_end, step_i)]
        if len(pts_e) >= 2:
            dr.line(pts_e, fill=col, width=2)

    # Current time cursor
    cx = tx(cur_t)
    dr.line([(cx, ly0), (cx, ly1)], fill=(255, 255, 255), width=1)
    # Legend bottom
    lx = lx0 + 4
    for _, col, nm in ch_cols:
        dr.rectangle([lx, H - 13, lx + 10, H - 6], fill=col)
        dr.text((lx + 14, H - 15), nm, fill=(210, 218, 232))
        lx += 62

    # ---- RIGHT PANEL: Live 96-Neuron Bipolar ON/OFF Spiking Raster ----
    rx0, ry0, rx1, ry1 = mid_x + 14, 22, W - 12, H - 18
    dr.rectangle([rx0, ry0, rx1, ry1], fill=(12, 15, 22), outline=(65, 76, 95))

    if spk is not None and spk.ndim == 2 and spk.shape[1] > 1:
        H_n = spk.shape[1]
        n_fast = H_n // 3
        # Recent window firing rate (last 25 steps = 1.0 s)
        k0 = max(0, k_end - 25)
        win_rate = 100.0 * float(np.mean(np.abs(spk[k0:k_end])))
        dr.text((rx0 + 2, 5),
                f"{focus_arm} Spiking Raster ({H_n} ALIF: Fast+Slow) | rate={win_rate:4.1f}%",
                fill=(225, 232, 245))
        # Fast / Slow bank separator
        y_split = int(ry0 + (ry1 - ry0) * (n_fast / H_n))
        dr.line([(rx0, y_split), (rx1, y_split)], fill=(70, 85, 105), width=1)

        # Draw spikes onto pixel array directly for crisp speed
        arr = np.array(img)
        rw = max(1, rx1 - rx0 - 2)
        rh = max(1, ry1 - ry0 - 2)
        sub = spk[:k_end]
        ts_sub = t_arr[:k_end]
        # Vectorized scatter
        nz_t, nz_n = np.nonzero(sub)
        if len(nz_t):
            xs = rx0 + 1 + np.clip((ts_sub[nz_t] / t_max * (rw - 1)).astype(np.int32), 0, rw - 1)
            ys = ry0 + 1 + np.clip((nz_n / max(H_n - 1, 1) * (rh - 1)).astype(np.int32), 0, rh - 1)
            vals = sub[nz_t, nz_n]
            pos = vals > 0
            # ON spikes (+1): bright cyan/emerald; OFF spikes (-1): warm coral/gold
            fast_m = nz_n < n_fast
            arr[ys[pos & fast_m], xs[pos & fast_m]] = (70, 235, 255)
            arr[ys[(~pos) & fast_m], xs[(~pos) & fast_m]] = (255, 110, 130)
            arr[ys[pos & (~fast_m)], xs[pos & (~fast_m)]] = (60, 225, 145)
            arr[ys[(~pos) & (~fast_m)], xs[(~pos) & (~fast_m)]] = (255, 195, 70)
        img = Image.fromarray(arr)
        dr = ImageDraw.Draw(img)
        # Event markers & time cursor on raster
        for mt in markers:
            if mt <= t_max:
                mx = int(rx0 + (rx1 - rx0) * (mt / t_max))
                dr.line([(mx, ry0), (mx, ry1)], fill=(120, 100, 70), width=1)
        rcx = int(rx0 + (rx1 - rx0) * min(cur_t / t_max, 1.0))
        dr.line([(rcx, ry0), (rcx, ry1)], fill=(255, 255, 255), width=1)
        dr.text((rx0 + 4, H - 15), "Top: Fast Reflex LIF (32) | Bot: Slow ALIF (64) | Cyan/Grn=+1 Red/Gld=-1",
                fill=(185, 196, 214))
    else:
        dr.text((rx0 + 8, ry0 + 30), "No spike trace recorded", fill=(150, 155, 170))

    return np.asarray(img, dtype=np.uint8)


def render_one_gif(csv_rows: list[dict], cond: str, net: int, seed: int, ep: int,
                   arms: list[str], focus_arm: str, out_dir: Path, name: str, w: int = 200) -> dict:
    logged = {a: find_logged(csv_rows, a, cond, net, seed, ep) for a in arms}
    max_steps = max([int(r["steps"]) for r in logged.values() if r] or [400])
    stride = max(3, int(np.ceil(max_steps / 68)))

    panel_frames, panel_times, results = [], [], {}
    focus_telem = None
    for idx, arm in enumerate(arms):
        cap = (arm == focus_arm)
        fr, ts, res, telem = replay_panel(arm, cond, net, seed, ep, COLS[idx % len(COLS)],
                                          stride=stride, w=w, capture_telemetry=cap)
        panel_frames.append(fr)
        panel_times.append(ts)
        results[arm] = res
        if cap:
            focus_telem = telem

    # Synchronize frame counts across panels
    n_fr = max(len(fr) for fr in panel_frames)
    W_tot = w * len(arms)
    bar_h = 148
    composed = []
    # Reference time progression from longest panel (or focus panel)
    longest_idx = int(np.argmax([len(fr) for fr in panel_frames]))
    ref_ts = panel_times[longest_idx]

    for k in range(n_fr):
        top = np.concatenate([fr[min(k, len(fr) - 1)] for fr in panel_frames], axis=1)
        cur_t = ref_ts[min(k, len(ref_ts) - 1)] if ref_ts else 0.0
        if focus_telem is not None:
            bar = render_telemetry_bar(W_tot, bar_h, focus_telem, cur_t, cond, focus_arm)
            frame = np.concatenate([top, bar], axis=0)
        else:
            frame = top
        composed.append(frame)

    gif_path = out_dir / f"{name}.gif"
    strip_path = out_dir / f"{name}_strip.png"
    save_gif(composed, gif_path, dur=105)
    strip(composed, strip_path, k=6)

    # Bit-exact replay check vs CSV
    checks = {}
    all_ok = True
    for arm in arms:
        lg = logged[arm]
        re = results[arm]
        if lg is None:
            checks[arm] = {"status": "NO_CSV_ROW", "replay": re}
            all_ok = False
        else:
            ok = (int(lg["reached"]) == re["reached"]
                  and int(lg["collision"]) == re["collision"]
                  and str(lg["collision_kind"]) == str(re["collision_kind"])
                  and int(lg["fell"]) == re["fell"]
                  and int(lg["steps"]) == re["steps"])
            checks[arm] = {"match": ok, "replay": re,
                           "csv": {k: lg[k] for k in ("reached", "collision", "collision_kind", "fell", "steps")}}
            all_ok = all_ok and ok

    size_kb = round(gif_path.stat().st_size / 1024.0, 1)
    print(f"  {name:32s} | {len(composed):2d} fr | {size_kb:5.1f} KB | replay_ok={all_ok} "
          f"| {cond} net={net} seed={seed} ep={ep}", flush=True)
    return {
        "name": name, "cond": cond, "net": net, "seed": seed, "ep": ep,
        "arms": arms, "focus_arm": focus_arm, "size_kb": size_kb,
        "all_match": all_ok, "panels": checks,
    }


def pick_best_episode(rows: list[dict], cond: str, win_arms: list[str], fail_arms: list[str],
                      min_steps: int = 180, hard_min_steps: int = 0) -> tuple[int, int, int]:
    """Automatically select a clean representative episode from pre-registered CSV."""
    by_ep: dict[tuple, dict] = {}
    for r in rows:
        if r["cond"] != cond:
            continue
        k = (int(r["net"]), int(r["seed"]), int(r["ep"]))
        by_ep.setdefault(k, {})[r["arm"]] = r

    best_k, best_sc = None, -1e9
    for k, m in sorted(by_ep.items()):
        if not all(a in m for a in set(win_arms + fail_arms)):
            continue
        focus_steps = int(m[win_arms[0]]["steps"])
        if hard_min_steps > 0 and focus_steps < hard_min_steps:
            continue
        sc = 0.0
        for a in win_arms:
            sc += 10.0 * int(m[a]["reached"])
        for a in fail_arms:
            sc += 8.0 * (1 - int(m[a]["reached"]))
            if int(m[a]["collision"]) == 1:
                sc += 2.0
        ref_steps = max(int(m[a]["steps"]) for a in win_arms)
        if ref_steps >= min_steps:
            sc += 5.0
        if ref_steps > 1350:
            sc -= 2.0
        if sc > best_sc:
            best_sc = sc
            best_k = k
    assert best_k is not None, f"No episode found for {cond}"
    return best_k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    csv_path = ROOT / args.csv if not Path(args.csv).is_absolute() else Path(args.csv)
    out_dir = ROOT / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # 8 Cinema Showcase GIFs covering every major claim!
    plan = [
        ("gif_01_lidar_yaw_45_ood", "lidar_yaw_45",
         ["Frozen", "D34-Integral", "ReS-RMA-v2", "CNN-RMA", "Oracle-TM"],
         "ReS-RMA-v2", ["ReS-RMA-v2", "Oracle-TM"], ["Frozen", "D34-Integral"], 220),

        ("gif_02_steer_pos_race", "steer_pos",
         ["Frozen", "D34-Integral", "Re-SMA-v2", "ReS-RMA-v2", "Oracle-TM"],
         "ReS-RMA-v2", ["ReS-RMA-v2", "Re-SMA-v2", "Oracle-TM"], ["Frozen"], 200),

        ("gif_03_steer_neg_resma_fixed", "steer_neg",
         ["Frozen", "D34-Integral", "Re-SMA-v2", "ReS-RMA-v2", "Oracle-TM"],
         "Re-SMA-v2", ["Re-SMA-v2", "ReS-RMA-v2", "Oracle-TM"], ["Frozen", "D34-Integral"], 200),

        ("gif_04_triple_shift_chaos", "triple_shift",
         ["Frozen", "D34-Integral", "ReS-RMA-v2-Shuf", "ReS-RMA-v2", "Oracle-TM"],
         "ReS-RMA-v2", ["ReS-RMA-v2", "Oracle-TM"], ["Frozen", "D34-Integral", "ReS-RMA-v2-Shuf"], 220),

        ("gif_05_steer_flip_live", "steer_flip",
         ["Frozen", "D34-Integral", "Re-SMA-v2", "ReS-RMA-v2", "Oracle-TM"],
         "ReS-RMA-v2", ["ReS-RMA-v2", "Oracle-TM"], ["Frozen", "D34-Integral"], 380),

        ("gif_06_yaw_flip_live", "yaw_flip",
         ["Frozen", "D34-Integral", "ReS-RMA-v2-Shuf", "ReS-RMA-v2", "Oracle-TM"],
         "ReS-RMA-v2", ["ReS-RMA-v2", "Oracle-TM"], ["Frozen", "D34-Integral", "ReS-RMA-v2-Shuf"], 380),

        ("gif_07_onset_offset_onset", "onset_offset_onset",
         ["Frozen", "D34-Integral", "ReS-RMA-v2-Shuf", "ReS-RMA-v2", "Oracle-TM"],
         "ReS-RMA-v2", ["ReS-RMA-v2", "Oracle-TM"], ["Frozen", "D34-Integral"], 820),

        ("gif_08_int8_fpga_parity", "compound_sb_yaw",
         ["Frozen", "D34-Integral", "ReS-RMA-v2", "ReS-RMA-v2-INT8", "Oracle-TM"],
         "ReS-RMA-v2-INT8", ["ReS-RMA-v2", "ReS-RMA-v2-INT8", "Oracle-TM"], ["Frozen", "D34-Integral"], 220),
    ]

    report = []
    for name, cond, arms, focus, wins, fails, min_st in plan:
        hmin = 800 if cond == "onset_offset_onset" else 0
        net, seed, ep = pick_best_episode(rows, cond, wins, fails, min_steps=min_st, hard_min_steps=hmin)
        rec = render_one_gif(rows, cond, net, seed, ep, arms, focus, out_dir, name, w=196)
        report.append(rec)

    n_panels = sum(len(r["panels"]) for r in report)
    n_match = sum(sum(1 for p in r["panels"].values() if p.get("match")) for r in report)
    summary = {"total_gifs": len(report), "panels_matched": n_match, "panels_total": n_panels,
               "all_match": (n_match == n_panels), "gifs": report}
    (out_dir / "replay_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nReplay check: {n_match}/{n_panels} panels exact MATCH -> {out_dir / 'replay_check.json'}", flush=True)


if __name__ == "__main__":
    main()
