"""Side-by-side replay videos for four archived experiments that had none: I7 (CF-Re-SMA), I11v3 (hazard-aware SNN),
V3.2 (dead-zone SNN) and I3v2 (spiking QD gait switching).

Every clip is a deterministic REPLAY of logged rows: each arm is re-run with the exact code path of the experiment's own
eval function (same env/controller construction order, same seeds, preceding episodes of the unit replayed without
rendering), its outcome is compared with the logged row (replay_check.json), and panels play to the episode's real end.
Episodes are chosen by the rules written down in archive/<exp>/gifs/PROGRESS_videos.md before looking at rows.

Layout: 1920x1080 MP4 (media/new_clips/<exp>/, git-ignored), GIF (<8 MB) + 8-frame contact strip in archive/<exp>/gifs/.
Reuses the drawing conventions of render_online_adapt_gifs.py (top-down map, trail, goal ring, mover rings/arrows, red
alarm rays) and lc5_render_hq.py (chase camera, ffmpeg pipe).

Usage (PYTHONPATH=src, OMP_NUM_THREADS=1, KMP_DUPLICATE_LIB_OK=TRUE):
  python scripts/render_missing_videos.py pick                 # apply the selection rules -> archive/<exp>/gifs/picks.json
  python scripts/render_missing_videos.py clip <exp> <clip_id>  # exp in i7, i11v3, v32, i3v2
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import imageio_ffmpeg  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

OUT_W, OUT_H, HDR = 1920, 1080, 72
PANE_H = OUT_H - HDR
TD_DIST = 13.0
R_OBS, R_BOT = 0.4, 0.35
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
_F = "C:/Windows/Fonts/"


def font(n, b=False):
    try:
        return ImageFont.truetype(_F + ("segoeuib.ttf" if b else "segoeui.ttf"), n)
    except Exception:
        return ImageFont.load_default()


F_H1, F_H2 = font(24, True), font(17)
F_ARM, F_TXT, F_SM, F_BAN, F_BAN2 = font(19, True), font(16), font(13), font(25, True), font(15, True)
BG = (18, 24, 34)
FG = (228, 234, 242)
DIM = (150, 160, 175)
GREEN, RED, ORANGE, YEL = (70, 220, 140), (240, 70, 70), (245, 140, 20), (245, 210, 80)

EXPS = {
    "i7": ROOT / "archive" / "I7_cf_resma",
    "i11v3": ROOT / "archive" / "I11v3_hazard_aware_snn",
    "v32": ROOT / "archive" / "V3_2_deadzone_snn",
    "i3v2": ROOT / "archive" / "I3v2_spiking_qd_damage",
}
MEDIA = {k: ROOT / "media" / "new_clips" / v.name for k, v in EXPS.items()}


def jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


# ============================================================================ selection rules (see PROGRESS_videos.md)
def pick_all():
    picks = {}
    # ---- I7
    rows = jsonl(EXPS["i7"] / "results/i7_rows.jsonl")
    by = {(r["arm"], r["cond"], r["net"], r["seed"], r["ep"]): r for r in rows}
    assert len(by) == len(rows), "duplicate I7 keys"
    oor5 = ("yaw_p60", "yaw_m60", "yaw_p75", "yaw_flip_45", "yaw_ramp")
    p = {"A": dict(cond="yaw_p60", net=0, seed=198000, ep=0, rule="headline OOD: first eval unit (net 0, seed 198000, ep 0) of yaw_p60"),
         "B": dict(cond="yaw_flip_45", net=0, seed=198000, ep=0, rule="reversal: first eval unit (net 0, seed 198000, ep 0) of yaw_flip_45")}
    L = None
    for c in oor5:
        for n in (0, 1, 2):
            for s in range(198000, 198012):
                for e in range(4):
                    if by[("CL-SNN-G", c, n, s, e)]["reached"] == 1 and by[("CF-Re-SMA", c, n, s, e)]["reached"] == 0 and L is None:
                        L = dict(cond=c, net=n, seed=s, ep=e, rule="limitation: first OOR5 unit where CL-SNN-G reached and CF-Re-SMA did not")
    same = [k for k in ("A", "B") if (p[k]["cond"], p[k]["net"], p[k]["seed"], p[k]["ep"]) == (L["cond"], L["net"], L["seed"], L["ep"])]
    if same:
        p[same[0]]["rule"] += " (also = limitation rule L)"
    else:
        p["L"] = L
    B2 = None  # rule added after viewing B (B ends before the t=12 s flip); selects on episode length only
    for n in (0, 1, 2):
        for s in range(198000, 198012):
            for e in range(4):
                if B2 is None and all(by[(a, "yaw_flip_45", n, s, e)]["steps"] > 350 for a in I7_ARMS):
                    B2 = dict(cond="yaw_flip_45", net=n, seed=s, ep=e,
                              rule="reversal seen: first yaw_flip_45 unit where all 5 arms last > 14 s (2 s past the flip)")
    p["B2"] = B2
    for k in p:
        p[k]["logged"] = {a: by[(a, p[k]["cond"], p[k]["net"], p[k]["seed"], p[k]["ep"])] for a in I7_ARMS}
    picks["i7"] = p

    # ---- I11v3
    rows = jsonl(EXPS["i11v3"] / "results/i11v3_rows.jsonl")
    by = {(r["arm"], r["cond"], r["seed"], r["ep"]): r for r in rows}
    assert len(by) == len(rows), "duplicate I11v3 keys"
    p = {"A": dict(cond="crowd", seed=201500, ep=0, rule="first test episode (seed 201500, ep 0) of crowd"),
         "B": dict(cond="pursuer", seed=201500, ep=0, rule="first test episode (seed 201500, ep 0) of pursuer")}
    L = None
    for c in ("none", "fast_movers", "pursuer", "crowd"):
        for s in range(201500, 201520):
            for e in range(4):
                if L is None and by[("Frozen_SNNv2", c, s, e)]["reached"] == 1 and by[("SNNv2_I11v2_Spiking", c, s, e)]["reached"] == 0:
                    L = dict(cond=c, seed=s, ep=e, rule="limitation: first episode where Frozen_SNNv2 reached and the spiking-alarm SNN did not")
    same = [k for k in ("A", "B") if (p[k]["cond"], p[k]["seed"], p[k]["ep"]) == (L["cond"], L["seed"], L["ep"])]
    if same:
        p[same[0]]["rule"] += " (also = limitation rule L)"
    else:
        p["L"] = L
    for k in p:
        p[k]["logged"] = {a: by[(a, p[k]["cond"], p[k]["seed"], p[k]["ep"])] for a in I11_ARMS}
    picks["i11v3"] = p

    # ---- V3.2 (analysis dedups by key, keep last occurrence like cmd_analyze)
    rows = jsonl(EXPS["v32"] / "results/v32_rows.jsonl")
    by = {}
    for r in rows:
        by[(r["arm"], r["cond"], r["net"], r["seed"], r["ep"])] = r
    p = {"A": dict(cond="none", net=0, seed=199000, ep=0, rule="nominal: first eval unit (net 0, seed 199000, ep 0) of none"),
         "B": dict(cond="yaw_p75", net=0, seed=199000, ep=0, rule="largest twist: first eval unit (net 0, seed 199000, ep 0) of yaw_p75")}
    L = None
    for c in oor5:
        for n in (0, 1, 2):
            for s in range(199000, 199012):
                for e in range(4):
                    if L is None and by[("CL-SNN-G", c, n, s, e)]["reached"] == 1 and by[("CL-SNN-DZ", c, n, s, e)]["reached"] == 0:
                        L = dict(cond=c, net=n, seed=s, ep=e, rule="limitation: first OOR5 unit where CL-SNN-G reached and CL-SNN-DZ did not")
    same = [k for k in ("A", "B") if (p[k]["cond"], p[k]["net"], p[k]["seed"], p[k]["ep"]) == (L["cond"], L["net"], L["seed"], L["ep"])]
    if same:
        p[same[0]]["rule"] += " (also = limitation rule L)"
    else:
        p["L"] = L
    for k in p:
        p[k]["logged"] = {a: by[(a, p[k]["cond"], p[k]["net"], p[k]["seed"], p[k]["ep"])] for a in V32_ARMS}
    picks["v32"] = p

    # ---- I3v2
    rows = json.loads((EXPS["i3v2"] / "results/mujoco_qd_rows.json").read_text())
    by = {(r["arm"], r["cond"], r["seed"]): r for r in rows}
    assert len(by) == len(rows), "duplicate I3v2 keys"
    p = {"A": dict(cond="dead_RL_000", seed=202000, rule="first test seed (202000) of dead_RL_000"),
         "B": dict(cond="weak_RL_020", seed=202000, rule="first test seed (202000) of weak_RL_020")}
    for k in p:
        p[k]["logged"] = {a: by[(a, p[k]["cond"], p[k]["seed"])] for a in I3_ARMS}
    picks["i3v2"] = p

    for exp, pp in picks.items():
        (EXPS[exp] / "gifs" / "picks.json").write_text(json.dumps(pp, indent=1))
        for k, v in pp.items():
            print(exp, k, {kk: vv for kk, vv in v.items() if kk != "logged"})
            for a, r in v["logged"].items():
                print("    ", a, {kk: r[kk] for kk in r if kk in ("steps", "reached", "collision", "fell", "dyn_coll", "stat_coll", "fall", "prog_m", "final_gait", "switch_step")})


# ============================================================================ drawing helpers
def outcome_nav(info, t, ep_len=60.0):
    if info.get("reached"):
        return f"REACHED GOAL  t={t:.1f}s", True
    if info.get("fell"):
        return f"FELL  t={t:.1f}s", False
    if info.get("collision"):
        k = info.get("collision_kind")
        return (f"HIT BY MOVER  t={t:.1f}s" if k == "dynamic" else f"HIT OBSTACLE  t={t:.1f}s"), False
    return f"TIMEOUT  ({t:.0f}s)", False


def draw_plot(d, box, t_now, series, y_rng, t_max_min=20.0, hlines=(), vlines=(), ylabel="", xlabel="t (s)", marks=None):
    """Simple live line plot. series: list of (ts, ys, color, width, dashed)."""
    x0, y0, x1, y1 = box
    d.rectangle(box, fill=(26, 33, 46), outline=(70, 80, 96))
    t_max = max(t_max_min, t_now * 1.05)
    lo, hi = y_rng

    def P(t, y):
        y = min(max(y, lo), hi)
        return x0 + (x1 - x0) * t / t_max, y1 - (y1 - y0) * (y - lo) / (hi - lo)

    for yv, col in hlines:
        a, b = P(0, yv), P(t_max, yv)
        d.line([a, b], fill=col, width=1)
    for tv, col in vlines:
        if tv <= t_max:
            a, b = P(tv, lo), P(tv, hi)
            d.line([a, b], fill=col, width=1)
    if marks is not None:  # list of (t, color) tick marks along the bottom
        for tv, col in marks:
            u, _ = P(tv, lo)
            d.line([(u, y1 - 7), (u, y1 - 1)], fill=col, width=1)
    for ts, ys, col, w, dashed in series:
        if len(ts) < 2:
            continue
        pts = [P(a, b) for a, b in zip(ts, ys)]
        if dashed:
            for i in range(0, len(pts) - 1, 2):
                d.line([pts[i], pts[i + 1]], fill=col, width=w)
        else:
            d.line(pts, fill=col, width=w)
    d.text((x0 + 4, y0 + 2), f"{hi:+.0f}" if abs(hi) >= 10 else f"{hi:+.1f}", font=F_SM, fill=DIM)
    d.text((x0 + 4, y1 - 17), f"{lo:+.0f}" if abs(lo) >= 10 else f"{lo:+.1f}", font=F_SM, fill=DIM)
    d.text((x1 - 70, y1 - 17), f"{xlabel} 0-{t_max:.0f}", font=F_SM, fill=DIM)
    if ylabel:
        d.text((x0 + 40, y0 + 2), ylabel, font=F_SM, fill=DIM)


def banner(d, cx, cy, w, text, ok, sub=""):
    bg = (22, 115, 72) if ok else (165, 35, 35)
    d.rounded_rectangle([cx - w / 2, cy - 34, cx + w / 2, cy + 34], 10, fill=bg, outline=(255, 255, 255), width=2)
    tw = d.textlength(text, font=F_BAN)
    d.text((cx - tw / 2, cy - 30), text, font=F_BAN, fill=(255, 255, 255))
    if sub:
        sw = d.textlength(sub, font=F_BAN2)
        d.text((cx - sw / 2, cy + 6), sub, font=F_BAN2, fill=(255, 245, 200))


class PaneWriter:
    """Streams one arm's pane frames (W x PANE_H) into a near-lossless temp MP4; remembers frame count + last frame."""

    def __init__(self, path: Path, W: int, fps: int = 25):
        self.path, self.W, self.n, self.last = path, W, 0, None
        path.parent.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{W}x{PANE_H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "10",
                                   "-preset", "fast", "-pix_fmt", "yuv444p", str(path)], stdin=subprocess.PIPE)

    def write(self, img: Image.Image):
        a = np.asarray(img.convert("RGB"), dtype=np.uint8)
        assert a.shape == (PANE_H, self.W, 3), a.shape
        self.p.stdin.write(a.tobytes())
        self.n += 1
        self.last = img

    def close(self):
        self.p.stdin.close()
        self.p.wait()


# ============================================================================ navigation pane (I7, V3.2, I11v3)
class NavPane:
    def __init__(self, env, W, label, accent):
        self.W, self.label, self.accent = W, label, accent
        self.ch = int(round(W * 9 / 16)) // 2 * 2
        g = env.model.vis.global_
        g.offwidth, g.offheight = max(g.offwidth, W), max(g.offheight, W)
        self.rc = mujoco.Renderer(env.model, height=self.ch, width=W)
        self.rm = mujoco.Renderer(env.model, height=W, width=W)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[4] = 1
        self.trail = []
        self.f = (W / 2.0) / np.tan(np.radians(env.model.vis.global_.fovy) / 2.0)

    def proj(self, x, y):
        return self.W / 2.0 + self.f * x / TD_DIST, self.W / 2.0 - self.f * y / TD_DIST

    def render(self, env, lines, plot_fn, rays=None, ray_col=RED, final=None):
        W = self.W
        p = env.data.qpos[:3].copy()
        self.trail.append(p[:2].copy())
        w, xq, yq, zq = env.data.qpos[3:7]
        yaw = float(np.arctan2(2 * (w * zq + xq * yq), 1 - 2 * (yq * yq + zq * zq)))
        cam = mujoco.MjvCamera()
        cam.lookat[:] = p
        cam.distance, cam.azimuth, cam.elevation = 2.8, np.degrees(yaw) + 180 - 35, -24
        self.rc.update_scene(env.data, camera=cam, scene_option=self.opt)
        chase = self.rc.render()
        c2 = mujoco.MjvCamera()
        c2.lookat[:] = [0, 0, 0]
        c2.distance, c2.azimuth, c2.elevation = TD_DIST, 90, -90
        self.rm.update_scene(env.data, camera=c2, scene_option=self.opt)
        td = Image.fromarray(self.rm.render())
        dm = ImageDraw.Draw(td)
        gu, gv = self.proj(float(env.goal[0]), float(env.goal[1]))
        rg = self.f * 0.6 / TD_DIST
        dm.ellipse([gu - rg, gv - rg, gu + rg, gv + rg], outline=(0, 170, 50), width=3)
        pts = [self.proj(float(a), float(b)) for a, b in self.trail]
        if len(pts) > 1:
            dm.line(pts, fill=(230, 40, 40), width=3)
        ru, rv = self.proj(float(p[0]), float(p[1]))
        if rays is not None:
            angs, ranges, on = rays
            for i in range(len(on)):
                if on[i]:
                    ang = yaw + float(angs[i])
                    rr = min(float(ranges[i]), 3.5)
                    eu, ev = self.proj(float(p[0]) + rr * np.cos(ang), float(p[1]) + rr * np.sin(ang))
                    dm.line([(ru, rv), (eu, ev)], fill=ray_col, width=2)
        for dd in getattr(env, "_active_d", []):
            q = env.data.mocap_pos[env._mocap[dd["name"]]][:2]
            u, v = self.proj(float(q[0]), float(q[1]))
            ro = self.f * R_OBS / TD_DIST + 3
            dm.ellipse([u - ro, v - ro, u + ro, v + ro], outline=ORANGE, width=3)
            u2, v2 = self.proj(float(q[0] + 2.5 * dd["vel"][0]), float(q[1] + 2.5 * dd["vel"][1]))
            dm.line([(u, v), (u2, v2)], fill=ORANGE, width=2)
        hu, hv = self.proj(float(p[0]) + 0.7 * np.cos(yaw), float(p[1]) + 0.7 * np.sin(yaw))
        dm.line([(ru, rv), (hu, hv)], fill=(255, 255, 255), width=2)

        im = Image.new("RGB", (W, PANE_H), BG)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, W - 1, 38], fill=(30, 40, 56))
        d.text((10, 8), self.label, font=F_ARM, fill=self.accent)
        im.paste(Image.fromarray(chase), (0, 40))
        im.paste(td, (0, 40 + self.ch))
        y = 40 + self.ch + W + 6
        for txt, col in lines:
            d.text((10, y), txt, font=F_TXT, fill=col)
            y += 21
        plot_fn(d, (8, y + 4, W - 8, PANE_H - 8))
        d.line([(W - 1, 0), (W - 1, PANE_H)], fill=(60, 70, 85), width=2)
        if final is not None:
            banner(d, W / 2, 40 + self.ch + W / 2, W - 30, final[0], final[1], final[2])
        return im

    def close(self):
        self.rc.close()
        self.rm.close()


# ============================================================================ I7 + V3.2 (yaw-shift navigation)
I7_ARMS = ("Frozen", "ReS-RMA-v2", "CF-Re-SMA", "CL-Heur-G", "CL-SNN-G")
V32_ARMS = ("Frozen", "CL-Heur-G", "CL-SNN-G", "CL-SNN-DZ")
ARM_COL = {"Frozen": (170, 175, 185), "ReS-RMA-v2": (110, 150, 230), "CF-Re-SMA": (60, 210, 150),
           "CL-Heur-G": (235, 150, 90), "CL-SNN-G": (180, 150, 240), "CL-SNN-DZ": (60, 210, 150)}
ARM_DESC = {"Frozen": "Frozen SNN v2 (no adaptation)", "ReS-RMA-v2": "ReS-RMA-v2 (open-loop SNN est.)",
            "CF-Re-SMA": "CF-Re-SMA (64 plastic syn.)", "CL-Heur-G": "CL-Heur-G (heuristic state)",
            "CL-SNN-G": "CL-SNN-G (V3.1, state only)", "CL-SNN-DZ": "CL-SNN-DZ (V3.2 dead-zone)"}
COND_DESC = {"none": "no shift", "yaw_p60": "LiDAR mount yawed +60 deg at t=3 s", "yaw_m60": "LiDAR mount yawed -60 deg at t=3 s",
             "yaw_p75": "LiDAR mount yawed +75 deg at t=3 s", "yaw_flip_45": "LiDAR yaw +45 deg from t=3 s, flips to -45 deg at t=12 s",
             "yaw_ramp": "LiDAR yaw ramps 0 -> +60 deg over t=3..60 s", "steer_pos": "steering bias +", "steer_neg": "steering bias -"}


def run_yaw_arm(exp, arm, pk, W, tmp):
    import v3_runner as R
    import v31_runner as R31
    torch.set_num_threads(1)
    R31.patch()
    cond, net, seed, ep_t = pk["cond"], pk["net"], pk["seed"], pk["ep"]
    if exp == "i7":
        import i7_cf_resma as M
        choices = M.load_v31_choices()
        env = R31.build_env(cond)
        ctrl = M.build_i7_ctrl(arm, net, seed, env, cond, choices)
    else:
        import v32_deadzone_snn as V
        from nmc.controllers.snn_v2 import snn_v2_path
        choices = V.load_v31_choices()
        env = R31.build_env(cond)
        if arm == "CL-SNN-DZ":
            ctrl = V.V32DeadzoneSNNController(snn_v2_path(net), ROOT / f"assets/rtma/s1_jrtma_net{net}.pt",
                                              ROOT / f"assets/rtma/s2_res_rma_v2_net{net}.pt", V.MOD_DIR / f"post_snn_dz_net{net}.pt",
                                              cl=dict(choices["v31"]["CL-SNN-G"]), seed=seed, e_clip=1.8)
        else:
            ctrl = R31.build_ctrl(arm, net, seed, env, cond, choice=choices, record_spikes=False)
    pw = None
    for ep in range(ep_t + 1):
        es = seed * 100 + ep
        obs, _ = env.reset(seed=es)
        ctrl.reset_episode()
        steps, info = 0, {}
        rec = ep == ep_t
        if rec:
            pane = NavPane(env, W, ARM_DESC[arm], ARM_COL[arm])
            pw = PaneWriter(tmp / f"{arm}.mp4", W)
            ts, tru, est, gate_t, write_t = [], [], [], [], []
            prev_nw = 0
        while True:
            a = int(ctrl.act(obs))
            if rec:
                phi = float(R.applied_yaw(ctrl))
                true = float(R31.oracle_e(cond, env)[2]) * 30.0
                gate = bool(getattr(ctrl, "cl_active", False))
                nw = int(getattr(ctrl, "n_writes", 0))
            nobs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, nobs, term or trunc)
            obs = nobs
            steps += 1
            if rec:
                ts.append(env.t); tru.append(true); est.append(phi)
                if gate:
                    gate_t.append(env.t)
                if arm == "CF-Re-SMA" and nw > prev_nw:
                    write_t.append((env.t, nw))
                prev_nw = nw
                if arm == "CF-Re-SMA":
                    duty = f"synaptic writes {ctrl.n_writes} ({100.0 * ctrl.n_writes / max(ctrl.n_steps_cf, 1):.0f}% of steps)"
                elif arm.startswith("CL-"):
                    duty = f"state-update gate on {100.0 * getattr(ctrl, 'n_active', 0) / max(steps, 1):.0f}% of steps (0 weight writes)"
                elif arm == "Frozen":
                    duty = "no adaptation"
                else:
                    duty = "open-loop estimate, 0 weight writes"
                lines = [(f"t = {env.t:5.2f} s    step {steps}", FG),
                         (f"true LiDAR yaw {true:+6.1f} deg", (235, 235, 235)),
                         (f"applied correction {phi:+6.1f} deg", ARM_COL[arm]),
                         (f"residual error {true - phi:+6.1f} deg", YEL if abs(true - phi) > 15 else GREEN),
                         (duty, DIM)]
                marks = [(t, (90, 200, 255)) for t in gate_t] if arm.startswith("CL-") else [(t, GREEN) for t, _ in write_t]

                def plot_fn(d, box, ts=ts, tru=tru, est=est, marks=marks, arm=arm):
                    draw_plot(d, box, ts[-1], [(ts, tru, (235, 235, 235), 2, True), (ts, est, ARM_COL[arm], 3, False)],
                              (-90, 90), hlines=[(0, (80, 90, 105))], ylabel="yaw (deg): white dashed = true, colour = applied",
                              marks=marks)
                img = pane.render(env, lines, plot_fn)
                pw.write(img)
            if term or trunc:
                break
        if rec:
            row = dict(steps=steps, reached=int(info.get("reached", 0)), collision=int(info.get("collision", 0)),
                       fell=int(info.get("fell", 0)), t_end=round(env.t, 2), collision_kind=info.get("collision_kind"))
            txt, ok = outcome_nav(info, env.t)
            final = (txt, ok)
            pane_final = pane
        gc.collect()
    env.close()
    return row, pw, pane_final, final


# ============================================================================ I11v3 (moving obstacles)
I11_ARMS = ("Frozen_SNNv2", "SNNv2_NoForecast", "SNNv2_Blob_Ctrl", "SNNv2_I11v2_Spiking")
I11_DESC = {"Frozen_SNNv2": "Frozen SNN v2 (2-round DAgger)", "SNNv2_NoForecast": "SNN v2 NoForecast (BC, 105-d)",
            "SNNv2_Blob_Ctrl": "SNN v2 + blob hazard (BC)", "SNNv2_I11v2_Spiking": "SNN v2 + spiking alarm (BC)"}
I11_COL = {"Frozen_SNNv2": (170, 175, 185), "SNNv2_NoForecast": (110, 165, 235), "SNNv2_Blob_Ctrl": (235, 150, 90),
           "SNNv2_I11v2_Spiking": (60, 210, 150)}
I11_COND_DESC = {"none": "3 base movers", "fast_movers": "fast movers", "pursuer": "one mover pursues the robot",
                 "crowd": "crowd of movers"}


def run_i11_arm(arm, pk, W, tmp):
    import e4_runner as E
    import i11v3_hazard_dagger as H
    from nmc.controllers.snn import LIFNet
    from nmc.controllers.snn_v2 import snn_v2_path
    from nmc.encoding.lidar_events import LidarEventEncoder
    from p2_shifts import make_env, make_env_cfg
    torch.set_num_threads(1)
    cond, seed, ep_t = pk["cond"], pk["seed"], pk["ep"]
    spec = E.spec_of(cond, H.CONDS[cond])
    cfg = make_env_cfg(spec["shift"], spec["severity"], spec["onset_s"], **spec["params"])
    env = make_env(spec["shift"], cfg)
    ck_path = snn_v2_path(0) if arm == "Frozen_SNNv2" else (H.DATA_DIR / f"{arm}.pt")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    net = LIFNet(in_dim=ck["in_dim"], hidden=tuple(ck["hidden"]), n_pops=ck["n_pops"], pop_size=ck["pop_size"],
                 neuron=ck.get("neuron", "alif"), readout=ck.get("readout", "membrane"))
    net.load_state_dict(ck["state_dict"])
    net.eval()
    enc = LidarEventEncoder(ck.get("events", "sd:theta=0.01"))
    fore = None
    if arm == "SNNv2_I11v2_Spiking":
        from i11v2_closed_loop import OnlineSpikingDelayForecaster
        from i11v2_spiking_delay import MOD_DIR as I11V2_MOD_DIR
        fore = OnlineSpikingDelayForecaster(I11V2_MOD_DIR / "snn_delay_s0.pt")
    elif arm == "SNNv2_Blob_Ctrl":
        from i11v2_closed_loop import OnlineBlobTracker
        fore = OnlineBlobTracker()
    angs = np.linspace(-np.pi, np.pi, 32, endpoint=False)
    act_names = ["forward", "left turn", "right turn", "brake"]
    for ep in range(ep_t + 1):
        es = seed * 100 + ep
        obs, _ = env.reset(seed=es)
        enc.reset()
        if fore is not None:
            fore.reset()
        steps, info = 0, {}
        rec = ep == ep_t
        if rec:
            pane = NavPane(env, W, I11_DESC[arm], I11_COL[arm])
            pw = PaneWriter(tmp / f"{arm}.mp4", W)
            ts, dmin, nal = [], [], []
        while True:
            x105 = H._encode_105(obs, enc)
            hz = None
            if fore is not None:
                Rr = np.asarray(obs[:32], dtype=np.float32) * 8.0
                _, h = fore.step(Rr, float(obs[-2]), float(obs[-1]))
                thr = fore.haz_thr if arm == "SNNv2_I11v2_Spiking" else 0.5
                hz = (h >= thr).astype(np.float32)
                x_in = np.concatenate([x105, hz])
            else:
                x_in = x105
            with torch.no_grad():
                out_sum, _ = net(torch.from_numpy(x_in).view(1, 1, -1).expand(5, 1, -1))
                a = int(out_sum.argmax(-1).item())
            if rec:
                Rr_now = np.asarray(obs[:32], dtype=np.float32) * 8.0
            obs, _, term, trunc, info = env.step(a)
            steps += 1
            if rec:
                p = env.data.qpos[:2]
                ds = [float(np.linalg.norm(env.data.mocap_pos[env._mocap[dd["name"]]][:2] - p)) - R_OBS - R_BOT
                      for dd in env._active_d]
                dm_ = max(0.0, min(ds)) if ds else 9.9
                ts.append(env.t); dmin.append(dm_); nal.append(int(hz.sum()) if hz is not None else 0)
                if fore is None:
                    al = ("hazard input: none (105-d navigator)", DIM)
                else:
                    kind = "spiking-alarm" if arm == "SNNv2_I11v2_Spiking" else "blob-tracker"
                    al = (f"{kind} hazard bits ON: {int(hz.sum())}/32 (red rays)", RED if hz.sum() > 0 else DIM)
                lines = [(f"t = {env.t:5.2f} s    step {steps}", FG),
                         (f"action: {act_names[a] if a < 4 else a}", I11_COL[arm]),
                         (f"nearest mover gap {dm_:.2f} m", RED if dm_ < 0.5 else (YEL if dm_ < 1.0 else FG)),
                         al]

                def plot_fn(d, box, ts=ts, dmin=dmin, nal=nal):
                    x0, y0, x1, y1 = box
                    draw_plot(d, box, ts[-1], [(ts, dmin, ORANGE, 2, False), (ts, [n / 8.0 for n in nal], RED, 2, False)],
                              (0, 4), hlines=[(0.5, (120, 60, 60)), (1.0, (110, 100, 60))],
                              ylabel="orange = nearest mover gap (m)  red = alarm bits/8")
                rays = (angs, Rr_now, hz > 0.5) if hz is not None else None
                img = pane.render(env, lines, plot_fn, rays=rays)
                pw.write(img)
                last = (lines, plot_fn, rays)
            if term or trunc:
                break
        if rec:
            kind = info.get("collision_kind")
            row = dict(steps=steps, reached=int(info.get("reached", 0)),
                       dyn_coll=int(info.get("collision", 0) and kind == "dynamic"),
                       stat_coll=int(info.get("collision", 0) and kind == "static"),
                       fell=int(info.get("fell", 0)), t_end=round(env.t, 2))
            txt, ok = outcome_nav(info, env.t)
            final = (txt, ok)
            pane_final = pane
        gc.collect()
    env.close()
    return row, pw, pane_final, final


# ============================================================================ I3v2 (dead / weak RL leg)
I3_ARMS = ("Single_S*", "Heuristic_Boost", "Spiking_QD_Reaff", "Oracle_QD")
I3_DESC = {"Single_S*": "Single S* (no switching)", "Heuristic_Boost": "Heuristic boost (RL cmd x1.8)",
           "Spiking_QD_Reaff": "Spiking QD + reafference switch", "Oracle_QD": "Oracle QD (told the fault)"}
I3_COL = {"Single_S*": (170, 175, 185), "Heuristic_Boost": (235, 150, 90), "Spiking_QD_Reaff": (60, 210, 150),
          "Oracle_QD": (110, 150, 230)}
GAIT_NAME = ("G0 healthy S*", "G1 ice gait", "G2 3-leg gait")
GAIT_COL = ((200, 205, 215), (110, 180, 245), (60, 210, 150))


def run_i3_arm(arm, pk, W, tmp):
    import i3v2_eval_qd_mujoco as Q
    from nmc.locomotion.terrain_mujoco import Go2TerrainSim, build_model
    from nmc.locomotion.terrain_students import load_student
    torch.set_num_threads(1)
    cond, seed = pk["cond"], pk["seed"]
    spec = Q.CONDS[cond]
    sim = Go2TerrainSim(build_model(None, physics=True, floor_friction=1.0))
    foot_gids = [mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("FL", "FR", "RL", "RR")]
    gaits = [load_student(str(Q.G0_PATH)), load_student(str(Q.G1_PATH)), load_student(str(Q.G2_PATH))]
    for g in gaits:
        g.eval()
    states = [g.zero_state(1, torch.device("cpu")) for g in gaits]
    sel = Q.SpikingReafferenceQDSelector()
    rng = np.random.default_rng(seed)
    sim.heading_target = 0.0
    sim.reset((rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1)), rng.uniform(-0.1, 0.1))
    x0 = float(sim.d.qpos[0])
    sel.reset()
    fall, gait_used, steps = False, 0, 0

    # ---- rendering (visual only: renderers + RL-leg tint after the fault; no effect on physics)
    ch = int(round(W * 0.75)) // 2 * 2
    sh = int(round(W * 9 / 16)) // 2 * 2
    rc = mujoco.Renderer(sim.m, height=ch, width=W)
    rs = mujoco.Renderer(sim.m, height=sh, width=W)
    rl_geoms = [g for g in range(sim.m.ngeom) if sim.m.body(sim.m.geom_bodyid[g]).name.startswith("RL")]
    rgba0 = sim.m.geom_rgba.copy()
    pw = PaneWriter(tmp / f"{arm.replace('*', 'star')}.mp4", W)
    ts, xs, gs, dts = [], [], [], []

    def frame(t_idx, final=None):
        if t_idx >= Q.ONSET_STEP and spec["g_rl"] < 1.0:
            for g in rl_geoms:
                sim.m.geom_rgba[g] = [0.95, 0.15, 0.15, 1.0] if spec["g_rl"] == 0.0 else [0.95, 0.55, 0.1, 1.0]
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = sim.base
        cam.distance, cam.elevation, cam.azimuth = 2.1, -20, -40
        rc.update_scene(sim.d, camera=cam)
        a_img = rc.render()
        cam.distance, cam.elevation, cam.azimuth = 1.9, -16, -90
        rs.update_scene(sim.d, camera=cam)
        b_img = rs.render()
        for g in rl_geoms:
            sim.m.geom_rgba[g] = rgba0[g]
        tsec = steps * 0.02
        prog = float(sim.d.qpos[0] - x0)
        im = Image.new("RGB", (W, PANE_H), BG)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, W - 1, 38], fill=(30, 40, 56))
        d.text((10, 8), I3_DESC[arm], font=F_ARM, fill=I3_COL[arm])
        im.paste(Image.fromarray(a_img), (0, 40))
        im.paste(Image.fromarray(b_img), (0, 40 + ch))
        d.rectangle([4, 44 + ch, 330, 62 + ch], fill=(20, 26, 36))
        d.text((8, 45 + ch), "left side view (rear-left leg tinted after fault)", font=F_SM, fill=(220, 225, 235))
        y = 40 + ch + sh + 6
        fault = (f"RL torque {int(round(spec['g_rl'] * 100))}% (fault since 1.5 s)" if steps > Q.ONSET_STEP and spec["g_rl"] < 1.0
                 else "RL torque 100% (fault at t = 1.5 s)")
        g_shown = gait_used
        lines = [(f"t = {tsec:4.2f} s    step {steps}/450", FG),
                 (fault, RED if steps > Q.ONSET_STEP else DIM),
                 (f"active gait: {GAIT_NAME[g_shown]}", GAIT_COL[g_shown]),
                 (f"forward progress x = {prog:+.2f} m", FG)]
        if arm == "Spiking_QD_Reaff":
            lines.append((f"detector: RL-vs-other err {sel.rl_err_ema - sel.other_err_ema:+.2f} (switch > 0.14)", DIM))
        elif arm == "Heuristic_Boost":
            lines.append(("RL joint command x1.8 after fault (no gait switch)", DIM))
        elif arm == "Oracle_QD":
            lines.append(("switches gait at fault onset using the true fault", DIM))
        else:
            lines.append(("always G0, no fault handling", DIM))
        for txt, col in lines:
            d.text((10, y), txt, font=F_TXT, fill=col)
            y += 21
        ts.append(tsec); xs.append(prog)
        draw_plot(d, (8, y + 4, W - 8, PANE_H - 8), tsec, [(ts, xs, I3_COL[arm], 3, False)], (-1, 9), t_max_min=9.0,
                  hlines=[(2.0, (90, 130, 90)), (0.0, (80, 90, 105))], vlines=[(1.5, (160, 60, 60))],
                  ylabel="forward progress (m); green line = 2 m crossing", marks=dts)
        d.line([(W - 1, 0), (W - 1, PANE_H)], fill=(60, 70, 85), width=2)
        if final is not None:
            banner(d, W / 2, 40 + ch / 2, W - 30, final[0], final[1], final[2])
        return im

    pw.write(frame(0))
    with torch.no_grad():
        for t in range(Q.MAX_STEPS):
            cur_g_rl = spec["g_rl"] if t >= Q.ONSET_STEP else 1.0
            if t == Q.ONSET_STEP and spec["mu"] < 1.0:
                sim.m.geom_friction[sim.terrain_geom, 0] = spec["mu"]
                for fg in foot_gids:
                    sim.m.geom_friction[fg, 0] = spec["mu"]
            obs = sim.obs().astype(np.float32)
            if arm in ("Single_S*", "Heuristic_Boost"):
                gait_used = 0
            elif arm == "Oracle_QD":
                gait_used = (2 if spec["g_rl"] < 0.5 else (1 if spec["mu"] < 0.5 else 0)) if t >= Q.ONSET_STEP else 0
            else:
                gait_used = sel.gait
            pol = gaits[gait_used]
            x = pol.normalize(torch.from_numpy(obs).unsqueeze(0))
            a_t, states[gait_used], _, _ = pol.step(x, states[gait_used])
            a = a_t[0].numpy().astype(np.float64)
            if arm == "Heuristic_Boost" and t >= Q.ONSET_STEP and spec["g_rl"] < 0.5:
                a[list(Q.RL_ISAAC_IDX)] = np.clip(a[list(Q.RL_ISAAC_IDX)] * 1.8, -4.0, 4.0)
            g_before = sel.gait
            sel.update(t, obs, a)
            if arm == "Spiking_QD_Reaff" and sel.gait != g_before:
                dts.append(((t + 1) * 0.02, GAIT_COL[sel.gait]))
            Q.step_faulted(sim, a, g_rl=cur_g_rl)
            steps += 1
            if sim.base_contact() or sim.tilted():
                fall = True
                break
            if steps % 2 == 0 and steps < Q.MAX_STEPS:
                pw.write(frame(t + 1))
    prog = float(sim.d.qpos[0] - x0)
    row = dict(fall=int(fall), steps=steps, prog_m=round(prog, 3), crossed=int((not fall) and prog >= Q.CROSS_M),
               final_gait=int(gait_used), switch_step=int(sel.switch_step), t_end=round(steps * 0.02, 2))
    if fall:
        txt, ok = f"FELL  t={steps * 0.02:.2f}s  x={prog:.2f} m", False
    else:
        txt, ok = (f"SURVIVED 9 s  x={prog:.2f} m", prog >= Q.CROSS_M)
    last = frame(steps)
    pw.write(last)
    holder = dict(frame=frame, steps=steps, label=I3_DESC[arm])
    return row, pw, holder, (txt, ok, rc, rs)


# ============================================================================ composition
def finish_and_compose(exp, cid, pk, arms, results, title1, title2, fps=25):
    """results[arm] = (row, PaneWriter, pane_obj, final_info). Writes final banner frames, composes, makes GIF + strip."""
    tmp = MEDIA[exp] / f"_tmp_{cid}"
    logged = pk["logged"]
    check = {}
    for arm in arms:
        row, pw, pane, fin = results[arm]
        lg = logged[arm]
        if exp == "i3v2":
            keys = ("fall", "steps", "final_gait", "switch_step")
            ok_m = all(row[k] == lg[k] for k in keys) and abs(row["prog_m"] - lg["prog_m"]) <= 0.001
        elif exp == "i11v3":
            keys = ("steps", "reached", "dyn_coll", "stat_coll", "fell")
            ok_m = all(row[k] == lg[k] for k in keys)
        else:
            keys = ("steps", "reached", "collision") + (("fell",) if exp == "i7" else ())
            ok_m = all(row[k] == lg[k] for k in keys)
        check[arm] = dict(match=bool(ok_m), replay=row, logged=lg)
        sub = (f"log match: {'YES' if ok_m else 'NO'} ({lg['steps']} steps" +
               (f", x={lg['prog_m']:.2f} m)" if exp == "i3v2" else ")"))
        # final banner frame, held to the end of the composite
        # terminal-state frame + outcome: label bar recoloured, banner across the top of the camera view
        img = pw.last.copy()
        if exp == "i3v2":
            fin[2].close(); fin[3].close()
            label, accent = pane["label"], (255, 255, 255)
        else:
            label, accent = pane.label, (255, 255, 255)
            pane.close()
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, pw.W - 3, 38], fill=(22, 115, 72) if fin[1] else (165, 35, 35))
        d.text((10, 8), label, font=F_ARM, fill=accent)
        banner(d, pw.W / 2, 40 + 40, pw.W - 24, fin[0], fin[1], sub)
        pw.write(img)
        pw.close()
        results[arm] = (row, pw, img, fin)
    (EXPS[exp] / "gifs" / f"replay_check_{cid}.json").write_text(json.dumps(check, indent=1))

    n_max = max(results[a][1].n for a in arms)
    hold = int(2.5 * fps)
    total = n_max + hold
    W = results[arms[0]][1].W
    hdr = Image.new("RGB", (OUT_W, HDR), (10, 14, 22))
    dh = ImageDraw.Draw(hdr)
    dh.text((14, 6), title1, font=F_H1, fill=(240, 240, 245))
    dh.text((14, 40), title2, font=F_H2, fill=(170, 185, 205))
    readers = {a: imageio_ffmpeg.read_frames(str(results[a][1].path)) for a in arms}
    for a in arms:
        next(readers[a])  # meta
    lastf = {a: None for a in arms}
    out_mp4 = MEDIA[exp] / f"{exp}_{cid}.mp4"
    pr = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OUT_W}x{OUT_H}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20", "-preset", "medium",
                           "-pix_fmt", "yuv420p", str(out_mp4)], stdin=subprocess.PIPE)
    pick_idx = set(np.linspace(0, n_max - 1, 8).round().astype(int).tolist())
    strip = []
    hdr_a = np.asarray(hdr)
    for i in range(total):
        cols = []
        for a in arms:
            if i < results[a][1].n:
                try:
                    fb = next(readers[a])
                    lastf[a] = np.frombuffer(fb, dtype=np.uint8).reshape(PANE_H, W, 3)
                except StopIteration:
                    pass
            if i >= results[a][1].n - 1:
                lastf[a] = np.asarray(results[a][2].convert("RGB"))  # exact banner frame (no codec loss)
            cols.append(lastf[a])
        body = np.concatenate(cols, axis=1)
        if body.shape[1] < OUT_W:
            body = np.concatenate([body, np.zeros((PANE_H, OUT_W - body.shape[1], 3), np.uint8)], axis=1)
        fr = np.concatenate([hdr_a, body], axis=0)
        pr.stdin.write(np.ascontiguousarray(fr).tobytes())
        if i in pick_idx:
            strip.append(Image.fromarray(fr))
    pr.stdin.close()
    pr.wait()

    gdir = EXPS[exp] / "gifs"
    sw, shh = 640, 360
    st = Image.new("RGB", (sw * 4, shh * 2), "white")
    for j, im in enumerate(strip[:8]):
        st.paste(im.resize((sw, shh), Image.LANCZOS), ((j % 4) * sw, (j // 4) * shh))
    st.save(gdir / f"{exp}_{cid}_strip.png")
    strip[-1].save(MEDIA[exp] / f"{exp}_{cid}_final.png")

    gif = gdir / f"{exp}_{cid}.gif"
    used = None
    for speed, gfps, gw in ((1, 8, 960), (2, 8, 960), (2, 6, 880), (3, 6, 800), (4, 5, 800), (6, 5, 720), (8, 4, 640)):
        vf = (f"setpts=PTS/{speed},fps={gfps},scale={gw}:-1:flags=lanczos,split[a][b];"
              f"[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(out_mp4), "-filter_complex", vf, str(gif)], check=True)
        mb = gif.stat().st_size / 1e6
        if mb < 8.0:
            used = dict(speed=speed, fps=gfps, width=gw, mb=round(mb, 2))
            break
    meta = dict(exp=exp, clip=cid, pick={k: v for k, v in pk.items() if k != "logged"}, arms=list(arms),
                frames=total, seconds=round(total / fps, 1), mp4=str(out_mp4.relative_to(ROOT)),
                gif=str(gif.relative_to(ROOT)), gif_cfg=used,
                replay_match={a: check[a]["match"] for a in arms})
    (gdir / f"{exp}_{cid}_meta.json").write_text(json.dumps(meta, indent=1))
    for a in arms:
        try:
            results[a][1].path.unlink()
        except OSError:
            pass
    try:
        tmp.rmdir()
    except OSError:
        pass
    print(json.dumps(meta, indent=1), flush=True)
    return meta


def do_clip(exp, cid):
    pk = json.loads((EXPS[exp] / "gifs" / "picks.json").read_text())[cid]
    tmp = MEDIA[exp] / f"_tmp_{cid}"
    tmp.mkdir(parents=True, exist_ok=True)
    if exp in ("i7", "v32"):
        arms = I7_ARMS if exp == "i7" else V32_ARMS
        W = OUT_W // len(arms)
        res = {a: run_yaw_arm(exp, a, pk, W, tmp) for a in arms}
        name = "I7 climbing-fibre plastic adapter (CF-Re-SMA) vs state adapters" if exp == "i7" else \
            "V3.2 dead-zone SNN estimator (CL-SNN-DZ) vs V3.1 / heuristic / frozen"
        t1 = f"{name}  |  {pk['cond']}: {COND_DESC.get(pk['cond'], pk['cond'])}  |  net {pk['net']}  seed {pk['seed']}  ep {pk['ep']}"
    elif exp == "i11v3":
        arms = I11_ARMS
        W = OUT_W // len(arms)
        res = {a: run_i11_arm(a, pk, W, tmp) for a in arms}
        t1 = f"I11v3 hazard-aware SNN navigator  |  {pk['cond']}: {I11_COND_DESC[pk['cond']]}  |  seed {pk['seed']}  ep {pk['ep']}"
    else:
        arms = I3_ARMS
        W = OUT_W // len(arms)
        res = {a: run_i3_arm(a, pk, W, tmp) for a in arms}
        t1 = f"I3v2 spiking QD gait switching  |  {pk['cond']}: rear-left leg torque -> {int(Q_G(pk['cond']) * 100)}% at t = 1.5 s  |  seed {pk['seed']}"
    t2 = (f"MuJoCo replay, real time. Same seed for every arm. Episode chosen by fixed rule: {pk['rule']}. "
          f"Each panel plays to its own episode end.")
    return finish_and_compose(exp, cid, pk, arms, res, t1, t2)


def Q_G(cond):
    return {"healthy": 1.0, "ice_012": 1.0, "weak_RL_020": 0.20, "dead_RL_000": 0.0}[cond]


if __name__ == "__main__":
    if sys.argv[1] == "pick":
        pick_all()
    elif sys.argv[1] == "clip":
        do_clip(sys.argv[2], sys.argv[3])
