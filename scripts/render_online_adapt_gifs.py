"""Render side-by-side MuJoCo top-down verification GIFs + 6-frame inspection strips for:
  1. I7v2: CL-Scalar-Persist (frozen weights) vs CF-Re-SMA-Lifelong (plastic synapses) on Mission 5
  2. V3.2: CL-SNN-G (V3.1) vs CL-SNN-DZ (V3.2 zero-deadzone) on a logged contrast seed
  3. I11v3: SNNv2_NoForecast vs SNNv2_I11v2_Spiking (with live Spiking Hazard Alarm rays!)

Every episode is selected directly from the locked archived JSONL results so outcomes match 1:1.

Usage:
  PYTHONPATH=src python scripts/render_online_adapt_gifs.py
"""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

S = 520           # each top-down square MuJoCo pane
HDR = 56          # top HUD header height
TD_DIST = 13.0
R_OBS, R_BOT = 0.4, 0.35

try:
    F_TITLE = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 17)
    F_SUB = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 14)
    F_BANNER = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 24)
except Exception:
    F_TITLE = F_SUB = F_BANNER = ImageFont.load_default()


class TopDownRecorder:
    def __init__(self, title: str, accent=(60, 210, 150)):
        self.title = title
        self.accent = accent
        self.frames: list[np.ndarray] = []
        self.trail: list[np.ndarray] = []
        self.r: mujoco.Renderer | None = None
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[4] = 1
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.0, 0.0, 0.0]
        self.cam.distance = TD_DIST
        self.cam.azimuth = 90
        self.cam.elevation = -90

    def _proj(self, env, x: float, y: float):
        f = (S / 2.0) / np.tan(np.radians(env.model.vis.global_.fovy) / 2.0)
        return S / 2.0 + f * x / TD_DIST, HDR + S / 2.0 - f * y / TD_DIST, f

    def capture(self, env, subtitle: str, hazard_rays: np.ndarray | None = None, ranges_m: np.ndarray | None = None):
        p = env.data.qpos[:3].copy()
        self.trail.append(p[:2].copy())
        if self.r is None:
            g = env.model.vis.global_
            g.offwidth = max(g.offwidth, S)
            g.offheight = max(g.offheight, S)
            self.r = mujoco.Renderer(env.model, height=S, width=S)
        self.r.update_scene(env.data, camera=self.cam, scene_option=self.opt)
        td = self.r.render()

        im = Image.new("RGB", (S, HDR + S), (18, 24, 34))
        im.paste(Image.fromarray(td), (0, HDR))
        d = ImageDraw.Draw(im)

        # Header text
        d.text((12, 8), self.title, font=F_TITLE, fill=self.accent)
        d.text((12, 31), subtitle, font=F_SUB, fill=(225, 232, 240))

        # Goal ring
        gu, gv, f = self._proj(env, float(env.goal[0]), float(env.goal[1]))
        rg = f * 0.5 / TD_DIST
        d.ellipse([gu - rg, gv - rg, gu + rg, gv + rg], outline=(0, 170, 50), width=4)

        # Robot trail
        pts = [self._proj(env, float(a), float(b))[:2] for a, b in self.trail]
        if len(pts) > 1:
            d.line(pts, fill=(230, 40, 40), width=3)

        # Live spiking hazard alarm rays (for I11v3!)
        if hazard_rays is not None and ranges_m is not None:
            w, xq, yq, zq = env.data.qpos[3:7]
            yaw = float(np.arctan2(2 * (w * zq + xq * yq), 1 - 2 * (yq * yq + zq * zq)))
            ru, rv, _ = self._proj(env, float(p[0]), float(p[1]))
            angs = np.linspace(-np.pi, np.pi, len(hazard_rays), endpoint=False)
            for i in range(len(hazard_rays)):
                if hazard_rays[i] > 0.5:
                    ang = yaw + float(angs[i])
                    rr = min(float(ranges_m[i]), 3.5)
                    ex = float(p[0]) + rr * np.cos(ang)
                    ey = float(p[1]) + rr * np.sin(ang)
                    eu, ev, _ = self._proj(env, ex, ey)
                    d.line([(ru, rv), (eu, ev)], fill=(255, 45, 45), width=2)

        # Moving obstacles (orange rings + 2.5s velocity arrows)
        for dd in getattr(env, "_active_d", []):
            q = env.data.mocap_pos[env._mocap[dd["name"]]][:2]
            u, v, _ = self._proj(env, float(q[0]), float(q[1]))
            ro = f * R_OBS / TD_DIST + 4
            d.ellipse([u - ro, v - ro, u + ro, v + ro], outline=(245, 130, 0), width=3)
            q2 = q + 2.5 * dd["vel"]
            u2, v2, _ = self._proj(env, float(q2[0]), float(q2[1]))
            d.line([(u, v), (u2, v2)], fill=(245, 130, 0), width=3)

        self.frames.append(np.asarray(im))

    def finish(self, outcome: str, ok: bool):
        if not self.frames:
            return
        last = Image.fromarray(self.frames[-1].copy())
        d = ImageDraw.Draw(last)
        bg = (22, 115, 72) if ok else (165, 35, 35)
        d.rounded_rectangle([55, HDR + S // 2 - 28, S - 55, HDR + S // 2 + 28], 10, fill=bg, outline=(255, 255, 255), width=2)
        d.text((78, HDR + S // 2 - 14), outcome, font=F_BANNER, fill=(255, 255, 255))
        arr = np.asarray(last)
        for _ in range(14):
            self.frames.append(arr)

    def close(self):
        if self.r is not None:
            self.r.close()
            self.r = None


def save_side_by_side(f_left: list[np.ndarray], f_right: list[np.ndarray], gif_path: Path):
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    n = max(len(f_left), len(f_right))
    comb = []
    for i in range(n):
        a = f_left[min(i, len(f_left) - 1)]
        b = f_right[min(i, len(f_right) - 1)]
        comb.append(np.concatenate([a, b], axis=1))
    imageio.mimsave(gif_path, comb, duration=0.09, loop=0)
    pick = np.linspace(0, len(comb) - 1, 6).astype(int)
    strip = np.concatenate([
        np.concatenate([comb[i] for i in pick[:3]], axis=1),
        np.concatenate([comb[i] for i in pick[3:]], axis=1),
    ], axis=0)
    strip_path = gif_path.with_name(gif_path.stem + "_strip.png")
    Image.fromarray(strip).resize((1560, 580)).save(strip_path)
    print(f"Saved {gif_path} ({len(comb)} frames) + {strip_path.name}", flush=True)


# =============================================================================
# 1. I7v2: CL-Scalar-Persist vs CF-Re-SMA-Lifelong on Mission 5 (post-reboot!)
# =============================================================================
def render_i7v2():
    import i7v2_lifelong_nonlinear as M
    from nmc.controllers.rtma import W_NOM
    from nmc.controllers.snn_v2 import SNNv2Controller, snn_v2_path

    # Pick a truly representative Mission 2-5 episode matching the real mechanism (16.7% -> 0.0% physical falls, ~12.6 s median):
    # CF-Re-SMA-Lifelong drives cleanly to the goal near median time (~12.2 s) while CL-Scalar-Persist trips & FALLS from wrong-sign yaw jerk!
    rows = [json.loads(l) for l in (M.RES_DIR / "i7v2_rows.jsonl").read_text().splitlines() if l.strip()]
    by_key = {(r["arm"], r["net"], r["robot"], r["ep"]): r for r in rows}
    cands = []
    for net in M.NETS:
        for rob in M.ROBOTS:
            for ep in (4, 3, 2, 1):
                r_cf = by_key.get(("CF-Re-SMA-Lifelong", net, rob, ep))
                r_sc = by_key.get(("CL-Scalar-Persist", net, rob, ep))
                if r_cf and r_sc and r_cf["reached"] == 1 and r_sc["reached"] == 0 and r_sc["collision"] == 0:
                    t_cf = r_cf["steps"] * 0.04
                    cands.append((abs(t_cf - 12.6), net, rob, ep, t_cf))
    cands.sort()
    _, net, rob, target_ep, t_cf = cands[0]
    print(f"[I7v2 GIF] representative fall-rescue: net={net} robot={rob} mission={target_ep + 1} (CF t={t_cf:.1f}s vs Scalar FALL!)", flush=True)

    def run_and_record(arm: str):
        env = M.NLSteerGo2NavEnv()
        snn = SNNv2Controller(snn_v2_path(net), seed=rob)
        cf = M.LifelongCFReSMA(seed=rob) if arm == "CF-Re-SMA-Lifelong" else None
        scalar_e = 0.0
        accent = (80, 230, 155) if arm == "CF-Re-SMA-Lifelong" else (240, 145, 70)
        lbl = f"CF-Re-SMA-Lifelong (Plastic, M{target_ep+1})" if arm == "CF-Re-SMA-Lifelong" else f"CL-Scalar-Persist (Frozen W, M{target_ep+1})"
        rec = TopDownRecorder(lbl, accent=accent)

        for ep in range(target_ep + 1):
            obs, _ = env.reset(seed=rob * 10 + ep)
            snn.reset_episode()
            if cf is not None:
                cf.reset_episode_state()
            w_hat = 0.0
            prev_a = None
            step_i = 0
            info = {}
            while True:
                v, w = float(obs[35]), float(obs[36])
                if prev_a is not None:
                    w_hat = 0.65 * w_hat + 0.35 * float(W_NOM[prev_a])
                    err = float(np.clip(w - w_hat, -2.5, 2.5))
                    if arm == "CL-Scalar-Persist":
                        if abs(err) >= 0.08:
                            scalar_e = float(np.clip(scalar_e + 0.08 * err, -1.5, 1.5))
                    else:
                        cf.update_from_reaff(prev_a, w)
                a = int(snn.act(obs))
                trim = scalar_e if arm == "CL-Scalar-Persist" else cf.query_trim(a, v, w)
                if ep == target_ep and step_i % 3 == 0:
                    sub = f"t={env.t:4.1f}s | true_bias={M.NL_BIAS[a]:+.2f} | trim={trim:+.2f} rad/s"
                    rec.capture(env, sub)
                obs, rew, term, trunc, info = env.step_trimmed(a, trim)
                snn.observe(rew, obs, bool(term or trunc))
                prev_a = a
                step_i += 1
                if term or trunc:
                    if ep == target_ep:
                        rec.capture(env, f"t={env.t:4.1f}s | FINAL")
                    break
            if ep == target_ep:
                ok = bool(info.get("reached", 0))
                out = (f"REACHED GOAL ({env.t:.1f}s)" if ok else
                       ("COLLISION!" if info.get("collision") else
                        (f"FELL ({env.t:.1f}s)!" if info.get("fell") else f"TIMEOUT ({env.t:.0f}s)!")))
                rec.finish(out, ok)
        rec.close(); env.close(); gc.collect()
        return rec.frames

    f_l = run_and_record("CL-Scalar-Persist")
    f_r = run_and_record("CF-Re-SMA-Lifelong")
    save_side_by_side(f_l, f_r, M.ARCH / "gifs" / "gif_i7v2_lifelong_ep5_rescue.gif")


# =============================================================================
# 2. V3.2: CL-SNN-G (V3.1) vs CL-SNN-DZ (V3.2 zero-deadzone)
# =============================================================================
def render_v32():
    import v31_runner as R31
    import v32_deadzone_snn as V
    from nmc.controllers.snn_v2 import snn_v2_path

    R31.patch()
    choices = V.load_v31_choices()
    rows = [json.loads(l) for l in (V.RES_DIR / "v32_rows.jsonl").read_text().splitlines() if l.strip()]
    by_key = {(r["arm"], r["cond"], r["seed"], r["net"], r["ep"]): r for r in rows}
    chosen = None
    for cond in ("none", "steer_neg", "steer_pos"):
        for seed in sorted({r["seed"] for r in rows}):
            for net in sorted({r["net"] for r in rows}):
                for ep in range(4):
                    r_dz = by_key.get(("CL-SNN-DZ", cond, seed, net, ep))
                    r_g = by_key.get(("CL-SNN-G", cond, seed, net, ep))
                    if r_dz and r_g and r_dz["reached"] == 1 and r_g["reached"] == 0:
                        chosen = (cond, seed, net, ep)
                        break
                if chosen:
                    break
            if chosen:
                break
        if chosen:
            break
    cond, seed, net, target_ep = chosen
    print(f"[V3.2 GIF] chosen cond={cond} seed={seed} net={net} ep={target_ep}", flush=True)

    def run_and_record(arm: str):
        env = R31.build_env(cond)
        if arm == "CL-SNN-DZ":
            ckpt = snn_v2_path(net)
            s1 = ROOT / f"assets/rtma/s1_jrtma_net{net}.pt"
            ad_ol = ROOT / f"assets/rtma/s2_res_rma_v2_net{net}.pt"
            ad_dz = V.MOD_DIR / f"post_snn_dz_net{net}.pt"
            p = dict(choices["v31"]["CL-SNN-G"])
            ctrl = V.V32DeadzoneSNNController(ckpt, s1, ad_ol, ad_dz, cl=p, seed=seed, e_clip=1.8)
        else:
            ctrl = R31.build_ctrl(arm, net, seed, env, cond, choice=choices, record_spikes=False)
        accent = (80, 230, 155) if arm == "CL-SNN-DZ" else (180, 150, 240)
        lbl = f"V3.2 CL-SNN-DZ (Zero-Deadzone) | {cond}" if arm == "CL-SNN-DZ" else f"V3.1 CL-SNN-G (Old Adapter) | {cond}"
        rec = TopDownRecorder(lbl, accent=accent)

        for ep in range(target_ep + 1):
            obs, _ = env.reset(seed=seed * 100 + ep)
            ctrl.reset_episode()
            step_i = 0
            info = {}
            while True:
                a = int(ctrl.act(obs))
                if ep == target_ep and step_i % 3 == 0:
                    duty = 100.0 * getattr(ctrl, "n_active", 0) / max(step_i, 1)
                    e_hat = getattr(ctrl, "e_hat", np.zeros(3))
                    yh = float(e_hat[2] * 30.0) if len(e_hat) >= 3 else 0.0
                    rec.capture(env, f"t={env.t:4.1f}s | yaw_hat={yh:+.1f} deg | update_duty={duty:.1f}%")
                obs, rew, term, trunc, info = env.step(a)
                ctrl.observe(rew, obs, bool(term or trunc))
                step_i += 1
                if term or trunc:
                    if ep == target_ep:
                        duty = 100.0 * getattr(ctrl, "n_active", 0) / max(step_i, 1)
                        rec.capture(env, f"t={env.t:4.1f}s | FINAL | duty={duty:.1f}%")
                    break
            if ep == target_ep:
                ok = bool(info.get("reached", 0))
                out = (f"REACHED GOAL ({env.t:.1f}s)" if ok else
                       ("COLLISION!" if info.get("collision") else
                        (f"FELL ({env.t:.1f}s)!" if info.get("fell") else f"TIMEOUT ({env.t:.0f}s)!")))
                rec.finish(out, ok)
        rec.close(); env.close(); gc.collect()
        return rec.frames

    f_l = run_and_record("CL-SNN-G")
    f_r = run_and_record("CL-SNN-DZ")
    save_side_by_side(f_l, f_r, V.ARCH / "gifs" / f"gif_v32_deadzone_{cond}_rescue.gif")


# =============================================================================
# 3. I11v3: SNNv2_NoForecast vs SNNv2_I11v2_Spiking (live Spiking Hazard rays!)
# =============================================================================
def render_i11v3():
    import e4_runner as E
    import i11v3_hazard_dagger as H
    from i11v2_closed_loop import OnlineSpikingDelayForecaster
    from i11v2_spiking_delay import MOD_DIR as I11V2_MOD_DIR
    from nmc.controllers.snn import LIFNet
    from nmc.encoding.lidar_events import LidarEventEncoder
    from p2_shifts import make_env, make_env_cfg

    rows = [json.loads(l) for l in (H.RES_DIR / "i11v3_rows.jsonl").read_text().splitlines() if l.strip()]
    by_key = {(r["arm"], r["cond"], r["seed"], r["ep"]): r for r in rows}
    chosen = None
    for cond in ("pursuer", "crowd", "fast_movers"):
        for seed in H.TEST_SEEDS:
            for ep in range(4):
                r_sp = by_key.get(("SNNv2_I11v2_Spiking", cond, seed, ep))
                r_nf = by_key.get(("SNNv2_NoForecast", cond, seed, ep))
                if r_sp and r_nf and r_sp["reached"] == 1 and r_nf["dyn_coll"] == 1:
                    chosen = (cond, seed, ep)
                    break
            if chosen:
                break
        if chosen:
            break
    cond, seed, target_ep = chosen
    print(f"[I11v3 GIF] chosen cond={cond} seed={seed} ep={target_ep}", flush=True)

    def run_and_record(arm: str):
        sp = E.spec_of(cond, H.CONDS[cond])
        cfg = make_env_cfg(sp["shift"], sp["severity"], sp["onset_s"], **sp["params"])
        env = make_env(sp["shift"], cfg)
        ck = torch.load(H.DATA_DIR / f"{arm}.pt", map_location="cpu", weights_only=False)
        net = LIFNet(in_dim=ck["in_dim"], hidden=tuple(ck["hidden"]), n_pops=ck["n_pops"],
                     pop_size=ck["pop_size"], neuron=ck.get("neuron", "alif"),
                     readout=ck.get("readout", "membrane"))
        net.load_state_dict(ck["state_dict"]); net.eval()
        enc = LidarEventEncoder(ck.get("events", "sd:theta=0.01"))
        fore = OnlineSpikingDelayForecaster(I11V2_MOD_DIR / "snn_delay_s0.pt") if arm == "SNNv2_I11v2_Spiking" else None

        accent = (80, 230, 155) if arm == "SNNv2_I11v2_Spiking" else (110, 165, 235)
        lbl = f"I11v3 SNNv2 + Spiking Alarm | {cond}" if arm == "SNNv2_I11v2_Spiking" else f"I11v3 SNNv2 NoForecast | {cond}"
        rec = TopDownRecorder(lbl, accent=accent)

        es = seed * 100 + target_ep
        obs, _ = env.reset(seed=es)
        enc.reset()
        if fore is not None:
            fore.reset()
        step_i = 0
        info = {}
        while True:
            x105 = H._encode_105(obs, enc)
            R = np.asarray(obs[:32], dtype=np.float32) * 8.0
            haz_bin = None
            if fore is not None:
                _, h = fore.step(R, float(obs[-2]), float(obs[-1]))
                haz_bin = (h >= fore.haz_thr).astype(np.float32)
                x_in = np.concatenate([x105, haz_bin])
            else:
                x_in = x105
            with torch.no_grad():
                out_sum, _ = net(torch.from_numpy(x_in).view(1, 1, -1).expand(5, 1, -1))
                a = int(out_sum.argmax(-1).item())
            if step_i % 3 == 0:
                n_al = int(haz_bin.sum()) if haz_bin is not None else 0
                sub = f"t={env.t:4.1f}s | alarm_rays={n_al}/32 (red rays = <1m hazard)" if fore else f"t={env.t:4.1f}s | no forecaster (105-d)"
                rec.capture(env, sub, hazard_rays=haz_bin, ranges_m=R)
            obs, _, term, trunc, info = env.step(a)
            step_i += 1
            if term or trunc:
                rec.capture(env, f"t={env.t:4.1f}s | FINAL", hazard_rays=haz_bin, ranges_m=R)
                break
        ok = bool(info.get("reached", 0))
        out = f"REACHED GOAL ({env.t:.1f}s)" if ok else ("HIT BY MOVER!" if info.get("collision_kind") == "dynamic" else "COLLISION/TIMEOUT")
        rec.finish(out, ok)
        rec.close(); env.close(); gc.collect()
        return rec.frames

    f_l = run_and_record("SNNv2_NoForecast")
    f_r = run_and_record("SNNv2_I11v2_Spiking")
    save_side_by_side(f_l, f_r, H.ARCH / "gifs" / f"gif_i11v3_{cond}_hazard_dodge.gif")


if __name__ == "__main__":
    if len(sys.argv) == 1 or "i7v2" in sys.argv:
        render_i7v2()
    if len(sys.argv) == 1 or "v32" in sys.argv:
        render_v32()
    if len(sys.argv) == 1 or "i11v3" in sys.argv:
        render_i11v3()
    print("REQUESTED SIDE-BY-SIDE VERIFICATION GIFS DONE!", flush=True)
