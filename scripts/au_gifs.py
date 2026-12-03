"""AU audit: replay archived navigation episodes (same net / seed / arm / plastic state) and render
failure-case GIFs: top-down arena (+ trail) for each arm side by side, optional chase camera.

Each replay re-runs the unit's episodes 0..ep-1 without rendering (plastic state carried, exactly as
scripts/p2_runner.run_task) and renders episode `ep`; the replayed outcome is compared with the
archived CSV row (reached / collision / kind / fell / steps) and written to replay_check.json.
Output: archive/AU_experiment_audit/gifs/<experiment>/<name>.gif + <name>_strip.png (key frames).
  MUJOCO_GL=egl .venv/bin/python scripts/au_gifs.py [case ...]
"""
from __future__ import annotations

import csv
import gc
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from PIL import Image, ImageDraw

A = ROOT / "archive"
OUT = A / "AU_experiment_audit" / "gifs"
TA = {"eta": 2.0 ** -10}
GATE = json.loads((A / "S4_homeostatic_gate" / "gate_choice.json").read_text())["params"]
CEIL = "assets/snn_v2_ceil/ceil_{shift}_seed{net}.pt"
COL = {"Frozen SNNv2": [0.15, 0.45, 0.9, 1], "ThreshAdapt SNNv2": [0.9, 0.3, 0.1, 1],
       "ThreshAdapt gated SNNv2": [0.0, 0.65, 0.45, 1], "Frozen SNNv2@ceil": [0.6, 0.2, 0.7, 1]}


def spec(shift, sev, onset=3.0):
    return {"shift": shift, "severity": float(sev), "onset_s": float(onset), "params": {},
            "layout": "random", "layout_id": None, "layout_map": None}


# name: (experiment dir, csv, [(arm label, controller, params, ckpt)], net, seed, spec, ep, chase, note)
F = ("Frozen SNNv2", "Frozen SNNv2", {}, None)
T = ("ThreshAdapt SNNv2", "ThreshAdapt SNNv2", TA, None)
G = ("ThreshAdapt gated SNNv2", "ThreshAdapt gated SNNv2", GATE, None)
C = ("Frozen SNNv2@ceil", "Frozen SNNv2", {}, CEIL)
CASES = {
    "steer_bias_net2_seed8001_ep0": ("P3_adaptation", ["P3_adaptation/episodes_steer_bias.csv",
                                     "S4_homeostatic_gate/runs/ev_steer_bias/episodes_ev_steer_bias.csv"],
                                     [F, T, G], 2, 8001, spec("steer_bias", 0.7), 0, False),
    "e1_U116_net0_seed31004_ep0": ("P3_adaptation", ["P3_adaptation/episodes_e1.csv",
                                   "P4_dr_ceiling/new/p4_e1/episodes_p4_e1.csv"],
                                   [F, T, C], 0, 31004, spec("trap", 116), 0, False),
    "e1_slidedoor37_net1_seed31014_ep0": ("P4_dr_ceiling", ["P3_adaptation/episodes_e1.csv",
                                          "P4_dr_ceiling/new/p4_e1/episodes_p4_e1.csv"],
                                          [F, C], 1, 31014, spec("trap", 37), 0, True),
    "cmd_latency35_net0_seed9520_ep0": ("E56_dose_onset", ["E56_dose_onset/runs/e6/episodes_e6.csv"],
                                        [F, T, G], 0, 9520, spec("cmd_latency", 35), 0, False),
    "actuator_asym_net0_seed9201_ep1": ("S4b_gate_heldout", ["S4b_gate_heldout/runs/actuator_asym/episodes_actuator_asym.csv"],
                                        [F, T, G], 0, 9201, spec("actuator_asym", 0.6), 1, False),
    "actuator_asym_fall_net1_seed9202_ep0": ("S4b_gate_heldout", ["S4b_gate_heldout/runs/actuator_asym/episodes_actuator_asym.csv"],
                                             [F], 1, 9202, spec("actuator_asym", 0.6), 0, True),
    "none_dyncoll_net0_seed8003_ep0": ("P3_adaptation", ["P3_adaptation/episodes_none.csv"],
                                       [F], 0, 8003, spec("none", 0.0), 0, True),
    # PC-2 reference rows first (P3's PC-1 rows are not bitwise reproducible on PC 2; P4 README sec. 2)
    "steer_bias_pc2_net1_seed8005_ep0": ("P3_adaptation", ["P4_dr_ceiling/ref_pc2/steer_bias/episodes_steer_bias.csv",
                                         "S4_homeostatic_gate/runs/ev_steer_bias/episodes_ev_steer_bias.csv"],
                                         [F, T, G], 1, 8005, spec("steer_bias", 0.7), 0, True),
}


def logged(csvs, ctrl, net, seed, ep, sp):
    for f in csvs:
        for r in csv.DictReader(open(A / f)):
            if (r["controller"] == ctrl and int(r["net"]) == net and int(r["seed"]) == seed
                    and int(r["ep"]) == ep and r["shift"] == sp["shift"]
                    and abs(float(r["severity"]) - sp["severity"]) < 1e-9):
                return r
    return None


class TopDown:
    def __init__(self, env, w, rgba):
        import mujoco
        self.mj = mujoco
        self.r = mujoco.Renderer(env.model, height=w, width=w)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0, 0, 0]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 17.0, 90, -89.9
        self.opt = mujoco.MjvOption(); self.opt.geomgroup[4] = 1
        self.trail, self.rgba = [], np.array(rgba, np.float32)

    def add(self, env):
        self.trail.append(env.data.qpos[:2].copy())

    def __call__(self, env):
        mj = self.mj
        self.r.update_scene(env.data, camera=self.cam, scene_option=self.opt)
        sc = self.r.scene
        for q in self.trail[::3][-450:]:
            if sc.ngeom >= sc.maxgeom:
                break
            mj.mjv_initGeom(sc.geoms[sc.ngeom], mj.mjtGeom.mjGEOM_SPHERE, np.array([0.05, 0, 0]),
                            np.array([q[0], q[1], 0.03]), np.eye(3).flatten(), self.rgba)
            sc.ngeom += 1
        return self.r.render()

    def close(self):
        self.r.close()


def label(img, lines):
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 12 * len(lines) + 2], fill=(255, 255, 255))
    for i, t in enumerate(lines):
        d.text((3, 1 + 12 * i), t, fill=(20, 20, 20))
    return np.asarray(im)


def outcome_of(info, coll, kind):
    if info.get("reached"):
        return "REACHED"
    if coll:
        return f"COLLISION ({kind})"
    if info.get("fell"):
        return "FELL"
    return "TIMEOUT"


def replay(arm, net, seed, sp, ep, stride, chase, w=250):
    import torch
    torch.set_num_threads(1)
    from p2_shifts import make_env_cfg, make_env
    from nmc.controllers.snn_v2 import build_controller, snn_v2_path
    lab, ctrl_name, params, ck = arm
    cfg = make_env_cfg(sp["shift"], sp["severity"], sp["onset_s"], **sp["params"])
    env = make_env(sp["shift"], cfg)
    ckpt = snn_v2_path(net) if ck is None else ROOT / ck.format(net=net, shift=sp["shift"])
    ctrl = build_controller(ctrl_name, ckpt, seed=seed, **params)
    frames, res = [], None
    for e in range(ep + 1):
        obs, _ = env.reset(seed=seed * 100 + e)
        ctrl.reset_episode()
        td = TopDown(env, w, COL[lab]) if e == ep else None
        steps, coll, kind = 0, False, ""
        while True:
            a = ctrl.act(obs)
            obs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, obs, term or trunc)
            steps += 1
            if info.get("collision"):
                coll, kind = True, info.get("collision_kind") or ""
            if td is not None:
                td.add(env)
                if steps % stride == 0 or steps == 1 or term or trunc:
                    lines = [f"{lab}", f"t={env.t:4.1f}s  act={'FLRB'[a]}" +
                             (f"  shift ON" if (env._shifted and sp['shift'] not in ('none', 'trap')) else "")]
                    if hasattr(ctrl, "s_motor"):
                        c = min(1, max(0, (abs(ctrl.s_motor) - ctrl.gate_lo) / (ctrl.gate_hi - ctrl.gate_lo)))
                        lines.append(f"gate closure c={c:.2f} s={ctrl.s_motor:+.2f}")
                    if term or trunc:
                        lines.append(outcome_of(info, coll, kind))
                    img = label(td(env), lines)
                    if chase:
                        ch = env.render(w=w, h=w, cam_dist=2.4, azimuth=135, elevation=-30)
                        img = np.concatenate([img, label(ch, ["chase camera", lines[-1] if (term or trunc) else ""])], axis=1)
                    frames.append(img)
            if term or trunc:
                break
        if e == ep:
            res = {"reached": int(info["reached"]), "collision": int(coll), "collision_kind": kind,
                   "fell": int(info.get("fell", False)), "steps": steps}
            td.close()
    env.close()
    del ctrl, env
    gc.collect()
    return frames, res


def save_gif(frames, path, dur=120, limit=390_000):
    for scale, colors in ((1.0, 64), (0.85, 48), (0.7, 40), (0.6, 32)):
        h, w = frames[0].shape[:2]
        ims = [Image.fromarray(f) for f in frames]
        if scale != 1.0:
            ims = [im.resize((int(w * scale), int(h * scale)), Image.LANCZOS) for im in ims]
        sample = ims[:: max(1, len(ims) // 10)] + [ims[-1]]
        mosaic = Image.fromarray(np.concatenate([np.asarray(s) for s in sample], axis=0))
        pal = mosaic.quantize(colors=colors, method=Image.FASTOCTREE)
        q = [im.quantize(palette=pal, dither=Image.NONE) for im in ims] + [None] * 0
        q += [q[-1]] * 6
        q[0].save(path, save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=True)
        if os.path.getsize(path) <= limit:
            break
    return os.path.getsize(path)


def strip(frames, path, k=6):
    idx = sorted(set([0] + [int(i) for i in np.linspace(0, len(frames) - 1, k)][1:]))
    if len(frames) > 3:
        idx = sorted(set(idx + [len(frames) - 3, len(frames) - 2]))
    ims = [frames[i] for i in idx]
    Image.fromarray(np.concatenate(ims, axis=0)).save(path)


def compose(per_arm):
    n = max(len(f) for f in per_arm)
    rows = []
    for i in range(n):
        rows.append(np.concatenate([f[min(i, len(f) - 1)] for f in per_arm], axis=1))
    return rows


def run_case(name):
    exp, csvs, arms, net, seed, sp, ep, chase = CASES[name]
    od = OUT / exp; od.mkdir(parents=True, exist_ok=True)
    rows = {a[0]: logged(csvs, a[0], net, seed, ep, sp) for a in arms}
    maxsteps = max(int(r["steps"]) for r in rows.values() if r)
    stride = max(2, math.ceil(maxsteps / 90))
    per, checks = [], {}
    for arm in arms:
        fr, res = replay(arm, net, seed, sp, ep, stride, chase)
        lg = rows[arm[0]]
        want = None if lg is None else {k: (lg[k] if k == "collision_kind" else int(lg[k]))
                                          for k in ("reached", "collision", "collision_kind", "fell", "steps")}
        checks[arm[0]] = {"replayed": res, "logged": want, "match": res == want}
        print(name, arm[0], res, "MATCH" if res == want else f"MISMATCH logged={want}", flush=True)
        per.append(fr)
    frames = compose(per)
    size = save_gif(frames, od / f"{name}.gif")
    strip(frames, od / f"{name}_strip.png")
    print(f"  -> {od / (name + '.gif')} {size / 1e3:.0f} KB, {len(frames)} frames", flush=True)
    rc = OUT / "replay_check.json"
    allc = json.loads(rc.read_text()) if rc.exists() else {}
    allc[f"{exp}/{name}"] = checks
    rc.write_text(json.dumps(allc, indent=1))


if __name__ == "__main__":
    for c in (sys.argv[1:] or list(CASES)):
        run_case(c)
