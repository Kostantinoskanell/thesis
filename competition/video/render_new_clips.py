"""Render fresh, higher-res clips on the deterministic custom map, keeping only
episodes whose simulator verdict matches the intended label (so captions are
guaranteed, not guessed). Run from the repo root."""
import sys, os, json
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
from PIL import Image
from custom_map import apply_custom_map, make_custom_env
from m6_energy import build

OUT = os.path.join("competition", "video", "tmp", "new_clips")


def episode(name, seed):
    env = make_custom_env(shift_type="sensor", shift_time_s=0.5,
                          sensor_dropout_frac=0.20, sensor_dropout_start=8)
    obs, _ = env.reset(seed=seed)
    apply_custom_map(env)
    obs = env._observation()
    ctrl = build(name, seed)
    frames, step = [], 0
    while True:
        a = ctrl.act(obs)
        nobs, r, term, trunc, info = env.step(a)
        ctrl.observe(r, nobs, term or trunc)
        obs = nobs
        if step % 3 == 0:
            frames.append(env.render(w=960, h=540, cam_dist=7.5, azimuth=90, elevation=-55))
        step += 1
        if term or trunc:
            break
    env.close()
    verdict = ("REACHED" if info["reached"] else "FELL" if info["fell"]
               else f"COLLIDED_{info['collision_kind']}" if info["collision"] else "TIMEOUT")
    return verdict, frames


def keep(name, want, tag, seeds):
    for s in seeds:
        v, frames = episode(name, s)
        print(f"{name} seed={s}: {v} ({len(frames)} frames)", flush=True)
        if v.startswith(want):
            np.savez_compressed(os.path.join(OUT, f"{tag}.npz"), frames=np.stack(frames))
            return {"tag": tag, "controller": name, "seed": s, "verdict": v, "frames": len(frames)}
    return None


log = []
log.append(keep("Pure-STDP SNN", "COLLIDED", "purestdp_collision", range(9000, 9010)))
log.append(keep("Frozen SNN", "REACHED", "frozensnn_reached_hires", range(9000, 9010)))
json.dump(log, open(os.path.join(OUT, "log.json"), "w"), indent=1)
print(json.dumps(log, indent=1))
