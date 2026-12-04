"""AU audit: L-C / L-C2 failure GIFs (moving-obstacle collisions, spiking-walker fall), replayed with
lc_core.run_episode / lc2_core.run_episode2 (unchanged) and checked against the logged rows.
  MUJOCO_GL=egl .venv/bin/python scripts/au_gifs_lc.py
"""
import gc, json, math, os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from au_gifs import TopDown, label, save_gif, strip, compose, OUT

RGBA = {"a_kin": [0.15, 0.49, 0.88, 1], "b_teacher": [0.96, 0.45, 0.19, 1], "c_snn": [0.0, 0.72, 0.58, 1],
        "d_snn8": [0.69, 0.49, 0.0, 1], "e_lc2": [0.6, 0.2, 0.7, 1]}
# (experiment, name, [arms], net, seed, chase)
CASES = [("LC_full_stack", "lc_dyncoll_all_arms_net1_seed15057", ["a_kin", "b_teacher", "c_snn"], 1, 15057, False),
         ("LC_full_stack", "lc_snn_fall_net0_seed14101", ["b_teacher", "c_snn"], 0, 14101, True),
         ("LC2_closed_loop_dagger", "lc2_dyncoll_net0_seed86032", ["b_teacher", "e_lc2"], 0, 86032, True)]


def logged(exp, arm, seed):
    f = ROOT / "archive" / exp / "results" / "episodes.jsonl"
    for l in open(f):
        r = json.loads(l)
        if r["arm"] == arm and r["seed"] == seed:
            return r


def render(exp, arm, net, seed, stride, chase, w=250):
    st = {"fr": []}

    def cb(env, k):
        if "td" not in st:
            st["td"] = TopDown(env, w, RGBA[arm])
        st["td"].add(env)
        if k % stride == 0 or k == 1:
            img = label(st["td"](env), [arm, f"t={env.t:4.1f}s"])
            if chase:
                img = np.concatenate([img, label(env.render(w=w, h=w, cam_dist=2.4, azimuth=135, elevation=-30), ["chase camera"])], axis=1)
            st["fr"].append(img)
        st["env"] = env
    if exp == "LC_full_stack":
        from lc_core import run_episode
        row = run_episode(arm, net, seed, frame_cb=cb)
    else:
        from lc2_core import run_episode2
        row = run_episode2(arm, net, seed, frame_cb=cb)
    st["td"].close()
    out = "REACHED" if row["reached"] else (f"COLLISION ({row['kind']})" if row["collision"] else ("FELL" if row["fell"] else "TIMEOUT"))
    st["fr"][-1] = label(st["fr"][-1], [arm, f"t={row['t']:.2f}s", out])
    gc.collect()
    return st["fr"], row


def main():
    checks = {}
    for exp, name, arms, net, seed, chase in CASES:
        lg = {a: logged(exp, a, seed) for a in arms}
        stride = max(2, math.ceil(max(r["decisions"] for r in lg.values()) / 90))
        per = []
        for a in arms:
            fr, row = render(exp, a, net, seed, stride, chase)
            keys = ("reached", "collision", "kind", "fell", "timeout", "decisions")
            m = all(row[k] == lg[a][k] for k in keys)
            checks[f"{exp}/{name}/{a}"] = {"replayed": {k: row[k] for k in keys}, "logged": {k: lg[a][k] for k in keys}, "match": m}
            print(name, a, {k: row[k] for k in keys}, "MATCH" if m else "MISMATCH", flush=True)
            per.append(fr)
        od = OUT / exp; od.mkdir(parents=True, exist_ok=True)
        frames = compose(per)
        s = save_gif(frames, od / f"{name}.gif")
        strip(frames, od / f"{name}_strip.png")
        print("  ->", od / f"{name}.gif", f"{s/1e3:.0f} KB", flush=True)
    (OUT / "replay_check_lc.json").write_text(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
