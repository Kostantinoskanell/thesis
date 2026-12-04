"""M12p GIFs: 4-panel side-by-side replays of one env episode: Frozen SNN v2 (net 0) | Motion SNN v2 (net 0) |
same-recipe control (net 0) | T1 teacher. Top-down arena (e4_gifs.WorldTopDown: robot trail in the arm colour, mover
trails over the last 2 s, orange; the pursuer red). Picks follow the pre-registered rules (preregistration.json
"gifs"): per condition, scanning net 0, seeds in order, episodes in order,
  G1 = Frozen ends in a moving collision (in the pursuer condition: with the pursuer) and Motion reaches the goal;
  G2 = Frozen and Motion both end in a moving collision.
Every replayed row is compared with its logged row (gifs/replay_check.json); 6-frame strips *_strip.png.

  MUJOCO_GL=egl .venv/bin/python scripts/m12p_gifs.py pick
  MUJOCO_GL=egl .venv/bin/python scripts/m12p_gifs.py render [name ...]
"""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

import av_runner as AV  # noqa: E402
import e4_runner as E4  # noqa: E402
import m12p_runner as R  # noqa: E402
from au_gifs import label, save_gif  # noqa: E402
from e4_gifs import WorldTopDown, out5  # noqa: E402

OUT = R.OUT / "gifs"
T1 = "T1"
ARMS = [R.F, R.MOT, R.CTL, T1]
SHORT = {R.F: "Frozen SNN v2", R.MOT: "Motion SNN v2 (trace)", R.CTL: "Same-recipe control", T1: "T1 teacher (MPC)"}
RGBA = {R.F: [0.15, 0.45, 0.9, 1], R.MOT: [0.85, 0.2, 0.55, 1], R.CTL: [0.6, 0.3, 0.75, 1], T1: [0.0, 0.62, 0.3, 1]}
KEYS = ["reached", "collision", "collision_kind", "fell", "steps"]


def t1_arm(cond):
    return "MPC-T1" if cond == "pursuer" else "MPC-exact"


def rows(cond):
    fr = pd.read_csv(E4.OUT / f"runs/ev_{cond}/episodes_ev_{cond}.csv", keep_default_na=False)
    fr = fr[(fr.controller == E4.F) & (fr.net == 0)]
    me = pd.read_csv(R.OUT / f"runs/ev_{cond}/episodes_ev_{cond}.csv", keep_default_na=False)
    me = me[me.net == 0]
    pv = pd.read_csv(AV.OUT / f"runs/pv_{cond}/episodes_pv_{cond}.csv", keep_default_na=False)
    pv = pv[pv.controller == t1_arm(cond)].copy()
    pv["controller"] = T1
    return pd.concat([fr, me, pv], ignore_index=True)


def pick():
    picks = {}
    n = int(R.choice()["n_eval_seeds"])
    for c in R.CONDS:
        d = rows(c)
        d["o"] = [out5(r) for _, r in d.iterrows()]
        idx = d.set_index(["controller", "seed", "ep"])
        found = {}
        for s in R.EVAL_SEEDS[:n]:
            for e in range(R.EPS):
                try:
                    fz, mo = idx.loc[(R.F, s, e)], idx.loc[(R.MOT, s, e)]
                except KeyError:
                    continue
                if fz["o"] != "moving" or (c == "pursuer" and fz["coll_src"] != "pursuer"):
                    continue
                if "G1" not in found and mo["o"] == "success":
                    found["G1"] = (s, e)
                if "G2" not in found and mo["o"] == "moving":
                    found["G2"] = (s, e)
                if len(found) == 2:
                    break
            if len(found) == 2:
                break
        for k, (s, e) in found.items():
            o = {a: idx.loc[(a, s, e)]["o"] for a in ARMS}
            picks[f"{c}_{k}_seed{s}_ep{e}"] = {"cond": c, "rule": k, "seed": int(s), "ep": int(e), "outcomes": o}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "picks.json").write_text(json.dumps(picks, indent=1))
    print(json.dumps(picks, indent=1))


def render_one(name, pk, w=240, stride=5):
    sp = R.spec(pk["cond"])
    logged = rows(pk["cond"])
    panels, checks = [], []
    for a in ARMS:
        frames, st = [], {"td": None, "k": 0}

        def on_step(env, ctrl, act, info, coll, kind, done, *_, a=a, st=st, frames=frames):
            if st["td"] is None:
                st["td"] = WorldTopDown(env, w, RGBA[a])
            st["td"].add(env)
            st["k"] += 1
            if st["k"] % stride == 0 or st["k"] == 1 or done:
                lines = [SHORT[a], f"t={env.t:4.1f}s act={'FLRB'[act]}" + ("  SHIFT" if env._shifted else "")]
                if done:
                    lines.append("REACHED" if info["reached"] else (f"COLLISION ({kind})" if coll else
                                                                    ("FELL" if info["fell"] else "TIMEOUT")))
                frames.append(label(st["td"](env), lines))

        if a == T1:
            rr = AV.run_task(t1_arm(pk["cond"]), -1, pk["seed"], sp, R.EPS, render_ep=pk["ep"], on_step=on_step,
                             only_ep=pk["ep"])
        else:
            rr = E4.run_task(a, 0, pk["seed"], sp, pk["ep"] + 1, R.ARMS[a], None, render_ep=pk["ep"], on_step=on_step)
        st["td"].close()
        mine = rr[-1]
        lg = logged[(logged.controller == a) & (logged.seed == pk["seed"]) & (logged.ep == pk["ep"])]
        lg = lg.iloc[0].to_dict() if len(lg) else None
        ok = lg is not None and all(str(mine[k]) == str(lg[k]) for k in KEYS)
        checks.append({"gif": name, "arm": a, "replay": {k: mine[k] for k in KEYS},
                       "logged": {k: lg[k] for k in KEYS} if lg else None, "match": bool(ok)})
        print(name, a, {k: mine[k] for k in KEYS}, "match" if ok else "MISMATCH", flush=True)
        panels.append(frames)
        gc.collect()
    n = max(len(p) for p in panels)
    panels = [p + [p[-1]] * (n - len(p)) for p in panels]
    frames = [np.concatenate([p[k] for p in panels], axis=1) for k in range(n)]
    size = save_gif(frames, OUT / f"{name}.gif", dur=100, limit=1_200_000)
    idx = sorted(set([int(i) for i in np.linspace(0, n - 1, 6)]))
    Image.fromarray(np.concatenate([frames[i] for i in idx], axis=0)).save(OUT / f"{name}_strip.png")
    print(f"{name}.gif {size / 1e3:.0f} KB, {n} frames", flush=True)
    return checks


def main():
    if sys.argv[1] == "pick":
        return pick()
    picks = json.loads((OUT / "picks.json").read_text())
    names = sys.argv[2:] or list(picks)
    chk_p = OUT / "replay_check.json"
    allc = json.loads(chk_p.read_text()) if chk_p.exists() else []
    for nm in names:
        allc = [c for c in allc if c["gif"] != nm] + render_one(nm, picks[nm])
        chk_p.write_text(json.dumps(allc, indent=1))
    print("replay checks:", sum(c["match"] for c in allc), "/", len(allc))


if __name__ == "__main__":
    main()
