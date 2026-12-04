"""E2b GIFs: 4-arm side-by-side replays (Frozen / ThreshAdapt / D30 gated / D34 integral) of the same
body-shift episode, top-down arena with trails (row 1) + chase camera (row 2). Episodes are picked by
the pre-registered rules A and B (preregistration.json "gifs"). Each replay re-runs the unit's episodes
0..ep-1 with plastic state carried (scripts/e2b_runner.run_task, unchanged loop) and renders episode ep;
the replayed row is compared with the logged CSV row (gifs/replay_check.json).

  MUJOCO_GL=egl .venv/bin/python scripts/e2b_gifs.py pick          # -> gifs/picks.json
  MUJOCO_GL=egl .venv/bin/python scripts/e2b_gifs.py render [name ...]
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
import numpy as np
import pandas as pd

import e2b_runner as R
from au_gifs import TopDown, label, save_gif, strip

OUT = R.OUT / "gifs"
ARMS4 = [R.F, R.TA, R.G, R.INT]
SHORT = {R.F: "Frozen", R.TA: "ThreshAdapt", R.G: "D30 gated", R.INT: "D34 integral"}
RGBA = {R.F: [0.15, 0.45, 0.9, 1], R.TA: [0.96, 0.45, 0.19, 1], R.G: [0.0, 0.72, 0.58, 1],
        R.INT: [0.42, 0.30, 0.89, 1]}
SEV = {"actuator_asym": 0.6, "torque_loss": 0.57, "payload": 9.0, "terrain": 0.2}
ORDER_SEEDS = list(range(9200, 9220)) + list(range(9700, 9720))


def out5(r, collapse=False):
    if r["reached"]:
        return "success"
    if collapse and r["t_collapse"] >= 0:
        return "fall"
    if r["collision"]:
        return "static" if r["collision_kind"] == "static" else "moving"
    return "fall" if r["fell"] else "timeout"


def pick():
    picks = {}
    for s in SEV:
        d = pd.read_csv(R.OUT / "runs" / s / f"episodes_{s}.csv", keep_default_na=False)
        d = d[d.controller.isin(ARMS4)]
        d["o"] = [out5(r) for r in d.to_dict("records")]
        d["oc"] = [out5(r, True) for r in d.to_dict("records")]
        idx = d.set_index(["seed", "net", "ep", "controller"])
        a_pick = b_pick = b_fallback = None
        for seed in ORDER_SEEDS:
            for net in (0, 1, 2):
                for ep in range(30):
                    try:
                        rows = [idx.loc[(seed, net, ep, a)] for a in ARMS4]
                    except KeyError:
                        continue
                    o = [r["o"] for r in rows]
                    if a_pick is None and "success" in o and any(x != "success" for x in o):
                        a_pick = (net, seed, ep, o)
                    if b_pick is None and rows[0]["oc"] == "fall" and rows[0]["o"] != "fall" and not rows[0]["reached"]:
                        b_pick = (net, seed, ep, o)
                    if b_fallback is None and rows[0]["o"] == "fall":
                        b_fallback = (net, seed, ep, o)
        picks[f"{s}_A"] = {"shift": s, "rule": "A", "pick": a_pick}
        picks[f"{s}_B"] = {"shift": s, "rule": "B" if b_pick else "B-fallback (first Frozen fall)",
                           "pick": b_pick or b_fallback}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "picks.json").write_text(json.dumps(picks, indent=1, default=int))
    print(json.dumps(picks, indent=1, default=int))


def render_arm(arm, params, net, seed, spec, ep, stride, w):
    frames, trace = [], []
    td = {"obj": None}

    def hook(env, ctrl, a, info, coll, kind, done, ht):
        if td["obj"] is None:
            td["obj"] = TopDown(env, w, RGBA[arm])
        td["obj"].add(env)
        h = float(env.bot.data.qpos[2])
        trace.append({"t": round(env.t, 2), "h": round(h, 3), "a": int(a), "x": round(float(env.data.qpos[0]), 2),
                      "y": round(float(env.data.qpos[1]), 2)})
        if ht.k % stride == 0 or ht.k == 1 or done:
            lines = [SHORT[arm], f"t={env.t:4.1f}s act={'FLRB'[a]} h={h:.2f}m" + ("  SHIFT" if env._shifted else "")]
            if hasattr(ctrl, "s_motor"):
                c = min(1, max(0, (abs(ctrl.s_motor) - ctrl.gate_lo) / (ctrl.gate_hi - ctrl.gate_lo)))
                lines.append(f"gate c={c:.2f} s={ctrl.s_motor:+.2f}")
            else:
                lines.append("")
            if done:
                lines.append("REACHED" if info.get("reached") else f"COLLISION ({kind})" if coll
                             else "FELL" if info.get("fell") else "TIMEOUT")
            else:
                lines.append("")
            top = label(td["obj"](env), lines)
            ch = env.render(w=w, h=w, cam_dist=2.2, azimuth=135, elevation=-25)
            frames.append(np.concatenate([top, label(ch, ["chase camera"])], axis=0))

    rows = R.run_task(arm, net, seed, spec, ep + 1, params, None, render_ep=ep, on_step=hook)
    if td["obj"] is not None:
        td["obj"].close()
    gc.collect()
    return frames, rows[-1], trace


def render(names):
    picks = json.loads((OUT / "picks.json").read_text())
    arms = R.locked_arms()
    chk = json.loads((OUT / "replay_check.json").read_text()) if (OUT / "replay_check.json").exists() else {}
    for name in names or list(picks):
        p = picks[name]
        if not p["pick"]:
            print(name, "no episode matches the rule")
            continue
        net, seed, ep, _ = p["pick"]
        s = p["shift"]
        spec = R.spec_of(s, SEV[s])
        log = pd.read_csv(R.OUT / "runs" / s / f"episodes_{s}.csv", keep_default_na=False)
        cols, res, traces = [], {}, {}
        for arm in ARMS4:
            fr, row, tr = render_arm(arm, arms[arm], net, seed, spec, ep, 5, 210)
            lg = log[(log.controller == arm) & (log.net == net) & (log.seed == seed) & (log.ep == ep)].iloc[0]
            same = all(str(row[k]) == str(lg[k]) for k in ["reached", "collision", "collision_kind", "fell", "steps"])
            res[arm] = {"replay": {k: row[k] for k in ["reached", "collision", "collision_kind", "fell", "steps",
                                                        "t_collapse", "h_min"]},
                        "logged_out": out5(lg), "logged_out_collapse": out5(lg, True), "match": bool(same)}
            cols.append(fr)
            traces[arm] = tr
            print(name, arm, "match" if same else "MISMATCH", res[arm]["replay"], flush=True)
        n = max(len(c) for c in cols)
        cols = [c + [c[-1]] * (n - len(c)) for c in cols]
        frames = [np.concatenate([c[i] for c in cols], axis=1) for i in range(n)]
        gname = f"{name}_net{net}_seed{seed}_ep{ep}"
        size = save_gif(frames, OUT / f"{gname}.gif", dur=110)
        strip(frames, OUT / f"{gname}_strip.png", k=7)
        chk[gname] = {"rule": p["rule"], "arms": res, "gif_bytes": size}
        (OUT / f"{gname}_trace.json").write_text(json.dumps(traces))
        (OUT / "replay_check.json").write_text(json.dumps(chk, indent=1, default=float))
        print(gname, size, "bytes", flush=True)
        del frames, cols
        gc.collect()


if __name__ == "__main__":
    if sys.argv[1] == "pick":
        pick()
    else:
        render(sys.argv[2:])
