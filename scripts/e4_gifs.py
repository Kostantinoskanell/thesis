"""E4 GIFs: 6-arm side-by-side replays of the same world-shift episode (Frozen / ThreshAdapt / D30 gated /
D34 integral / Frozen+escape / DR-frozen), top-down arena with robot trails (arm colour) and mover trails
(last 2 s, orange; the pursuer red), so faster movers / chasing / crowding are visible in single frames.
Episodes are picked by the pre-registered rules A and B (preregistration.json "gifs"). Each replay re-runs
the unit's episodes 0..ep-1 with plastic state carried (scripts/e4_runner.run_task, unchanged loop) and
renders episode ep; the replayed row is compared with the logged CSV row (gifs/replay_check.json).

  MUJOCO_GL=egl .venv/bin/python scripts/e4_gifs.py pick
  MUJOCO_GL=egl .venv/bin/python scripts/e4_gifs.py render [name ...]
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

import e4_runner as R  # noqa: E402
from au_gifs import TopDown, label, save_gif  # noqa: E402

OUT = R.OUT / "gifs"
ARMS = [R.F, R.TA, R.G, R.INT, R.ESC, R.DR]
SHORT = {R.F: "Frozen", R.TA: "ThreshAdapt", R.G: "D30 gated", R.INT: "D34 integral", R.ESC: "Frozen+escape",
         R.DR: "DR-frozen"}
RGBA = {R.F: [0.15, 0.45, 0.9, 1], R.TA: [0.96, 0.45, 0.19, 1], R.G: [0.0, 0.72, 0.58, 1],
        R.INT: [0.42, 0.30, 0.89, 1], R.ESC: [0.85, 0.2, 0.55, 1], R.DR: [0.35, 0.35, 0.35, 1]}
KEYS = ["reached", "collision", "collision_kind", "fell", "steps"]


class WorldTopDown(TopDown):
    """au_gifs.TopDown + mover trails (last 50 decisions = 2 s)."""

    def __init__(self, env, w, rgba):
        super().__init__(env, w, rgba)
        self.mtrail = []

    def add(self, env):
        super().add(env)
        self.mtrail.append([(env.data.mocap_pos[env._mocap[d["name"]]][:2].copy(), "pursue" in d)
                            for d in env._active_d])
        self.mtrail = self.mtrail[-50:]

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
        for snap in self.mtrail[::2]:
            for p, pur in snap:
                if sc.ngeom >= sc.maxgeom:
                    break
                col = np.array([0.85, 0.1, 0.1, 0.8] if pur else [1.0, 0.6, 0.1, 0.8], np.float32)
                mj.mjv_initGeom(sc.geoms[sc.ngeom], mj.mjtGeom.mjGEOM_SPHERE, np.array([0.06, 0, 0]),
                                np.array([p[0], p[1], 0.55]), np.eye(3).flatten(), col)
                sc.ngeom += 1
        return self.r.render()


def out5(r):
    if int(r["reached"]):
        return "success"
    if int(r["collision"]):
        return "static" if r["collision_kind"] == "static" else "moving"
    return "fall" if int(r["fell"]) else "timeout"


def load_rows(shift):
    p = R.OUT / "runs" / f"ev_{shift}" / f"episodes_ev_{shift}.csv"
    d = pd.read_csv(p, keep_default_na=False)
    return d[d.controller.isin(ARMS)]


def pick():
    ch = R.choice()["chosen"]
    picks = {}
    for sh in ["fast_movers", "pursuer", "crowd"]:
        d = load_rows(sh).set_index(["seed", "net", "ep", "controller"]).sort_index()
        found = {}
        for s in R.EVAL_SEEDS:
            for n in R.NETS:
                for e in range(R.EPS):
                    try:
                        rows = {a: d.loc[(s, n, e, a)] for a in ARMS}
                    except KeyError:
                        continue
                    o = {a: out5(r) for a, r in rows.items()}
                    if "A" not in found and any(v == "success" for v in o.values()) and \
                            any(v != "success" for v in o.values()):
                        found["A"] = (n, s, e, o)
                    if "B" not in found and all(v != "success" for v in o.values()) and o[R.F] == "moving" and \
                            (sh != "pursuer" or rows[R.F]["coll_src"] == "pursuer"):
                        found["B"] = (n, s, e, o)
                    if len(found) == 2:
                        break
                if len(found) == 2:
                    break
            if len(found) == 2:
                break
        for k, (n, s, e, o) in found.items():
            picks[f"{sh}_{k}_net{n}_seed{s}_ep{e}"] = {"shift": sh, "severity": ch[sh]["severity"], "rule": k,
                                                       "net": n, "seed": s, "ep": e, "outcomes": o}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "picks.json").write_text(json.dumps(picks, indent=1))
    print(json.dumps(picks, indent=1))


def render_one(name, pk, w=210, stride=5):
    arms = R.locked_arms()
    sp = R.spec_of(pk["shift"], pk["severity"])
    logged = load_rows(pk["shift"])
    panels, checks = [], []
    for a in ARMS:
        frames = []
        st = {"td": None, "k": 0}

        def on_step(env, ctrl, act, info, coll, kind, done, a=a, st=st, frames=frames):
            if st["td"] is None:
                st["td"] = WorldTopDown(env, w, RGBA[a])
            st["td"].add(env)
            st["k"] += 1
            k = st["k"]
            if k % stride == 0 or k == 1 or done:
                lines = [SHORT[a], f"t={env.t:4.1f}s act={'FLRB'[act]}" + ("  SHIFT ON" if env._shifted else ""),
                         f"movers {len(env._active_d)}"]
                if done:
                    lines.append("REACHED" if info["reached"] else (f"COLLISION ({kind})" if coll else
                                                                    ("FELL" if info["fell"] else "TIMEOUT")))
                frames.append(label(st["td"](env), lines))

        rows = R.run_task(a, pk["net"], pk["seed"], sp, pk["ep"] + 1, arms[a], None, render_ep=pk["ep"], on_step=on_step)
        st["td"].close()
        mine = rows[pk["ep"]]
        lg = logged[(logged.controller == a) & (logged.net == pk["net"]) & (logged.seed == pk["seed"]) &
                    (logged.ep == pk["ep"])]
        lg = lg.iloc[0].to_dict() if len(lg) else None
        ok = lg is not None and all(str(mine[k]) == str(lg[k]) for k in KEYS)
        checks.append({"gif": name, "arm": a, "replay": {k: mine[k] for k in KEYS},
                       "logged": {k: lg[k] for k in KEYS} if lg else None, "match": bool(ok)})
        print(name, a, {k: mine[k] for k in KEYS}, "match" if ok else "MISMATCH", flush=True)
        panels.append(frames)
        gc.collect()
    n = max(len(p) for p in panels)
    panels = [p + [p[-1]] * (n - len(p)) for p in panels]
    frames = [np.concatenate([np.concatenate(p[k:k + 1], axis=0) for p in panels], axis=1) for k in range(n)]
    # 2 x 3 grid per frame (narrower GIF)
    grid = []
    for k in range(n):
        row1 = np.concatenate([panels[i][k] for i in range(3)], axis=1)
        row2 = np.concatenate([panels[i][k] for i in range(3, 6)], axis=1)
        grid.append(np.concatenate([row1, row2], axis=0))
    size = save_gif(grid, OUT / f"{name}.gif", dur=100)
    # PNG strip: 6 key frames (rows) x 6 arms (columns)
    idx = sorted(set([0] + [int(i) for i in np.linspace(0, n - 1, 6)][1:]))
    Image.fromarray(np.concatenate([frames[i] for i in idx], axis=0)).save(OUT / f"{name}_strip.png")
    print(f"{name}.gif {size / 1e3:.0f} KB, {n} frames", flush=True)
    return checks


def sanity(shift, sev, net, seed, ep, exp="screen"):
    """Visual check of a shift itself: Frozen only, one screening episode (+ replay check vs screening row)."""
    arms = R.locked_arms()
    sp = R.spec_of(shift, sev)
    frames, st = [], {"td": None, "k": 0}

    def on_step(env, ctrl, act, info, coll, kind, done):
        if st["td"] is None:
            st["td"] = WorldTopDown(env, 300, RGBA[R.F])
        st["td"].add(env)
        st["k"] += 1
        if st["k"] % 25 == 0 or done:
            frames.append(label(st["td"](env), [f"{shift}={sev:g} Frozen", f"t={env.t:4.1f}s movers {len(env._active_d)}"
                                                + ("  SHIFT ON" if env._shifted else "")]))

    rows = R.run_task(R.F, net, seed, sp, ep + 1, arms[R.F], None, render_ep=ep, on_step=on_step)
    st["td"].close()
    d = pd.read_csv(R.OUT / "runs" / exp / f"episodes_{exp}.csv", keep_default_na=False)
    lg = d[(d["shift"] == shift) & (d.severity == sev) & (d.net == net) & (d.seed == seed) & (d.ep == ep)].iloc[0]
    ok = all(str(rows[ep][k]) == str(lg[k]) for k in KEYS)
    n = len(frames)
    idx = [int(i) for i in np.linspace(0, n - 1, min(n, 8))]
    tiles = [frames[i] for i in idx] + [np.full_like(frames[0], 255)] * ((4 - len(idx) % 4) % 4)
    rowsimg = [np.concatenate(tiles[i:i + 4], axis=1) for i in range(0, len(tiles), 4)]
    name = f"sanity_{shift}{sev:g}_net{net}_seed{seed}_ep{ep}"
    (OUT / "sanity").mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rowsimg, axis=0)).save(OUT / "sanity" / f"{name}_strip.png")
    print(name, {k: rows[ep][k] for k in KEYS}, "match" if ok else f"MISMATCH {dict(lg[KEYS])}", flush=True)
    return {"name": name, "replay": {k: rows[ep][k] for k in KEYS}, "logged": {k: str(lg[k]) for k in KEYS},
            "match": bool(ok)}


def main():
    if sys.argv[1] == "pick":
        return pick()
    if sys.argv[1] == "sanity":       # sanity <exp> <shift> <sev> <net> <seed> <ep>
        r = sanity(sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), sys.argv[2])
        cp = OUT / "sanity" / "replay_check.json"
        allc = json.loads(cp.read_text()) if cp.exists() else []
        cp.write_text(json.dumps([c for c in allc if c["name"] != r["name"]] + [r], indent=1))
        return
    picks = json.loads((OUT / "picks.json").read_text())
    names = sys.argv[2:] or list(picks)
    cp = OUT / "replay_check.json"
    allc = json.loads(cp.read_text()) if cp.exists() else []
    for nm in names:
        checks = render_one(nm, picks[nm])
        allc = [c for c in allc if c["gif"] != nm] + checks
        cp.write_text(json.dumps(allc, indent=1))


if __name__ == "__main__":
    main()
