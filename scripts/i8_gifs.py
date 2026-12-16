"""I8 GIFs (PLAN.md section 9): 4-panel top-down replays of one evaluation env episode:
  Frozen SNN v2 net 0 | privileged ref (MPC-exact; pursuer: MPC-T1) | MPC-obs | MPC-PA
Robot trail in the arm colour, true mover trails (orange; pursuer red). On the MPC-obs / MPC-PA panels the planner's
mover ESTIMATES are drawn as cyan discs (confirmed tracks) or grey discs (tentative, planned as standing) with a
velocity arrow (dots over the next 1 s). Every panel replay is compared with its logged row (gifs/replay_check.json).

  python scripts/i8_gifs.py pick ; python scripts/i8_gifs.py render [name ...]
"""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

if os.name == "nt":
    os.environ["MUJOCO_GL"] = "glfw"
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import i8_runner as I  # noqa: E402
I._install()
import av_runner as AV  # noqa: E402
from au_gifs import label, save_gif  # noqa: E402
from e4_gifs import WorldTopDown  # noqa: E402
from i8_analysis import REF, load, out5  # noqa: E402

OUT = I.OUT / "gifs"
SHORT = {I.F: "Frozen SNN v2 (net 0)", I.MX: "MPC privileged (pos+vel)", I.MT: "MPC privileged (T1, CV)",
         I.OBS: "MPC observable (scan tracker)", I.PA: "MPC perfect-association"}
RGBA = {I.F: [0.15, 0.45, 0.9, 1], I.MX: [0.0, 0.62, 0.3, 1], I.MT: [0.0, 0.62, 0.3, 1],
        I.OBS: [0.9, 0.35, 0.0, 1], I.PA: [0.6, 0.3, 0.75, 1]}
KEYS = ["reached", "collision", "collision_kind", "fell", "steps"]


class EstTopDown(WorldTopDown):
    """WorldTopDown + the planner's mover estimates (cyan = confirmed, grey = tentative) and velocity dots."""

    def __init__(self, env, w, rgba):
        super().__init__(env, w, rgba)
        self.est, self.conf = [], []

    def __call__(self, env):
        mj = self.mj
        self.r.update_scene(env.data, camera=self.cam, scene_option=self.opt)
        sc = self.r.scene

        def put(kind, size, pos, col):
            if sc.ngeom < sc.maxgeom:
                mj.mjv_initGeom(sc.geoms[sc.ngeom], kind, np.array(size, float), np.array(pos, float),
                                np.eye(3).flatten(), np.array(col, np.float32))
                sc.ngeom += 1
        for q in self.trail[::3][-450:]:
            put(mj.mjtGeom.mjGEOM_SPHERE, [0.05, 0, 0], [q[0], q[1], 0.03], self.rgba)
        for snap in self.mtrail[::2]:
            for p, pur in snap:
                put(mj.mjtGeom.mjGEOM_SPHERE, [0.06, 0, 0], [p[0], p[1], 0.55],
                    [0.85, 0.1, 0.1, 0.8] if pur else [1.0, 0.6, 0.1, 0.8])
        for e, c in zip(self.est, self.conf):
            col = [0.0, 0.85, 0.95, 0.55] if c else [0.5, 0.5, 0.5, 0.5]
            put(mj.mjtGeom.mjGEOM_CYLINDER, [0.4, 0.02, 0], [e[0], e[1], 0.6], col)
            for k in range(1, 6):
                put(mj.mjtGeom.mjGEOM_SPHERE, [0.05, 0, 0], [e[0] + e[3] * 0.2 * k, e[1] + e[4] * 0.2 * k, 0.62],
                    [0.0, 0.5, 0.9, 1.0])
        return self.r.render()


def rows_idx(exp="eval"):
    rows = load(exp)
    idx = {}
    for r in rows:
        if r["controller"] == I.F and int(r["net"]) != 0:
            continue
        idx[(r["controller"], r["cond"], int(r["seed"]), int(r["ep"]))] = r
    return idx


def pick():
    idx = rows_idx()
    picks = {}
    for c in I.CONDS:
        ref = REF[c]
        found = {}
        for s in I.EVAL_SEEDS:
            for e in range(I.EPS):
                try:
                    fz, rf, ob = idx[(I.F, c, s, e)], idx[(ref, c, s, e)], idx[(I.OBS, c, s, e)]
                    _ = idx[(I.PA, c, s, e)]
                except KeyError:
                    continue
                if "G1" not in found and out5(fz) == "moving" and out5(rf) == "success" \
                        and float(rf["min_mover_dist"]) < 1.2:
                    found["G1"] = (s, e)
                if "G2" not in found and out5(rf) == "success" and out5(ob) == "moving":
                    found["G2"] = (s, e)
                if len(found) == 2:
                    break
            if len(found) == 2:
                break
        for k, (s, e) in found.items():
            o = {a: out5(idx[(a, c, s, e)]) for a in (I.F, ref, I.OBS, I.PA)}
            picks[f"{c}_{k}_seed{s}_ep{e}"] = {"cond": c, "rule": k, "seed": int(s), "ep": int(e), "outcomes": o}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "picks.json").write_text(json.dumps(picks, indent=1))
    print(json.dumps(picks, indent=1))


def render_one(name, pk, w=240, stride=5):
    sp = AV.spec(pk["cond"])
    idx = rows_idx()
    arms = [I.F, REF[pk["cond"]], I.OBS, I.PA]
    panels, checks = [], []
    for a in arms:
        frames, st = [], {"td": None, "k": 0}

        def on_step(env, ctrl, act, info, coll, kind, done, reflex, a=a, st=st, frames=frames):
            if st["td"] is None:
                st["td"] = EstTopDown(env, w, RGBA[a])
            td = st["td"]
            td.add(env)
            if a in (I.OBS, I.PA):
                td.est = list(getattr(ctrl, "last_est", []))
                td.conf = [tr.confirmed for tr in ctrl.trk.tracks] if ctrl.trk is not None else []
            st["k"] += 1
            if st["k"] % stride == 0 or st["k"] == 1 or done:
                lines = [SHORT[a], f"t={env.t:4.1f}s act={'FLRB'[act]}" + ("  SHIFT" if env._shifted else "")]
                if a in (I.OBS, I.PA):
                    lines.append(f"tracks {len(td.est)} (conf {sum(td.conf)})")
                if done:
                    lines.append("REACHED" if info["reached"] else (f"COLLISION ({kind})" if coll else
                                                                    ("FELL" if info["fell"] else "TIMEOUT")))
                frames.append(label(td(env), lines))

        if a == I.F:
            rr = AV.run_task(I.F, 0, pk["seed"], sp, pk["ep"] + 1, None, render_ep=pk["ep"], on_step=on_step)
        else:
            rr = AV.run_task(a, -1, pk["seed"], sp, I.EPS, render_ep=pk["ep"], on_step=on_step, only_ep=pk["ep"])
        st["td"].close()
        mine = rr[-1]
        lg = idx.get((a, pk["cond"], pk["seed"], pk["ep"]))
        ok = lg is not None and all(str(mine[k]) == str(lg[k]) for k in KEYS)
        checks.append({"gif": name, "arm": a, "replay": {k: mine[k] for k in KEYS},
                       "logged": {k: lg[k] for k in KEYS} if lg else None, "match": bool(ok)})
        print(name, a, {k: mine[k] for k in KEYS}, "match" if ok else "MISMATCH", flush=True)
        panels.append(frames)
        gc.collect()
    n = max(len(p) for p in panels)
    panels = [p + [p[-1]] * (n - len(p)) for p in panels]
    frames = [np.concatenate([p[k] for p in panels], axis=1) for k in range(n)]
    size = save_gif(frames, OUT / f"{name}.gif", dur=100, limit=1_500_000)
    sel = sorted(set(int(i) for i in np.linspace(0, n - 1, 6)))
    Image.fromarray(np.concatenate([frames[i] for i in sel], axis=0)).save(OUT / f"{name}_strip.png")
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
