"""RTMA side-by-side GIF and key-frame strip renderer with exact replay verification.

Renders multi-arm comparisons on identical (cond, net, seed, ep) episodes with live overlays
showing action, shift status, online physical shift estimate e_hat = [b, k, phi], ||z_t||,
and outcome. Saves compressed GIF (<400 KB), full-res 6-frame strip PNG, and replay_check.json.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from au_gifs import TopDown, label, outcome_of, save_gif, strip
from rtma_eval import build_arm_ctrl, build_eval_env

COLS = [
    [0.15, 0.45, 0.90, 1.0],
    [0.90, 0.30, 0.10, 1.0],
    [0.00, 0.65, 0.35, 1.0],
    [0.60, 0.20, 0.75, 1.0],
    [0.85, 0.55, 0.00, 1.0],
    [0.10, 0.10, 0.10, 1.0],
]


def find_logged(csv_path: Path, arm: str, cond: str, net: int, seed: int, ep: int):
    if not csv_path.exists():
        return None
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if (r["arm"] == arm and r["cond"] == cond and int(r["net"]) == net
                    and int(r["seed"]) == seed and int(r["ep"]) == ep):
                return r
    return None


def replay_panel(arm_name: str, arm_spec: dict, cond: str, net: int, seed: int, ep: int,
                 col, stride: int, w: int = 200):
    env, oracle_fn = build_eval_env(cond)
    ctrl = build_arm_ctrl(arm_spec, net, seed, oracle_fn)
    frames, res = [], None
    for e in range(ep + 1):
        obs, _ = env.reset(seed=seed * 100 + e)
        ctrl.reset_episode()
        td = TopDown(env, w, col) if e == ep else None
        steps, coll, ckind = 0, False, ""
        while True:
            act = ctrl.act(obs)
            obs, r, term, trunc, info = env.step(act)
            ctrl.observe(r, obs, term or trunc)
            steps += 1
            if info.get("collision"):
                coll, ckind = True, info.get("collision_kind") or ""
            if td is not None:
                td.add(env)
                if steps % stride == 0 or steps == 1 or term or trunc:
                    tag = " SHIFT" if env._shifted else ""
                    if cond == "steer_flip" and env.t >= 12.0:
                        tag = " FLIP!"
                    lines = [arm_name, f"t={env.t:4.1f}s {'FLRB'[act]}{tag}"]
                    if hasattr(ctrl, "last_e_hat"):
                        eh = ctrl.last_e_hat
                        zn = float(np.linalg.norm(ctrl.last_z))
                        lines.append(f"e=[{eh[0]:+.1f},{eh[1]:+.1f},{eh[2]:+.1f}] |z|={zn:.1f}")
                    if term or trunc:
                        lines.append(outcome_of(info, coll, ckind))
                    frames.append(label(td(env), lines))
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
    return frames, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms-json", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--cond", required=True)
    ap.add_argument("--net", type=int, default=0)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ep", type=int, default=0)
    ap.add_argument("--arms", required=True, help="comma-separated arm names")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    arms_all = json.loads(Path(args.arms_json).read_text())
    want = [a.strip() for a in args.arms.split(",")]
    csv_path = ROOT / args.csv if not Path(args.csv).is_absolute() else Path(args.csv)
    out_dir = ROOT / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logged_rows = {a: find_logged(csv_path, a, args.cond, args.net, args.seed, args.ep) for a in want}
    max_steps = max([int(r["steps"]) for r in logged_rows.values() if r] or [400])
    stride = max(3, int(np.ceil(max_steps / 70)))

    panels, checks = [], []
    for i, a in enumerate(want):
        fr, res = replay_panel(a, arms_all[a], args.cond, args.net, args.seed, args.ep, COLS[i % len(COLS)], stride)
        lg = logged_rows[a]
        ok = lg is not None and all(str(res[q]) == str(lg[q]) for q in res)
        checks.append({"gif": args.name, "cond": args.cond, "arm": a, "replay": res,
                       "logged": {q: lg[q] for q in res} if lg else None, "match": ok})
        panels.append(fr)
        print(f"  {a:16s} {res} {'MATCH' if ok else 'MISMATCH'}", flush=True)

    n = max(len(p) for p in panels)
    panels = [p + [p[-1]] * (n - len(p)) for p in panels]
    frames = [np.concatenate([p[j] for p in panels], axis=1) for j in range(n)]
    gif_path = out_dir / f"{args.name}.gif"
    strip_path = out_dir / f"{args.name}_strip.png"
    size = save_gif(frames, gif_path, dur=110)
    strip(frames, strip_path, k=6)
    print(f"Saved {gif_path.name} ({size/1e3:.0f} KB, {n} frames) + {strip_path.name}", flush=True)

    cp = out_dir / "replay_check.json"
    allc = json.loads(cp.read_text()) if cp.exists() else []
    allc = [c for c in allc if c["gif"] != args.name] + checks
    cp.write_text(json.dumps(allc, indent=2))


if __name__ == "__main__":
    main()
