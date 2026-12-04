"""M12f (archive/M12f_imitation_fidelity) step 0: the FIXED UNSEEN validation set of T1-labelled mover-world states.

Per episode: condition = none / fast_movers x5 / crowd +9 (E4 evaluation severities, onset 3 s), 1/3 each by episode
index; driver = beta-0.5 mixture per decision of Frozen SNN v2 (net = episode index mod 3) and T1, so the set holds
both student-like (near-collision) and teacher-like states; clean observations.
Per decision we store
  obs (37), the T1 label (a_teacher, the action T1 executes incl. its hysteresis) and its per-first-action costs q (4),
  a_retest / q_retest: a SECOND, independent T1 instance (MPCTeacher reset with a different seed: other random
      candidates, own warm start) planning on the same state -> T1's test-retest agreement = the label-noise ceiling,
  ttc_mover: constant-velocity time to contact (s) between the robot's bounding circle (env.ROBOT_RADIUS 0.45 m) and
      the nearest MOVING obstacle (relative motion from privileged positions / velocities; robot velocity = vx along the
      heading; inf if no approach within 10 s; 0 if already overlapping),
  t_to_impact: time (s) until the episode's terminal moving collision (inf if the episode does not end in one),
  a_exec, driver (0 = SNN, 1 = T1).
Env seeds: 7,900,000 + i (scanned fresh). Halves for selection / confirmation are by episode parity (pre-registered).
gc.collect() per episode; <= 4 workers.

  python scripts/m12f_valset.py --episodes 300 --workers 4
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data" / "m12f" / "valset.npz"
SEED0 = 7_900_000
CONDS = [("none", 0.0), ("fast_movers", 5.0), ("crowd", 9.0)]
BETA = 0.5


def ttc_mover(env):
    pos, yaw, goal, obst = env.privileged_state()
    s0 = env.bot.base_state()
    vr = s0["vx"] * np.array([np.cos(yaw), np.sin(yaw)])
    best = np.inf
    for o in obst:
        if o[3] * o[3] + o[4] * o[4] < 1e-12:
            continue
        p = np.array([o[0] - pos[0], o[1] - pos[1]])
        w = np.array([o[3], o[4]]) - vr
        R = o[2] + env.ROBOT_RADIUS
        c = p @ p - R * R
        if c <= 0:
            return 0.0
        a, b = w @ w, 2 * p @ w
        disc = b * b - 4 * a * c
        if a < 1e-12 or b >= 0 or disc < 0:
            continue
        t = (-b - np.sqrt(disc)) / (2 * a)
        if 0 <= t < best:
            best = t
    return float(best) if best <= 10.0 else np.inf


def run_episode(i):
    import torch
    torch.set_num_threads(1)
    from p2_shifts import make_env, make_env_cfg
    from nmc.controllers.mpc_teacher import MPCTeacher
    from nmc.controllers.snn_v2 import SNNv2Controller
    seed = SEED0 + i
    cond, sev = CONDS[i % 3]
    net = (i // 3) % 3
    rng = np.random.default_rng(seed)
    env = make_env(cond, make_env_cfg(cond, sev, 3.0))
    obs, _ = env.reset(seed=seed)
    t1, t1b = MPCTeacher(), MPCTeacher()
    t1.reset(seed)
    t1b.reset(seed + 10_000_000)
    snn = SNNv2Controller(ROOT / f"assets/snn_v2/snn_v2_seed{net}.pt", seed=seed)
    snn.reset_episode()
    R = {k: [] for k in ("obs", "q", "a_teacher", "q_retest", "a_retest", "ttc", "a_exec", "driver", "a_snn")}
    info, coll_kind = {}, ""
    while True:
        a, q = t1.plan(env)
        ab, qb = t1b.plan(env)
        a_s = snn.act(obs)
        drv = int(rng.random() < BETA)
        ax = a if drv else a_s
        R["obs"].append(np.asarray(obs, np.float32)); R["q"].append(q.astype(np.float32))
        R["a_teacher"].append(a); R["q_retest"].append(qb.astype(np.float32)); R["a_retest"].append(ab)
        R["ttc"].append(ttc_mover(env)); R["a_exec"].append(ax); R["driver"].append(drv); R["a_snn"].append(a_s)
        obs, r, term, trunc, info = env.step(ax)
        snn.observe(r, obs, term or trunc)
        if info.get("collision"):
            coll_kind = info.get("collision_kind") or ""
        if term or trunc:
            break
    n = len(R["a_teacher"])
    tti = np.full(n, np.inf, np.float32)
    if coll_kind == "dynamic":
        tti = ((n - np.arange(n)) * env.dt).astype(np.float32)
    env.close()
    out = {k: np.array(v) for k, v in R.items()}
    out.update(t_to_impact=tti, seed=seed, cond=cond, net=net, steps=n, reached=bool(info.get("reached")),
               ckind=coll_kind)
    del env, t1, t1b, snn
    gc.collect()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.workers > 4:
        raise SystemExit("at most 4 workers")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; refusing to overwrite")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_episode, i) for i in range(a.episodes)]
        for k, f in enumerate(as_completed(futs)):
            r = f.result(); res.append(r)
            print(f"[{k + 1}/{a.episodes}] seed {r['seed']} {r['cond']} net{r['net']} steps {r['steps']} reached "
                  f"{r['reached']} coll {r['ckind']}  {time.time() - t0:.0f}s", flush=True)
    res.sort(key=lambda r: r["seed"])
    cat = lambda k, dt=None: np.concatenate([r[k] for r in res]).astype(dt) if dt else np.concatenate([r[k] for r in res])
    ep = np.concatenate([np.full(r["steps"], j, np.int32) for j, r in enumerate(res)])
    tmp = OUT.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ep=ep, obs=cat("obs", np.float32), q=cat("q", np.float32),
                        a_teacher=cat("a_teacher", np.int8), q_retest=cat("q_retest", np.float32),
                        a_retest=cat("a_retest", np.int8), ttc=cat("ttc", np.float32),
                        t_to_impact=cat("t_to_impact", np.float32), a_exec=cat("a_exec", np.int8),
                        driver=cat("driver", np.int8), a_snn=cat("a_snn", np.int8),
                        seeds=np.array([r["seed"] for r in res]), conds=np.array([r["cond"] for r in res]),
                        nets=np.array([r["net"] for r in res]), reached=np.array([r["reached"] for r in res]),
                        ckind=np.array([r["ckind"] for r in res]), beta=BETA)
    tmp.rename(OUT)
    h = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(json.dumps({"out": str(OUT), "sha256": h, "episodes": len(res), "states": int(len(ep)),
                      "minutes": (time.time() - t0) / 60}), flush=True)


if __name__ == "__main__":
    main()
