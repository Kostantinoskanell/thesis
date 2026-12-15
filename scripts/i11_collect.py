"""I11: log LiDAR scans + world-forecast labels by rolling out Frozen SNN v2 (nets 0-2) in Go2NavEnv.

The episode loop is e4_runner.run_task's core (same env construction via p2_shifts, same controller via
e4_runner.build, same act / step / observe order); logging is read-only (observation, robot pose, mover
positions). After the terminal step the movers are advanced 50 more decisions with the env's own mover law
(robot frozen) so the 2 s world-forecast label exists for every logged decision (PLAN §2). Nothing else is run
after termination; the next episode resets the env.

Conditions = E4's hash-locked severities: none, fast_movers x5, pursuer 0.45 m/s, crowd +9 (onset 3 s).
Seeds (fresh, archive/I11_spiking_range_forecaster/seed_scan.json):
  train unit seeds 67000-67023, val 67040-67047, test 67100-67119; env seed = unit * 100 + ep, ep 0-9.

  PYTHONPATH=src python scripts/i11_collect.py --split train --workers 5
Output: data/i11/<split>/<cond>_net<n>_seed<s>.npz (resumable: existing files are skipped).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

SPLITS = {"train": list(range(67000, 67024)), "val": list(range(67040, 67048)),
          "test": list(range(67100, 67120)), "pilot": [67090]}
CONDS = {"none": 0.0, "fast_movers": 5.0, "pursuer": 0.45, "crowd": 9.0}
NETS = (0, 1, 2)
EPS = 10
EXT = 50          # decisions of mover extension after termination (= longest horizon)
MSLOTS = 16       # mover slots (none 3, crowd 12, pursuer 4)
OUT = ROOT / "data" / "i11"


def run_unit(split, cond, net, seed):
    import torch
    torch.set_num_threads(1)
    import e4_runner as E
    from p2_shifts import make_env_cfg, make_env
    from nmc.platform.go2_rl_walker import CTRL_DT
    from nmc.forecast.range_forecast import raycast, HORIZONS, N
    path = OUT / split / f"{cond}_net{net}_seed{seed}.npz"
    if path.exists():
        return str(path), 0, 0.0
    t0 = time.time()
    spec = E.spec_of(cond, CONDS[cond])
    cfg = make_env_cfg(spec["shift"], spec["severity"], spec["onset_s"], **spec["params"])
    env = make_env(spec["shift"], cfg)
    ctrl, brk, fam = E.build("Frozen SNNv2", {}, net, seed, env)
    keys = ["R", "v", "w", "act", "pose", "Y", "Ykind", "Yidx", "K0", "spawn", "ep", "t", "scan_err"]
    acc = {k: [] for k in keys}
    eps_info, statics_all, movers_all, max_err = [], [], [], 0.0
    for ep in range(EPS):
        es = seed * 100 + ep
        obs, _ = env.reset(seed=es)
        ctrl.reset_episode()
        statics = np.array([env.data.mocap_pos[env._mocap[n]][:2] for n in env._active_s], float)
        Robs, V, W, A, P, MOV = [], [], [], [], [], []

        def log(o):
            pos, yaw = env._robot_pose()
            Robs.append(np.asarray(o[:N], float) * 8.0)
            V.append(float(o[-2])); W.append(float(o[-1]))
            P.append([float(pos[0]), float(pos[1]), float(yaw)])
            m = np.full((MSLOTS, 2), np.nan)
            for i, d in enumerate(env._active_d[:MSLOTS]):
                m[i] = env.data.mocap_pos[env._mocap[d["name"]]][:2]
            MOV.append(m)
        info = {}
        while True:
            log(obs)
            a = ctrl.act(obs)
            A.append(int(a))
            nobs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, nobs, term or trunc)
            obs = nobs
            if term or trunc:
                break
        log(obs)
        A.append(-1)
        T = len(Robs)
        for _ in range(EXT):                          # movers only; robot frozen (labels, PLAN §2)
            for _k in range(env._ticks_per_step):
                env._advance_dynamic(CTRL_DT)
            m = np.full((MSLOTS, 2), np.nan)
            for i, d in enumerate(env._active_d[:MSLOTS]):
                m[i] = env.data.mocap_pos[env._mocap[d["name"]]][:2]
            MOV.append(m)
        MOV = np.array(MOV); P = np.array(P); Rm = np.array(Robs)
        nmov = (~np.isnan(MOV[:, :, 0])).sum(1)
        Y = np.zeros((T, len(HORIZONS), N), np.float32)
        Yk = np.zeros((T, len(HORIZONS), N), np.int8)
        Yi = np.zeros((T, len(HORIZONS), N), np.int16)
        K0 = np.zeros((T, N), np.int8)
        spawn = np.zeros((T, len(HORIZONS)), bool)
        serr = np.zeros(T, np.float32)       # |analytic - measured| of the current scan (stale-scan frames)
        sd = np.c_[statics, np.full(len(statics), 0.4), np.ones(len(statics))]
        for t in range(T):
            def discs(j):
                md = np.c_[MOV[j], np.full(MSLOTS, 0.4), np.full(MSLOTS, 2.0)]
                return np.r_[sd, md]
            r0, k0, _ = raycast(P[t, 0], P[t, 1], P[t, 2], discs(t))
            serr[t] = float(np.abs(r0 - Rm[t]).max())
            max_err = max(max_err, float(serr[t]))
            K0[t] = k0
            for hi, h in enumerate(HORIZONS):
                rr, kk, ii = raycast(P[t, 0], P[t, 1], P[t, 2], discs(t + h))
                Y[t, hi], Yk[t, hi] = rr, kk
                Yi[t, hi] = np.where(kk == 2, ii - len(statics), -1)
                spawn[t, hi] = nmov[t + h] > nmov[t]
        for k, vv in (("R", Rm.astype(np.float32)), ("v", np.array(V, np.float32)), ("w", np.array(W, np.float32)),
                      ("act", np.array(A, np.int8)), ("pose", P.astype(np.float32)), ("Y", Y), ("Ykind", Yk),
                      ("Yidx", Yi), ("K0", K0), ("spawn", spawn), ("ep", np.full(T, ep, np.int16)),
                      ("t", np.arange(T, dtype=np.int16)), ("scan_err", serr)):
            acc[k].append(vv)
        eps_info.append([ep, es, T, int(info.get("reached", 0)), int(info.get("collision", 0)),
                         {"dynamic": 2, "static": 1}.get(info.get("collision_kind") or "", 0),
                         int(info.get("fell", 0))])
        statics_all.append(np.c_[np.full(len(statics), ep), statics])
        movers_all.append(MOV.astype(np.float32))
        gc.collect()
    env.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {k: np.concatenate(v) for k, v in acc.items()}
    out["eps"] = np.array(eps_info, np.int64)        # ep, env_seed, T, reached, collision, kind, fell
    out["statics"] = np.concatenate(statics_all).astype(np.float32)
    mv = np.full((EPS, max(len(m) for m in movers_all), MSLOTS, 2), np.nan, np.float32)
    for i, m in enumerate(movers_all):
        mv[i, :len(m)] = m
    out["movers"] = mv
    out["label_check_max_err_m"] = np.array(max_err)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)
    return str(path), len(out["R"]), max_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    units = [(a.split, c, n, s) for s in SPLITS[a.split] for c in CONDS for n in NETS]
    t0 = time.time()
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(a.workers, 5)) as ex:
        futs = [ex.submit(run_unit, *u) for u in units]
        for f in concurrent.futures.as_completed(futs):
            p, nf, err = f.result()
            done += 1
            print(f"[{done}/{len(units)}] {Path(p).name} frames={nf} label_err={err:.2e} "
                  f"t={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
