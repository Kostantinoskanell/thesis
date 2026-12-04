"""M12g: consistent T1 labels for the FIXED validation set (data/m12f/valset.npz, sha 24089027...), by exact replay of
scripts/m12f_valset.run_episode (same seed, condition, Frozen net, beta-0.5 driver coin, both original T1 instances).
Adds three ConsistentMPCTeacher re-plans per decision (seed, seed + 10,000,019, seed + 20,000,038; state committed to
the EXECUTED action). The primary M12g metric stays M12f's (stored a_teacher); these labels give a SECONDARY metric.
Verifies obs, a_teacher, a_retest and the driver bit for bit. Output data/m12g/valset_cons.npz.

  python scripts/m12g_valset_relabel.py --workers 4
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
VAL = ROOT / "data/m12f/valset.npz"
OUT = ROOT / "data/m12g/valset_cons.npz"
K, SEED_STEP = 3, 10_000_019


def replay(i, obs_ref, a_ref, ab_ref, drv_ref):
    import torch
    torch.set_num_threads(1)
    import m12f_valset as V
    from p2_shifts import make_env, make_env_cfg
    from nmc.controllers.mpc_teacher import MPCTeacher
    from nmc.controllers.mpc_teacher_consistent import ConsistentMPCTeacher
    from nmc.controllers.snn_v2 import SNNv2Controller
    seed = V.SEED0 + i
    cond, sev = V.CONDS[i % 3]
    net = (i // 3) % 3
    rng = np.random.default_rng(seed)
    env = make_env(cond, make_env_cfg(cond, sev, 3.0))
    obs, _ = env.reset(seed=seed)
    t1, t1b = MPCTeacher(), MPCTeacher()
    t1.reset(seed); t1b.reset(seed + 10_000_000)
    cons = [ConsistentMPCTeacher() for _ in range(K)]
    for j, t in enumerate(cons):
        t.reset(seed + j * SEED_STEP)
    snn = SNNv2Controller(ROOT / f"assets/snn_v2/snn_v2_seed{net}.pt", seed=seed)
    snn.reset_episode()
    n = len(a_ref)
    a_c, q_c = np.zeros((n, K), np.int8), np.zeros((n, K, 4), np.float32)
    ok = True
    for s in range(n):
        ok &= bool(np.array_equal(np.asarray(obs, np.float32), obs_ref[s]))
        a, q = t1.plan(env)
        ab, qb = t1b.plan(env)
        for j, t in enumerate(cons):
            a_c[s, j], q_c[s, j] = t.plan(env)
        a_s = snn.act(obs)
        drv = int(rng.random() < V.BETA)
        ok &= (a == a_ref[s]) and (ab == ab_ref[s]) and (drv == drv_ref[s])
        ax = a if drv else a_s
        obs, r, term, trunc, info = env.step(ax)
        snn.observe(r, obs, term or trunc)
        for t in cons:
            t.commit(ax)
        if term or trunc:
            ok &= (s == n - 1)
            break
    env.close()
    del env, t1, t1b, cons, snn
    gc.collect()
    return i, a_c, q_c, bool(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.workers > 4:
        raise SystemExit("at most 4 workers")
    if OUT.exists():
        raise SystemExit("exists")
    z = np.load(VAL)
    n_ep = len(z["seeds"])
    res, t0 = {}, time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = []
        for i in range(n_ep):
            m = z["ep"] == i
            futs.append(ex.submit(replay, i, z["obs"][m], z["a_teacher"][m], z["a_retest"][m], z["driver"][m]))
        for k, f in enumerate(as_completed(futs)):
            i, ac, qc, ok = f.result()
            res[i] = (ac, qc, ok)
            if (k + 1) % 25 == 0:
                print(f"[{k + 1}/{n_ep}] {time.time() - t0:.0f}s", flush=True)
    ok = np.array([res[i][2] for i in range(n_ep)])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, a_cons=np.concatenate([res[i][0] for i in range(n_ep)]),
                        q_cons=np.concatenate([res[i][1] for i in range(n_ep)]), replay_ok=ok)
    print(json.dumps({"episodes": n_ep, "replay_ok": int(ok.sum()), "minutes": (time.time() - t0) / 60}), flush=True)


if __name__ == "__main__":
    main()
