"""M12g: relabel M12p's student-driven DAgger rounds with CONSISTENT T1 re-plans, by deterministic replay.

For every episode of data/m12p/round<rid>.npz (beta 0, student-driven) the episode is replayed exactly as
scripts/m12p_collect.run_episode generated it (same env seed, same sampled world condition, same student checkpoint;
the trajectory depends only on env + student because beta = 0). At every decision we run
  orig   MPCTeacher reset(seed)            -- the M12p labeller itself; must reproduce the stored a_teacher and q
  cons0  ConsistentMPCTeacher reset(seed)  -- same random candidates as orig; state follows the executed action
  cons1, cons2  ConsistentMPCTeacher reset(seed + k * 10,000,019)   -- other random candidates
and verify that the replayed observations equal the stored ones bit for bit.
Outputs
  data/m12g/relabel_round<rid>.npz   per decision: a_orig, q_orig, a_cons[3], q_cons[3], ok flags (step 0 analysis)
  data/m12p/round<rid+2000>.npz      label variant (a): stored obs, q = q_cons0, a_teacher = a_cons0
  data/m12p/round<rid+3000>.npz      label variant (b): q = mean of q_cons0..2, a_teacher = argmin of that mean
(both variant files keep every other key of the original round, incl. beta 0 and no_resample, so t2_data.build reads
them unchanged). gc.collect() per episode; <= 4 workers.

  python scripts/m12g_relabel.py --rids 1211,1241 --workers 4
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

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
D12P = ROOT / "data/m12p"
DOUT = ROOT / "data/m12g"
K = 3
SEED_STEP = 10_000_019


def replay(rid, k, seed, student, obs_ref, a_ref, q_ref):
    import torch
    torch.set_num_threads(1)
    import m12p_collect as C
    from p2_shifts import make_env, make_env_cfg
    from nmc.controllers.mpc_teacher import MPCTeacher
    from nmc.controllers.mpc_teacher_consistent import ConsistentMPCTeacher
    rng = np.random.default_rng(seed)
    c = C.sample_condition(rng)
    env = make_env(c["kind"], make_env_cfg(c["kind"], c["sev"], c["onset_s"]))
    obs, _ = env.reset(seed=seed)
    orig = MPCTeacher(); orig.reset(seed)
    cons = [ConsistentMPCTeacher() for _ in range(K)]
    for j, t in enumerate(cons):
        t.reset(seed + j * SEED_STEP)
    st = C.build_student(student, seed)
    st.reset_episode()
    n = len(a_ref)
    out = {"a_orig": np.zeros(n, np.int8), "q_orig": np.zeros((n, 4), np.float32),
           "a_cons": np.zeros((n, K), np.int8), "q_cons": np.zeros((n, K, 4), np.float32),
           "a_exec": np.zeros(n, np.int8)}
    obs_ok = True
    for i in range(n):
        obs_ok &= bool(np.array_equal(np.asarray(obs, np.float32), obs_ref[i]))
        a, q = orig.plan(env)
        out["a_orig"][i], out["q_orig"][i] = a, q
        for j, t in enumerate(cons):
            aj, qj = t.plan(env)
            out["a_cons"][i, j], out["q_cons"][i, j] = aj, qj
        a_s = st.act(obs)
        rng.random()                                  # m12p_collect draws the beta coin every step
        out["a_exec"][i] = a_s
        obs, r, term, trunc, info = env.step(a_s)
        st.observe(r, obs, term or trunc)
        for t in cons:
            t.commit(a_s)
        if term or trunc:
            obs_ok &= (i == n - 1)
            break
    env.close()
    out["ok_obs"] = obs_ok
    out["ok_label"] = bool(np.array_equal(out["a_orig"], a_ref)) and bool(np.array_equal(out["q_orig"], q_ref))
    del env, orig, cons, st
    gc.collect()
    return rid, k, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rids", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.workers > 4:
        raise SystemExit("at most 4 workers")
    DOUT.mkdir(parents=True, exist_ok=True)
    rids = [int(r) for r in a.rids.split(",")]
    todo, data = [], {}
    for rid in rids:
        if (DOUT / f"relabel_round{rid}.npz").exists():
            print(f"round {rid} already relabelled; skip", flush=True)
            continue
        d = np.load(D12P / f"round{rid}.npz", allow_pickle=True)
        assert float(d["beta"]) == 0.0 and str(d["student"])
        data[rid] = {k: d[k] for k in d.files}
        for k, s in enumerate(d["seeds"]):
            m = d["ep"] == k
            todo.append((rid, k, int(s), str(d["student"]), d["obs"][m], d["a_teacher"][m], d["q"][m]))
    res = {rid: {} for rid in data}
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(replay, *t) for t in todo]
        for i, f in enumerate(as_completed(futs)):
            rid, k, out = f.result()
            res[rid][k] = out
            if (i + 1) % 20 == 0:
                print(f"[{i + 1}/{len(todo)}] {time.time() - t0:.0f}s", flush=True)
    for rid, d in data.items():
        eps = [res[rid][k] for k in range(len(d["seeds"]))]
        cat = lambda key: np.concatenate([e[key] for e in eps])
        rel = {k: cat(k) for k in ("a_orig", "q_orig", "a_cons", "q_cons", "a_exec")}
        ok_obs = np.array([e["ok_obs"] for e in eps]); ok_lab = np.array([e["ok_label"] for e in eps])
        np.savez_compressed(DOUT / f"relabel_round{rid}.npz", ok_obs=ok_obs, ok_label=ok_lab, ep=d["ep"], **rel)
        if not (ok_obs.all() and ok_lab.all()):
            print(f"round {rid}: REPLAY MISMATCH obs {ok_obs.sum()}/{len(ok_obs)} label {ok_lab.sum()}/{len(ok_lab)}; "
                  f"variants NOT written", flush=True)
            continue
        qm = rel["q_cons"].mean(1)
        for off, q, at in ((2000, rel["q_cons"][:, 0], rel["a_cons"][:, 0]), (3000, qm, qm.argmin(1))):
            dd = dict(d)
            dd.update(q=q.astype(np.float32), a_teacher=at.astype(np.int8), label_variant=off, source_round=rid)
            np.savez_compressed(D12P / f"round{rid + off}.npz", **dd)
        dis = {"orig_vs_cons0": float((rel["a_orig"] != rel["a_cons"][:, 0]).mean()),
               "cons0_vs_cons1": float((rel["a_cons"][:, 0] != rel["a_cons"][:, 1]).mean()),
               "orig_vs_avg": float((rel["a_orig"] != qm.argmin(1)).mean())}
        print(json.dumps({"rid": rid, "episodes": len(eps), "steps": int(len(rel["a_orig"])), "replay_obs_ok":
                          int(ok_obs.sum()), "replay_label_ok": int(ok_lab.sum()), **dis,
                          "minutes": (time.time() - t0) / 60}), flush=True)


if __name__ == "__main__":
    main()
