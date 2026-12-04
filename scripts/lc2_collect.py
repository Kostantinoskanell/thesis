"""L-C2 closed-loop DAgger data: roll out the FULL STACK (frozen SNN v2 navigator net k -> spiking walker
-> MuJoCo Go2 in the D3 arena, exactly lc_core.run_episode) on training env seeds, record every 50 Hz
walker observation and the action the student walker applied (beta = 0: the student always acts), and
label each visited state with the Playground MLP teacher (TeacherPolicy, = Go2RLWalker's policy), computed in
the worker on the float64 observation (as scripts/l9_collect.py does).

Output npz (L9 format, read by scripts/l9_distill.py): obs (S, E, 48) f32, label (S, E, 12) f32,
applied (S, E, 12) f32, first (S, E) bool, mask (S, E) f32, meta json. Episodes are concatenated in seed
order into one stream with `first` set at every episode start, cut into E columns of S = 1000 ticks; the
tail of the last column is padding (mask 0, first set at the pad start). Episode rows go to --rows (JSONL).

Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/lc2_collect.py --walker data/l9_final/t2c_sp_s{k}.pt \
        --net 0 --base 80000 --n 1000 --workers 4 --out data/lc2_data/r1_s0.npz --rows .../r1_s0.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

S_COL = 1000
# env-seed ranges that must never be used for collection (evaluation / pilot / other tracks)
FORBIDDEN = [(86000, 88999), (89900, 89999), (14000, 16999), (11900, 13919), (17000, 17159),
             (50000, 50999), (60000, 60999)]


def task(walker, net, seed):
    from lc2_core import task_gc
    return task_gc("c_snn", net, seed, walker_ckpt=walker, record=True)


def pack(obs_list, act_list, lab_list, S=S_COL):
    n = sum(len(o) for o in obs_list)
    E = int(np.ceil(n / S))
    tot = E * S
    O = np.zeros((tot, 48), np.float32); A = np.zeros((tot, 12), np.float32); Y = np.zeros((tot, 12), np.float32)
    F = np.zeros(tot, bool); M = np.zeros(tot, np.float32)
    i = 0
    for o, a, y in zip(obs_list, act_list, lab_list):
        O[i:i + len(o)], A[i:i + len(o)], Y[i:i + len(o)] = o, a, y
        F[i] = True
        M[i:i + len(o)] = 1.0
        i += len(o)
    if i < tot:
        F[i] = True
    # stream -> (E, S) -> step-major (S, E)
    f = lambda x: np.ascontiguousarray(np.swapaxes(x.reshape(E, S, *x.shape[1:]), 0, 1))
    F2 = f(F)
    F2[0] = True                         # every column starts fresh (the state is not carried across columns)
    return f(O), f(A), f(Y), F2, f(M), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walker", required=True, help="student checkpoint (pattern with {k} allowed)")
    ap.add_argument("--net", type=int, required=True)
    ap.add_argument("--base", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--pilot", action="store_true", help="timing/smoke run on the pilot range 89900-89999 only")
    a = ap.parse_args()
    if a.workers > 4:
        raise SystemExit("at most 4 workers for L-C2")
    if os.path.exists(a.out) or os.path.exists(a.rows):
        raise SystemExit(f"refusing to overwrite {a.out} / {a.rows}")
    seeds = [a.base + 1000 * a.net + i for i in range(a.n)]
    if a.pilot:
        if not all(89900 <= s <= 89999 for s in seeds):
            raise SystemExit("--pilot runs must stay in 89900-89999")
    for lo, hi in ([] if a.pilot else FORBIDDEN):
        if any(lo <= s <= hi for s in seeds):
            raise SystemExit(f"seed range collides with reserved range {lo}-{hi}")
    walker = a.walker.format(k=a.net)
    if not os.path.exists(walker):
        raise SystemExit(f"missing {walker}")
    t0 = time.time()
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(task, walker, a.net, s): s for s in seeds}
        for i, fu in enumerate(as_completed(futs)):
            res[futs[fu]] = fu.result()
            if (i + 1) % 100 == 0 or i + 1 == len(seeds):
                print(f"[{i + 1}/{len(seeds)}] {time.time() - t0:.0f}s", flush=True)
    rows = [res[s][0] for s in seeds]
    obs = [res[s][1] for s in seeds]
    app = [res[s][2] for s in seeds]
    labs = [res[s][3] for s in seeds]
    del res
    O, A, lab, F, M, n = pack(obs, app, labs)
    S, E = F.shape
    mse = float((((lab - A) ** 2).mean(-1) * M).sum() / M.sum())
    meta = dict(vars(a), walker=walker, seeds=[seeds[0], seeds[-1]], n_states=n, S=S, E=E,
                student_teacher_mse=mse, reached=int(sum(r["reached"] for r in rows)),
                collision=int(sum(r["collision"] for r in rows)), fell=int(sum(r["fell"] for r in rows)),
                seconds=time.time() - t0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, obs=O, label=lab, applied=A, first=F, mask=M, meta=json.dumps(meta))
    os.makedirs(os.path.dirname(os.path.abspath(a.rows)), exist_ok=True)
    with open(a.rows, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps({k: meta[k] for k in ("walker", "net", "n_states", "S", "E", "student_teacher_mse",
                                           "reached", "collision", "fell", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
