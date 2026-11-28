"""P4 (archive/P4_dr_ceiling): data collection for the DR-frozen and ceiling SNN v2 nets.

Like scripts/t2_collect.py (same npz format, read by scripts/t2_data.build), but every episode
is drawn from a written-down distribution (archive/P4_dr_ceiling/dr_distribution.md):

  --mode dr                the DR distribution (clean / original fault mix / steer_bias /
                           cmd_latency / lidar_yaw / training trap layout), see DR below
  --mode fixed:<shift>     the evaluation shift at its R4_CHOSEN severity, + sign, onset 3 s
                           (ceiling data for steer_bias, cmd_latency, lidar_yaw)
  --mode trap              a uniformly drawn TRAINING trap layout (trap ceiling data)

Labels: ShiftAwareMPCTeacher (src/nmc/controllers/mpc_teacher_shift.py) from the privileged
state; identical to the T1 MPC teacher except under steer_bias / cmd_latency after the onset.
The stored `obs` is what the env returns (so env-level sensor shifts such as lidar_yaw are in
it); the original fault mix is stored as a fault row and applied offline by t2_data exactly as
for rounds 0-9. `no_resample=True` is stored, so t2_data never stacks extra sampled faults on
these episodes (additive key; rounds 0-9 unaffected).

Episode env seeds: SEED0 + 1000 * rid + i with SEED0 = 9,000,000 (disjoint from every
evaluation / screening seed range; dr_distribution.md).

  python scripts/p4_collect.py --rid 400 --mode dr --beta 1 --episodes 400 --workers 4
  python scripts/p4_collect.py --rid 401 --mode dr --beta 0 --episodes 100 \
      --student snn:assets/snn_v2_dr/base_seed0.pt --workers 4
"""
from __future__ import annotations

import argparse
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
DATA = ROOT / "data" / "p4"
SEED0 = 9_000_000

# ---------------------------------------------------------------- the DR distribution
# (documented, with the same numbers, in archive/P4_dr_ceiling/dr_distribution.md; that file's
# sha256 is recorded in the README before any training)
DR_P = {"clean": 0.15, "fault": 0.15, "steer_bias": 0.20, "cmd_latency": 0.20, "lidar_yaw": 0.20,
        "trap": 0.10}
DR_MAX = {"steer_bias": 1.2 * 0.7, "cmd_latency": 1.2 * 25, "lidar_yaw": 1.2 * 30.0}   # 1.2 x R4_CHOSEN
DR_ONSET_S = (0.0, 10.0)
KINDS = list(DR_P)


def sample_condition(rng, mode):
    """-> dict(kind, magnitude (signed; steps for cmd_latency), onset_s, layout)"""
    from nmc.envs.trap_layouts_train import TRAIN_LAYOUTS, TRAIN_ID0
    from p2_shifts import R4_CHOSEN, R4_ONSET_S
    if mode == "trap":
        return {"kind": "trap", "mag": 0.0, "onset_s": 0.0,
                "layout": TRAIN_ID0 + int(rng.integers(len(TRAIN_LAYOUTS)))}
    if mode.startswith("fixed:"):
        sh = mode.split(":", 1)[1]
        return {"kind": sh, "mag": float(R4_CHOSEN[sh]), "onset_s": float(R4_ONSET_S), "layout": -1}
    assert mode == "dr"
    kind = str(rng.choice(KINDS, p=[DR_P[k] for k in KINDS]))
    c = {"kind": kind, "mag": 0.0, "onset_s": 0.0, "layout": -1}
    if kind in ("steer_bias", "lidar_yaw"):
        c["mag"] = float(rng.uniform(0, DR_MAX[kind]) * rng.choice([-1.0, 1.0]))
        c["onset_s"] = float(rng.uniform(*DR_ONSET_S))
    elif kind == "cmd_latency":
        c["mag"] = float(int(round(rng.uniform(0, DR_MAX[kind]))))
        c["onset_s"] = float(rng.uniform(*DR_ONSET_S))
    elif kind == "trap":
        c["layout"] = TRAIN_ID0 + int(rng.integers(len(TRAIN_LAYOUTS)))
    return c


def env_cfg_of(c):
    from p2_shifts import make_env_cfg
    from nmc.envs.go2_nav_env import Go2NavConfig
    if c["kind"] in ("clean", "fault"):
        return Go2NavConfig(shift_time_s=1e9, episode_len_s=60.0)        # = t2_collect's env
    if c["kind"] == "trap":
        return make_env_cfg("trap", c["layout"])
    return make_env_cfg(c["kind"], c["mag"], c["onset_s"])


def run_episode(ep_seed, mode, beta, student_spec):
    import torch
    torch.set_num_threads(1)
    from nmc.envs.go2_nav_env import Go2NavEnv
    from nmc.controllers.mpc_teacher_shift import ShiftAwareMPCTeacher
    from nmc.controllers.mpc_teacher import MPCTeacher
    from nmc.envs.faults import sample_fault, apply_fault, Fault
    rng = np.random.default_rng(ep_seed)
    c = sample_condition(rng, mode)
    fault = sample_fault(rng, p_none=0.0) if c["kind"] == "fault" else Fault()
    env = Go2NavEnv(env_cfg_of(c))
    obs, _ = env.reset(seed=ep_seed)
    teacher = MPCTeacher() if os.environ.get("P4_NOMINAL_TEACHER") else ShiftAwareMPCTeacher()
    teacher.reset(ep_seed)
    student = None
    if student_spec:
        assert student_spec.startswith("snn:")
        from t2_eval_students import Student
        student = Student(student_spec, ep_seed)
    rows_obs, rows_q, a_t, a_x = [], [], [], []
    info, step = {}, 0
    while True:
        a_teacher, q = teacher.plan(env)
        o_c = apply_fault(obs, fault, step)
        if student is not None:
            a_s = student.act(o_c)
            a = a_s if rng.random() >= beta else a_teacher
        else:
            a = a_teacher
        rows_obs.append(np.asarray(obs, np.float32)); rows_q.append(q.astype(np.float32))
        a_t.append(a_teacher); a_x.append(a)
        obs, r, term, trunc, info = env.step(a)
        step += 1
        if term or trunc:
            break
    env.close()
    return {"obs": np.array(rows_obs), "q": np.array(rows_q), "a_teacher": np.array(a_t, np.int8),
            "a_exec": np.array(a_x, np.int8), "fault": np.array(fault.as_row(), np.float32),
            "cond": np.array([KINDS.index(c["kind"]) if c["kind"] in KINDS else -1, c["mag"], c["onset_s"],
                              c["layout"]], np.float32), "kind": c["kind"],
            "reached": bool(info.get("reached")), "collision": bool(info.get("collision")),
            "ckind": info.get("collision_kind") or "", "fell": bool(info.get("fell")),
            "steps": step, "seed": ep_seed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rid", type=int, required=True, help="round id (data/p4/round<rid>.npz)")
    ap.add_argument("--mode", required=True, help="dr | fixed:<shift> | trap")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--student", default="", help='"snn:<ckpt>" (required if beta < 1)')
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="", help="override output path (tests)")
    a = ap.parse_args()
    if not isinstance(a.beta, float) or not 0.0 <= a.beta <= 1.0:
        raise SystemExit("beta must be a float in [0, 1]")
    if a.beta < 1.0 and not a.student:
        raise SystemExit("beta < 1 needs --student snn:<ckpt>")
    if a.mode not in ("dr", "trap") and not (a.mode.startswith("fixed:") and
                                              a.mode[6:] in ("steer_bias", "cmd_latency", "lidar_yaw")):
        raise SystemExit(f"bad --mode {a.mode}")
    out = Path(a.out) if a.out else DATA / f"round{a.rid}.npz"
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    if a.student and not (ROOT / a.student[4:]).exists():
        raise SystemExit(f"missing student {a.student}")
    out.parent.mkdir(parents=True, exist_ok=True)
    seeds = [SEED0 + 1000 * a.rid + i for i in range(a.episodes)]
    res, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_episode, s, a.mode, a.beta, a.student) for s in seeds]
        for i, fu in enumerate(as_completed(futs)):
            r = fu.result(); res.append(r)
            print(f"[{i + 1}/{len(seeds)}] seed {r['seed']} {r['kind']} {r['cond'][1]:+.2f} onset {r['cond'][2]:.1f} "
                  f"layout {int(r['cond'][3])} fault {int(r['fault'][0])} steps {r['steps']} reached {r['reached']} "
                  f"coll {r['ckind']} fell {r['fell']}  {time.time() - t0:.0f}s", flush=True)
    res.sort(key=lambda r: r["seed"])
    ep = np.concatenate([np.full(r["steps"], k, np.int32) for k, r in enumerate(res)])
    st = np.concatenate([np.arange(r["steps"], dtype=np.int32) for r in res])
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ep=ep, step=st, obs=np.concatenate([r["obs"] for r in res]),
                        q=np.concatenate([r["q"] for r in res]),
                        a_teacher=np.concatenate([r["a_teacher"] for r in res]),
                        a_exec=np.concatenate([r["a_exec"] for r in res]),
                        fault=np.stack([r["fault"] for r in res]), cond=np.stack([r["cond"] for r in res]),
                        cond_kinds=np.array(KINDS), seeds=np.array([r["seed"] for r in res]),
                        reached=np.array([r["reached"] for r in res]),
                        collision=np.array([r["collision"] for r in res]),
                        fell=np.array([r["fell"] for r in res]),
                        beta=a.beta, student=a.student, mode=a.mode, no_resample=True)
    tmp.rename(out)
    by = {}
    for r in res:
        by.setdefault(r["kind"], []).append(r["reached"])
    summ = {"rid": a.rid, "mode": a.mode, "beta": a.beta, "student": a.student, "episodes": len(res),
            "steps": int(len(ep)), "reached": float(np.mean([r["reached"] for r in res])),
            "by_kind": {k: [len(v), float(np.mean(v))] for k, v in by.items()},
            "seeds": [seeds[0], seeds[-1]], "minutes": (time.time() - t0) / 60,
            "out": str(out), "bytes": out.stat().st_size}
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
