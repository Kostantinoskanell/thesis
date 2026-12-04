"""M12p (archive/M12p_motion_input): DAgger data in mover worlds, T1 MPC teacher labels.

Same npz format as scripts/p4_collect.py (read unchanged by scripts/t2_data.build). Differences:
  * every episode samples one WORLD condition from the M12p training distribution (pre-registered in
    archive/M12p_motion_input/preregistration.json "training"):
        none 1/3 | fast_movers 1/3 (factor ~ U(1.0, 6.0) = up to 1.2 x E4's x5) |
        crowd 1/3 (extra movers ~ U{1..11} = up to 1.2 x E4's +9); onset ~ U(0, 10) s.
    The pursuer is NEVER used (held out for evaluation).
  * the student sees the clean observation (E4 evaluation has no sensor faults); the stored fault row is
    "none" and no_resample=True, so t2_data never stacks sampled faults on these episodes.
  * labels: the T1 MPCTeacher (nmc.controllers.mpc_teacher, unchanged), privileged; on these shifts its
    constant-velocity + bounce mover model is the env's exact law (AV identity check 180/180).
  * the driving student (beta < 1) is an SNN v2 controller: "frozen:<ckpt>" (SNNv2Controller, the control
    arm) or "motion:<ckpt>" (MotionSNNv2Controller). Both are the evaluation controllers themselves.
Episode env seeds: SEED0 + 1000 * (rid - 1200) + i, SEED0 = 7,700,000 (scanned fresh, seed_scan.json).
gc.collect() after every episode (lc_run_gc lesson); no max_tasks_per_child.

  python scripts/m12p_collect.py --rid 1200 --beta 1 --episodes 300 --workers 4
  python scripts/m12p_collect.py --rid 1211 --beta 0 --episodes 100 --student motion:assets/m12p/motion_r0_seed0.pt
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
DATA = ROOT / "data" / "m12p"
SEED0 = 7_700_000
RID0 = 1200
KINDS = ["none", "fast_movers", "crowd"]
P_KIND = [1 / 3, 1 / 3, 1 / 3]
FAST_RANGE = (1.0, 6.0)
CROWD_RANGE = (1, 11)            # inclusive integers
ONSET_RANGE_S = (0.0, 10.0)


def seed_of(rid: int, i: int) -> int:
    assert RID0 <= rid < RID0 + 100 and 0 <= i < 1000
    return SEED0 + 1000 * (rid - RID0) + i


def sample_condition(rng):
    kind = str(rng.choice(KINDS, p=P_KIND))
    if kind == "none":
        return {"kind": kind, "sev": 0.0, "onset_s": 3.0}
    onset = float(rng.uniform(*ONSET_RANGE_S))
    if kind == "fast_movers":
        return {"kind": kind, "sev": float(rng.uniform(*FAST_RANGE)), "onset_s": onset}
    return {"kind": kind, "sev": float(rng.integers(CROWD_RANGE[0], CROWD_RANGE[1] + 1)), "onset_s": onset}


def build_student(spec: str, seed: int):
    kind, _, ck = spec.partition(":")
    if kind == "frozen":
        from nmc.controllers.snn_v2 import SNNv2Controller
        return SNNv2Controller(ROOT / ck, seed=seed)
    if kind == "motion":
        from nmc.controllers.snn_v2_motion import MotionSNNv2Controller
        return MotionSNNv2Controller(ROOT / ck, seed=seed)
    raise ValueError(f"bad student spec {spec!r}")


def run_episode(ep_seed, beta, student_spec):
    import torch
    torch.set_num_threads(1)
    from p2_shifts import make_env, make_env_cfg
    from nmc.controllers.mpc_teacher import MPCTeacher
    from nmc.envs.faults import Fault
    rng = np.random.default_rng(ep_seed)
    c = sample_condition(rng)
    env = make_env(c["kind"], make_env_cfg(c["kind"], c["sev"], c["onset_s"]))
    obs, _ = env.reset(seed=ep_seed)
    teacher = MPCTeacher()
    teacher.reset(ep_seed)
    student = build_student(student_spec, ep_seed) if student_spec else None
    if student is not None:
        student.reset_episode()
    rows_obs, rows_q, a_t, a_x = [], [], [], []
    info, step, coll_kind = {}, 0, ""
    while True:
        a_teacher, q = teacher.plan(env)
        if student is not None:
            a_s = student.act(obs)
            a = a_s if rng.random() >= beta else a_teacher
        else:
            a = a_teacher
        rows_obs.append(np.asarray(obs, np.float32)); rows_q.append(q.astype(np.float32))
        a_t.append(a_teacher); a_x.append(a)
        obs, r, term, trunc, info = env.step(a)
        if student is not None:
            student.observe(r, obs, term or trunc)
        step += 1
        if info.get("collision"):
            coll_kind = info.get("collision_kind") or ""
        if term or trunc:
            break
    env.close()
    out = {"obs": np.array(rows_obs), "q": np.array(rows_q), "a_teacher": np.array(a_t, np.int8),
           "a_exec": np.array(a_x, np.int8), "fault": np.array(Fault().as_row(), np.float32),
           "cond": np.array([KINDS.index(c["kind"]), c["sev"], c["onset_s"], -1], np.float32), "kind": c["kind"],
           "reached": bool(info.get("reached")), "collision": bool(info.get("collision")),
           "ckind": coll_kind, "fell": bool(info.get("fell")), "steps": step, "seed": ep_seed,
           "agree": float(np.mean(np.array(a_t) == np.array(a_x)))}
    del env, teacher, student
    gc.collect()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rid", type=int, required=True)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--student", default="", help='"frozen:<ckpt>" | "motion:<ckpt>" (required if beta < 1)')
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.workers > 4:
        raise SystemExit("at most 4 workers (shared PC)")
    if not 0.0 <= a.beta <= 1.0:
        raise SystemExit("beta must be in [0, 1]")
    if a.beta < 1.0 and not a.student:
        raise SystemExit("beta < 1 needs --student")
    out = Path(a.out) if a.out else DATA / f"round{a.rid}.npz"
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    if a.student and not (ROOT / a.student.partition(":")[2]).exists():
        raise SystemExit(f"missing student {a.student}")
    out.parent.mkdir(parents=True, exist_ok=True)
    seeds = [seed_of(a.rid, i) for i in range(a.episodes)]
    res, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_episode, s, a.beta, a.student) for s in seeds]
        for i, fu in enumerate(as_completed(futs)):
            r = fu.result(); res.append(r)
            print(f"[{i + 1}/{len(seeds)}] seed {r['seed']} {r['kind']} {r['cond'][1]:.2f} onset {r['cond'][2]:.1f} "
                  f"steps {r['steps']} reached {r['reached']} coll {r['ckind']} fell {r['fell']} "
                  f"agree {r['agree']:.2f}  {time.time() - t0:.0f}s", flush=True)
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
                        ckind=np.array([r["ckind"] for r in res]),
                        fell=np.array([r["fell"] for r in res]),
                        beta=a.beta, student=a.student, mode="m12p_worlds", no_resample=True)
    tmp.rename(out)
    by = {}
    for r in res:
        by.setdefault(r["kind"], []).append(r)
    summ = {"rid": a.rid, "beta": a.beta, "student": a.student, "episodes": len(res), "steps": int(len(ep)),
            "reached": float(np.mean([r["reached"] for r in res])),
            "moving": float(np.mean([r["ckind"] == "dynamic" for r in res])),
            "static": float(np.mean([r["ckind"] == "static" for r in res])),
            "agree": float(np.mean([r["agree"] for r in res])),
            "by_kind": {k: {"n": len(v), "reached": float(np.mean([r["reached"] for r in v])),
                            "moving": float(np.mean([r["ckind"] == "dynamic" for r in v]))} for k, v in by.items()},
            "seeds": [seeds[0], seeds[-1]], "minutes": (time.time() - t0) / 60, "out": str(out),
            "bytes": out.stat().st_size}
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
