"""T2 step 1 -- fault-aware DAgger data collection with the MPC teacher (teacher v2).

Each episode samples one sensor fault (src/nmc/envs/faults.py; p_none=0.2, onset
uniform in [0, 36] s). The STUDENT sees the corrupted observation; the MPC teacher
labels every visited state from the CLEAN privileged state, recording its per-action
cost vector q (-> soft labels) and its chosen action. Per-step mixing: with probability
beta the teacher's action is executed, else the student's (DAgger with beta schedule;
beta=1 is pure teacher demonstration).

Stored per step (everything needed to rebuild any student input offline, including the
ON/OFF motion channels, which need the per-episode frame history):
  ep, step, obs_clean(37), q(4), a_teacher, a_exec, fault row per episode.

Usage:
  python scripts/t2_collect.py --round 0 --beta 1.0 --episodes 120 --workers 3
  python scripts/t2_collect.py --round 1 --beta 0.5 --episodes 80 --student assets/t2/mlp_r0.pt
  # R3 S5: the SNN student drives (beta = 0), MPC labels the clean state
  python scripts/t2_collect.py --round 10 --beta 0 --episodes 100 \
      --student snn:assets/t2/carry/seq_T1_reset_dm.pt
Output: data/t2/round<r>.npz, or --out <path> (+ archive/T2_student_v2/collect_round<r>.log)

--student: an MLP checkpoint path (as before) or "snn:<path>" for a spiking student, which is
run through scripts/t2_eval_students.Student (encoding / readout / carry keys honoured).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data" / "t2"
SEED0 = 20000          # disjoint from eval seeds (1000s teacher eval, 7000s P1)


def build_student(path):
    """MLP checkpoint path (unchanged behaviour). For SNN students see build_snn_student."""
    if not path:
        return None, None
    import torch
    from nmc.controllers.mlp import MLPPolicy
    ck = torch.load(path, weights_only=False)
    pol = MLPPolicy(ck["obs_dim"], 4, hidden=tuple(ck.get("hidden", (512, 512))))
    pol.load_state_dict(ck["state_dict"]); pol.eval()
    return pol, ck.get("motion", False)


def build_snn_student(spec, ep_seed):
    """SNN student (R3 S5 prep): spec "snn:<checkpoint relative to repo root>". Uses the
    evaluator's Student class (scripts/t2_eval_students.py), so the checkpoint keys encoding /
    readout / carry / carry_adapt / motion are honoured exactly as in closed-loop evaluation.
    A fresh Student per episode (state and LiDAR history reset at episode start, as in eval).
    The Student is fed the corrupted observation at EVERY step (also when the teacher's action
    is executed, beta > 0), so its carried state / motion history follow the true trajectory."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from t2_eval_students import Student
    return Student(spec, ep_seed)


def run_episode(ep_seed, beta, student_path, max_s=60.0):
    import torch
    torch.set_num_threads(1)
    from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig
    from nmc.controllers.mpc_teacher import MPCTeacher
    from nmc.envs.faults import sample_fault, apply_fault, motion_channels
    rng = np.random.default_rng(ep_seed)
    fault = sample_fault(rng)
    env = Go2NavEnv(Go2NavConfig(shift_time_s=1e9, episode_len_s=max_s))
    obs = env.reset(seed=ep_seed)
    obs = obs[0] if isinstance(obs, tuple) else obs
    teacher = MPCTeacher(); teacher.reset(ep_seed)
    snn = student_path.startswith("snn:")
    if snn:
        student, motion = build_snn_student(student_path, ep_seed), None
    else:
        student, motion = build_student(student_path)
    rows_obs, rows_q, a_t, a_x, hist = [], [], [], [], []
    info = {}
    step = 0
    while True:
        a_teacher, q = teacher.plan(env)
        o_c = apply_fault(obs, fault, step)
        hist.append(o_c[:32]); hist = hist[-8:]
        if snn:
            a_s = student.act(o_c)                  # every step: keeps carry / history in sync
            a = a_s if rng.random() >= beta else a_teacher
        elif student is not None and rng.random() >= beta:
            x = o_c if not motion else np.concatenate([o_c, motion_channels(np.array(hist))])
            with torch.no_grad():
                a = int(student(torch.as_tensor(x, dtype=torch.float32)[None])[0].argmax(-1))
        else:
            a = a_teacher
        rows_obs.append(np.asarray(obs, np.float32)); rows_q.append(q.astype(np.float32))
        a_t.append(a_teacher); a_x.append(a)
        obs, r, term, trunc, info = env.step(a)
        step += 1
        if term or trunc:
            break
    env.close()
    out = {"obs": np.array(rows_obs), "q": np.array(rows_q), "a_teacher": np.array(a_t, np.int8),
           "a_exec": np.array(a_x, np.int8), "fault": np.array(fault.as_row(), np.float32),
           "reached": bool(info.get("reached")), "collision": bool(info.get("collision")),
           "kind": info.get("collision_kind") or "", "steps": step, "seed": ep_seed}
    if snn:
        out["student_rate"] = student.rate()        # mean hidden spike rate (log only)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--student", default="")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="", help="output .npz (default data/t2/round<r>.npz)")
    args = ap.parse_args()
    out_path = Path(args.out) if args.out else DATA / f"round{args.round}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seeds = [SEED0 + 1000 * args.round + i for i in range(args.episodes)]
    res, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(run_episode, s, args.beta, args.student) for s in seeds]
        for i, fu in enumerate(as_completed(futs)):
            r = fu.result(); res.append(r)
            print(f"[{i + 1}/{len(seeds)}] seed {r['seed']} fault {r['fault'][:2]} steps {r['steps']} "
                  f"reached {r['reached']} coll {r['kind']}"
                  + (f" student_rate {r['student_rate']}" if "student_rate" in r else "")
                  + f"  {time.time() - t0:.0f}s", flush=True)
    res.sort(key=lambda r: r["seed"])
    ep = np.concatenate([np.full(r["steps"], k, np.int32) for k, r in enumerate(res)])
    st = np.concatenate([np.arange(r["steps"], dtype=np.int32) for r in res])
    np.savez_compressed(out_path,
                        ep=ep, step=st,
                        obs=np.concatenate([r["obs"] for r in res]),
                        q=np.concatenate([r["q"] for r in res]),
                        a_teacher=np.concatenate([r["a_teacher"] for r in res]),
                        a_exec=np.concatenate([r["a_exec"] for r in res]),
                        fault=np.stack([r["fault"] for r in res]),
                        seeds=np.array([r["seed"] for r in res]),
                        reached=np.array([r["reached"] for r in res]),
                        collision=np.array([r["collision"] for r in res]),
                        beta=args.beta, student=args.student)
    n = len(res)
    print(f"round {args.round}: {n} eps, {len(ep)} steps, reached {sum(r['reached'] for r in res)}/{n}, "
          f"collisions {sum(r['collision'] for r in res)}", flush=True)


if __name__ == "__main__":
    main()
