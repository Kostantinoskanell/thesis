"""AV (archive/AV_avoidability) -- moving-collision avoidability: privileged controllers with / without mover
velocities, the existing teachers, and a LiDAR-only looming reflex on Frozen SNN v2, on E4's evaluation units.

Additive: a new script. The SNN v2 loop re-implements scripts/e4_runner.run_task line for line (same env /
controller construction via e4_runner.build, same call order, same read-only WorldProbe and row fields);
it optionally wraps the controller in nmc.controllers.looming_reflex.LoomingReflex and optionally logs
per-decision trajectories (read-only). Rows of the unwrapped Frozen arm are checked against E4's archived
rows field by field (--exp bitcheck).

Privileged arms (env-seed units; they do not depend on the SNN net, so `net` = -1):
  MPC-exact  -- nmc.controllers.mpc_variants.MoverModelMPC("exact"): positions + velocities, clairvoyant
  MPC-pos    -- MoverModelMPC("pos"): positions only (movers predicted to stand still), re-planned at 25 Hz
  MPC-T1     -- MoverModelMPC("cv") == T1 MPCTeacher, the teacher SNN v2 was distilled from
  A*-teacher -- PrivilegedExpert(inflate 0.9, fallbacks 0.9/0.7/0.55): the teacher of the old P1 nets
Execution-only: gc.collect() after every episode and every task (lc_run_gc.py lesson); at most 4 workers.

  OMP_NUM_THREADS=1 .venv/bin/python scripts/av_runner.py --exp bitcheck --workers 4
  OMP_NUM_THREADS=1 .venv/bin/python scripts/av_runner.py --exp screen --workers 4
  OMP_NUM_THREADS=1 .venv/bin/python scripts/av_runner.py --exp pv_none,pv_fast_movers,pv_pursuer,pv_crowd,lm_none,lm_fast_movers,lm_pursuer,lm_crowd --workers 4
Output: archive/AV_avoidability/runs/<exp>/episodes_<exp>.csv (+ run_<exp>.json, traj/). Resumable.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import e4_runner as E4  # noqa: E402

OUT = ROOT / "archive" / "AV_avoidability"
PREREG, PREREG_SHA = OUT / "preregistration.json", OUT / "preregistration.sha256"
CHOICE, CHOICE_SHA = OUT / "choice.json", OUT / "choice.sha256"
E4_CHOICE_SHA = "43c38c05"          # prefix recorded in the E4 README (checked against E4 choice.sha256)
EPS = 30
F, LOOM = E4.F, "Frozen SNNv2+loom"
MX, MP, MT, AS = "MPC-exact", "MPC-pos", "MPC-T1", "A*-teacher"
PRIV = (MX, MP, MT, AS)
CONDS = ("none", "fast_movers", "pursuer", "crowd")
EVAL_SEEDS = E4.EVAL_SEEDS                          # 53000-53039, = E4 evaluation units (paired)
SCREEN_SEEDS = list(range(55000, 55004))            # fresh (scanned; see prereg "seed_freshness")
EXTRA = ["n_reflex_trig", "n_override", "ms_per_dec", "n_brake", "n_left", "n_right", "n_fwd"]
FIELDS = E4.FIELDS + [k for k in EXTRA if k not in E4.FIELDS]
# looming-reflex screening grid (Frozen SNN v2 + reflex, fresh seeds only)
LOOM_GRID = [{"response": r, "ttc_s": t, "e_thr": e, "k": 3, "r_max_m": 4.0, "hold_s": 0.2, "jump_m": 0.5,
              "robot_r_m": 0.35}
             for r in ("brake", "away", "auto") for t in (1.0, 2.0) for e in (0.3, 0.5)]


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def severities() -> dict:
    ch = json.loads((E4.OUT / "choice.json").read_text())["chosen"]
    if not E4.CHOICE_SHA.read_text().startswith(E4_CHOICE_SHA) or sha(E4.CHOICE) != E4.CHOICE_SHA.read_text().split()[0]:
        raise SystemExit("E4 choice.json changed")
    return {"none": 0.0, **{k: float(v["severity"]) for k, v in ch.items()}}


def spec(cond):
    return E4.spec_of(cond, severities()[cond])


def loom_name(i):
    return f"{LOOM}#{i}"


# ------------------------------------------------------------------ trajectory logging (read-only)
class TrajLog:
    def __init__(self):
        self.eps = {}

    def start(self, env, ep):
        self.cur = {"t": [], "robot": [], "act": [], "movers": [], "mvel": [], "pursue": [],
                    "statics": np.array([env.data.mocap_pos[env._mocap[n]][:2] for n in env._active_s]),
                    "goal": env.goal.copy()}
        self.eps[ep] = self.cur

    def step(self, env, a, obs):
        rp, yaw = env._robot_pose()
        self.cur["t"].append(env.t)
        self.cur["robot"].append([rp[0], rp[1], yaw, float(obs[-2]), float(obs[-1])])
        self.cur["act"].append(int(a))
        self.cur["movers"].append([env.data.mocap_pos[env._mocap[d["name"]]][:2].copy() for d in env._active_d])
        self.cur["mvel"].append([np.asarray(d["vel"], float).copy() for d in env._active_d])
        self.cur["pursue"].append([float(d.get("pursue", 0.0)) for d in env._active_d])
        if not env._shifted or len(self.cur["statics"]) != len(env._active_s):
            self.cur["statics"] = np.array([env.data.mocap_pos[env._mocap[n]][:2] for n in env._active_s])

    def save(self, path):
        out = {}
        for ep, d in self.eps.items():
            M = max(len(m) for m in d["movers"])
            T = len(d["t"])
            mov = np.full((T, M, 2), np.nan, np.float32)
            mv = np.full((T, M, 2), np.nan, np.float32)
            pu = np.zeros((T, M), np.float32)
            for i in range(T):
                n = len(d["movers"][i])
                if n:
                    mov[i, :n] = d["movers"][i]
                    mv[i, :n] = d["mvel"][i]
                    pu[i, :n] = d["pursue"][i]
            out[f"ep{ep}_t"] = np.array(d["t"], np.float32)
            out[f"ep{ep}_robot"] = np.array(d["robot"], np.float32)
            out[f"ep{ep}_act"] = np.array(d["act"], np.int8)
            out[f"ep{ep}_movers"], out[f"ep{ep}_mvel"], out[f"ep{ep}_pursue"] = mov, mv, pu
            out[f"ep{ep}_statics"] = np.asarray(d["statics"], np.float32)
            out[f"ep{ep}_goal"] = np.asarray(d["goal"], np.float32)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **out)


# ------------------------------------------------------------------ controllers
def build_priv(arm):
    if arm == AS:
        from nmc.controllers.privileged_expert import PrivilegedConfig, PrivilegedExpert
        return PrivilegedExpert(PrivilegedConfig(inflate_m=0.9, fallback_inflations_m=(0.9, 0.7, 0.55)))
    from nmc.controllers.mpc_variants import MoverModelMPC
    return MoverModelMPC({MX: "exact", MP: "pos", MT: "cv"}[arm])


def run_task(name, net, seed, sp, n_eps, loom_cfg=None, traj_path=None, render_ep=None, on_step=None, only_ep=None):
    """One unit. SNN arms (name F or LOOM*): e4_runner.run_task's loop (+ optional reflex wrapper).
    Privileged arms: same env, same row fields, controller.act(obs, env).
    only_ep: run just that episode (valid for privileged arms and Frozen, whose episodes are independent:
    Frozen resets its state every episode -- checked by the GIF replay checks)."""
    import torch
    torch.set_num_threads(1)
    from bl_runner import StillTracker
    from p2_runner import env_seed_of
    from p2_shifts import format_params, make_env, make_env_cfg
    cfg = make_env_cfg(sp["shift"], sp["severity"], sp["onset_s"], **sp["params"])
    env = make_env(sp["shift"], cfg)
    priv = name in PRIV
    reflex = None
    if priv:
        ctrl, brk, fam = build_priv(name), None, "priv"
        agent = ctrl
    else:
        ctrl, brk, fam = E4.build(F, {}, net, seed, env)
        agent = ctrl
        if loom_cfg is not None:
            from nmc.controllers.looming_reflex import LoomingReflex
            reflex = LoomingReflex(ctrl, loom_cfg, env.dt)
            agent = reflex
    trk, probe = StillTracker(env.dt), E4.WorldProbe(env)
    tl = TrajLog() if traj_path else None
    rows = []
    eps = [only_ep] if only_ep is not None else range(n_eps)
    for ep in eps:
        es = env_seed_of(seed, ep, sp["layout"], sp["layout_id"], sp["layout_map"])
        obs, _ = env.reset(seed=es)
        if fam == "v2":
            ctrl.reset_episode()
        else:
            if hasattr(ctrl, "reset"):
                ctrl.reset(es) if name != AS else None
        if reflex is not None:
            reflex.new_episode()
        trk.reset(obs)
        probe.reset()
        if tl is not None:
            tl.start(env, ep)
        steps, coll, kind, cinfo, ct = 0, False, "", {}, -1.0
        tdec, nact = 0.0, [0, 0, 0, 0]
        while True:
            t0 = time.perf_counter()
            a = agent.act(obs, env) if priv else agent.act(obs)
            tdec += time.perf_counter() - t0
            nact[int(a)] += 1
            nobs, r, term, trunc, info = env.step(a)
            if not priv:
                agent.observe(r, nobs, term or trunc)
            obs = nobs
            trk.step(obs)
            probe.step()
            if tl is not None:
                tl.step(env, a, obs)
            steps += 1
            if info.get("collision"):
                coll, kind = True, info.get("collision_kind") or ""
                cinfo, ct = probe.collision(obs), env.t
            if on_step is not None and ep == render_ep:
                on_step(env, ctrl, a, info, coll, kind, term or trunc, reflex)
            if term or trunc:
                break
        t_end = steps * env.dt
        row = {"controller": name if loom_cfg is None or name != F else LOOM, "net": net, "seed": seed, "ep": ep,
               "reached": int(info["reached"]), "collision": int(coll),
               "collision_kind": kind, "fell": int(info.get("fell", False)),
               "steps": steps, "shift": sp["shift"], "severity": sp["severity"],
               "onset_s": sp["onset_s"], "shift_params": format_params(sp["params"]),
               "layout": sp["layout"], "env_seed": es,
               "n_override": reflex.n_override if reflex else 0, "n_escape": 0,
               "max_still_s": round(trk.max_n * trk.dt, 3), "t_still5": round(trk.t5, 3),
               "final_dist": round(float(np.linalg.norm(obs[-5:-3])), 4),
               "t_end": round(t_end, 3), "t_exposed": round(max(0.0, t_end - sp["onset_s"]), 3),
               "n_movers_end": len(env._active_d), "min_mover_dist": round(probe.min_mov, 4),
               "pursuer_min_dist": round(probe.min_pur, 4) if probe.min_pur < 99 else "",
               "coll_t": round(ct, 3) if coll else "",
               **{k: cinfo.get(k, "") for k in ("coll_obj", "coll_src", "coll_bearing_deg", "coll_robot_v",
                                               "coll_mover_closing", "coll_robot_toward")},
               "n_reflex_trig": reflex.n_trigger if reflex else 0,
               "ms_per_dec": round(1000 * tdec / max(1, steps), 3),
               "n_brake": nact[3], "n_left": nact[1], "n_right": nact[2], "n_fwd": nact[0]}
        rows.append(row)
        if fam == "v2":          # e4_runner's weight-log calls (read-only for Frozen); kept for call parity
            ctrl.weight_norms()
            td = getattr(ctrl, "td_trace", None)
            if td:
                ctrl.td_trace = []
            ctrl.mean_hidden_rate()
        gc.collect()
        if render_ep is not None and ep == render_ep:
            break
    env.close()
    if tl is not None:
        tl.save(traj_path)
    del env, ctrl, brk, agent, probe, tl
    gc.collect()
    return rows


# ------------------------------------------------------------------ experiments
def prereg() -> dict:
    if not PREREG.exists() or sha(PREREG) != PREREG_SHA.read_text().split()[0]:
        raise SystemExit("preregistration.json missing or changed after it was hash-locked")
    return json.loads(PREREG.read_text())


def choice() -> dict:
    if not CHOICE.exists() or sha(CHOICE) != CHOICE_SHA.read_text().split()[0]:
        raise SystemExit("choice.json missing or changed after it was hash-locked")
    return json.loads(CHOICE.read_text())


def tasks_of(exp):
    """[(arm_label, net, seed, cond, loom_cfg, traj)]"""
    if exp == "bitcheck":
        # Frozen through this loop on E4 evaluation units (net 0 seeds 53000-53009 + one unit of nets 1, 2),
        # all 4 conditions, trajectories logged (input of the geometric avoidability test).
        t = [(F, 0, s, c, None, True) for c in CONDS for s in EVAL_SEEDS[:10]]
        t += [(F, 1, EVAL_SEEDS[10], c, None, True) for c in CONDS] + [(F, 2, EVAL_SEEDS[11], c, None, True) for c in CONDS]
        return t
    if exp == "timing":
        return [(a, -1, EVAL_SEEDS[0], c, None, False) for a in PRIV for c in CONDS]
    pr = prereg()
    if exp == "screen":
        t = [(F, n, s, c, None, False) for c in CONDS for s in SCREEN_SEEDS for n in E4.NETS]
        t += [(loom_name(i), n, s, c, g, False) for i, g in enumerate(LOOM_GRID)
              for c in CONDS for s in SCREEN_SEEDS for n in E4.NETS]
        return t
    if exp.startswith("pv_"):      # privileged arms, env-seed units
        c = exp[3:]
        seeds = EVAL_SEEDS[:pr["design"]["n_priv_seeds"]]
        return [(a, -1, s, c, None, False) for s in seeds for a in pr["design"]["priv_arms_by_cond"][c]]
    if exp.startswith("lm_"):      # looming reflex on Frozen SNN v2, (net, seed) units
        c = exp[3:]
        lc = choice()["chosen_cfg"]
        return [(LOOM, n, s, c, lc, False) for s in EVAL_SEEDS for n in E4.NETS]
    if exp == "t1_identity":     # MPC-T1 must equal MPC-exact row by row where no pursuer exists
        return [(MT, -1, s, c, None, False) for c in ("none", "fast_movers", "crowd") for s in EVAL_SEEDS[:2]]
    raise SystemExit(f"unknown experiment {exp}")


def _task(exp, arm, net, seed, cond, loom_cfg, traj, tdir):
    t0 = time.time()
    tp = (Path(tdir) / f"{arm.split('#')[0].replace(' ', '_').replace('+', 'p')}_{cond}_net{net}_seed{seed}.npz") \
        if traj else None
    rows = run_task(F if arm.startswith(LOOM) or arm == F else arm, net, seed, spec(cond), EPS, loom_cfg, tp)
    for r in rows:
        r["controller"] = arm
    return exp, arm, net, seed, cond, rows, time.time() - t0


def done_tasks(csv_path: Path) -> set:
    if not csv_path.exists():
        return set()
    per = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            k = (r["controller"], int(r["net"]), int(r["seed"]), r["shift"])
            per[k] = per.get(k, 0) + 1
    return {k for k, n in per.items() if n >= EPS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    if args.workers > 4:
        raise SystemExit("at most 4 workers (shared PC)")
    import mujoco
    meta_env = {"mujoco": mujoco.__version__, "python": platform.python_version(), "host": platform.node(),
                "av_runner_sha256": sha(Path(__file__)), "e4_runner_sha256": sha(ROOT / "scripts/e4_runner.py"),
                "go2_nav_env_sha256": sha(ROOT / "src/nmc/envs/go2_nav_env.py"),
                "mpc_variants_sha256": sha(ROOT / "src/nmc/controllers/mpc_variants.py"),
                "mpc_teacher_sha256": sha(ROOT / "src/nmc/controllers/mpc_teacher.py"),
                "looming_reflex_sha256": sha(ROOT / "src/nmc/controllers/looming_reflex.py"),
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if PREREG.exists():
        meta_env["prereg_sha256"] = sha(PREREG)
    files, todo = {}, []
    for exp in args.exp.split(","):
        od = OUT / "runs" / exp
        od.mkdir(parents=True, exist_ok=True)
        p = od / f"episodes_{exp}.csv"
        files[exp] = p
        if not p.exists():
            with open(p, "w", newline="") as f:
                csv.DictWriter(f, FIELDS).writeheader()
        done = done_tasks(p)
        ts = tasks_of(exp)
        mp = od / f"run_{exp}.json"
        meta = json.loads(mp.read_text()) if mp.exists() else {"experiment": exp, "launches": []}
        meta["n_tasks"] = len(ts)
        meta["launches"].append(meta_env)
        mp.write_text(json.dumps(meta, indent=1))
        new = [(exp, *t, str(od / "traj")) for t in ts if (t[0], t[1], t[2], t[3]) not in done]
        print(f"{exp}: {len(ts)} tasks, {len(ts) - len(new)} done, {len(new)} to run", flush=True)
        todo += new
    # slow privileged tasks first (better packing), then SNN tasks; seed-major
    todo.sort(key=lambda t: (t[1] not in PRIV, t[3], t[4]))
    if args.dry or not todo:
        return
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_task, *t) for t in todo]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            exp, arm, net, seed, cond, rows, dt = f.result()
            with open(files[exp], "a", newline="") as fh:
                csv.DictWriter(fh, FIELDS).writerows(rows)
            el = time.time() - t0
            mc = np.mean([r["collision_kind"] == "dynamic" for r in rows])
            print(f"  [{i + 1}/{len(todo)}] {exp} | {arm} {cond} net{net} seed{seed}: succ "
                  f"{np.mean([r['reached'] for r in rows]):.2f} mov {mc:.2f} ({dt / 60:.1f} min) "
                  f"elapsed {el / 60:.1f} min, eta {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
