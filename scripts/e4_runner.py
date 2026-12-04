"""E4 (archive/E4_world_shifts) -- world shifts (faster movers, a pursuer, a denser crowd) with the
adaptation arms; H1' ("no mechanism helps on world shifts") and problem B (moving-obstacle floor).

Additive: a new script. The SNN v2 episode loop re-implements scripts/p2_runner.run_task line for line
(same env construction, controller construction, call order, weight-log calls); the escape arm wraps the
controller in scripts/bl_runner.DeadlockBreaker (imported unchanged) and follows bl_runner._episode; the
old-net (P1) family follows bl_runner's p1 loop (no per-episode controller reset, env seed seed*100+ep).
Per-decision logging is READ-ONLY (robot pose, mover positions, contacts after the terminal step), so rows
are bit-identical to the archived runners' rows (checked: --exp bitcheck).

Execution-only: gc.collect() after every episode and every task (MuJoCo env leak guard, lc_run_gc.py).

  OMP_NUM_THREADS=1 .venv/bin/python scripts/e4_runner.py --exp bitcheck --workers 4
  OMP_NUM_THREADS=1 .venv/bin/python scripts/e4_runner.py --exp screen --workers 4
  OMP_NUM_THREADS=1 .venv/bin/python scripts/e4_runner.py --exp ev_fast_movers,ev_pursuer,ev_crowd,ev_none --workers 4
Output: archive/E4_world_shifts/runs/<exp>/episodes_<exp>.csv (+ run_<exp>.json, weightlog/). Resumable.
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

from p2_runner import FIELDS as P2_FIELDS  # noqa: E402

A = ROOT / "archive"
OUT = A / "E4_world_shifts"
PREREG = OUT / "preregistration.json"
PREREG_SHA = OUT / "preregistration.sha256"
CHOICE = OUT / "choice.json"
CHOICE_SHA = OUT / "choice.sha256"
LOCKS = {
    "S4_homeostatic_gate/gate_choice.json": "8974246d9ad4ca1d62c567fba0eb21e92f29ec66ab3952f1136d984892d8af57",
    "S5_integral_threshold/integral_choice.json": "6b3f11d3b5709b25f966e535d932559c60cea1216057d326f619638831b4c224",
    "BL_deadlock_baselines/choice.json": "e17ea4fe87a495d02b9778e6049676605275fa4eca214d8fd88b00f42418a182",
    "P3_adaptation/eta_choice.json": "41c216c7eadf536ea8805c2645153b80d8b258bd3c7fe18ff3a28175e4c70543",
}
ETA_CHOICE_CRLF_SHA = "242f37b4482f6acac1fb1769527ed79c473839565aaee1dbe08bc7d9eff09aed"  # debug-log 2026-11-27
NETS = (0, 1, 2)
ONSET_S = 3.0
EPS = 30
EXTRA = ["n_override", "n_escape", "max_still_s", "t_still5", "final_dist", "t_end", "t_exposed",
         "n_movers_end", "min_mover_dist", "pursuer_min_dist", "coll_obj", "coll_src", "coll_t",
         "coll_bearing_deg", "coll_robot_v", "coll_mover_closing", "coll_robot_toward"]
FIELDS = P2_FIELDS + EXTRA

F, TA, G, INT, ESC, DR = ("Frozen SNNv2", "ThreshAdapt SNNv2", "ThreshAdapt gated SNNv2",
                          "ThreshIntegral SNNv2", "Frozen SNNv2+escape", "Frozen SNNv2@DR")
PF, PE = "Frozen SNN", "e-prop SNN"            # old P1 nets (scripts/powered_retest.build)
DR_CKPT = "assets/snn_v2_dr/snn_v2_dr_seed{net}.pt"
V2_ARMS = (F, TA, G, INT, ESC, DR)
P1_ARMS = (PF, PE)

# screening (Frozen SNN v2 only); candidates in increasing severity per family
SCREEN_SEEDS = list(range(52000, 52008))           # env seeds 5,200,000-5,200,729 (fresh)
SCREEN2_SEEDS = list(range(52100, 52108))          # optional 2nd round (pre-registered rule)
SCREEN_CANDIDATES = {"fast_movers": [1.5, 2.0, 3.0], "pursuer": [0.2, 0.3, 0.45], "crowd": [3, 6, 9]}
SCREEN2_CANDIDATES = {"fast_movers": [4.0, 5.0], "pursuer": [0.6, 0.8], "crowd": [12, 15]}
EVAL_SEEDS = list(range(53000, 53040))             # env seeds 5,300,000-5,303,929 (fresh)
P1_EVAL_SEEDS = EVAL_SEEDS[:20]                    # old nets: 60 units (compute)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def locked_arms() -> dict:
    """Arm parameters read from the hash-locked choice files (never typed by hand)."""
    for rel, want in LOCKS.items():
        h = sha(A / rel)
        if h != want:
            raise SystemExit(f"{rel} changed: sha256 {h} != {want}")
    crlf = hashlib.sha256((A / "P3_adaptation/eta_choice.json").read_bytes().replace(b"\n", b"\r\n")).hexdigest()
    if crlf != ETA_CHOICE_CRLF_SHA or ETA_CHOICE_CRLF_SHA not in (A / "P3_adaptation/eta_choice.sha256").read_text():
        raise SystemExit("eta_choice.json does not match its recorded (CRLF) hash")
    eta = json.loads((A / "P3_adaptation/eta_choice.json").read_text())["chosen_params"]
    gate = json.loads((A / "S4_homeostatic_gate/gate_choice.json").read_text())["params"]
    integ = json.loads((A / "S5_integral_threshold/integral_choice.json").read_text())["params"]
    bl = json.loads((A / "BL_deadlock_baselines/choice.json").read_text())["choice"]["esc"]["breaker"]
    arms = {F: {}, TA: dict(eta["ThreshAdapt"]), G: dict(gate), INT: dict(integ),
            ESC: {"_base": F, "_breaker": dict(bl)}, DR: {"_ckpt": DR_CKPT},
            PF: {"_family": "p1"}, PE: {"_family": "p1"}}
    typecheck(arms)
    return arms


def typecheck(arms: dict):
    """Lesson W1 (learn='Frozen'): every numeric parameter must be a real number, not a str/bool."""
    for arm, p in arms.items():
        for k, v in p.items():
            if k in ("_ckpt", "_base", "_family"):
                if not isinstance(v, str):
                    raise SystemExit(f"{arm}: {k} must be a str")
            elif k == "_breaker":
                if v.get("mode") != "escape":
                    raise SystemExit(f"{arm}: breaker mode {v.get('mode')!r}")
            elif k == "k_sign":
                if v != "true":
                    raise SystemExit(f"{arm}: k_sign {v!r}")
            elif isinstance(v, bool) or not isinstance(v, (int, float)):
                raise SystemExit(f"{arm}: param {k}={v!r} is not a number")


def spec_of(shift, severity, onset=ONSET_S, params=None):
    return {"shift": shift, "severity": float(severity), "onset_s": float(onset), "params": params or {},
            "layout": "random", "layout_id": None, "layout_map": None}


# ------------------------------------------------------------------ read-only episode probe
class WorldProbe:
    """Read-only per-decision logging: closest mover / pursuer distance after the onset, and at the
    terminal collision the hazard's identity, bearing, the robot's speed and the mover's closing speed."""

    def __init__(self, env):
        self.env = env
        m = env.model
        self.gname = {}
        for i in range(m.ngeom):
            n = m.geom(i).name
            if n.startswith("obst_") or n.startswith("wall_"):
                self.gname[i] = n

    def reset(self):
        self.min_mov, self.min_pur = 99.0, 99.0

    def step(self):
        env = self.env
        rp, _ = env._robot_pose()
        for d in env._active_d:          # centre distance, whole episode
            p = env.data.mocap_pos[env._mocap[d["name"]]][:2]
            dist = float(np.linalg.norm(p - rp))
            self.min_mov = min(self.min_mov, dist)
            if "pursue" in d:
                self.min_pur = min(self.min_pur, dist)

    def collision(self, obs):
        """Called once after a collision step: which hazard, where, how fast."""
        env = self.env
        out = {"coll_obj": "", "coll_src": "", "coll_bearing_deg": "", "coll_robot_v": "",
               "coll_mover_closing": "", "coll_robot_toward": ""}
        hz = None
        for i in range(env.data.ncon):
            c = env.data.contact[i]
            for g, o in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if g in env._hazard_geoms and o in env._robot_geoms:
                    hz = g
                    break
            if hz is not None:
                break
        if hz is None:
            return out
        name = self.gname.get(hz, str(hz))
        out["coll_obj"] = name
        rp, yaw = env._robot_pose()
        if name.startswith("wall_"):
            out["coll_src"] = "wall"
            return out
        body = name[len("obst_"):-2]                    # s3 / d4 / w12
        p = env.data.mocap_pos[env._mocap[body]][:2]
        rel = p - rp
        bear = np.degrees(np.arctan2(rel[1], rel[0]) - yaw)
        out["coll_bearing_deg"] = round(float((bear + 180) % 360 - 180), 2)
        out["coll_robot_v"] = round(float(obs[-2]), 4)
        u = rel / max(1e-9, np.linalg.norm(rel))
        out["coll_robot_toward"] = round(float(obs[-2] * np.cos(np.radians(out["coll_bearing_deg"]))), 4)
        if body.startswith("d"):
            d = next((d for d in env._active_d if d["name"] == body), None)
            k = int(body[1:])
            if d is not None and "pursue" in d:
                out["coll_src"] = "pursuer"
            elif k < env.cfg.n_dynamic_obstacles:
                out["coll_src"] = "base_mover"
            else:
                out["coll_src"] = "shift_mover"
            if d is not None:
                out["coll_mover_closing"] = round(float(-(d["vel"] @ u)), 4)   # >0: mover moving at robot
        else:
            out["coll_src"] = "static"
        return out


def build(arm, params, net, seed, env):
    from nmc.controllers.snn_v2 import build_controller, snn_v2_path
    import nmc.controllers.thresh_integral  # noqa: F401  (registers ThreshIntegral SNNv2)
    from bl_runner import DeadlockBreaker
    p = dict(params)
    fam = p.pop("_family", "v2")
    if fam == "p1":
        import powered_retest as PR
        ctrl = PR.build(arm, net, seed)
        return ctrl, DeadlockBreaker(ctrl, {"mode": "none"}, env.dt, net, seed), "p1"
    ck = p.pop("_ckpt", None)
    base = p.pop("_base", arm)
    bcfg = p.pop("_breaker", None)
    ckpt = snn_v2_path(net) if ck is None else str(ROOT / ck.format(net=net))
    ctrl = build_controller(base.split("@")[0], ckpt, seed=seed, **p)
    brk = DeadlockBreaker(ctrl, bcfg, env.dt, net, seed) if bcfg is not None else None
    return ctrl, brk, "v2"


def run_task(name, net, seed, spec, n_eps, params, wlog_dir, render_ep=None, on_step=None):
    """One unit: p2_runner.run_task (SNN v2 arms, weight log), bl_runner._episode (escape arm, P1 arms).
    render_ep/on_step: GIF hook, called after each decision of episode render_ep (read-only)."""
    import torch
    torch.set_num_threads(1)
    from p2_shifts import make_env_cfg, make_env, format_params
    from p2_runner import env_seed_of
    from bl_runner import StillTracker
    cfg = make_env_cfg(spec["shift"], spec["severity"], spec["onset_s"], **spec["params"])
    env = make_env(spec["shift"], cfg)
    ctrl, brk, fam = build(name, params, net, seed, env)
    agent = brk if brk is not None else ctrl
    weight_log = brk is None
    trk, probe = StillTracker(env.dt), WorldProbe(env)
    rows, wlog = [], []
    for ep in range(n_eps):
        es = env_seed_of(seed, ep, spec["layout"], spec["layout_id"], spec["layout_map"])
        obs, _ = env.reset(seed=es)
        if fam == "v2":
            ctrl.reset_episode()
        if brk is not None:
            brk.new_episode()
        trk.reset(obs)
        probe.reset()
        steps, coll, kind, cinfo, ct = 0, False, "", {}, -1.0
        while True:
            a = agent.act(obs)
            nobs, r, term, trunc, info = env.step(a)
            agent.observe(r, nobs, term or trunc)
            obs = nobs
            trk.step(obs)
            probe.step()
            steps += 1
            if info.get("collision"):
                coll, kind = True, info.get("collision_kind") or ""
                cinfo, ct = probe.collision(obs), env.t
            if on_step is not None and ep == render_ep:
                on_step(env, ctrl, a, info, coll, kind, term or trunc)
            if term or trunc:
                break
        t_end = steps * env.dt
        row = {"controller": name, "net": net, "seed": seed, "ep": ep,
               "reached": int(info["reached"]), "collision": int(coll),
               "collision_kind": kind, "fell": int(info.get("fell", False)),
               "steps": steps, "shift": spec["shift"], "severity": spec["severity"],
               "onset_s": spec["onset_s"], "shift_params": format_params(spec["params"]),
               "layout": spec["layout"], "env_seed": es,
               "n_override": brk.n_override if brk else 0, "n_escape": brk.n_escape if brk else 0,
               "max_still_s": round(trk.max_n * trk.dt, 3), "t_still5": round(trk.t5, 3),
               "final_dist": round(float(np.linalg.norm(obs[-5:-3])), 4),
               "t_end": round(t_end, 3), "t_exposed": round(max(0.0, t_end - spec["onset_s"]), 3),
               "n_movers_end": len(env._active_d), "min_mover_dist": round(probe.min_mov, 4),
               "pursuer_min_dist": round(probe.min_pur, 4) if probe.min_pur < 99 else "",
               "coll_t": round(ct, 3) if coll else "",
               **{k: cinfo.get(k, "") for k in ("coll_obj", "coll_src", "coll_bearing_deg", "coll_robot_v",
                                               "coll_mover_closing", "coll_robot_toward")}}
        rows.append(row)
        if weight_log:
            rec = {"ep": ep, "reached": row["reached"], **ctrl.weight_norms()}
            td = getattr(ctrl, "td_trace", None)
            if td:
                rec["td_absmean"] = float(np.mean(np.abs(td)))
                ctrl.td_trace = []
            rec["hidden_rate"] = ctrl.mean_hidden_rate()
            wlog.append(rec)
        gc.collect()
        if render_ep is not None and ep == render_ep:
            break
    env.close()
    if wlog_dir and wlog:
        Path(wlog_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(wlog_dir) / f"{name.replace(' ', '_')}_net{net}_seed{seed}.csv", "w", newline="") as fh:
            keys = list(dict.fromkeys(k for r in wlog for k in r))
            w = csv.DictWriter(fh, keys)
            w.writeheader()
            w.writerows(wlog)
    del env, ctrl, brk, agent, probe
    gc.collect()
    return rows


# ------------------------------------------------------------------ experiments
def prereg() -> dict:
    if not PREREG.exists() or sha(PREREG) != PREREG_SHA.read_text().split()[0]:
        raise SystemExit("preregistration.json missing or changed after it was hash-locked")
    pr = json.loads(PREREG.read_text())
    if json.loads(json.dumps(locked_arms())) != pr["arms"]:
        raise SystemExit("arm parameters differ from the pre-registered ones")
    return pr


def choice() -> dict:
    if not CHOICE.exists() or sha(CHOICE) != CHOICE_SHA.read_text().split()[0]:
        raise SystemExit("choice.json missing or changed after it was hash-locked")
    return json.loads(CHOICE.read_text())


def experiment(name: str) -> dict:
    arms = locked_arms()
    if name == "bitcheck":
        P4 = A / "P4_dr_ceiling"
        units = [  # (arm, net, seed, spec, n_eps, reference csv)
            (F, 0, 8000, spec_of("none", 0.0), 30, P4 / "ref_pc2/none/episodes_none.csv"),
            (F, 1, 8001, spec_of("cmd_latency", 25), 30, P4 / "ref_pc2/cmd_latency/episodes_cmd_latency.csv"),
            (TA, 2, 8002, spec_of("cmd_latency", 25), 30, P4 / "ref_pc2/cmd_latency/episodes_cmd_latency.csv"),
            (G, 2, 9202, spec_of("terrain", 0.2), 30, A / "S4b_gate_heldout/runs/terrain/episodes_terrain.csv"),
            (INT, 0, 4200, spec_of("steer_bias", 0.7), 30,
             A / "S5_integral_threshold/runs/ev_steer_bias/episodes_ev_steer_bias.csv"),
            (DR, 0, 8000, spec_of("steer_bias", 0.7), 30,
             P4 / "new/p4_steer_bias/episodes_p4_steer_bias.csv"),
            (ESC, 0, 8000, spec_of("steer_bias", 0.7), 30,
             A / "BL_deadlock_baselines/eval/steer_bias/episodes_steer_bias.csv"),
            (PF, 0, 7000, spec_of("sensor", 0.2, onset=0.5), 30,
             A / "DA_device_plasticity/grid_t1/episodes_grid_t1.csv"),
            (PE, 0, 7000, spec_of("sensor", 0.2, onset=0.5), 30,
             A / "DA_device_plasticity/grid_t1/episodes_grid_t1.csv"),
        ]
        return {"bitcheck": units, "arms": arms}
    pr = prereg()
    if name in ("screen", "screen2"):
        cands = SCREEN_CANDIDATES if name == "screen" else pr["screening"]["round2_candidates_used"]
        seeds = SCREEN_SEEDS if name == "screen" else SCREEN2_SEEDS
        conds = [("none", 0.0)] if name == "screen" else []
        conds += [(sh, sev) for sh, v in cands.items() for sev in v]
        units = [(n, s, spec_of(sh, sev)) for sh, sev in conds for s in seeds for n in NETS]
        return {"units": units, "arms": {F: arms[F]}, "eps": EPS}
    if name.startswith("ev_"):
        sh = name[3:]
        sev = 0.0 if sh == "none" else choice()["chosen"][sh]["severity"]
        units = [(n, s, spec_of(sh, sev)) for s in EVAL_SEEDS for n in NETS]
        return {"units": units, "arms": {a: arms[a] for a in pr["eval_arms"]}, "eps": EPS}
    raise SystemExit(f"unknown experiment {name}")


def _task(exp, name, net, seed, spec, n_eps, params, wlog_dir):
    t0 = time.time()
    rows = run_task(name, net, seed, spec, n_eps, params, wlog_dir)
    return exp, name, net, seed, spec, rows, time.time() - t0


def _bit_task(arm, net, seed, spec, n_eps, params, ref):
    t0 = time.time()
    rows = run_task(arm, net, seed, spec, n_eps, params, None)
    keys = ["reached", "collision", "collision_kind", "fell", "steps", "env_seed"]
    refrows = [r for r in csv.DictReader(open(ref)) if r["controller"] == arm and int(r["net"]) == net
               and int(r["seed"]) == seed]
    refrows = sorted(refrows, key=lambda r: int(r["ep"]))[:n_eps]
    by_ep = {int(r["ep"]): r for r in refrows}
    per = []
    for a in rows:
        b = by_ep.get(int(a["ep"]))
        ok = b is not None and all(str(a[k]) == str(b[k]) for k in keys if k in b)
        per.append({"ep": a["ep"], "identical": bool(ok), "mine": {k: a[k] for k in keys},
                    "ref": {k: b[k] for k in keys if k in b} if b else None})
    return {"arm": arm, "net": net, "seed": seed, "shift": spec["shift"], "severity": spec["severity"],
            "onset_s": spec["onset_s"], "n": len(rows), "n_ref": len(refrows),
            "identical": sum(p["identical"] for p in per), "ref": str(Path(ref).relative_to(ROOT)),
            "rows": per, "wall_s": round(time.time() - t0, 1),
            "mean_steps": float(np.mean([r["steps"] for r in rows]))}


def done_tasks(csv_path: Path, n_eps: int) -> set:
    if not csv_path.exists():
        return set()
    per = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            k = (r["controller"], int(r["net"]), int(r["seed"]), r["shift"], float(r["severity"]))
            per[k] = per.get(k, 0) + 1
    return {k for k, n in per.items() if n >= n_eps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    if args.workers > 4:
        raise SystemExit("at most 4 workers (shared PC)")
    import mujoco
    env_meta = {"mujoco": mujoco.__version__, "python": platform.python_version(),
                "platform": platform.platform(), "host": platform.node(),
                "go2_nav_env_sha256": sha(ROOT / "src/nmc/envs/go2_nav_env.py"),
                "p2_shifts_sha256": sha(ROOT / "scripts/p2_shifts.py"),
                "e4_runner_sha256": sha(Path(__file__)), "bl_runner_sha256": sha(ROOT / "scripts/bl_runner.py")}
    if args.exp == "bitcheck":
        ex = experiment("bitcheck")
        od = OUT / "bitcheck"
        od.mkdir(parents=True, exist_ok=True)
        res = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_bit_task, a, n, s, sp, k, ex["arms"][a], ref) for a, n, s, sp, k, ref in ex["bitcheck"]]
            for f in concurrent.futures.as_completed(futs):
                r = f.result()
                res.append(r)
                print(f"  bitcheck {r['arm']} net{r['net']} seed{r['seed']} {r['shift']}: "
                      f"{r['identical']}/{r['n']} identical (ref n={r['n_ref']}; {r['ref']}; {r['wall_s']} s, "
                      f"mean steps {r['mean_steps']:.0f})", flush=True)
        ok = all(r["identical"] == r["n"] == r["n_ref"] for r in res)
        (od / "bitcheck_result.json").write_text(json.dumps(
            {"all_ok": ok, "n_rows": sum(r["n"] for r in res), "n_identical": sum(r["identical"] for r in res),
             "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **env_meta, "checks": res}, indent=1))
        print("BITCHECK", "ALL OK" if ok else "FAILED", flush=True)
        return
    env_meta["prereg_sha256"] = sha(PREREG)
    tasks, files, wdirs, per_exp = [], {}, {}, {}
    for exp in args.exp.split(","):
        ex = experiment(exp)
        arms = ex["arms"]
        od = OUT / "runs" / exp
        od.mkdir(parents=True, exist_ok=True)
        csv_path = od / f"episodes_{exp}.csv"
        files[exp], wdirs[exp] = csv_path, od / "weightlog"
        if not csv_path.exists():
            with open(csv_path, "w", newline="") as f:
                csv.DictWriter(f, FIELDS).writeheader()
        done = done_tasks(csv_path, ex["eps"])
        meta_p = od / f"run_{exp}.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {"experiment": exp, "eps": ex["eps"],
                                                                       "arms": arms, "launches": []}
        meta["units"] = [[n, s, sp["shift"], sp["severity"], sp["onset_s"]] for n, s, sp in ex["units"]]
        meta["launches"].append({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **env_meta})
        meta_p.write_text(json.dumps(meta, indent=1))
        todo = [(exp, a, n, s, sp, ex["eps"]) for n, s, sp in ex["units"] for a in arms
                if (a, n, s, sp["shift"], sp["severity"]) not in done
                and not (exp.startswith("ev_") and a in P1_ARMS and s not in P1_EVAL_SEEDS)]
        print(f"{exp}: {len(ex['units'])} units x {len(arms)} arms, {len(done)} tasks done, {len(todo)} to run",
              flush=True)
        per_exp[exp] = [(t, arms[t[1]]) for t in todo]
    # v2 family first, then old nets; seed-major across experiments within a family, so that complete
    # units of every condition accumulate early
    for v in per_exp.values():
        tasks += v
    tasks.sort(key=lambda t: (t[0][1] in P1_ARMS, t[0][3], list(per_exp).index(t[0][0])))
    if args.dry or not tasks:
        return
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_task, exp, a, n, s, sp, eps, p, str(wdirs[exp]))
                for (exp, a, n, s, sp, eps), p in tasks]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            exp, a, n, s, sp, rows, dt = f.result()
            with open(files[exp], "a", newline="") as fh:
                csv.DictWriter(fh, FIELDS).writerows(rows)
            el = time.time() - t0
            print(f"  [{i + 1}/{len(tasks)}] {exp} | {a} {sp['shift']}={sp['severity']:g} net{n} seed{s}: "
                  f"{np.mean([r['reached'] for r in rows]):.2f} ({dt / 60:.1f} min)  elapsed {el / 60:.1f} min, "
                  f"eta {el / (i + 1) * (len(tasks) - i - 1) / 60:.0f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
