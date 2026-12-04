"""E2b (archive/E2b_body_shifts) -- all adaptation arms on the E2 body shifts (actuator_asym, torque_loss,
payload, terrain ice), held-out for every arm.

Additive: a new script; no shared module is edited. The episode loop re-implements
scripts/p2_runner.run_task line for line (same env construction, controller construction, call order,
weight-log calls) and adds READ-ONLY per-decision logging of the trunk height (env.bot.data.qpos[2])
and the BL odometry still-tracker, so rows are bit-identical to p2_runner's (checked: bitcheck/).
The BL escape-reflex arm wraps the controller in scripts/bl_runner.DeadlockBreaker (imported unchanged,
parameters from the hash-locked archive/BL_deadlock_baselines/choice.json); its loop follows
bl_runner._episode (no weight-log calls), so it is bit-identical to BL's rows (checked).

Execution-only: gc.collect() after every task (MuJoCo env-per-task leak guard, scripts/lc_run_gc.py).

  python scripts/e2b_runner.py --exp bitcheck --workers 5
  python scripts/e2b_runner.py --exp actuator_asym,torque_loss,payload,terrain --workers 5
Output: archive/E2b_body_shifts/runs/<exp>/episodes_<exp>.csv (+ run_<exp>.json, weightlog/).
Resumable (re-issue the same command).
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

import numpy as np

from p2_runner import FIELDS as P2_FIELDS  # noqa: E402

A = ROOT / "archive"
OUT = A / "E2b_body_shifts"
PREREG = OUT / "preregistration.json"
PREREG_SHA = OUT / "preregistration.sha256"
LOCKS = {   # file -> sha256 that must hold (eta_choice: LF version; the recorded CRLF hash is checked too)
    "S4_homeostatic_gate/gate_choice.json": "8974246d9ad4ca1d62c567fba0eb21e92f29ec66ab3952f1136d984892d8af57",
    "S5_integral_threshold/integral_choice.json": "6b3f11d3b5709b25f966e535d932559c60cea1216057d326f619638831b4c224",
    "BL_deadlock_baselines/choice.json": "e17ea4fe87a495d02b9778e6049676605275fa4eca214d8fd88b00f42418a182",
    "P3_adaptation/eta_choice.json": "41c216c7eadf536ea8805c2645153b80d8b258bd3c7fe18ff3a28175e4c70543",
}
ETA_CHOICE_CRLF_SHA = "242f37b4482f6acac1fb1769527ed79c473839565aaee1dbe08bc7d9eff09aed"  # debug-log 2026-11-27
NETS = (0, 1, 2)
ONSET_S = 3.0
EPS = 30
H_COLLAPSE = 0.20          # m; audit problem E
COLLAPSE_S = 1.0           # strictly longer than this below H_COLLAPSE
EXTRA = ["n_override", "n_escape", "max_still_s", "t_still5", "final_dist",
         "h_min", "h_final", "t_low_s", "t_collapse", "t_end"]
FIELDS = P2_FIELDS + EXTRA

F, TA, G = "Frozen SNNv2", "ThreshAdapt SNNv2", "ThreshAdapt gated SNNv2"
DR, INT, EP, RS, ESC = ("Frozen SNNv2@DR", "ThreshIntegral SNNv2", "e-prop SNNv2", "R-STDP SNNv2",
                        "Frozen SNNv2+escape")
DR_CKPT = "assets/snn_v2_dr/snn_v2_dr_seed{net}.pt"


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
    arms = {
        F: {},
        TA: dict(eta["ThreshAdapt"]),
        G: dict(gate),
        DR: {"_ckpt": DR_CKPT},
        INT: dict(integ),
        EP: dict(eta["e-prop"]),
        RS: dict(eta["R-STDP"]),
        ESC: {"_base": F, "_breaker": dict(bl)},
    }
    typecheck(arms)
    return arms


def typecheck(arms: dict):
    """Lesson W1 (learn='Frozen'): every numeric parameter must be a real number, not a str/bool."""
    for arm, p in arms.items():
        for k, v in p.items():
            if k in ("_ckpt", "_base"):
                if not isinstance(v, str):
                    raise SystemExit(f"{arm}: {k} must be a str")
            elif k == "_breaker":
                if v.get("mode") != "escape":
                    raise SystemExit(f"{arm}: breaker mode {v.get('mode')!r}")
            elif k == "k_sign":
                if v != "true":
                    raise SystemExit(f"{arm}: k_sign {v!r}")
            elif k == "plastic_layers":
                if not all(isinstance(x, int) and not isinstance(x, bool) for x in v):
                    raise SystemExit(f"{arm}: plastic_layers {v!r}")
            elif k == "eta_layers":
                if not all(isinstance(x, float) for x in v.values()):
                    raise SystemExit(f"{arm}: eta_layers {v!r}")
            elif isinstance(v, bool) or not isinstance(v, (int, float)):
                raise SystemExit(f"{arm}: param {k}={v!r} is not a number")


def prereg() -> dict:
    if sha(PREREG) != PREREG_SHA.read_text().split()[0]:
        raise SystemExit("preregistration.json changed after it was hash-locked")
    pr = json.loads(PREREG.read_text())
    arms = locked_arms()
    if json.loads(json.dumps(arms)) != pr["arms"]:
        raise SystemExit("arm parameters differ from the pre-registered ones")
    return pr


def spec_of(shift, severity, onset=ONSET_S, params=None):
    return {"shift": shift, "severity": float(severity), "onset_s": float(onset), "params": params or {},
            "layout": "random", "layout_id": None, "layout_map": None}


# ------------------------------------------------------------------ episode loop
class HeightTracker:
    """Read-only: trunk height per decision -> min / final / time below H_COLLAPSE / collapse onset."""

    def __init__(self, dt):
        self.dt = dt
        self.need = int(np.floor(COLLAPSE_S / dt + 1e-9)) + 1   # strictly > 1 s: 26 decisions at 40 ms

    def reset(self):
        self.k = 0
        self.hmin, self.h, self.low, self.run, self.t_collapse = 9.9, 9.9, 0, 0, -1.0

    def step(self, env):
        self.k += 1
        h = float(env.bot.data.qpos[2])
        self.h, self.hmin = h, min(self.hmin, h)
        if h < H_COLLAPSE:
            self.low += 1
            self.run += 1
            if self.run == self.need and self.t_collapse < 0:
                self.t_collapse = (self.k - self.need + 1) * self.dt      # start of the low run
        else:
            self.run = 0

    def extra(self):
        return {"h_min": round(self.hmin, 4), "h_final": round(self.h, 4),
                "t_low_s": round(self.low * self.dt, 3), "t_collapse": round(self.t_collapse, 3),
                "t_end": round(self.k * self.dt, 3)}


def build(arm, params, net, seed, env):
    from nmc.controllers.snn_v2 import build_controller, snn_v2_path
    import nmc.controllers.thresh_integral  # noqa: F401  (registers ThreshIntegral SNNv2)
    p = dict(params)
    ck = p.pop("_ckpt", None)
    base = p.pop("_base", arm)
    bcfg = p.pop("_breaker", None)
    ckpt = snn_v2_path(net) if ck is None else str(ROOT / ck.format(net=net))
    ctrl = build_controller(base.split("@")[0], ckpt, seed=seed, **p)
    brk = None
    if bcfg is not None:
        from bl_runner import DeadlockBreaker
        brk = DeadlockBreaker(ctrl, bcfg, env.dt, net, seed)
    return ctrl, brk


def run_task(name, net, seed, spec, n_eps, params, wlog_dir, render_ep=None, on_step=None):
    """p2_runner.run_task (weight_log=True) or, for the breaker arm, bl_runner's v2 loop; + trackers.
    render_ep/on_step: GIF hook (called after each decision of episode render_ep; read-only)."""
    import torch
    torch.set_num_threads(1)
    from p2_shifts import make_env_cfg, make_env, format_params
    from p2_runner import env_seed_of
    from bl_runner import StillTracker
    cfg = make_env_cfg(spec["shift"], spec["severity"], spec["onset_s"], **spec["params"])
    env = make_env(spec["shift"], cfg)
    ctrl, brk = build(name, params, net, seed, env)
    agent = brk if brk is not None else ctrl
    weight_log = brk is None
    trk, ht = StillTracker(env.dt), HeightTracker(env.dt)
    rows, wlog = [], []
    for ep in range(n_eps):
        es = env_seed_of(seed, ep, spec["layout"], spec["layout_id"], spec["layout_map"])
        obs, _ = env.reset(seed=es)
        ctrl.reset_episode()
        if brk is not None:
            brk.new_episode()
        trk.reset(obs)
        ht.reset()
        steps, coll, kind = 0, False, ""
        while True:
            a = agent.act(obs)
            nobs, r, term, trunc, info = env.step(a)
            agent.observe(r, nobs, term or trunc)
            obs = nobs
            trk.step(obs)
            ht.step(env)
            steps += 1
            if info.get("collision"):
                coll, kind = True, info.get("collision_kind") or ""
            if on_step is not None and ep == render_ep:
                on_step(env, ctrl, a, info, coll, kind, term or trunc, ht)
            if term or trunc:
                break
        row = {"controller": name, "net": net, "seed": seed, "ep": ep,
               "reached": int(info["reached"]), "collision": int(coll),
               "collision_kind": kind, "fell": int(info.get("fell", False)),
               "steps": steps, "shift": spec["shift"], "severity": spec["severity"],
               "onset_s": spec["onset_s"], "shift_params": format_params(spec["params"]),
               "layout": spec["layout"], "env_seed": es,
               "n_override": brk.n_override if brk else 0, "n_escape": brk.n_escape if brk else 0,
               "max_still_s": round(trk.max_n * trk.dt, 3), "t_still5": round(trk.t5, 3),
               "final_dist": round(float(np.linalg.norm(obs[-5:-3])), 4), **ht.extra()}
        rows.append(row)
        if weight_log:
            rec = {"ep": ep, "reached": row["reached"], **ctrl.weight_norms()}
            td = getattr(ctrl, "td_trace", None)
            if td:
                rec["td_absmean"] = float(np.mean(np.abs(td)))
                ctrl.td_trace = []
            rec["hidden_rate"] = ctrl.mean_hidden_rate()
            wlog.append(rec)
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
    del env, ctrl, brk, agent
    gc.collect()
    return rows


# ------------------------------------------------------------------ experiments
BITCHECK_SEED = 9790      # bit-check-only unit seed (env 979000-979029); never evaluated


def experiment(name: str) -> dict:
    if name == "bitcheck":
        arms = locked_arms()
        S = A / "S4b_gate_heldout" / "runs"
        units = [  # (arm, net, seed, spec, n_eps, reference csv or None -> compare with p2_runner.run_task)
            (F, 0, 9200, spec_of("actuator_asym", 0.6), 30, S / "actuator_asym/episodes_actuator_asym.csv"),
            (TA, 1, 9201, spec_of("torque_loss", 0.57), 30, S / "torque_loss/episodes_torque_loss.csv"),
            (G, 2, 9202, spec_of("terrain", 0.2), 30, S / "terrain/episodes_terrain.csv"),
            (G, 0, 9203, spec_of("payload", 9.0), 30, S / "payload/episodes_payload.csv"),
            (DR, 0, 8000, spec_of("steer_bias", 0.7), 30,
             A / "P4_dr_ceiling/new/p4_steer_bias/episodes_p4_steer_bias.csv"),
            (INT, 0, 4200, spec_of("steer_bias", 0.7), 30,
             A / "S5_integral_threshold/runs/ev_steer_bias/episodes_ev_steer_bias.csv"),
            (ESC, 0, 8000, spec_of("steer_bias", 0.7), 30,
             A / "BL_deadlock_baselines/eval/steer_bias/episodes_steer_bias.csv"),
            (EP, 0, BITCHECK_SEED, spec_of("actuator_asym", 0.6), 10, None),
            (RS, 1, BITCHECK_SEED, spec_of("torque_loss", 0.57), 10, None),
            (INT, 2, BITCHECK_SEED, spec_of("payload", 9.0), 10, None),
            (DR, 1, BITCHECK_SEED, spec_of("terrain", 0.2), 10, None),
        ]
        return {"bitcheck": units, "arms": arms}
    pr = prereg()
    sh = pr["shifts"][name]
    seeds = list(range(*pr["units"]["seed_blocks"][0])) + list(range(*pr["units"]["seed_blocks"][1]))
    units = [(n, s, spec_of(name, sh["severity"])) for s in seeds for n in NETS]
    return {"units": units, "arms": pr["arms"], "eps": EPS}


def _task(exp, name, net, seed, spec, n_eps, params, wlog_dir):
    t0 = time.time()
    rows = run_task(name, net, seed, spec, n_eps, params, wlog_dir)
    return exp, name, net, seed, rows, time.time() - t0


def _bit_task(arm, net, seed, spec, n_eps, params, ref):
    rows = run_task(arm, net, seed, spec, n_eps, params, None)
    keys = ["reached", "collision", "collision_kind", "fell", "steps", "env_seed"]
    if ref is not None:
        refrows = [r for r in csv.DictReader(open(ref)) if r["controller"] == arm and int(r["net"]) == net
                   and int(r["seed"]) == seed]
        refrows = sorted(refrows, key=lambda r: int(r["ep"]))[:n_eps]
        src = str(Path(ref).relative_to(ROOT))
    else:   # reference = the archived episode loop itself (p2_runner.run_task, unchanged)
        from p2_runner import run_task as p2_run
        import nmc.controllers.thresh_integral  # noqa: F401
        p = dict(params)
        ck = p.pop("_ckpt", None)
        refrows = p2_run(arm, net, seed, spec, n_eps, p, True, "/tmp/_e2b_bit_wl_unused",
                         ckpt_path=None if ck is None else str(ROOT / ck.format(net=net)))
        src = "p2_runner.run_task (same process family, same unit)"
        gc.collect()
    same = sum(all(str(a[k]) == str(b[k]) for k in keys) for a, b in zip(rows, refrows))
    return {"arm": arm, "net": net, "seed": seed, "shift": spec["shift"], "n": len(rows), "n_ref": len(refrows),
            "identical": same, "ref": src}


def done_tasks(csv_path: Path, n_eps: int) -> set:
    if not csv_path.exists():
        return set()
    per = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            k = (r["controller"], int(r["net"]), int(r["seed"]))
            per[k] = per.get(k, 0) + 1
    return {k for k, n in per.items() if n >= n_eps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    if args.workers > 5:
        raise SystemExit("at most 5 workers (shared PC)")
    import mujoco
    env_meta = {"mujoco": mujoco.__version__, "python": platform.python_version(),
                "platform": platform.platform(), "host": platform.node()}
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
                      f"{r['identical']}/{r['n']} identical (ref n={r['n_ref']}; {r['ref']})", flush=True)
        ok = all(r["identical"] == r["n"] == r["n_ref"] for r in res)
        (od / "bitcheck_result.json").write_text(json.dumps({"all_ok": ok, "checks": res, **env_meta}, indent=1))
        print("BITCHECK", "ALL OK" if ok else "FAILED", flush=True)
        return
    env_meta["prereg_sha256"] = sha(PREREG)
    tasks, files, wdirs = [], {}, {}
    per_exp = {}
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
        todo = [(exp, a, n, s, sp, ex["eps"]) for n, s, sp in ex["units"] for a in arms if (a, n, s) not in done]
        print(f"{exp}: {len(ex['units'])} units x {len(arms)} arms, {len(done)} tasks done, {len(todo)} to run",
              flush=True)
        per_exp[exp] = [(t, arms[t[1]]) for t in todo]
    # interleave shifts, seed-major within each, so that complete units of every shift accumulate early
    order = {s: i for i, s in enumerate(sorted({t[0][3] for v in per_exp.values() for t in v}))}
    for v in per_exp.values():
        tasks += v
    tasks.sort(key=lambda t: (order[t[0][3]], list(per_exp).index(t[0][0])))
    if args.dry or not tasks:
        return
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_task, exp, a, n, s, sp, eps, p, str(wdirs[exp]))
                for (exp, a, n, s, sp, eps), p in tasks]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            exp, a, n, s, rows, dt = f.result()
            with open(files[exp], "a", newline="") as fh:
                csv.DictWriter(fh, FIELDS).writerows(rows)
            el = time.time() - t0
            print(f"  [{i + 1}/{len(tasks)}] {exp} | {a} net{n} seed{s}: "
                  f"{np.mean([r['reached'] for r in rows]):.2f} ({dt / 60:.1f} min)  elapsed {el / 60:.1f} min, "
                  f"eta {el / (i + 1) * (len(tasks) - i - 1) / 60:.0f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
