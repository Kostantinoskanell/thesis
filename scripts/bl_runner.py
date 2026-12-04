"""BL -- trivial non-learning deadlock breakers vs plasticity (archive/BL_deadlock_baselines/).

Additive: a new script; no shared module is edited. It re-implements the two existing episode
loops (scripts/p2_runner.run_task for SNN v2, scripts/powered_retest.run_task for the old P1 nets)
line for line and wraps the controller in an optional `DeadlockBreaker`. With no breaker the loop
issues exactly the same calls in the same order as the archived runners, so rows are bit-identical
(checked: archive/BL_deadlock_baselines/repro/).

Breakers (decision only from the robot's own observation; no privileged state):
  escape  -- odometry p_t = -goal_vec_t (obs[-5:-3]; the goal is fixed, so differences of goal_vec are
             robot displacement in the world frame). If |p_t - p_{t-K}| < eps_m with K = k_s / dt and
             at least K decisions since the episode start or the end of the last escape, the next
             n_turn decisions are a turn (left or right drawn from the breaker's own RNG; or fixed
             'left') followed by n_fwd 'forward' decisions; then control returns to the network.
  noise   -- epsilon-greedy: with probability eps the executed action is uniform over the 4 actions.
The wrapped controller's act()/observe() are called on EVERY decision (its encoder / threshold state
keeps tracking the real observations); only the executed action is replaced. The breaker RNG is its
own numpy Generator seeded by (net, seed, 0xB1), so the controller's RNG stream is untouched.

Extra per-episode columns: n_override (decisions overridden), n_escape (escape sequences started),
max_still_s (longest interval in which the robot stays within STILL_R = 0.10 m of an anchor point),
t_still5 (time at which a 5 s standstill was first completed, -1 if never), final_dist (m to goal).

Run (repo root):
  OMP_NUM_THREADS=1 .venv/bin/python scripts/bl_runner.py --exp screen_trap,screen_drop \
      --arms-json archive/BL_deadlock_baselines/screen_arms.json --out archive/BL_deadlock_baselines/screen --workers 5
  ... --exp e1,drop,cmd_latency,steer_bias,none --arms-json archive/BL_deadlock_baselines/eval_arms.json \
      --out archive/BL_deadlock_baselines/eval --workers 5
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import json
import os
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

BASE_FIELDS = ["controller", "net", "seed", "ep", "reached", "collision", "collision_kind",
               "fell", "steps", "shift", "severity", "onset_s", "shift_params", "layout", "env_seed"]
EXTRA_FIELDS = ["n_override", "n_escape", "max_still_s", "t_still5", "final_dist"]
FIELDS = BASE_FIELDS + EXTRA_FIELDS
STILL_R = 0.10
EPS = 30

# ------------------------------------------------------------------ units
SCREEN_TRAP_SEED0 = 47000          # fresh (env seeds 4,700,000-4,701,129); layouts = P3 screening traps
SCREEN_DROP_SEEDS = [47100, 47101]  # fresh (env seeds 4,710,000-4,710,129), old P1 nets, dropout 0.20
DROP_SEEDS = list(range(7000, 7040))  # = D-A grid_t1 / P1 units


def units(exp):
    """[(family, net, seed, spec)]; family 'v2' (SNN v2 nav runner) or 'p1' (old nets, P1 runner)."""
    import p3_runner as P3
    from p2_shifts import R4_CHOSEN
    if exp == "screen_trap":
        return [("v2", n, SCREEN_TRAP_SEED0 + i, P3.spec_of("trap", L)) for i, (L, n) in enumerate(P3.SCREEN_TRAP)]
    if exp == "screen_drop":
        return [("p1", n, s, {"shift": "sensor", "severity": 0.20}) for s in SCREEN_DROP_SEEDS for n in P3.NETS]
    if exp == "e1":
        return [("v2", n, s, sp) for n, s, sp in P3.units_e1()]
    if exp in ("steer_bias", "cmd_latency"):
        return [("v2", n, s, sp) for n, s, sp in P3.units_e23(P3.E23_SEEDS, exp, R4_CHOSEN[exp])]
    if exp == "none":
        return [("v2", n, s, P3.spec_of("none", 0.0)) for s in P3.NONE_SEEDS for n in P3.NETS]
    if exp == "drop":
        return [("p1", n, s, {"shift": "sensor", "severity": 0.20}) for s in DROP_SEEDS for n in (0, 1, 2)]
    raise SystemExit(f"unknown exp {exp}")


# ------------------------------------------------------------------ breaker
class DeadlockBreaker:
    def __init__(self, inner, cfg: dict, dt: float, net: int, seed: int):
        self.inner, self.cfg, self.dt = inner, dict(cfg), float(dt)
        self.mode = self.cfg.get("mode", "none")
        if self.mode not in ("none", "escape", "noise"):
            raise ValueError(self.mode)
        self.rng = np.random.default_rng([int(net), int(seed), 0xB1])
        if self.mode == "escape":
            self.K = int(round(float(self.cfg["k_s"]) / self.dt))
            self.eps_m = float(self.cfg["eps_m"])
            self.n_turn = int(round(float(self.cfg["turn_s"]) / self.dt))
            self.n_fwd = int(round(float(self.cfg.get("fwd_s", 0.0)) / self.dt))
            self.turn = self.cfg.get("turn", "random")
        if self.mode == "noise":
            self.eps = float(self.cfg["eps"])
            if not (0.0 < self.eps <= 1.0):
                raise ValueError(self.eps)
        self.new_episode()

    def new_episode(self):
        self.hist, self.queue, self.cool = [], [], 0
        self.n_override = self.n_escape = 0

    def act(self, obs):
        a = int(self.inner.act(obs))
        if self.mode == "none":
            return a
        if self.mode == "noise":
            if self.rng.random() < self.eps:
                b = int(self.rng.integers(4))
                self.n_override += int(b != a)
                return b
            return a
        p = -np.asarray(obs[-5:-3], dtype=np.float64)
        self.hist.append(p)
        if len(self.hist) > self.K + 1:
            self.hist.pop(0)
        if not self.queue:
            self.cool += 1
            if self.cool > self.K and len(self.hist) == self.K + 1 \
                    and np.linalg.norm(self.hist[-1] - self.hist[0]) < self.eps_m:
                d = 1 if self.turn == "left" else int(self.rng.choice([1, 2]))
                self.queue = [d] * self.n_turn + [0] * self.n_fwd
                self.n_escape += 1
        if self.queue:
            b = self.queue.pop(0)
            if not self.queue:
                self.cool = 0
            self.n_override += 1
            return b
        return a

    def observe(self, r, nobs, done):
        self.inner.observe(r, nobs, done)


class StillTracker:
    def __init__(self, dt):
        self.dt = dt

    def reset(self, obs):
        self.anchor = -np.asarray(obs[-5:-3], dtype=np.float64)
        self.n = 0
        self.max_n = 0
        self.t5 = -1.0
        self.k = 0

    def step(self, obs):
        self.k += 1
        p = -np.asarray(obs[-5:-3], dtype=np.float64)
        if np.linalg.norm(p - self.anchor) > STILL_R:
            self.anchor, self.n = p, 0
        else:
            self.n += 1
        self.max_n = max(self.max_n, self.n)
        if self.t5 < 0 and self.n * self.dt >= 5.0:
            self.t5 = self.k * self.dt


# ------------------------------------------------------------------ episode loops
def _episode(env, ctrl, brk, trk, es, reset_ctrl):
    obs, _ = env.reset(seed=es)
    if reset_ctrl:
        ctrl.reset_episode()
    brk.new_episode()
    trk.reset(obs)
    steps, coll, kind = 0, False, ""
    while True:
        a = brk.act(obs)
        nobs, r, term, trunc, info = env.step(a)
        brk.observe(r, nobs, term or trunc)
        obs = nobs
        trk.step(obs)
        steps += 1
        if info.get("collision"):
            coll, kind = True, info.get("collision_kind") or ""
        if term or trunc:
            break
    extra = {"n_override": brk.n_override, "n_escape": brk.n_escape,
             "max_still_s": round(trk.max_n * trk.dt, 3), "t_still5": round(trk.t5, 3),
             "final_dist": round(float(np.linalg.norm(obs[-5:-3])), 4)}
    return info, coll, kind, steps, extra


def run_task(family, arm, base, bcfg, ctrl_params, net, seed, spec, n_eps):
    import torch
    torch.set_num_threads(1)
    rows = []
    if family == "v2":
        from p2_shifts import make_env_cfg, make_env, format_params
        from p2_runner import env_seed_of
        from nmc.controllers.snn_v2 import build_controller, snn_v2_path
        cfg = make_env_cfg(spec["shift"], spec["severity"], spec["onset_s"], **spec["params"])
        env = make_env(spec["shift"], cfg)
        ctrl = build_controller(base.split("@")[0], snn_v2_path(net), seed=seed, **ctrl_params)
        brk, trk = DeadlockBreaker(ctrl, bcfg, env.dt, net, seed), StillTracker(env.dt)
        for ep in range(n_eps):
            es = env_seed_of(seed, ep, spec["layout"], spec["layout_id"], spec["layout_map"])
            info, coll, kind, steps, extra = _episode(env, ctrl, brk, trk, es, True)
            rows.append({"controller": arm, "net": net, "seed": seed, "ep": ep,
                         "reached": int(info["reached"]), "collision": int(coll),
                         "collision_kind": kind, "fell": int(info.get("fell", False)),
                         "steps": steps, "shift": spec["shift"], "severity": spec["severity"],
                         "onset_s": spec["onset_s"], "shift_params": format_params(spec["params"]),
                         "layout": spec["layout"], "env_seed": es, **extra})
    else:
        import powered_retest as PR
        from nmc.envs.go2_nav_env import Go2NavEnv
        env = Go2NavEnv(PR.env_cfg(spec["shift"], spec["severity"]))
        ctrl = PR.build(base, net, seed)
        brk, trk = DeadlockBreaker(ctrl, bcfg, env.dt, net, seed), StillTracker(env.dt)
        for ep in range(n_eps):
            es = seed * 100 + ep
            info, coll, kind, steps, extra = _episode(env, ctrl, brk, trk, es, False)
            rows.append({"controller": arm, "net": net, "seed": seed, "ep": ep,
                         "reached": int(info["reached"]), "collision": int(coll),
                         "collision_kind": kind, "fell": int(info.get("fell", False)),
                         "steps": steps, "shift": spec["shift"], "severity": spec["severity"],
                         "onset_s": 0.5, "shift_params": "", "layout": "random", "env_seed": es,
                         **extra})
    env.close()
    del env, ctrl, brk
    gc.collect()
    return rows


def _task(exp, arm, a, family, net, seed, spec, n_eps):
    t0 = time.time()
    rows = run_task(family, arm, a["base"], a.get("breaker", {"mode": "none"}), a.get("params", {}),
                    net, seed, spec, n_eps)
    return exp, arm, net, seed, rows, time.time() - t0


def done_tasks(path, n_eps):
    if not path.exists():
        return set()
    per = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            k = (r["controller"], int(r["net"]), int(r["seed"]))
            per[k] = per.get(k, 0) + 1
    return {k for k, n in per.items() if n >= n_eps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--arms-json", required=True,
                    help='{"<exp>": {"<arm name>": {"base": "...", "params": {...}, "breaker": {...}}}} '
                         '(key "*" = arms for every exp of the matching family: "*v2" / "*p1")')
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--eps", type=int, default=EPS)
    ap.add_argument("--units", default="", help="optional subset 'net:seed,net:seed' (repro checks)")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    if "BL_deadlock_baselines" not in str(out):
        raise SystemExit("--out must be inside archive/BL_deadlock_baselines")
    spec_all = json.loads(Path(args.arms_json).read_text())
    want_units = {tuple(int(x) for x in u.split(":")) for u in args.units.split(",") if u}
    tasks, files = [], {}
    for exp in args.exp.split(","):
        us = units(exp)
        fam = us[0][0]
        arms = dict(spec_all.get(f"*{fam}", {}))
        arms.update(spec_all.get(exp, {}))
        for name, a in arms.items():
            b = a.get("breaker", {"mode": "none"})
            if not isinstance(b, dict) or b.get("mode", "none") not in ("none", "escape", "noise"):
                raise SystemExit(f"bad breaker for {name}: {b!r}")
        od = out / exp
        od.mkdir(parents=True, exist_ok=True)
        path = od / f"episodes_{exp}.csv"
        files[exp] = path
        if not path.exists():
            with open(path, "w", newline="") as f:
                csv.DictWriter(f, FIELDS).writeheader()
        done = done_tasks(path, args.eps)
        todo = [(exp, name, arms[name], fam, n, s, sp) for fam_, n, s, sp in us for name in arms
                if (name, n, s) not in done and (not want_units or (n, s) in want_units)]
        import mujoco
        import platform
        (od / f"run_{exp}.json").write_text(json.dumps(
            {"exp": exp, "arms": arms, "eps": args.eps, "mujoco": mujoco.__version__,
             "python": platform.python_version(), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
             "n_units": len(us), "units_subset": sorted(want_units)}, indent=1))
        print(f"{exp}: {len(us)} units x {len(arms)} arms, {len(done)} done, {len(todo)} to run", flush=True)
        tasks += todo
    if args.dry or not tasks:
        return
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_task, exp, name, a, fam, n, s, sp, args.eps)
                for exp, name, a, fam, n, s, sp in tasks]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            exp, name, n, s, rows, dt = f.result()
            with open(files[exp], "a", newline="") as fh:
                csv.DictWriter(fh, FIELDS).writerows(rows)
            el = time.time() - t0
            print(f"  [{i + 1}/{len(tasks)}] {exp} | {name} net{n} seed{s}: "
                  f"{np.mean([r['reached'] for r in rows]):.2f} ({dt / 60:.1f} min) "
                  f"elapsed {el / 60:.1f} min, eta {el / (i + 1) * (len(tasks) - i - 1) / 60:.0f} min",
                  flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
