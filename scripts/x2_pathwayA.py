"""X2: pre-registered controls for D43's Pathway A on the ARCHIVED L9 walkers (data/l9_final/t2c_sp_s{0,1,2}.pt).

Additive only: imports lrtma.py / lrtma_eval.py / lrtma_collect.py, edits nothing shared.

Arms (all but Frozen-native run the walker through D43's adapter path:
ThresholdManifoldPopSAN.step_norm (torch, z=None) -> physics_compensate_action(a_nom, obs, e, phys_scale=0.85)):
  Frozen-native : NumPy NpPopSAN (load_policy), D43's Frozen code path
  Frozen-TM     : torch TM path, e = 0 (Pathway A at its exact-zero point)
  Heuristic-A   : e_leg = clip(k_w * underreach_rel, 0, 0.72), e_ice = clip(k_i * slip_w_ratio, 0, 1)
                  from LocoReafferenceExtractor (no learning, no privileged info)
  Constant-A    : e_leg = c on all 4 legs, every step (generic stiffening), e_ice = 0
  Oracle-A      : e = true shift_to_e_body (privileged), as D43's L-Oracle-TM with use_manifold=False

A job = (arm spec, condition, walker seed, seed_start, n_seeds_per_cmd): 16 commands (CANONICAL+NOVEL) x n seeds,
one batched PerEnvBodyShiftBatch, 1000 steps (20 s), D43 metric (task_fail = fell OR xy_err > 0.35 m/s).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from nmc.locomotion.l9_io import load_policy
from nmc.locomotion.lrtma import (E_BODY_DIM, LocoReafferenceExtractor, ThresholdManifoldPopSAN,
                                  physics_compensate_action)
from nmc.locomotion.mujoco_walker import FALL_HEIGHT, FALL_UPZ, SETTLE
from lrtma_collect import PerEnvBodyShiftBatch
from lrtma_eval import LOCO_CONDS, apply_cond_to_batch, build_loco_episodes

WALKER = str(ROOT / "data/l9_final/t2c_sp_s{k}.pt")
PHYS_SCALE = 0.85
WEAK_DEADZONE = 0.14          # physics_compensate_action default (unchanged)
SHIFTS = [c for c in LOCO_CONDS if c != "none"]   # the 9 shifts
FWD_TAGS = ("fwd0.3", "fwd0.6", "fwd0.8", "fwd1.0")


class TMBase:
    """D43 adapter-path base walker: ThresholdManifoldPopSAN(base).step_norm(x_norm, state, z=None)."""

    def __init__(self, path: str):
        import torch
        torch.set_num_threads(1)
        self.torch = torch
        self.tm = ThresholdManifoldPopSAN(path, latent_dim=8)
        self.tm.eval()
        self.state = None

    def reset(self, n: int):
        self.state = None

    def act(self, o32: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            x = self.torch.from_numpy((o32 - self.tm.obs_mean) / (self.tm.obs_std + np.float32(0.01)))
            a, self.state = self.tm.step_norm(x, self.state, z=None)
        return a.numpy().astype(np.float64)


class NativeBase:
    def __init__(self, path: str):
        self.p = load_policy(path)

    def reset(self, n: int):
        self.p.reset(n)

    def on_dead(self, d):
        self.p.on_dead(d)

    def act(self, o32):
        return self.p.act(o32)


class PathAWalker:
    """mode: 'native' (no Pathway A call at all), 'zero', 'heur', 'const', 'oracle'."""

    def __init__(self, spec: dict, walker_seed: int):
        self.spec = dict(spec)
        self.mode = spec["mode"]
        path = WALKER.format(k=walker_seed)
        self.base = NativeBase(path) if self.mode == "native" else TMBase(path)
        self.ext = LocoReafferenceExtractor(1)
        self.cur_e = np.zeros(E_BODY_DIM, np.float32)
        self.last_e = None
        self.last_da = None

    def reset(self, n: int):
        self.base.reset(n)
        self.ext.reset(n)

    def on_dead(self, d):
        if hasattr(self.base, "on_dead"):
            self.base.on_dead(d)

    def estimate(self, o32: np.ndarray, B: int) -> np.ndarray:
        reaff, _ = self.ext.step(o32)          # always stepped (cheap); only 'heur' uses it
        e = np.zeros((B, E_BODY_DIM), np.float32)
        if self.mode == "heur":
            ur_rel = reaff[:, 24:28] / np.float32(1.5)          # cross-leg signed underreach contrast
            e[:, :4] = np.clip(np.float32(self.spec["k_w"]) * ur_rel, 0.0, 0.72)
            e[:, 4] = np.clip(np.float32(self.spec["k_i"]) * reaff[:, 30], 0.0, 1.0)   # yaw slip ratio
        elif self.mode == "const":
            e[:, :4] = np.float32(self.spec["c"])
        elif self.mode == "oracle":
            e[:] = self.cur_e[None, :]
        return e

    def act(self, obs: np.ndarray) -> np.ndarray:
        o32 = np.asarray(obs, dtype=np.float32)
        B = o32.shape[0]
        a_nom = self.base.act(o32)
        if self.mode == "native":
            self.last_e = np.zeros((B, E_BODY_DIM), np.float32)
            self.last_da = np.zeros(B)
            return a_nom
        e = self.estimate(o32, B)
        a = physics_compensate_action(a_nom, o32, e, phys_scale=PHYS_SCALE)
        self.last_e = e
        self.last_da = np.abs(a - a_nom).mean(axis=1)
        return a


def run_job(task: tuple, record: dict | None = None) -> list[dict]:
    """task = (arm_name, spec, cond, walker_seed, seed_start, n_seeds_cmd, n_steps).
    record: optional dict filled with per-step qpos (for GIF replay) when record={'qpos': True}."""
    arm, spec, cond, ws, seed_start, n_seeds_cmd, n_steps = task
    t0 = time.time()
    eps = build_loco_episodes(seed_start, n_seeds_cmd)
    B = len(eps)
    env = PerEnvBodyShiftBatch(B)
    pol = PathAWalker(spec, ws)
    for i, ep in enumerate(eps):
        env.reset_env(i, np.random.default_rng(ep.seed), randomize=True)
        env.cmd[i] = ep.cmd
    pol.reset(B)

    alive = np.ones(B, bool)
    fall_step = np.full(B, -1, np.int32)
    VB = np.zeros((n_steps, B, 2)); WZ = np.zeros((n_steps, B)); CMD = np.zeros((n_steps, B, 3))
    e_sum = np.zeros((B, E_BODY_DIM)); e_abs_err = np.zeros(B); da_sum = np.zeros(B)
    on_cnt = np.zeros(B); ice_on = np.zeros(B); cnt = np.zeros(B)
    if record is not None:
        record["qpos"] = []; record["e"] = []; record["alive"] = []; record["eps"] = eps
    for t in range(n_steps):
        cur_e = apply_cond_to_batch(env, cond, t)
        pol.cur_e = cur_e
        obs = env.obs()
        act = pol.act(obs)
        if t >= 50:
            m = alive
            e = pol.last_e.astype(np.float64)
            e_sum[m] += e[m]
            e_abs_err[m] += np.abs(e[m, :5] - cur_e[None, :5]).mean(axis=1)
            da_sum[m] += pol.last_da[m]
            on_cnt[m] += (e[m, :4] >= WEAK_DEADZONE).any(axis=1)
            ice_on[m] += (e[m, 4] >= 0.30)
            cnt[m] += 1
        env.step(act, active=alive)
        if record is not None:
            record["qpos"].append(np.stack([d.qpos.copy() for d in env.datas]))
            record["e"].append(pol.last_e.copy()); record["alive"].append(alive.copy())
        h, upz, _, vb, wz = env.base_quantities()
        VB[t], WZ[t], CMD[t] = vb, wz, env.cmd
        fell = alive & ((upz < FALL_UPZ) | (h < FALL_HEIGHT))
        fall_step[fell] = t
        alive &= ~fell
        pol.on_dead(~alive)
        if not alive.any():
            break
    rows = []
    c = np.maximum(cnt, 1)
    for i, ep in enumerate(eps):
        L = n_steps if fall_step[i] < 0 else int(fall_step[i]) + 1
        fell_b = int(fall_step[i] >= 0)
        if L > SETTLE:
            st = slice(SETTLE, L)
            xy = float(np.linalg.norm(VB[st, i] - CMD[st, i, :2], axis=1).mean())
            wze = float(np.abs(WZ[st, i] - CMD[st, i, 2]).mean())
            wzs = float((WZ[st, i] - CMD[st, i, 2]).mean())
        else:
            xy, wze, wzs = 9.99, 9.99, 0.0
        rows.append({
            "arm": arm, "cond": cond, "walker_seed": ws, "cmd_tag": ep.tag, "ep_seed": ep.seed,
            "block": ep.seed - seed_start,
            "fell": fell_b, "task_fail": int(fell_b or xy > 0.35), "steps": L,
            "xy_err": round(xy, 5), "wz_err": round(wze, 5), "wz_signed": round(wzs, 5),
            "e_mean": [round(float(x), 4) for x in e_sum[i] / c[i]],
            "e_mae5": round(float(e_abs_err[i] / c[i]), 4),
            "boost_on_frac": round(float(on_cnt[i] / c[i]), 4),
            "ice_on_frac": round(float(ice_on[i] / c[i]), 4),
            "da_mean": round(float(da_sum[i] / c[i]), 5),
        })
    del pol, env
    gc.collect()
    for r in rows:
        r["job_wall_s"] = round(time.time() - t0, 1)
    return rows


def job_key(task) -> str:
    arm, spec, cond, ws, s0, n, T = task
    return f"{arm}|{cond}|{ws}|{s0}|{n}|{T}"


def run_tasks(tasks: list, out_jsonl: str, workers: int, log=print):
    """Run tasks in a ProcessPoolExecutor (no max_tasks_per_child), append rows to out_jsonl,
    skip jobs whose key is already present (resume)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    done = set()
    if os.path.exists(out_jsonl):
        with open(out_jsonl) as f:
            for line in f:
                r = json.loads(line)
                done.add(r["job_key"])
    todo = [t for t in tasks if job_key(t) not in done]
    log(f"{len(tasks)} jobs, {len(done)} done, {len(todo)} to run, workers={workers}")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_job, t): t for t in todo}
        for k, f in enumerate(as_completed(futs), 1):
            t = futs[f]
            rows = f.result()
            with open(out_jsonl, "a") as fo:
                for r in rows:
                    r["job_key"] = job_key(t)
                    fo.write(json.dumps(r) + "\n")
            tf = 100 * np.mean([r["task_fail"] for r in rows]); fl = 100 * np.mean([r["fell"] for r in rows])
            log(f"[{k}/{len(todo)} {time.time()-t0:.0f}s] {t[0]} {t[2]} w{t[3]} fail {tf:.1f} fell {fl:.1f} "
                f"({rows[0]['job_wall_s']}s)")
