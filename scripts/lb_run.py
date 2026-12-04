"""L-B block runner: weak-leg adaptation arms on blocks of consecutive episodes.

Unit = (walker seed k, block b). A block is N_EP = 20 consecutive 20-s episodes under one shift;
episode j of block b has command CMDS[(b + j) % 10] (the 10 L9 canonical commands, rotated so that
every episode index sees every command equally often over 10 blocks) and MuJoCo reset seed
base + 20 b + j (sets: screen base 23000, eval base 24000; disjoint from L9 / L9b / L9c walker seeds
100-199, 9000-9359, 17000-17159). Everything an arm learns carries from one episode to the next
inside a block (per-episode network state is reset, as in L9); blocks are independent (each env of
a batch is one block; learned state is per env; per-unit RNG streams).

Arms (`ARMS`; hyper-parameters from --hp JSON or the locked choice file):
  frozen        t2c_sp_s<k> (D31 walker)
  rm            t2c_sp + LegModulator(amp, phase, off) + RMPerturbation(sigma, eta)
  rm_noise      same perturbations, eta = 0 (exploration-only control)
  rstdp         t2c_sp + R-STDP on fc0 + readout (L4 port), eta
  ta            t2c_sp + L9 ThreshAdapt ('ta', per-episode reset; reference to L9 / L9b)
  dr            assets/lb_dr/dr2_s<k>.pt  (DAgger fine-tune with leg-weakness DR)
  nomft         assets/lb_dr/nominal2_s<k>.pt (same fine-tune, nominal data; control for 'more training')
  cpg_frozen    cpg_t3c_sp_s<k> (L9 CPG + spiking residual walker, T3)
  cpg_rm        cpg_t3c_sp + CPGModulator(d_alpha, d_phi) + RMPerturbation
  cpg_noise     same perturbations, eta = 0

Output: JSON lines, one row per (arm, walker seed, shift, block, episode) with the L9 per-episode
metrics + block/episode ids + learned-state summaries. A job = (arm, walker seed, shift); finished
jobs found in --out are skipped (resume). Workers call gc.collect() after every episode.
Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/lb_run.py --set eval --arms frozen,rm --wseeds 0,1,2 \
        --shift '{"weak_leg":"RL","weak_gain":0.6}' --blocks 40 --hp archive/LB_weak_leg/choice.json \
        --workers 3 --out archive/LB_weak_leg/results/eval_RL06.jsonl
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from multiprocessing import get_context

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

N_EP = 20
SET_BASE = {"screen": 23000, "eval": 24000}
SET_ID = {"screen": 1, "eval": 2}
SALT = 4242
ARMS = ["frozen", "rm", "rm_noise", "rstdp", "ta", "dr", "nomft", "cpg_frozen", "cpg_rm", "cpg_noise"]
RM_KINDS = ("amp", "phase", "off")
DEFAULT_HP = dict(rm=dict(sigma=0.05, eta=1.0), cpg_rm=dict(sigma=0.05, eta=1.0), rstdp=dict(eta=0.05))


def cmds():
    from nmc.locomotion.l9_protocol import CANONICAL
    return list(CANONICAL.items())


def episodes_for(set_name, blocks, j):
    from nmc.locomotion.mujoco_walker import Episode
    C = cmds()
    base = SET_BASE[set_name]
    return [Episode(cmd=C[(b + j) % 10][1], seed=base + 20 * b + j, tag=C[(b + j) % 10][0]) for b in blocks]


def walker_path(arm, k):
    if arm in ("dr",):
        return f"assets/lb_dr/dr2_s{k}.pt"
    if arm in ("nomft",):
        return f"assets/lb_dr/nominal2_s{k}.pt"
    if arm.startswith("cpg"):
        return f"data/l9_final/cpg_t3c_sp_s{k}.pt"
    return f"data/l9_final/t2c_sp_s{k}.pt"


def build_arm(arm, k, blocks, set_name, hp):
    from nmc.locomotion.l9_io import load_policy
    from nmc.locomotion.lb_adapt import CPGModulator, LegModulator, RMPerturbation, RSTDPPopSAN
    path = os.path.join(ROOT, walker_path(arm, k))
    pol = load_policy(path, name=f"{arm}_s{k}")
    rngs = [np.random.default_rng([SALT, SET_ID[set_name], k, b]) for b in blocks]
    if arm in ("frozen", "dr", "nomft", "cpg_frozen"):
        return pol
    if arm in ("rm", "rm_noise"):
        h = hp["rm"]
        return RMPerturbation(LegModulator(pol, RM_KINDS), rngs, sigma=h["sigma"],
                              eta=(0.0 if arm == "rm_noise" else h["eta"]))
    if arm in ("cpg_rm", "cpg_noise"):
        h = hp["cpg_rm"]
        return RMPerturbation(CPGModulator(pol), rngs, sigma=h["sigma"],
                              eta=(0.0 if arm == "cpg_noise" else h["eta"]))
    if arm == "rstdp":
        return RSTDPPopSAN.from_net(pol, len(blocks), eta=hp["rstdp"]["eta"])
    if arm == "ta":
        from l9_variants import apply_variant
        pol._ckpt_path = path
        pol, _ = apply_variant(pol, "ta")
        return pol
    raise ValueError(arm)


def state_summary(arm, pol, i):
    if hasattr(pol, "theta") and hasattr(pol, "eta"):            # RMPerturbation
        return dict(theta=[round(float(x), 5) for x in pol.theta[i]], n_updates=int(pol.n_updates[i]))
    if hasattr(pol, "dW"):
        return dict(dw_abs=float(np.mean([np.abs(pol.dW[l][i]).mean() for l in pol.plastic])))
    if hasattr(pol, "dth"):
        return dict(dth_abs=float(np.mean([np.abs(pol.dth[l][i]).mean() for l in pol.layers])))
    return {}


def job(args):
    arm, k, shift_kw, set_name, blocks, hp, n_steps, record = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from nmc.locomotion.mujoco_walker import Shift, run_episodes
    shift = Shift(**shift_kw) if shift_kw else None
    pol = build_arm(arm, k, blocks, set_name, hp)
    rows, t0 = [], time.time()
    for j in range(N_EP):
        eps = episodes_for(set_name, blocks, j)
        res, _ = run_episodes(pol, eps, n_steps=n_steps, shift=shift)
        for i, (b, r) in enumerate(zip(blocks, res)):
            r.update(arm=arm, wseed=k, block=int(b), ep=j, set=set_name, shift_kw=shift_kw or {},
                     **state_summary(arm, pol, i))
            rows.append(r)
        del res
        gc.collect()
    falls = sum(r["fell"] for r in rows)
    print(f"[{arm} s{k} {shift_kw or 'none'} {set_name}] falls {falls}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
    return dict(arm=arm, wseed=k, shift_kw=shift_kw or {}, set=set_name, seconds=time.time() - t0, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(SET_BASE))
    ap.add_argument("--arms", required=True)
    ap.add_argument("--wseeds", default="0,1,2")
    ap.add_argument("--shift", action="append", default=None, help="json dict for Shift(**kw); '{}' = none")
    ap.add_argument("--blocks", type=int, default=40)
    ap.add_argument("--hp", default="", help="JSON file (or inline JSON) with rule hyper-parameters")
    ap.add_argument("--hp-tag", default="", help="label stored with the rows (screening configs)")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.workers > 3:
        raise SystemExit("CPU budget: at most 3 workers")
    hp = json.loads(json.dumps(DEFAULT_HP))
    if args.hp:
        src = json.load(open(args.hp)) if os.path.exists(args.hp) else json.loads(args.hp)
        for key in ("rm", "cpg_rm", "rstdp"):
            if key in src.get("hp", src):
                hp[key] = src.get("hp", src)[key]
    arms = args.arms.split(",")
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"unknown arm {a}")
    shifts = [json.loads(s) for s in args.shift] if args.shift else [{"weak_leg": "RL", "weak_gain": 0.6}]
    blocks = list(range(args.blocks))
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            d = json.loads(line)
            done.add((d["arm"], d["wseed"], json.dumps(d["shift_kw"], sort_keys=True), d.get("hp_tag", "")))
    jobs = []
    for a in arms:
        for k in [int(x) for x in args.wseeds.split(",")]:
            for sh in shifts:
                if (a, k, json.dumps(sh, sort_keys=True), args.hp_tag) in done:
                    continue
                jobs.append((a, k, sh, args.set, blocks, hp, args.steps, False))
    print(f"{len(jobs)} jobs ({len(done)} done) hp={hp} tag={args.hp_tag!r}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.time()
    with open(args.out, "a") as f:
        if args.workers <= 1 or len(jobs) <= 1:
            it = map(job, jobs)
            pool = None
        else:
            pool = get_context("spawn").Pool(min(args.workers, len(jobs)))
            it = pool.imap_unordered(job, jobs, chunksize=1)
        for out in it:
            for r in out["rows"]:
                r["hp_tag"] = args.hp_tag
                r["hp"] = hp.get("rm" if out["arm"] in ("rm", "rm_noise") else
                                 "cpg_rm" if out["arm"] in ("cpg_rm", "cpg_noise") else
                                 "rstdp" if out["arm"] == "rstdp" else "none", {})
                f.write(json.dumps(r) + "\n")
            f.flush()
        if pool is not None:
            pool.close(); pool.join()
    print(f"saved {args.out} ({len(jobs)} jobs, {time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
