"""M10 -- meta-learn the SNN's three-factor plasticity rule with an evolution strategy.

Outer loop: OpenAI-ES (antithetic Gaussian perturbations, centred-rank fitness shaping,
Adam), as in Salimans et al. 2017 / Najarro & Risi 2020 / Dittrich et al. 2026.
Inner loop ("lifetime"): one plastic controller lives through K consecutive episodes
under ONE sampled training shift (family + severity + dropout start); weights persist
across the K episodes, exactly like the M5 adaptation protocol.

Variance control: common random numbers -- every candidate in a generation sees the
same lifetimes (same shifts, same maps). Each generation also evaluates the FROZEN
network (eta=0) and the current mean theta on those lifetimes, so the logged
"gain vs frozen" is a paired estimate.

Fitness: mean episode return over the lifetime, with the last half of the episodes
weighted 2x (reward learning, not just being robust from the start).

Held-out protocol: --train-families excludes the test family. Default: meta-train on
{sensor_bias, sensor_range, goal_drift}; test on sensor DROPOUT (the M5/ceiling shift)
with scripts/m10_eval.py, so the result is directly comparable with the frozen SNN,
R-STDP, e-prop (P1) and the offline-retrain ceiling (~37-40%).

Run: python scripts/m10_meta_es.py --gens 150 --pop 32 --workers 16
Resume: rerun the same command (reads archive/M10_meta_plasticity/<tag>/state.json).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from nmc.controllers.meta_plastic import (MetaPlasticSNNController, default_theta,
                                          load_net, param_names)
from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig

OUT = ROOT / "archive" / "M10_meta_plasticity"
SEV = {  # training severity ranges (where the frozen SNN loses performance; D20 screens)
    "sensor_bias": ("lidar_bias_m", 1.0, 3.0),
    "sensor_range": ("sensor_range_m", 1.5, 3.0),
    "goal_drift": ("goal_drift_rad", 0.4, 1.2),
    "sensor": ("sensor_dropout_frac", 0.15, 0.35),
}


def make_cfg(fam: str, sev: float, start: int, ep_len: float) -> Go2NavConfig:
    field = SEV[fam][0]
    kw = {field: sev}
    if fam == "sensor":
        kw["sensor_dropout_start"] = start
    return Go2NavConfig(shift_type=fam, shift_time_s=0.5, episode_len_s=ep_len, **kw)


def lifetime(theta, frozen, ckpt, fam, sev, start, ep_seeds, ep_len, ctrl_seed):
    torch.set_num_threads(1)
    net, T = load_net(ckpt)
    ctrl = MetaPlasticSNNController(net, theta, n_steps=T, seed=ctrl_seed, frozen=frozen)
    env = Go2NavEnv(make_cfg(fam, sev, start, ep_len))
    rets, succ = [], []
    for s in ep_seeds:
        obs, _ = env.reset(seed=int(s))
        R = 0.0
        while True:
            a = ctrl.act(obs)
            obs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, obs, term or trunc)
            R += r
            if term or trunc:
                break
        rets.append(R)
        succ.append(int(info["reached"]))
    env.close()
    rets = np.array(rets)
    w = np.ones(len(rets)); w[len(rets) // 2:] = 2.0
    return float((w * rets).sum() / w.sum()), rets.tolist(), succ, (0.0 if frozen else ctrl.drift())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="ho-dropout_net0")
    ap.add_argument("--ckpt", default="assets/snn_seeds/snn_seed0.pt")
    ap.add_argument("--train-families", default="sensor_bias,sensor_range,goal_drift")
    ap.add_argument("--gens", type=int, default=150)
    ap.add_argument("--pop", type=int, default=32, help="even; antithetic pairs")
    ap.add_argument("--lifetimes", type=int, default=2, help="lifetimes per candidate per gen")
    ap.add_argument("--K", type=int, default=6, help="episodes per lifetime")
    ap.add_argument("--ep-len", type=float, default=40.0)
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    fams = args.train_families.split(",")
    names = param_names()
    state_path = out / "state.json"
    if state_path.exists():
        st = json.loads(state_path.read_text())
        theta, m, v, gen0 = (np.array(st["theta"]), np.array(st["m"]), np.array(st["v"]),
                             st["gen"] + 1)
        print(f"resuming at gen {gen0}", flush=True)
    else:
        theta, m, v, gen0 = default_theta(), np.zeros(len(names)), np.zeros(len(names)), 0
        (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    log_path = out / "log.jsonl"
    rng = np.random.default_rng(args.seed + 1000 * gen0)
    half = args.pop // 2
    ckpt = str(ROOT / args.ckpt)

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for gen in range(gen0, args.gens):
            t0 = time.time()
            # common lifetimes for this generation
            lts = []
            for _ in range(args.lifetimes):
                fam = fams[rng.integers(len(fams))]
                lo, hi = SEV[fam][1], SEV[fam][2]
                sev = float(rng.uniform(lo, hi))
                start = int(rng.integers(0, 32))
                ep_seeds = (rng.integers(0, 2 ** 31 - 1, size=args.K)).tolist()
                lts.append((fam, sev, start, ep_seeds, int(rng.integers(0, 2 ** 31 - 1))))
            eps = rng.standard_normal((half, len(names)))
            cands = [theta + args.sigma * e for e in eps] + [theta - args.sigma * e for e in eps]
            jobs = []
            for ci, th in enumerate(cands):
                for li, lt in enumerate(lts):
                    jobs.append(("cand", ci, li, th, False, lt))
            for li, lt in enumerate(lts):
                jobs.append(("mean", -1, li, theta, False, lt))
                jobs.append(("frozen", -1, li, theta, True, lt))
            futs = {ex.submit(lifetime, th, fr, ckpt, lt[0], lt[1], lt[2], lt[3], args.ep_len,
                              lt[4]): (kind, ci, li) for kind, ci, li, th, fr, lt in jobs}
            fit = np.zeros((len(cands), len(lts)))
            extra = {"mean": [], "frozen": [], "mean_succ": [], "frozen_succ": [], "drift": []}
            for f in concurrent.futures.as_completed(futs):
                kind, ci, li = futs[f]
                score, rets, succ, drift = f.result()
                if kind == "cand":
                    fit[ci, li] = score
                else:
                    extra[kind].append(score)
                    extra[kind + "_succ"].append(float(np.mean(succ)))
                    if kind == "mean":
                        extra["drift"].append(drift)
            F = fit.mean(1)
            # centred ranks in [-0.5, 0.5]
            ranks = np.empty(len(F)); ranks[np.argsort(F)] = np.arange(len(F))
            shaped = ranks / (len(F) - 1) - 0.5
            g = ((shaped[:half] - shaped[half:])[:, None] * eps).sum(0) / (half * args.sigma)
            # Adam ascent
            b1, b2 = 0.9, 0.999
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            mh, vh = m / (1 - b1 ** (gen + 1)), v / (1 - b2 ** (gen + 1))
            theta = theta + args.lr * mh / (np.sqrt(vh) + 1e-8)
            rec = {"gen": gen, "fit_mean": float(F.mean()), "fit_max": float(F.max()),
                   "mean_theta_fit": float(np.mean(extra["mean"])),
                   "frozen_fit": float(np.mean(extra["frozen"])),
                   "gain_vs_frozen": float(np.mean(extra["mean"]) - np.mean(extra["frozen"])),
                   "mean_succ": float(np.mean(extra["mean_succ"])),
                   "frozen_succ": float(np.mean(extra["frozen_succ"])),
                   "drift": float(np.mean(extra["drift"])) if extra["drift"] else 0.0,
                   "lifetimes": [(lt[0], round(lt[1], 3)) for lt in lts],
                   "theta": theta.tolist(), "sec": round(time.time() - t0, 1)}
            with open(log_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            state_path.write_text(json.dumps({"gen": gen, "theta": theta.tolist(),
                                              "m": m.tolist(), "v": v.tolist()}))
            print(f"gen {gen:3d}  pop {F.mean():+.3f}/{F.max():+.3f}  mean-theta "
                  f"{rec['mean_theta_fit']:+.3f}  frozen {rec['frozen_fit']:+.3f}  "
                  f"gain {rec['gain_vs_frozen']:+.3f}  succ {rec['mean_succ']:.2f} vs "
                  f"{rec['frozen_succ']:.2f}  drift {rec['drift']:.3f}  [{rec['sec']:.0f}s]",
                  flush=True)


if __name__ == "__main__":
    main()
