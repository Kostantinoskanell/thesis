"""E7b -- meta-ES whose fitness rewards only the REWARD-DEPENDENT part of the rule (archive/E7_heldout_family/e7b/).

Same outer loop, lifetimes, families, rule and env-seed scheme as scripts/e7_meta_es.py (imported, not modified), except:
  * fitness of a candidate theta on a lifetime  F = R(theta) - max(R_shuf(theta), R_frozen)
      R          lifetime return (last half x2) of the rule with the true reward,
      R_shuf     the same theta with the reward entering the modulator replaced by a random draw from the last 512 rewards
                 (mod_shuffle="perm": identical env seeds, identical marginal reward distribution, temporal alignment
                 destroyed),
      R_frozen   eta = 0 on the same lifetime (theta-independent; computed once per lifetime).
    The max() makes "beat the shuffled control" worthless unless the rule also beats the frozen net, so the ES cannot win by
    making the shuffled version destructive; and it cannot win by a reward-free perturbation (it cancels in R - R_shuf).
  * env seeds: generation g, lifetime l, episode k -> base + 1000 g + 100 l + k with base 22,000,000 (run 'dr3') or
    23,000,000 (run 'snnv2'): fresh, disjoint from E7 (20M / 21M) and every archive.
  * validation seeds 24,000,000 (dr3) / 25,000,000 (snnv2).
Run:  python scripts/e7b_meta_es.py --run dr3   --gens 15 --workers 2      (resumable; --gens 60 continues)
      python scripts/e7b_meta_es.py --run snnv2 --gens 15 --workers 2
      python scripts/e7b_meta_es.py --run dr3 --validate --workers 4
"""
from __future__ import annotations

import argparse
import concurrent.futures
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

import e7_meta_es as E7  # noqa: E402

OUT = ROOT / "archive" / "E7_heldout_family" / "e7b" / "es"
RUNS = {"dr3": {"ckpt": "assets/snn_v2_dr3/snn_v2_dr3_seed{net}.pt", "seed_es": 22_000_000, "seed_val": 24_000_000},
        "snnv2": {"ckpt": "assets/snn_v2/snn_v2_seed{net}.pt", "seed_es": 23_000_000, "seed_val": 25_000_000}}


def lifetime(theta, mode, ckpt, fam, sev, ep_seeds, ctrl_seed):
    """mode: 'rule' | 'shuf' | 'frozen'"""
    import torch
    torch.set_num_threads(1)
    from p2_shifts import make_env_cfg, make_env
    from nmc.controllers.meta_plastic_v2 import MetaPlasticSNNv2
    env = make_env(fam, make_env_cfg(fam, sev, E7.ONSET))
    ctrl = MetaPlasticSNNv2(ckpt, seed=ctrl_seed, theta=theta, frozen=(mode == "frozen"),
                            mod_shuffle=("perm" if mode == "shuf" else None))
    rets, succ = [], []
    for s in ep_seeds:
        obs, _ = env.reset(seed=int(s))
        ctrl.reset_episode()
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
    drift = 0.0 if mode == "frozen" else ctrl.drift()
    env.close()
    del env, ctrl
    gc.collect()
    rets = np.array(rets)
    w = np.ones(len(rets)); w[len(rets) // 2:] = 2.0
    return float((w * rets).sum() / w.sum()), succ, drift


def run_jobs(ex, jobs, ckpt):
    futs = {ex.submit(lifetime, th, mode, str(ROOT / ckpt.format(net=lt[2])), lt[0], lt[1], lt[3], lt[4]): key
            for key, th, mode, lt in jobs}
    out = {}
    for f in concurrent.futures.as_completed(futs):
        out[futs[f]] = f.result()
    return out


def validate(args, theta, out):
    cfg = RUNS[args.run]
    rng = np.random.default_rng(args.seed + 777)
    lts = []
    for v in range(args.val_lifetimes):
        lts += E7.make_lifetimes(rng, 1, args.K_val, cfg["seed_val"] + 1000 * v, args.nets)
    jobs = [((mode, li), theta, mode, lt) for li, lt in enumerate(lts) for mode in ("rule", "shuf", "frozen")]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = run_jobs(ex, jobs, cfg["ckpt"])
    rows = [{"mode": m, "lifetime": li, "fam": lts[li][0], "sev": lts[li][1], "net": lts[li][2], "ret": r[0],
             "succ": float(np.mean(r[1])), "drift": r[2]} for (m, li), r in res.items()]
    (out / "validation.json").write_text(json.dumps(rows, indent=1))
    g = lambda m, li, k: res[(m, li)][0] if k == "ret" else float(np.mean(res[(m, li)][1]))
    summ = {"n_lifetimes": len(lts), "K": args.K_val}
    for k in ("ret", "succ"):
        for a, b in (("rule", "shuf"), ("rule", "frozen"), ("shuf", "frozen")):
            d = np.array([g(a, li, k) - g(b, li, k) for li in range(len(lts))]) * (100 if k == "succ" else 1)
            summ[f"{k}:{a}-{b}"] = [float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))]
    (out / "validation_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=list(RUNS))
    ap.add_argument("--nets", default="0,1,2")
    ap.add_argument("--gens", type=int, default=15)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--lifetimes", type=int, default=3)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--val-lifetimes", type=int, default=24)
    ap.add_argument("--K-val", type=int, default=10)
    args = ap.parse_args()
    args.nets = [int(x) for x in args.nets.split(",")]
    cfg = RUNS[args.run]
    from nmc.controllers.meta_plastic_v2 import default_theta, param_names
    out = OUT / args.run
    out.mkdir(parents=True, exist_ok=True)
    names = param_names()
    sp = out / "state.json"
    if args.validate:
        return validate(args, np.array(json.loads(sp.read_text())["theta"]), out)
    if sp.exists():
        st = json.loads(sp.read_text())
        theta, m, v, gen0 = np.array(st["theta"]), np.array(st["m"]), np.array(st["v"]), st["gen"] + 1
        print(f"resuming at gen {gen0}", flush=True)
    else:
        theta, m, v, gen0 = default_theta(), np.zeros(len(names)), np.zeros(len(names)), 0
        (out / "config.json").write_text(json.dumps({**vars(args), **cfg, "fitness": "R - max(R_shuf, R_frozen)"}, indent=2))
    half = args.pop // 2
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for gen in range(gen0, args.gens):
            t0 = time.time()
            rng = np.random.default_rng([args.seed, gen])
            lts = E7.make_lifetimes(rng, args.lifetimes, args.K, cfg["seed_es"] + 1000 * gen, args.nets)
            eps = rng.standard_normal((half, len(names)))
            cands = [theta + args.sigma * e for e in eps] + [theta - args.sigma * e for e in eps]
            jobs = []
            for li, lt in enumerate(lts):
                jobs.append((("frozen", -1, li), theta, "frozen", lt))
                jobs.append((("mean", -1, li), theta, "rule", lt))
                jobs.append((("mean_shuf", -1, li), theta, "shuf", lt))
                for ci, th in enumerate(cands):
                    jobs.append((("cand", ci, li), th, "rule", lt))
                    jobs.append((("cand_shuf", ci, li), th, "shuf", lt))
            res = run_jobs(ex, jobs, cfg["ckpt"])
            L = range(len(lts))
            Rf = np.array([res[("frozen", -1, li)][0] for li in L])
            fit = np.array([[res[("cand", ci, li)][0] - max(res[("cand_shuf", ci, li)][0], Rf[li]) for li in L]
                            for ci in range(len(cands))])
            F = fit.mean(1)
            ranks = np.empty(len(F)); ranks[np.argsort(F)] = np.arange(len(F))
            shaped = ranks / (len(F) - 1) - 0.5
            g = ((shaped[:half] - shaped[half:])[:, None] * eps).sum(0) / (half * args.sigma)
            b1, b2 = 0.9, 0.999
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            mh, vh = m / (1 - b1 ** (gen + 1)), v / (1 - b2 ** (gen + 1))
            theta_old = theta
            theta = theta + args.lr * mh / (np.sqrt(vh) + 1e-8)
            Rm = np.array([res[("mean", -1, li)][0] for li in L])
            Rs = np.array([res[("mean_shuf", -1, li)][0] for li in L])
            sm = lambda k: float(np.mean([np.mean(res[(k, -1, li)][1]) for li in L]))
            rec = {"gen": gen, "F_pop_mean": float(F.mean()), "F_pop_max": float(F.max()),
                   "F_mean_theta": float(np.mean(Rm - np.maximum(Rs, Rf))),
                   "mean_minus_shuf": float(np.mean(Rm - Rs)), "mean_minus_frozen": float(np.mean(Rm - Rf)),
                   "cand_minus_shuf_mean": float(np.mean([[res[("cand", ci, li)][0] - res[("cand_shuf", ci, li)][0]
                                                          for li in L] for ci in range(len(cands))])),
                   "succ_mean": sm("mean"), "succ_shuf": sm("mean_shuf"), "succ_frozen": sm("frozen"),
                   "drift": float(np.mean([res[("mean", -1, li)][2] for li in L])),
                   "lifetimes": [(lt[0], lt[1], lt[2]) for lt in lts], "theta_evaluated": theta_old.tolist(),
                   "theta": theta.tolist(), "sec": round(time.time() - t0, 1)}
            with open(out / "log.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            tmp = out / "state.tmp.json"
            tmp.write_text(json.dumps({"gen": gen, "theta": theta.tolist(), "m": m.tolist(), "v": v.tolist()}))
            tmp.replace(sp)
            print(f"gen {gen:3d} F pop {F.mean():+.3f}/{F.max():+.3f} F(mean) {rec['F_mean_theta']:+.3f} "
                  f"mean-shuf {rec['mean_minus_shuf']:+.3f} mean-frozen {rec['mean_minus_frozen']:+.3f} succ "
                  f"{rec['succ_mean']:.2f}/{rec['succ_shuf']:.2f}/{rec['succ_frozen']:.2f} drift {rec['drift']:.4f} "
                  f"[{rec['sec']:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
