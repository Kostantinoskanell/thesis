"""E7 -- M10 meta-ES on SNN v2: OpenAI-ES over the 21 ABCD-rule parameters (nmc.controllers.meta_plastic_v2),
meta-trained on the 3 TRAINING families only (archive/E7_heldout_family/; held-out family steer_bias is
never simulated here).

Same outer loop as scripts/m10_meta_es.py (antithetic Gaussian perturbations, centred ranks, Adam, common
random lifetimes per generation, paired mean-theta and frozen references each generation). Differences:
  * SNN v2 architecture; base nets = the 3-family DR-frozen nets assets/snn_v2_dr3/snn_v2_dr3_seed{0,1,2}.pt
    (one shared theta; each lifetime draws its net);
  * families: cmd_latency U(10, 30) decisions, lidar_yaw |U(10, 36)| deg x random sign (onset 3 s, as the
    evaluation onset), trap = one TRAINING trap layout (ids 1000-1153, never E1 / screening), repeated over
    the lifetime;
  * env seeds from a fixed fresh range: lifetime l of generation g uses env seeds
    20,000,000 + 1000 g + 100 l + k  (k < K) -> 20,000,000-20,99x,xxx (no archive uses 20M+);
  * gc.collect() after every lifetime (env-per-episode leak, D33).
Fitness: mean episode return over the lifetime, last half weighted 2x (as M10).

Run:    python scripts/e7_meta_es.py --gens 80 --pop 16 --lifetimes 2 --K 5 --workers 4
Resume: re-run the same command (reads archive/E7_heldout_family/es/<tag>/state.json).
Validation (after ES, screening only): python scripts/e7_meta_es.py --validate --tag <tag> ...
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

OUT = ROOT / "archive" / "E7_heldout_family" / "es"
FAMS = ("cmd_latency", "lidar_yaw", "trap")
NET_CKPT = "assets/snn_v2_dr3/snn_v2_dr3_seed{net}.pt"
SEED_ES = 20_000_000
SEED_VAL = 21_000_000
ONSET = 3.0


def sample_lifetime(rng, fam):
    if fam == "cmd_latency":
        return float(int(round(rng.uniform(10, 30))))
    if fam == "lidar_yaw":
        return float(rng.uniform(10, 36) * rng.choice([-1.0, 1.0]))
    from nmc.envs.trap_layouts_train import TRAIN_ID0, TRAIN_LAYOUTS
    return float(TRAIN_ID0 + int(rng.integers(len(TRAIN_LAYOUTS))))


def lifetime(theta, frozen, ckpt, fam, sev, ep_seeds, ctrl_seed):
    import torch
    torch.set_num_threads(1)
    from p2_shifts import make_env_cfg, make_env
    from nmc.controllers.meta_plastic_v2 import MetaPlasticSNNv2
    env = make_env(fam, make_env_cfg(fam, sev, ONSET))
    ctrl = MetaPlasticSNNv2(ckpt, seed=ctrl_seed, theta=theta, frozen=bool(frozen))
    rets, succ, outc = [], [], []
    for s in ep_seeds:
        obs, _ = env.reset(seed=int(s))
        ctrl.reset_episode()
        R, coll = 0.0, ""
        while True:
            a = ctrl.act(obs)
            obs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, obs, term or trunc)
            R += r
            if info.get("collision"):
                coll = info.get("collision_kind") or "static"
            if term or trunc:
                break
        rets.append(R)
        succ.append(int(info["reached"]))
        outc.append("success" if info["reached"] else (f"coll_{coll}" if coll else
                    ("fall" if info.get("fell") else "timeout")))
    drift = 0.0 if frozen else ctrl.drift()
    env.close()
    del env, ctrl
    gc.collect()
    rets = np.array(rets)
    w = np.ones(len(rets)); w[len(rets) // 2:] = 2.0
    return float((w * rets).sum() / w.sum()), rets.tolist(), succ, outc, drift


def make_lifetimes(rng, n, K, seed_base, nets):
    lts = []
    for li in range(n):
        fam = FAMS[int(rng.integers(len(FAMS)))]
        sev = sample_lifetime(rng, fam)
        net = int(nets[int(rng.integers(len(nets)))])
        ep_seeds = [seed_base + 100 * li + k for k in range(K)]
        lts.append((fam, sev, net, ep_seeds, int(rng.integers(0, 2 ** 31 - 1))))
    return lts


def validate(args, theta, out):
    """Screening-only check of the final theta vs eta = 0 on fresh training-family lifetimes."""
    rng = np.random.default_rng(args.seed + 777)
    lts = []
    for v in range(args.val_lifetimes):
        lts += make_lifetimes(rng, 1, args.K_val, SEED_VAL + 1000 * v, args.nets)
    jobs = [(kind, li, lt) for li, lt in enumerate(lts) for kind in ("rule", "frozen")]
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(lifetime, theta, kind == "frozen", str(ROOT / NET_CKPT.format(net=lt[2])),
                          lt[0], lt[1], lt[3], lt[4]): (kind, li, lt) for kind, li, lt in jobs}
        for f in concurrent.futures.as_completed(futs):
            kind, li, lt = futs[f]
            score, rets, succ, outc, drift = f.result()
            rows.append({"arm": kind, "lifetime": li, "fam": lt[0], "sev": lt[1], "net": lt[2],
                         "fit": score, "succ": float(np.mean(succ)), "outcomes": outc,
                         "drift": drift, "rets": rets})
            print(f"  val {kind:6s} lt {li:2d} {lt[0]:11s} {lt[1]:+7.1f} net{lt[2]} fit {score:+.3f} "
                  f"succ {np.mean(succ):.2f} drift {drift:.4f}", flush=True)
    (out / "validation.json").write_text(json.dumps(rows, indent=1))
    by = {}
    for r in rows:
        by.setdefault(r["lifetime"], {})[r["arm"]] = r
    d_fit = [v["rule"]["fit"] - v["frozen"]["fit"] for v in by.values()]
    d_succ = [v["rule"]["succ"] - v["frozen"]["succ"] for v in by.values()]
    summ = {"n_lifetimes": len(by), "K": args.K_val, "fit_gain_mean": float(np.mean(d_fit)),
            "fit_gain_se": float(np.std(d_fit, ddof=1) / np.sqrt(len(d_fit))),
            "succ_gain_mean_pts": 100 * float(np.mean(d_succ)),
            "succ_gain_se_pts": 100 * float(np.std(d_succ, ddof=1) / np.sqrt(len(d_succ)))}
    for fam in FAMS:
        dd = [v["rule"]["succ"] - v["frozen"]["succ"] for v in by.values() if v["rule"]["fam"] == fam]
        summ[f"succ_gain_pts_{fam}"] = 100 * float(np.mean(dd)) if dd else None
    (out / "validation_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="ho-steer_bias_dr3")
    ap.add_argument("--nets", default="0,1,2")
    ap.add_argument("--gens", type=int, default=80)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--lifetimes", type=int, default=2)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--val-lifetimes", type=int, default=24)
    ap.add_argument("--K-val", type=int, default=10)
    ap.add_argument("--ckpt-template", default="")
    args = ap.parse_args()
    global NET_CKPT
    if args.ckpt_template:
        NET_CKPT = args.ckpt_template
    args.nets = [int(x) for x in args.nets.split(",")]
    from nmc.controllers.meta_plastic_v2 import default_theta, param_names
    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    names = param_names()
    state_path = out / "state.json"
    if args.validate:
        st = json.loads(state_path.read_text())
        return validate(args, np.array(st["theta"]), out)
    if state_path.exists():
        st = json.loads(state_path.read_text())
        theta, m, v, gen0 = np.array(st["theta"]), np.array(st["m"]), np.array(st["v"]), st["gen"] + 1
        print(f"resuming at gen {gen0}", flush=True)
    else:
        theta, m, v, gen0 = default_theta(), np.zeros(len(names)), np.zeros(len(names)), 0
        (out / "config.json").write_text(json.dumps({**vars(args), "net_ckpt": NET_CKPT}, indent=2))
    half = args.pop // 2
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for gen in range(gen0, args.gens):
            t0 = time.time()
            rng = np.random.default_rng([args.seed, gen])       # per-gen RNG -> exact resume
            lts = make_lifetimes(rng, args.lifetimes, args.K, SEED_ES + 1000 * gen, args.nets)
            eps = rng.standard_normal((half, len(names)))
            cands = [theta + args.sigma * e for e in eps] + [theta - args.sigma * e for e in eps]
            jobs = [("cand", ci, li, th, False, lt) for ci, th in enumerate(cands) for li, lt in enumerate(lts)]
            for li, lt in enumerate(lts):
                jobs += [("mean", -1, li, theta, False, lt), ("frozen", -1, li, theta, True, lt)]
            futs = {ex.submit(lifetime, th, fr, str(ROOT / NET_CKPT.format(net=lt[2])), lt[0], lt[1],
                              lt[3], lt[4]): (kind, ci, li) for kind, ci, li, th, fr, lt in jobs}
            fit = np.zeros((len(cands), len(lts)))
            ex_ = {"mean": [], "frozen": [], "mean_succ": [], "frozen_succ": [], "drift": []}
            for f in concurrent.futures.as_completed(futs):
                kind, ci, li = futs[f]
                score, rets, succ, outc, drift = f.result()
                if kind == "cand":
                    fit[ci, li] = score
                else:
                    ex_[kind].append(score)
                    ex_[kind + "_succ"].append(float(np.mean(succ)))
                    if kind == "mean":
                        ex_["drift"].append(drift)
            F = fit.mean(1)
            ranks = np.empty(len(F)); ranks[np.argsort(F)] = np.arange(len(F))
            shaped = ranks / (len(F) - 1) - 0.5
            g = ((shaped[:half] - shaped[half:])[:, None] * eps).sum(0) / (half * args.sigma)
            b1, b2 = 0.9, 0.999
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            mh, vh = m / (1 - b1 ** (gen + 1)), v / (1 - b2 ** (gen + 1))
            theta = theta + args.lr * mh / (np.sqrt(vh) + 1e-8)
            rec = {"gen": gen, "fit_mean": float(F.mean()), "fit_max": float(F.max()),
                   "mean_theta_fit": float(np.mean(ex_["mean"])), "frozen_fit": float(np.mean(ex_["frozen"])),
                   "gain_vs_frozen": float(np.mean(ex_["mean"]) - np.mean(ex_["frozen"])),
                   "mean_succ": float(np.mean(ex_["mean_succ"])), "frozen_succ": float(np.mean(ex_["frozen_succ"])),
                   "drift": float(np.mean(ex_["drift"])), "lifetimes": [(lt[0], lt[1], lt[2]) for lt in lts],
                   "theta": theta.tolist(), "sec": round(time.time() - t0, 1)}
            with open(out / "log.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            tmp = out / "state.tmp.json"
            tmp.write_text(json.dumps({"gen": gen, "theta": theta.tolist(), "m": m.tolist(), "v": v.tolist()}))
            tmp.replace(state_path)
            print(f"gen {gen:3d} pop {F.mean():+.3f}/{F.max():+.3f} mean {rec['mean_theta_fit']:+.3f} "
                  f"frozen {rec['frozen_fit']:+.3f} gain {rec['gain_vs_frozen']:+.3f} succ "
                  f"{rec['mean_succ']:.2f}/{rec['frozen_succ']:.2f} drift {rec['drift']:.4f} [{rec['sec']:.0f}s]",
                  flush=True)


if __name__ == "__main__":
    main()
