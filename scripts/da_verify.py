"""D-A verification of the device-aware e-prop wrapper (src/nmc/controllers/eprop_device.py).

1. Ideal-limit equivalence, open loop: 400 dataset observations (data/imitation_go2_dagger.npz,
   fixed random subset), learning ACTIVE (synthetic reward +0.02 if the action matches the expert
   label, else -0.01: the scale of the env's per-step progress reward), ideal EPropNavController vs device wrapper in the ideal limit
   (L=inf, nl 0, no noise, w2 = the ideal +-2 max|W| clip). Also N = 2^20 levels. Reports
   action agreement, the first mismatching step and max |W_dev - W_ideal| per step.
   Float-tolerance control ("1-ulp twin"): the ideal controller vs a copy whose plastic
   weights are moved by one ulp (np.nextafter). The online learning dynamics amplify any
   1e-16 difference exponentially, so the wrapper is judged against this twin: its weight
   deviation must follow the same round-off growth curve and its first action mismatch must
   come at a comparable step (2026-11-26: wrapper 265, twins 278-291).
2. Ideal-limit equivalence, closed loop: 2 episodes, sensor dropout 0.20 (P1 setting),
   identical seeds; per-step action sequences and outcomes compared.
3. Programming-only effect (no learning): device-programmed frozen vs the ideal numpy frozen
   forward on the same 400 observations (same encoder RNG) for each device configuration:
   action agreement and relative weight error per layer.
4. (--update-stats) Size of one per-decision e-prop update in units of one device level
   (|dW| / (2 Wr / (N-1)), N = 16, w1) on the same 400 observations, ideal e-prop; plus the
   1-ulp twin repeated with 4 random +-1-ulp sign patterns (spread of the first mismatch).

  python scripts/da_verify.py [--net 0] [--skip-closed] [--update-stats]
Writes archive/DA_device_plasticity/verify.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from nmc.controllers.eprop_snn import EPropNavController
from nmc.controllers.eprop_device import EPropDeviceController, parse_device_name

OUTD = ROOT / "archive" / "DA_device_plasticity"
KW = dict(eta=0.005, anchor=0.005, plastic_layers=(0, -1))


def ckpt(net):
    return str(ROOT / "assets" / "snn_seeds" / f"snn_seed{net}.pt")


def dev(name, net, seed):
    mode, cfg = parse_device_name(name)
    kw = dict(KW, eta=0.0) if mode == "Anchor" else KW
    return EPropDeviceController(ckpt(net), device=cfg, device_seed=(net, seed),
                                 learn=(mode != "Frozen"), seed=seed, **kw)


def dataset_obs(n=400):
    d = np.load(ROOT / "data" / "imitation_go2_dagger.npz")
    idx = np.sort(np.random.default_rng(0).choice(len(d["obs"]), n, replace=False))
    return d["obs"][idx], d["action"][idx]


R_HIT, R_MISS = 0.02, -0.01


def twin(net, seed):
    """Ideal e-prop with every plastic weight moved by one ulp (float-tolerance control)."""
    t = EPropNavController(ckpt(net), seed=seed, **KW)
    for i in t.plastic_layers:
        t.layers[i].W[...] = np.nextafter(t.layers[i].W, np.inf)
    return t


def open_loop(a, b, X, Y, learn=True):
    agree, first, md = 0, None, []
    for k in range(len(X)):
        ua, ub = a.act(X[k]), b.act(X[k])
        agree += int(ua == ub)
        if ua != ub and first is None:
            first = k
        if learn:
            nxt = X[k + 1] if k + 1 < len(X) else None
            a.observe(R_HIT if ua == Y[k] else R_MISS, nxt, nxt is None)
            b.observe(R_HIT if ub == Y[k] else R_MISS, nxt, nxt is None)
            md.append(max(float(np.abs(a.layers[i].W - b.layers[i].W).max()) for i in a.plastic_layers))
    out = {"agree": agree / len(X), "first_mismatch": first}
    if learn:
        md = np.array(md)
        out["max_abs_dW_at"] = {str(s): float(md[s]) for s in (0, 9, 49, 99, 199, len(md) - 1)}
        out["steps_dW_le_1e-12"] = int(np.argmax(md > 1e-12)) if (md > 1e-12).any() else len(md)
        out["ideal_rel_drift_L0"] = float(np.linalg.norm(a.layers[0].W - a.W0[0]) / np.linalg.norm(a.W0[0]))
    return out


def closed_loop(make_a, make_b, seeds):
    from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig
    env = Go2NavEnv(Go2NavConfig(shift_type="sensor", sensor_dropout_frac=0.2,
                                 sensor_dropout_start=8, shift_time_s=0.5, episode_len_s=60.0))
    out = []
    A, B = make_a(), make_b()                 # weights persist across the episodes, as in P1
    for s in seeds:
        res = []
        for ctrl in (A, B):
            obs, _ = env.reset(seed=s)
            acts = []
            while True:
                u = ctrl.act(obs)
                acts.append(u)
                obs2, r, te, tr, info = env.step(u)
                ctrl.observe(r, obs2, te or tr)
                obs = obs2
                if te or tr:
                    break
            res.append((acts, int(info["reached"]), int(info.get("collision", False))))
        (aa, ra, ca), (ab, rb, cb) = res
        n = min(len(aa), len(ab))
        out.append({"env_seed": s, "steps": [len(aa), len(ab)],
                    "identical_actions": aa == ab, "first_mismatch": first_div(aa, ab),
                    "agree_frac": float(np.mean([x == y for x, y in zip(aa[:n], ab[:n])])),
                    "reached": [ra, rb], "collision": [ca, cb]})
    maxdw = {f"L{i}": float(np.abs(A.layers[i].W - B.layers[i].W).max()) for i in A.plastic_layers}
    env.close()
    return {"episodes": out, "max_abs_dW_end": maxdw}


def first_div(a_acts, b_acts):
    for k, (x, y) in enumerate(zip(a_acts, b_acts)):
        if x != y:
            return k
    return None


def update_stats(net, seed, X, Y):
    a = EPropNavController(ckpt(net), seed=seed, **KW)
    step = {i: 2 * float(np.abs(a.W0[i]).max()) / 15 for i in a.plastic_layers}
    q = {i: [] for i in a.plastic_layers}
    for i in a.plastic_layers:
        L = a.layers[i]
        orig = L.consolidate

        def wrapped(sig, anchor=0.0, W0=None, L=L, i=i, orig=orig):
            W = L.W.copy()
            orig(sig, anchor=anchor, W0=W0)
            q[i].append(np.abs(L.W - W).ravel() / step[i])
        L.consolidate = wrapped
    for k in range(len(X)):
        u = a.act(X[k])
        nxt = X[k + 1] if k + 1 < len(X) else None
        a.observe(R_HIT if u == Y[k] else R_MISS, nxt, nxt is None)
    out = {}
    for i in a.plastic_layers:
        v = np.concatenate(q[i])
        out[f"L{i}"] = {"median": float(np.median(v)), "p99": float(np.percentile(v, 99)),
                        "max": float(v.max()), "frac_ge_half_level": float((v >= 0.5).mean())}
    firsts = []
    for r in range(4):
        b = EPropNavController(ckpt(net), seed=seed, **KW)
        rng = np.random.default_rng(r)
        for i in b.plastic_layers:
            W = b.layers[i].W
            b.layers[i].W[...] = np.where(rng.random(W.shape) < 0.5, np.nextafter(W, np.inf),
                                          np.nextafter(W, -np.inf))
        firsts.append(open_loop(EPropNavController(ckpt(net), seed=seed, **KW), b, X, Y)["first_mismatch"])
    res = {"update_in_levels_L16": out, "twin_first_mismatch_random_signs": firsts}
    print(res, flush=True)
    (OUTD / "verify_update_stats.json").write_text(json.dumps(res, indent=1))


PROG_CONFIGS = ["Frozen dev Linf SNN", "Frozen dev L64 SNN", "Frozen dev L32 SNN",
                "Frozen dev L16 SNN", "Frozen dev L8 SNN",
                "Frozen dev L16 nl2 s2 d5 SNN", "Frozen dev L8 nl3 s5 d5 SNN",
                "Frozen dev L16 w2 SNN", "Frozen dev L16 w0.7 SNN", "Frozen dev L16 w0.5 SNN",
                "Frozen dev L8 w0.5 SNN", "Frozen dev L32 nl2 s2 d5 SNN",
                "Frozen dev L64 nl2 s2 d5 SNN", "Frozen dev L16 s1 SNN", "Frozen dev L16 s5 SNN"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--skip-closed", action="store_true")
    ap.add_argument("--update-stats", action="store_true")
    args = ap.parse_args()
    net, seed = args.net, args.seed
    X, Y = dataset_obs()
    res = {"net": net, "seed": seed}
    if args.update_stats:
        update_stats(net, seed, X, Y)
        return

    for name in ["1-ulp twin", "e-prop dev Linf w2 SNN", "e-prop dev L1048576 w2 SNN"]:
        a = EPropNavController(ckpt(net), seed=seed, **KW)
        b = twin(net, seed) if name == "1-ulp twin" else dev(name, net, seed)
        res[f"open_loop[{name}]"] = r = open_loop(a, b, X, Y)
        print(name, r, flush=True)

    rows = []
    for name in PROG_CONFIGS:
        accs, errs = [], []
        for s in range(3):                     # 3 device draws (units)
            a = EPropNavController(ckpt(net), seed=seed + s, **KW)
            b = dev(name, net, seed + s)
            r = open_loop(a, b, X, Y, learn=False)
            accs.append(r["agree"])
            errs.append({f"L{i}": float(np.sqrt(np.mean((b.layers[i].W - b.W0[i]) ** 2))
                                        / np.sqrt(np.mean(b.W0[i] ** 2))) for i in b.plastic_layers})
        row = {"config": name, "agree_mean": float(np.mean(accs)), "agree_min": float(np.min(accs)),
               "rel_rmse_L0": float(np.mean([e["L0"] for e in errs])),
               "rel_rmse_L2": float(np.mean([e["L2"] for e in errs]))}
        rows.append(row)
        print(row, flush=True)
    res["programming"] = rows

    if not args.skip_closed:
        for nm, mk in [("e-prop dev Linf w2 SNN", lambda: dev("e-prop dev Linf w2 SNN", net, seed)),
                       ("1-ulp twin", lambda: twin(net, seed))]:
            r = closed_loop(lambda: EPropNavController(ckpt(net), seed=seed, **KW), mk,
                            [seed * 100 + 0, seed * 100 + 1])
            res[f"closed_loop[{nm}]"] = r
            print(nm, {k: v for k, v in r.items()}, flush=True)

    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "verify.json").write_text(json.dumps(res, indent=1))
    print("->", OUTD / "verify.json")


if __name__ == "__main__":
    main()
