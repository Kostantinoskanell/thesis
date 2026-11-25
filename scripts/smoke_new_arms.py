"""M14 smoke test: one short closed-loop episode per new arm, single process.

For each new controller (ThreshAdapt SNN, e-prop readout SNN, Meta SNN eta0, Meta SNN
shufmod) runs ONE episode of <= --steps decisions on net 0 with LiDAR dropout (P1
severity 0.20, beams 8..) injected at decision ~--shift-step, and prints evidence that
the mechanism is active: hidden spike rates before/after the fault, threshold shift,
||W - W0|| per plastic layer, and how many decisions differ from the Frozen SNN fed the
same observations (open-loop replay, so no extra simulation).

Meta arms: if --theta is not given, the M10 ES starting point default_theta() (R-STDP-
like) is used, because no meta-trained theta exists yet. A replay of the UNshuffled Meta
SNN on the same (obs, reward) stream is included as the reference for 'shufmod'.

Run: python scripts/smoke_new_arms.py         (writes archive/M14_new_arms/smoke_trace.npz)
Plot: python scripts/m14_plot_mechanism.py
"""
from __future__ import annotations

import argparse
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
import torch

import powered_retest as P
from nmc.controllers.meta_plastic import default_theta
from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig

OUT = ROOT / "archive" / "M14_new_arms"
ARMS = ["ThreshAdapt SNN", "e-prop readout SNN", "Meta SNN eta0", "Meta SNN shufmod"]


def wnorms(ctrl) -> dict:
    return P.plastic_norms(ctrl)


def snapshot(ctrl):
    return [s for s in ctrl.layer_spikes], [n for n in ctrl.layer_slots]


def rates_between(a, b):
    (s0, n0), (s1, n1) = a, b
    return [(x1 - x0) / max(m1 - m0, 1) for x0, x1, m0, m1 in zip(s0, s1, n0, n1)]


def run_arm(name, args, theta):
    torch.set_num_threads(1)
    P.EXTRA.update({"theta": theta, "weight_log": True})
    cfg = Go2NavConfig(shift_type="sensor", sensor_dropout_frac=0.20, sensor_dropout_start=8,
                       shift_time_s=args.shift_step / 25.0, episode_len_s=args.steps / 25.0)
    env = Go2NavEnv(cfg)
    ctrl = P.build(name, args.net, args.seed)
    if name == "ThreshAdapt SNN":
        ctrl.log = True
    obs, _ = env.reset(seed=args.seed * 100)
    rec = {"obs": [], "act": [], "rew": [], "done": [], "phase": [], "norms": []}
    snap0, snap_shift, shift_at = snapshot(ctrl), None, None
    t0 = time.time()
    while True:
        a = ctrl.act(obs)
        nobs, r, term, trunc, info = env.step(a)
        ctrl.observe(r, nobs, term or trunc)
        rec["obs"].append(np.asarray(obs, dtype=np.float64)); rec["act"].append(a)
        rec["rew"].append(r); rec["done"].append(term or trunc); rec["phase"].append(info["phase"])
        rec["norms"].append(wnorms(ctrl))
        if shift_at is None and info["phase"] == 2:
            # obs returned by THIS step is the first faulty one -> next decision sees it
            shift_at, snap_shift = len(rec["act"]), snapshot(ctrl)
        obs = nobs
        if term or trunc:
            break
    env.close()
    end = "reached" if info["reached"] else ("collision" if info["collision"] else
                                              ("fell" if info.get("fell") else "timeout"))
    pre = rates_between(snap0, snap_shift) if snap_shift else None
    post = rates_between(snap_shift, snapshot(ctrl)) if snap_shift else None
    return ctrl, rec, shift_at, pre, post, end, time.time() - t0


def replay(name, theta, args, rec, mod_shuffle=None):
    """Open-loop replay of a controller on a recorded (obs, reward) stream -> actions, norms."""
    P.EXTRA.update({"theta": theta})
    if name == "Frozen SNN":
        ctrl = P.build("Frozen SNN", args.net, args.seed)
    else:   # unshuffled Meta SNN reference, logging on
        from nmc.controllers.meta_plastic import MetaPlasticSNNController
        model, T = P.load_net(args.net)
        ctrl = MetaPlasticSNNController(model, np.asarray(theta), n_steps=T, seed=args.seed,
                                        mod_shuffle=mod_shuffle, log_weights=True)
    acts, norms = [], []
    obs = rec["obs"]
    for k in range(len(obs)):
        acts.append(ctrl.act(obs[k]))
        nobs = obs[k + 1] if k + 1 < len(obs) else obs[k]
        ctrl.observe(rec["rew"][k], nobs, rec["done"][k])
        norms.append(P.plastic_norms(ctrl) if name != "Frozen SNN" else {})
    return np.array(acts), norms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--shift-step", type=int, default=60)
    ap.add_argument("--theta", default="", help="JSON with 'theta' (default: default_theta())")
    args = ap.parse_args()
    theta = (json.loads(Path(args.theta).read_text())["theta"] if args.theta
             else default_theta().tolist())
    OUT.mkdir(parents=True, exist_ok=True)
    save = {"shift_step_cfg": args.shift_step}
    print(f"net{args.net} seed{args.seed} env seed {args.seed * 100}; sensor dropout 0.20 "
          f"(beams 8..) at decision ~{args.shift_step}; <= {args.steps} decisions; theta = "
          f"{'file ' + args.theta if args.theta else 'default_theta() (no meta-trained theta yet)'}")
    for name in ARMS:
        ctrl, rec, sh, pre, post, end, sec = run_arm(name, args, theta)
        key = name.replace(" ", "_").replace("-", "")
        n = len(rec["act"])
        fz_acts, _ = replay("Frozen SNN", theta, args, rec)
        acts = np.array(rec["act"])
        diff = acts != fz_acts
        print(f"\n== {name}: {n} decisions, ended '{end}', fault at decision {sh}, {sec:.1f} s")
        if pre:
            print("   hidden/readout rates pre-fault : " + ", ".join(f"L{i} {r:.4f}" for i, r in enumerate(pre)))
            print("   hidden/readout rates post-fault: " + ", ".join(f"L{i} {r:.4f}" for i, r in enumerate(post)))
        sh_i = sh if sh is not None else n
        print(f"   decisions differing from Frozen SNN replay: {int(diff[:sh_i].sum())}/{sh_i} pre-fault, "
              f"{int(diff[sh_i:].sum())}/{n - sh_i} post-fault")
        fin = rec["norms"][-1]
        mid = rec["norms"][sh_i - 1] if sh_i >= 1 else {}
        print("   at fault onset: " + ", ".join(f"{k}={v:.4g}" for k, v in mid.items()))
        print("   at end        : " + ", ".join(f"{k}={v:.4g}" for k, v in fin.items()))
        if name == "ThreshAdapt SNN":
            tr = ctrl.trace
            for l in ctrl.layers:
                print(f"   L{l}: clean target rate r* mean {ctrl.r_star[l].mean():.4f} "
                      f"(sigma* mean {ctrl.sigma[l].mean():.4f}); final dth mean {ctrl.dth[l].mean():+.4f}, "
                      f"min {ctrl.dth[l].min():+.4f}, max {ctrl.dth[l].max():+.4f}, "
                      f"saturated {np.mean(np.abs(ctrl.dth[l]) >= ctrl.dmax - 1e-12):.3f}")
            for k in tr[0]:
                save[f"{key}__{k}"] = np.array([t[k] for t in tr])
        if name == "Meta SNN eta0":
            print(f"   bit-exact vs Frozen SNN (same obs): {bool((~diff).all())}; max|dW| {ctrl.max_dw:.3g}")
        if name == "Meta SNN shufmod":
            ref_acts, ref_norms = replay("Meta SNN", theta, args, rec)
            print("   reference (true modulator, open-loop replay) at end: " +
                  ", ".join(f"{k}={v:.4g}" for k, v in ref_norms[-1].items()))
            for k in ref_norms[0]:
                save[f"Meta_SNN_ref__{k}"] = np.array([d[k] for d in ref_norms])
            print(f"   weight_log (per-episode logger): {ctrl.weight_log}")
        for k in rec["norms"][0]:
            save[f"{key}__{k}"] = np.array([d[k] for d in rec["norms"]])
        save[f"{key}__shift_at"] = np.array(-1 if sh is None else sh)
        save[f"{key}__diff_vs_frozen"] = diff.astype(np.int8)
        save[f"{key}__phase"] = np.array(rec["phase"])
        save[f"{key}__end"] = np.array(end)
    np.savez(OUT / "smoke_trace.npz", **save)
    print(f"\nsaved {OUT / 'smoke_trace.npz'}")


if __name__ == "__main__":
    main()
