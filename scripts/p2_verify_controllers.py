"""P2 task 2 verification -- the SNN v2 plasticity controllers vs the evaluator's Student.

  --equiv  (a) >= 400 real observations: closed-loop episodes of the frozen evaluator Student
               on faulted evaluation seeds (faults from nmc.envs.faults, as
               scripts/t2_eval_students.py) are recorded (corrupted obs, reward, next obs,
               done). Every controller, with its learning rate at 0 and ONE instance across
               all episodes (encoder reset only through observe(done=True)), is fed the same
               sequence and its action and membrane logits are compared with a fresh Student
               per episode (bitwise).
           (b) 3 full closed-loop episodes per controller: the evaluator loop with the
               controller driving (one instance across the 3 episodes, observe() called with
               the env reward) vs the Student driving; action sequences and outcomes compared.
  --smoke  2 episodes per controller with sensor dropout 0.20 (P1 fault, onset 0.5 s, beams
           8-13) at the runner's default learning rates; weight-change norms per episode.
           Also the P1 e-prop controller on the old ALIF nets, for the update-size reference.
Writes archive/P2_snn_v2/verify_controllers.txt (and smoke_controllers.json).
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

torch.set_num_threads(1)
OUT = ROOT / "archive" / "P2_snn_v2"
SRC = {0: "assets/t2/s3/s5/seq_T5_reset_dm_sd_s5r2.pt",
       1: "assets/t2/s3/s5/seq_T5_reset_dm_sd_seed1_s5r2.pt",
       2: "assets/t2/s3/s5/seq_T5_reset_dm_sd_seed2_s5r2.pt"}
LR0 = {"Frozen SNNv2": {},
       "e-prop SNNv2": {"eta": 0.0, "anchor": 0.005},
       "e-prop shufTD SNNv2": {"eta": 0.0, "anchor": 0.005},
       "e-prop epreset SNNv2": {"eta": 0.0, "anchor": 0.005},
       "R-STDP SNNv2": {"eta": 0.0, "anchor": 0.005},
       "ThreshAdapt SNNv2": {"eta": 0.0}}


class CapStudent:
    """t2_eval_students.Student with its network output captured (forward untouched)."""

    def __init__(self, net_idx, seed):
        from t2_eval_students import Student
        self.st = Student("snn:" + SRC[net_idx], seed)
        self.out = None
        fwd = self.st.net.forward

        def cap(x, *a, **k):
            r = fwd(x, *a, **k)
            self.out = r[0].clone()
            return r
        self.st.net.forward = cap

    def act(self, o):
        return self.st.act(o)


def record_episodes(net_idx, seeds):
    """Closed-loop Student episodes; returns list of episodes [(obs_c, r, next_obs_c, done)]."""
    from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig
    from nmc.envs.faults import sample_fault, apply_fault
    eps = []
    for s in seeds:
        f = sample_fault(np.random.default_rng(s))
        env = Go2NavEnv(Go2NavConfig(shift_time_s=1e9, episode_len_s=60.0))
        obs, _ = env.reset(seed=s)
        st = CapStudent(net_idx, s)
        k, steps = 0, []
        oc = apply_fault(obs, f, k)
        while True:
            a = st.act(oc)
            obs, r, term, trunc, info = env.step(a)
            k += 1
            noc = apply_fault(obs, f, k)
            steps.append((oc, float(r), noc, bool(term or trunc)))
            oc = noc
            if term or trunc:
                break
        env.close()
        eps.append({"seed": s, "family": f.family, "steps": steps})
    return eps


def equiv_obs(net_idx, eps, lines):
    from nmc.controllers.snn_v2 import build_controller, snn_v2_path
    n_obs = sum(len(e["steps"]) for e in eps)
    for name, kw in LR0.items():
        ctrl = build_controller(name, snn_v2_path(net_idx), seed=0, **kw)
        same_a = same_l = 0
        maxdiff = 0.0
        for e in eps:
            st = CapStudent(net_idx, e["seed"])           # fresh Student per episode
            for oc, r, noc, done in e["steps"]:
                a_s = st.act(oc)
                a_c = ctrl.act(oc)
                ls = (st.out[0] / st.st.T).double().numpy()
                lc = ctrl.logits()
                same_a += int(a_s == a_c)
                same_l += int(np.array_equal(ls, lc))
                maxdiff = max(maxdiff, float(np.abs(ls - lc).max()))
                ctrl.observe(r, noc, done)                # exercises the learning path (lr 0)
        wn = ctrl.weight_norms()
        wmax = max([v for k, v in wn.items() if k.startswith(("dW_", "dth_l2"))], default=0.0)
        lines.append(f"net {net_idx} | {name:22s} | {n_obs} obs ({len(eps)} episodes, one instance) | "
                     f"actions identical {same_a}/{n_obs} | logits bit-identical {same_l}/{n_obs} | "
                     f"max |dlogit| {maxdiff:.3g} | max ||W-W0|| / ||dth|| after {n_obs} updates {wmax:.3g}")
        print(lines[-1], flush=True)


def equiv_closed_loop(net_idx, seeds, lines):
    from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig
    from nmc.envs.faults import sample_fault, apply_fault
    from nmc.controllers.snn_v2 import build_controller, snn_v2_path

    def run(driver_factory, persistent):
        ctrl = driver_factory() if persistent else None
        res = []
        for s in seeds:
            f = sample_fault(np.random.default_rng(s))
            env = Go2NavEnv(Go2NavConfig(shift_time_s=1e9, episode_len_s=60.0))
            obs, _ = env.reset(seed=s)
            d = ctrl if persistent else driver_factory(s)
            k, acts = 0, []
            while True:
                a = d.act(apply_fault(obs, f, k))
                obs, r, term, trunc, info = env.step(a)
                k += 1
                if persistent:
                    d.observe(r, apply_fault(obs, f, k), term or trunc)
                acts.append(a)
                if term or trunc:
                    break
            env.close()
            res.append({"actions": acts, "reached": int(bool(info.get("reached"))),
                        "kind": info.get("collision_kind") or "", "steps": k})
        return res

    ref = run(lambda s: CapStudent(net_idx, s), persistent=False)
    for name, kw in LR0.items():
        got = run(lambda: build_controller(name, snn_v2_path(net_idx), seed=0, **kw), persistent=True)
        ok = [g["actions"] == r["actions"] and g["reached"] == r["reached"] and g["kind"] == r["kind"]
              for g, r in zip(got, ref)]
        lines.append(f"net {net_idx} | {name:22s} | closed loop seeds {seeds} | identical episodes "
                     f"{sum(ok)}/{len(ok)} | steps {[g['steps'] for g in got]} vs Student "
                     f"{[r['steps'] for r in ref]} | reached {[g['reached'] for g in got]}")
        print(lines[-1], flush=True)


def smoke():
    from p2_runner import CTRL_PARAMS, params_for
    from p2_shifts import make_env_cfg, make_env
    from nmc.controllers.snn_v2 import build_controller, snn_v2_path
    cfg = make_env_cfg("sensor", 0.20)
    res = {}
    names = list(CTRL_PARAMS)
    for name in names + ["P1 e-prop (old ALIF net 0, reference)"]:
        env = make_env("sensor", cfg)
        if name.startswith("P1"):
            from nmc.controllers.eprop_snn import EPropNavController
            ctrl = EPropNavController(str(ROOT / "assets/snn_seeds/snn_seed0.pt"), seed=7000, eta=0.005,
                                      anchor=0.005, plastic_layers=(0, -1))
        else:
            ctrl = build_controller(name.split("@")[0], snn_v2_path(0), seed=7000,
                                    **params_for(name, {}))
        res[name] = []
        for ep in range(2):
            t0 = time.time()
            obs, _ = env.reset(seed=7000 * 100 + ep)
            if hasattr(ctrl, "reset_episode"):
                ctrl.reset_episode()
            steps = 0
            while True:
                a = ctrl.act(obs)
                nobs, r, term, trunc, info = env.step(a)
                ctrl.observe(r, nobs, term or trunc)
                obs = nobs
                steps += 1
                if term or trunc:
                    break
            if hasattr(ctrl, "weight_norms"):
                wn = ctrl.weight_norms()
            else:   # P1 e-prop
                wn = {}
                for i, W0 in ctrl.W0.items():
                    n = float(np.linalg.norm(ctrl.layers[i].W - W0))
                    wn[f"dW_L{i}"] = n
                    wn[f"dWrel_L{i}"] = n / float(np.linalg.norm(W0))
            finite = all(np.isfinite(v) for v in wn.values())
            if hasattr(ctrl, "W"):
                finite = finite and all(np.isfinite(W).all() for W in ctrl.W.values())
            res[name].append({"ep": ep, "steps": steps, "reached": int(info["reached"]),
                              "kind": info.get("collision_kind") or "", "sec": round(time.time() - t0, 1),
                              "finite": bool(finite), **{k: float(v) for k, v in wn.items()}})
            print(name, res[name][-1], flush=True)
        env.close()
    (OUT / "smoke_controllers.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--equiv", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--nets", default="0")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.equiv:
        lines = ["# SNN v2 controllers vs scripts/t2_eval_students.Student (learning rate 0)",
                 "# observations: closed-loop Student episodes on faulted eval seeds; controllers keep "
                 "ONE instance across episodes (encoder reset via observe(done=True) only)"]
        for n in [int(x) for x in a.nets.split(",")]:
            eps = record_episodes(n, [30000, 30002, 30003])
            lines.append(f"net {n}: recorded episodes {[(e['seed'], e['family'], len(e['steps'])) for e in eps]}")
            equiv_obs(n, eps, lines)
            equiv_closed_loop(n, [30004, 30005, 30006], lines)
        (OUT / "verify_controllers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if a.smoke:
        smoke()


if __name__ == "__main__":
    main()
