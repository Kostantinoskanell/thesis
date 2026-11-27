"""S4' encoder arm on the TRAINED fault families (T2 evaluation protocol, scripts/t2_eval_students.py):
every seed s gets one fault sampled from s (nmc.envs.faults.sample_fault: p_none 0.2, dropout /
sensor_bias / sensor_range / goal_drift, onset uniform in [0, 36] s), applied to the observation;
env.reset(seed=s). One episode per (arm, net, seed); paired over (net, seed).
The controller is nmc.controllers.snn_v2 (SNNv2Controller path == the evaluator's Student for SNN v2,
scripts/p2_verify_controllers.py).

  python scripts/s4_t2faults.py --arms "Frozen ASD SNNv2@a1,Frozen ASD SNNv2" --workers 2
Output: archive/S4_homeostatic_gate/runs/asd_trained_faults/episodes_asd_trained_faults.csv
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
S4 = ROOT / "archive" / "S4_homeostatic_gate"
OUTD = S4 / "runs" / "asd_trained_faults"
FIELDS = ["controller", "net", "seed", "family", "severity", "onset", "reached", "collision",
          "collision_kind", "fell", "steps", "input_events_per_decision", "theta_rel_mean"]


def arm_params(arm):
    pr = json.loads((S4 / "preregistration.json").read_text())
    fix = pr["encoder_arm"]["fixed"]
    if arm.endswith("@a1"):
        return {"a": 1.0, **fix}
    if arm == "Frozen ASD SNNv2":
        return dict(json.loads((S4 / "asd_choice.json").read_text())["params"])
    raise SystemExit(f"unknown arm {arm}")


def run(arm, net, seed, params):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig
    from nmc.envs.faults import sample_fault, apply_fault
    from nmc.controllers.snn_v2 import build_controller, snn_v2_path
    f = sample_fault(np.random.default_rng(seed))
    env = Go2NavEnv(Go2NavConfig(shift_time_s=1e9, episode_len_s=60.0))
    obs, _ = env.reset(seed=seed)
    ctrl = build_controller(arm.split("@")[0], snn_v2_path(net), seed=seed, **params)
    ctrl.reset_episode()
    k, coll, kind = 0, False, ""
    while True:
        a = ctrl.act(apply_fault(obs, f, k))
        obs, r, term, trunc, info = env.step(a)
        ctrl.observe(r, obs, term or trunc)
        k += 1
        if info.get("collision"):
            coll, kind = True, info.get("collision_kind") or ""
        if term or trunc:
            break
    env.close()
    w = ctrl.weight_norms()
    return {"controller": arm, "net": net, "seed": seed, "family": f.family,
            "severity": round(f.severity, 3), "onset": f.onset, "reached": int(bool(info.get("reached"))),
            "collision": int(coll), "collision_kind": kind, "fell": int(bool(info.get("fell"))),
            "steps": k, **{x: round(w[x], 5) for x in ("input_events_per_decision", "theta_rel_mean")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True)
    ap.add_argument("--seed0", type=int, default=30000)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    OUTD.mkdir(parents=True, exist_ok=True)
    out = OUTD / "episodes_asd_trained_faults.csv"
    done = set()
    if out.exists():
        with open(out) as fh:
            done = {(r["controller"], int(r["net"]), int(r["seed"])) for r in csv.DictReader(fh)}
    else:
        with open(out, "w", newline="") as fh:
            csv.DictWriter(fh, FIELDS).writeheader()
    arms = args.arms.split(",")
    P = {a: arm_params(a) for a in arms}
    todo = [(a, n, s) for s in range(args.seed0, args.seed0 + args.n) for n in (0, 1, 2) for a in arms
            if (a, n, s) not in done]
    print(f"{len(todo)} episodes to run", flush=True)
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        futs = [pool.submit(run, a, n, s, P[a]) for a, n, s in todo]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            r = f.result()
            with open(out, "a", newline="") as fh:
                csv.DictWriter(fh, FIELDS).writerow(r)
            if (i + 1) % 25 == 0:
                print(f"  [{i + 1}/{len(todo)}]", flush=True)


if __name__ == "__main__":
    main()
