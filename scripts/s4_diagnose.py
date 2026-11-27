"""S4' (archive/S4_homeostatic_gate): diagnose WHY ThreshAdapt (M14, eta 2^-10) hurts under
steer_bias, on SCREENING units only (R4 screen seeds 50000+, P3 eta-screening trap layouts).

Per decision it logs, for Frozen SNNv2 and ThreshAdapt SNNv2 (eta_choice.json parameters):
  min LiDAR range (all rays / front rays 12-20), heading error, measured yaw rate, action,
  per-layer mean rate, signed mean and |mean| of the threshold shifts, input events,
  and -- for ThreshAdapt -- the COUNTERFACTUAL action/logits of the same input with the
  thresholds reset to v_th0 (dth = 0). Disagreement between the two, conditioned on obstacle
  proximity, measures directly whether the adapted thresholds make the net respond differently
  (e.g. less) to near obstacles in the very states it visits.
At the end of every unit the per-neuron dth vectors are saved, so their correlation with the
neurons' input weights (yaw-rate channel w_on/w_off, event channels, nearness) can be checked.

  python scripts/s4_diagnose.py --out archive/S4_homeostatic_gate/diagnosis --workers 2
Output: <out>/trace_<arm>_<shift>_net<n>_seed<s>.npz, <out>/summary.csv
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
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

ETA_CHOICE = ROOT / "archive" / "P3_adaptation" / "eta_choice.json"
FRONT = slice(12, 21)          # rays 12..20 (ray 16 = straight ahead, +-45 deg)


def unit_list(n_seeds: int):
    from p3_runner import spec_of, SCREEN_TRAP, SCREEN_TRAP_SEED0
    from p2_shifts import R4_CHOSEN
    units = []
    for s in range(50000, 50000 + n_seeds):
        for n in (0, 1, 2):
            units.append(("none", n, s, spec_of("none", 0.0)))
            units.append(("steer_bias", n, s, spec_of("steer_bias", R4_CHOSEN["steer_bias"])))
            units.append(("cmd_latency", n, s, spec_of("cmd_latency", R4_CHOSEN["cmd_latency"])))
    # trap screening layouts: one U, one end gap, one door, one V per net-pair (6 of the 12)
    for i in (0, 2, 4, 5, 8, 11):
        L, n = SCREEN_TRAP[i]
        sp = spec_of("trap", L)
        sp["layout"] = "random"
        units.append(("trap", n, SCREEN_TRAP_SEED0 + i, sp))
    return units


def run_unit(arm, shift, net, seed, spec, n_eps, out_dir):
    import torch
    torch.set_num_threads(1)
    from p2_shifts import make_env_cfg, make_env
    from p2_runner import env_seed_of
    from nmc.controllers.snn_v2 import build_controller, snn_v2_path
    params = {}
    if arm == "ThreshAdapt SNNv2":
        params = dict(json.loads(ETA_CHOICE.read_text())["chosen_params"]["ThreshAdapt"])
    ctrl = build_controller(arm, snn_v2_path(net), seed=seed, **params)
    ta = hasattr(ctrl, "dth")
    cfg = make_env_cfg(spec["shift"], spec["severity"], spec["onset_s"], **spec["params"])
    env = make_env(spec["shift"], cfg)
    rec = {k: [] for k in ("ep", "k", "minr", "minr_front", "head", "omega", "a", "a_cf",
                           "logit_margin", "rate0", "rate1", "dth0", "dth1", "adth0", "adth1",
                           "events", "reward")}
    outcomes = []
    for ep in range(n_eps):
        es = env_seed_of(seed, ep, spec["layout"], spec["layout_id"], spec["layout_map"])
        obs, _ = env.reset(seed=es)
        ctrl.reset_episode()
        k = 0
        coll, kind = False, ""
        while True:
            ev0 = ctrl.input_events
            # ---- act, with the counterfactual (dth = 0) forward on the identical input
            r = ctrl._encode(obs)
            x = torch.as_tensor(r).unsqueeze(1)
            with torch.no_grad():
                out_sum, spikes = ctrl.net(x)
                a_cf = -1
                if ta:
                    saved = {l: ctrl.net.lif[l].v_th for l in ctrl.layers}
                    for l in ctrl.layers:
                        ctrl.net.lif[l].v_th = torch.as_tensor(ctrl.v0[l] + 0 * ctrl.dth[l],
                                                               dtype=torch.float32)
                    out_cf, _ = ctrl.net(x)
                    for l in ctrl.layers:
                        ctrl.net.lif[l].v_th = saved[l]
                    a_cf = int(ctrl.net.decode(out_cf))
            ctrl._account(r, spikes)
            a = ctrl.net.decode(out_sum)
            ctrl._last = {"obs": np.asarray(obs, dtype=np.float64), "out_sum": out_sum,
                          "spikes": spikes, "rec": None, "action": a}
            lg = np.sort((out_sum[0] / ctrl.T).double().numpy())
            rates = [float(torch.stack([s[l][0] for s in spikes]).sum(0).mean()) / ctrl.T
                     for l in (0, 1)]
            nobs, rew, term, trunc, info = env.step(a)
            ctrl.observe(rew, nobs, term or trunc)
            o = np.asarray(obs)
            rec["ep"].append(ep); rec["k"].append(k)
            rec["minr"].append(float(o[:32].min() * 8)); rec["minr_front"].append(float(o[FRONT].min() * 8))
            rec["head"].append(float(o[34])); rec["omega"].append(float(o[36]))
            rec["a"].append(int(a)); rec["a_cf"].append(a_cf)
            rec["logit_margin"].append(float(lg[-1] - lg[-2]))
            rec["rate0"].append(rates[0]); rec["rate1"].append(rates[1])
            for l in (0, 1):
                d = ctrl.dth[l] if ta else np.zeros(1)
                rec[f"dth{l}"].append(float(d.mean())); rec[f"adth{l}"].append(float(np.abs(d).mean()))
            rec["events"].append(ctrl.input_events - ev0)
            rec["reward"].append(float(rew))
            obs = nobs
            k += 1
            if info.get("collision"):
                coll, kind = True, info.get("collision_kind") or ""
            if term or trunc:
                break
        outcomes.append({"arm": arm, "shift": shift, "net": net, "seed": seed, "ep": ep,
                         "reached": int(info["reached"]), "collision": int(coll),
                         "collision_kind": kind, "steps": k})
    env.close()
    fn = Path(out_dir) / f"trace_{arm.split()[0]}_{shift}_net{net}_seed{seed}.npz"
    extra = {}
    if ta:
        extra = {f"dth_final_L{l}": ctrl.dth[l] for l in ctrl.layers}
        extra.update({f"rbar_final_L{l}": ctrl.rbar[l] for l in ctrl.layers})
    np.savez_compressed(fn, **{k: np.asarray(v) for k, v in rec.items()}, **extra)
    return outcomes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--eps", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    units = unit_list(args.seeds)
    arms = ["Frozen SNNv2", "ThreshAdapt SNNv2"]
    summ = out / "summary.csv"
    done = set()
    if summ.exists():
        with open(summ) as f:
            for r in csv.DictReader(f):
                done.add((r["arm"], r["shift"], int(r["net"]), int(r["seed"])))
    else:
        with open(summ, "w", newline="") as f:
            csv.DictWriter(f, ["arm", "shift", "net", "seed", "ep", "reached", "collision",
                               "collision_kind", "steps"]).writeheader()
    todo = [(a, sh, n, s, sp) for sh, n, s, sp in units for a in arms if (a, sh, n, s) not in done]
    print(f"{len(todo)} unit-arms to run", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_unit, a, sh, n, s, sp, args.eps, str(out)) for a, sh, n, s, sp in todo]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            rows = f.result()
            with open(summ, "a", newline="") as fh:
                w = csv.DictWriter(fh, list(rows[0]))
                w.writerows(rows)
            r0 = rows[0]
            print(f"[{i + 1}/{len(todo)}] {r0['arm']} {r0['shift']} net{r0['net']} seed{r0['seed']}: "
                  f"{np.mean([r['reached'] for r in rows]):.2f}", flush=True)


if __name__ == "__main__":
    main()
