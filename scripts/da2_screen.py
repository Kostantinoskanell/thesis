"""D-A2 screening: choose the accumulator (buffer) width on SCREENING units only.

Pre-registered rule (archive/DA2_accumulate_write/preregistration.json, section "screening"):
  * closed loop, the float-buffer arm "e-prop dev <device> acc0 SNN" on screening units
    (nets 0-2 x seeds 6000-6001, 10 episodes, sensor dropout 0.20) -- seeds never evaluated;
  * at every consolidate the exact same update stream q (nominal device steps) is also fed to
    digital shadow buffers of width b in CANDIDATES (stochastic rounding into the buffer,
    theta = 0.5, the production code DeviceArray._accumulate); a shadow does not touch the
    devices, so all candidates see the identical stream;
  * metric per (unit, layer, b): relative error of the integrated digital update
        E_b = || (sum n_b + acc_b) - (sum n_ref + acc_ref) ||_F / || sum n_ref + acc_ref ||_F
    where ref = the float buffer (= exact integral of q), measured at the end of the run;
    plus the fraction of written pulses that differ, sum|N_b - N_ref| / sum|N_ref|;
  * choice: the smallest b with E_b <= 0.05 on every screening unit, both plastic layers and
    both devices; if none passes, acc0 (float) is evaluated and the cost reported as 32 bit.
Closed-loop success on the screening units is logged but NOT used for any decision.

Run: python scripts/da2_screen.py --workers 4 --out archive/DA2_accumulate_write/screening
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch

CANDIDATES = [8, 10, 12, 14, 16, 20, 24]
DEVICES = ["L16 nl2 s2 d5", "L8 nl3 s5 d5"]
NETS, SEEDS, EPS = [0, 1, 2], [6000, 6001], 10
TOL = 0.05


def probe(device: str, net: int, seed: int, n_eps: int):
    torch.set_num_threads(1)
    import powered_retest as pr
    from nmc.controllers.eprop_device import DeviceArray
    env = pr.Go2NavEnv(pr.env_cfg("sensor", 0.20))
    ctrl = pr.build(f"e-prop dev {device} acc0 SNN", net, seed)
    shadows = {}
    for i, arr in ctrl.arrays.items():
        shadows[i] = {}
        for b in CANDIDATES:
            cfg = copy.copy(arr.cfg)
            cfg.acc_bits, cfg.d2d, cfg.c2c, cfg.prog = b, 0.0, 0.0, 0.0
            sh = DeviceArray(np.ones((1, 1)), cfg, *(np.random.default_rng(k) for k in range(4)),
                             rng_acc=np.random.default_rng([0xDA2, net, seed, i, b]))
            sh.shape, sh.acc = arr.shape, np.zeros(arr.shape)
            shadows[i][b] = {"arr": sh, "N": np.zeros(arr.shape)}
        arr._N_ref = np.zeros(arr.shape)
        orig = arr._accumulate

        def wrapped(q, arr=arr, orig=orig, i=i):
            for b, s in shadows[i].items():
                n = s["arr"]._accumulate(q)
                if n is not None:
                    s["N"] += n
            n = orig(q)
            if n is not None:
                arr._N_ref += n
            return n
        arr._accumulate = wrapped
    reached = []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=seed * 100 + ep)
        while True:
            a = ctrl.act(obs)
            nobs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, nobs, term or trunc)
            obs = nobs
            if term or trunc:
                break
        reached.append(int(info["reached"]))
    env.close()
    out = []
    for i, arr in ctrl.arrays.items():
        D_ref = arr._N_ref + arr.acc
        nref = float(np.linalg.norm(D_ref))
        for b, s in shadows[i].items():
            D_b = s["N"] + s["arr"].acc
            out.append(dict(device=device, net=net, seed=seed, layer=i, bits=b,
                            E=float(np.linalg.norm(D_b - D_ref) / max(nref, 1e-300)),
                            pulse_diff=float(np.abs(s["N"] - arr._N_ref).sum() / max(np.abs(arr._N_ref).sum(), 1)),
                            pulses_ref=float(np.abs(arr._N_ref).sum()), pulses_b=float(np.abs(s["N"]).sum()),
                            sat=int(s["arr"].n_acc_sat), norm_ref=nref,
                            success=float(np.mean(reached))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eps", type=int, default=EPS)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(probe, d, n, s, args.eps): (d, n, s) for d in DEVICES for n in NETS for s in SEEDS}
        for f in concurrent.futures.as_completed(futs):
            rows += f.result()
            print("done", futs[f], flush=True)
    import pandas as pd
    df = pd.DataFrame(rows).sort_values(["device", "net", "seed", "layer", "bits"])
    df.to_csv(out / "screening_fidelity.csv", index=False)
    worst = df.groupby("bits")["E"].max()
    passing = [b for b in CANDIDATES if worst[b] <= TOL]
    choice = min(passing) if passing else 0
    summ = df.groupby(["device", "layer", "bits"]).agg(E_median=("E", "median"), E_max=("E", "max"),
                                                       pulse_diff_max=("pulse_diff", "max"),
                                                       sat_max=("sat", "max")).reset_index()
    summ.to_csv(out / "screening_summary.csv", index=False)
    res = {"rule": f"smallest b in {CANDIDATES} with max E_b <= {TOL} over all screening units, "
                   "layers, devices; else 0 (float)",
           "worst_E_per_bits": {int(k): float(v) for k, v in worst.items()},
           "chosen_bits": int(choice),
           "screening_units": [[n, s] for n in NETS for s in SEEDS], "eps": args.eps,
           "screening_success_not_used": df.groupby("device")["success"].mean().to_dict()}
    (out / "screening_choice.json").write_text(json.dumps(res, indent=1))
    print(summ.to_string())
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
