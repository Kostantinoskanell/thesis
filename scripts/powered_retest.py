"""P1 -- powered, paired re-test of online plasticity vs a frozen SNN.

Why this exists (thesis review, archive/R1_thesis_review/):
  * Every M5/D16-D20 comparison used ONE trained network (assets/snn_seeds/snn_seed0.pt);
    the "10 seeds" varied only the controller RNG and the episode layouts.
    Training-seed variance was never sampled.
  * 10 seeds x 30 episodes gives a minimum detectable effect of ~13-20 points
    (80% power, alpha = 0.0125). The +2..+9 point effects seen so far were
    never testable at that sample size.
  * Episodes were matched across controllers (same env seed seed*100+ep), but
    the tests were unpaired Welch tests, so the pairing was thrown away. Paired
    re-analysis of the D19 raw data already moves e-prop vs frozen (dropout 0.20)
    from p=0.077 to p=0.024 (uncorrected).
  * Only per-seed means were saved, so the learning curve (does success rise
    over the 30 adaptation episodes?) -- the most direct test of "online
    learning" -- could not be computed.

This script fixes all four: three independently trained ALIF networks, many
evaluation seeds per network, identical episode layouts for every controller
(paired), and one CSV row PER EPISODE. Rows are appended as tasks finish, so a
crash or reboot loses at most the in-flight tasks; rerunning resumes.

Run (from repo root):
  python scripts/powered_retest.py --shift sensor --severity 0.20 --seeds 40
  python scripts/powered_retest.py --shift sensor_bias --severity 3.0 --seeds 40
Analysis: python scripts/powered_analysis.py --csv <out csv>
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from nmc.controllers.snn import LIFNet, SNNNavController
from nmc.controllers.eprop_snn import EPropNavController
from nmc.plasticity.stdp import STDPConfig
from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig
from nmc.controllers.meta_plastic import MetaPlasticSNNController
from nmc.controllers.thresh_adapt import ThreshAdaptSNNController

# Optional controllers (M10/M11), configured from the command line:
#   "Meta SNN" -- meta-learned plasticity rule, theta read from --theta (JSON with "theta")
#   "DR SNN"   -- frozen ALIF trained with domain randomisation, leave-one-family-out,
#                 checkpoint assets/snn_dr/snn_dr_ho-<holdout>_seed<net>.pt (net index =
#                 training seed, so units stay paired by (net, seed))
# M14 arms (archive/M14_new_arms/README.md), opt-in by name via --controllers only:
#   "ThreshAdapt SNN"     -- frozen weights, homeostatic per-neuron ALIF threshold adaptation
#   "e-prop readout SNN"  -- e-prop on the readout layer only (hidden core frozen), eta=0.005
#   "Meta SNN eta0"       -- meta-learned theta (--theta) with eta=0 (control; == frozen path)
#   "Meta SNN shufmod"    -- meta-learned theta, modulator fed a temporally shuffled reward
# --weight-log additionally writes ||W-W0|| (or threshold-shift norms) per episode to
# archive/P1_powered_retest/weightlog/<shift>_<sev><tag>/<controller>_net<n>_seed<s>.csv;
# the episode CSV is unchanged.
# D-A arms (archive/DA_device_plasticity/README.md), opt-in by name via --controllers only:
#   "<Frozen|e-prop|Anchor> dev L<N|inf> [nl..] [s..] [d..] [r..] [p..] [w..] SNN" -- memristive-device
#   plastic weights (src/nmc/controllers/eprop_device.py); use --out to keep them out of P1 CSVs.
EXTRA = {"theta": None, "dr_holdout": None, "weight_log": False, "tag": "", "wlog_root": None}

OUT = ROOT / "archive" / "P1_powered_retest"
CONTROLLERS = ["Frozen SNN", "R-STDP SNN", "e-prop SNN"]
M14_CONTROLLERS = ["ThreshAdapt SNN", "e-prop readout SNN", "Meta SNN eta0", "Meta SNN shufmod"]
FIELDS = ["controller", "net", "seed", "ep", "reached", "collision", "collision_kind",
          "fell", "steps"]


def ckpt_path(net: int) -> Path:
    return ROOT / "assets" / "snn_seeds" / f"snn_seed{net}.pt"


def load_net(net: int):
    ckpt = torch.load(ckpt_path(net), weights_only=True)
    model = LIFNet(in_dim=ckpt["in_dim"], hidden=tuple(ckpt["hidden"]),
                   n_pops=ckpt["n_pops"], pop_size=ckpt["pop_size"],
                   neuron=ckpt.get("neuron", "lif"))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["tsteps"]


def build(name: str, net: int, seed: int):
    """Identical hyper-parameters to M5 (R-STDP) and D19 (e-prop, eta=0.005)."""
    if name == "Meta SNN":
        model, T = load_net(net)
        return MetaPlasticSNNController(model, np.asarray(EXTRA["theta"]), n_steps=T, seed=seed)
    if name in ("Meta SNN eta0", "Meta SNN shufmod"):
        if EXTRA["theta"] is None:
            raise ValueError(f"{name!r} needs --theta")
        model, T = load_net(net)
        kw = {"eta_scale": 0.0} if name == "Meta SNN eta0" else {"mod_shuffle": "perm"}
        return MetaPlasticSNNController(model, np.asarray(EXTRA["theta"]), n_steps=T, seed=seed,
                                        log_weights=bool(EXTRA["weight_log"]), **kw)
    if name == "ThreshAdapt SNN":
        model, T = load_net(net)
        return ThreshAdaptSNNController(model, n_steps=T, seed=seed)
    if name == "e-prop readout SNN":
        return EPropNavController(str(ckpt_path(net)), seed=seed, eta=0.005,
                                  anchor=0.005, plastic_layers=(-1,))
    if name == "DR SNN":
        p = ROOT / "assets" / "snn_dr" / f"snn_dr_ho-{EXTRA['dr_holdout']}_seed{net}.pt"
        ck = torch.load(p, weights_only=True)
        model = LIFNet(in_dim=ck["in_dim"], hidden=tuple(ck["hidden"]), n_pops=ck["n_pops"],
                       pop_size=ck["pop_size"], neuron=ck.get("neuron", "lif"))
        model.load_state_dict(ck["state_dict"]); model.eval()
        return SNNNavController(model, n_steps=ck["tsteps"], plasticity_enabled=False, seed=seed)
    if name in ("SNN T5", "SNN T10"):
        # M13 timestep sweep: same ALIF recipe retrained at T=5 / T=10 (seed = net index),
        # frozen; paired with the T=20 "Frozen SNN" rows on identical seeds/layouts.
        t = name.split("T")[-1]
        p = ROOT / "assets" / "snn_tsweep" / f"snn_T{t}_seed{net}.pt"
        ck = torch.load(p, weights_only=True)
        model = LIFNet(in_dim=ck["in_dim"], hidden=tuple(ck["hidden"]), n_pops=ck["n_pops"],
                       pop_size=ck["pop_size"], neuron=ck.get("neuron", "lif"))
        model.load_state_dict(ck["state_dict"]); model.eval()
        return SNNNavController(model, n_steps=ck["tsteps"], plasticity_enabled=False, seed=seed)
    if name in ("e-prop shufTD SNN", "e-prop epreset SNN"):
        # mechanism controls for the P1 e-prop gain (src/nmc/controllers/eprop_controls.py)
        from nmc.controllers.eprop_controls import EPropShufTD, EPropEpReset
        cls = EPropShufTD if "shufTD" in name else EPropEpReset
        return cls(str(ckpt_path(net)), seed=seed, eta=0.005, anchor=0.005, plastic_layers=(0, -1))
    if " dev L" in name:
        # D-A device-aware plasticity (src/nmc/controllers/eprop_device.py,
        # archive/DA_device_plasticity/README.md): "<Frozen|e-prop|Anchor> dev L<N|inf> [nl<P>[-<D>]]
        # [s<c2c%>] [d<d2d%>] [r<read%>] [p<prog%>] [w<range>] SNN". Same e-prop
        # hyper-parameters as "e-prop SNN"; devices seeded by (net, seed) so every arm with
        # the same device tokens gets identical programmed devices on a unit.
        from nmc.controllers.eprop_device import EPropDeviceController, parse_device_name
        parsed = parse_device_name(name)
        if parsed is None:
            raise ValueError(name)
        mode, dcfg = parsed          # "e-prop" | "Frozen" | "Anchor" (eta = 0, anchor writes only)
        return EPropDeviceController(str(ckpt_path(net)), device=dcfg, device_seed=(net, seed),
                                     learn=(mode != "Frozen"), seed=seed,
                                     eta=0.0 if mode == "Anchor" else 0.005, anchor=0.005,
                                     plastic_layers=(0, -1))
    if name == "e-prop SNN":
        return EPropNavController(str(ckpt_path(net)), seed=seed, eta=0.005,
                                  anchor=0.005, plastic_layers=(0, -1))
    model, T = load_net(net)
    if name == "Frozen SNN":
        return SNNNavController(model, n_steps=T, plasticity_enabled=False, seed=seed)
    if name == "R-STDP SNN":
        w = model.fc[-1].weight.detach().cpu().numpy()
        b = 2.0 * float(np.abs(w).max())
        cfg = STDPConfig(reward_modulated=True, eta=0.05, tau_e_ms=200.0, w_min=-b, w_max=b)
        return SNNNavController(model, n_steps=T, plasticity_enabled=True, stdp_cfg=cfg,
                                seed=seed, reward_mode="td", gate_threshold=0.0,
                                plastic_layers=[0, -1], anchor=0.005)
    raise ValueError(name)


def env_cfg(shift: str, severity: float) -> Go2NavConfig:
    common = dict(shift_time_s=0.5, episode_len_s=60.0)
    if shift == "sensor":
        return Go2NavConfig(shift_type="sensor", sensor_dropout_frac=severity,
                            sensor_dropout_start=8, **common)
    if shift == "sensor_bias":
        return Go2NavConfig(shift_type="sensor_bias", lidar_bias_m=severity, **common)
    if shift == "sensor_range":
        return Go2NavConfig(shift_type="sensor_range", sensor_range_m=severity, **common)
    if shift == "goal_drift":
        return Go2NavConfig(shift_type="goal_drift", goal_drift_rad=severity, **common)
    if shift == "none":
        return Go2NavConfig(shift_time_s=1e9, episode_len_s=60.0)
    raise ValueError(shift)


def plastic_norms(ctrl) -> dict:
    """||W - W0||_F per plastic layer (or threshold-shift norms) for --weight-log."""
    if hasattr(ctrl, "weight_norms"):                     # Meta*, ThreshAdapt
        return ctrl.weight_norms()
    pairs = []
    if hasattr(ctrl, "W0") and hasattr(ctrl, "layers"):   # e-prop
        pairs = [(i, ctrl.layers[i].W, W0) for i, W0 in ctrl.W0.items()]
    elif getattr(ctrl, "core", None) is not None:         # R-STDP
        pairs = [(i, L["W"], L["W0"]) for i, L in ctrl.core.layer.items()]
    d = {}
    for i, W, W0 in pairs:
        n = float(np.linalg.norm(W - W0))
        d[f"dW_L{i}"] = n
        d[f"dWrel_L{i}"] = n / max(float(np.linalg.norm(W0)), 1e-12)
    return d


def run_task(name, net, seed, shift, severity, n_eps, extra=None):
    torch.set_num_threads(1)
    if extra:
        EXTRA.update(extra)
    env = Go2NavEnv(env_cfg(shift, severity))
    ctrl = build(name, net, seed)
    rows, wlog = [], []
    for ep in range(n_eps):
        # Episode layout depends on (seed, ep) only, so every controller and every
        # network sees exactly the same maps -> a paired design.
        obs, _ = env.reset(seed=seed * 100 + ep)
        steps, coll, kind = 0, False, ""
        while True:
            a = ctrl.act(obs)
            nobs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, nobs, term or trunc)
            obs = nobs
            steps += 1
            if info.get("collision"):
                coll, kind = True, info.get("collision_kind") or ""
            if term or trunc:
                break
        rows.append({"controller": name, "net": net, "seed": seed, "ep": ep,
                     "reached": int(info["reached"]), "collision": int(coll),
                     "collision_kind": kind, "fell": int(info.get("fell", False)),
                     "steps": steps})
        if EXTRA.get("weight_log"):
            wlog.append({"ep": ep, **plastic_norms(ctrl)})
    env.close()
    if EXTRA.get("weight_log") and wlog and len(wlog[0]) > 1:
        d = Path(EXTRA.get("wlog_root") or OUT) / "weightlog" / f"{shift}_{severity:g}{EXTRA.get('tag', '')}"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"{name.replace(' ', '_')}_net{net}_seed{seed}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, list(wlog[0].keys()))
            w.writeheader()
            w.writerows(wlog)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shift", default="sensor")
    ap.add_argument("--severity", type=float, default=0.20)
    ap.add_argument("--nets", default="0,1,2")
    ap.add_argument("--seeds", type=int, default=40, help="evaluation seeds per network")
    ap.add_argument("--seed0", type=int, default=7000)
    ap.add_argument("--eps", type=int, default=30)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--controllers", default=",".join(CONTROLLERS))
    ap.add_argument("--tag", default="", help="suffix for the output CSV (smoke tests)")
    ap.add_argument("--theta", default="", help="JSON with key 'theta' for 'Meta SNN'")
    ap.add_argument("--dr-holdout", default="", help="held-out family of the 'DR SNN' nets")
    ap.add_argument("--weight-log", action="store_true",
                    help="also write per-episode ||W-W0|| side-car CSVs (episode CSV unchanged)")
    ap.add_argument("--out", default="",
                    help="explicit episode-CSV path (default: archive/P1_powered_retest/"
                         "episodes_<shift>_<severity><tag>.csv)")
    args = ap.parse_args()

    extra = {}
    if args.theta:
        import json
        extra["theta"] = json.loads(Path(args.theta).read_text())["theta"]
    if args.dr_holdout:
        extra["dr_holdout"] = args.dr_holdout
    if args.weight_log:
        extra["weight_log"] = True
        extra["tag"] = args.tag
    nets = [int(x) for x in args.nets.split(",")]
    ctrls = args.controllers.split(",")
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    OUT.mkdir(parents=True, exist_ok=True)
    out_csv = OUT / f"episodes_{args.shift}_{args.severity:g}{args.tag}.csv"
    if args.out:
        out_csv = Path(args.out)
        if not out_csv.is_absolute():
            out_csv = ROOT / out_csv
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        extra["wlog_root"] = str(out_csv.parent)

    done = set()
    if out_csv.exists():
        with open(out_csv, newline="") as f:
            per = {}
            for r in csv.DictReader(f):
                k = (r["controller"], int(r["net"]), int(r["seed"]))
                per[k] = per.get(k, 0) + 1
            done = {k for k, n in per.items() if n >= args.eps}
    else:
        with open(out_csv, "w", newline="") as f:
            csv.DictWriter(f, FIELDS).writeheader()

    tasks = [(c, n, s) for s in seeds for n in nets for c in ctrls if (c, n, s) not in done]
    print(f"{out_csv.name}: {len(done)} tasks already done, {len(tasks)} to run "
          f"({len(tasks) * args.eps} episodes, {args.workers} workers)", flush=True)
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_task, c, n, s, args.shift, args.severity, args.eps, extra): (c, n, s)
                for c, n, s in tasks}
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            rows = f.result()
            with open(out_csv, "a", newline="") as fh:
                w = csv.DictWriter(fh, FIELDS)
                for r in rows:
                    w.writerow(r)
            c, n, s = futs[f]
            el = time.time() - t0
            eta = el / (i + 1) * (len(tasks) - i - 1)
            print(f"  [{i + 1}/{len(tasks)}] {c} net{n} seed{s}: "
                  f"{np.mean([r['reached'] for r in rows]):.2f}  "
                  f"elapsed {el / 60:.1f} min, eta {eta / 60:.1f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
