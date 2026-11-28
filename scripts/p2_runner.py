"""P2 -- generic paired runner for online adaptation on the frozen SNN v2 navigator.

Modelled on scripts/powered_retest.py (P1): same paired design, resumable per
(controller, net, seed) task, one CSV row per episode with P1's columns plus the shift
columns. Differences:
  * nets = the 3 frozen SNN v2 seeds (assets/snn_v2/snn_v2_seed{0,1,2}.pt, archive/P2_snn_v2);
  * controllers = nmc.controllers.snn_v2 (Frozen / e-prop / R-STDP / ThreshAdapt / e-prop
    controls), every one holding the sigma-delta encoder state across steps and resetting it
    at every episode start, like the evaluator;
  * the shift is pluggable: --shift NAME --severity X --onset S --shift-params k=v,...
    resolved by scripts/p2_shifts.make_env_cfg (registry shared with the env agent);
  * --layout fixed: the same env seed for every episode of a unit (E1 repeated-trap design);
    the env seed is --layout-id if given, else the per-seed entry of --layout-map (JSON
    {"<seed>": env_seed}), else seed*100. --layout random (default) = P1: seed*100 + ep.

Pairing: the episode layout depends only on (unit seed, episode) [random] or on the unit's
layout [fixed], never on the controller or the net -> every controller and every net sees the
same maps and the same shift onset.

Run (repo root):
  python scripts/p2_runner.py --shift sensor --severity 0.20 --seeds 10 --eps 30 \
      --controllers "Frozen SNNv2,e-prop SNNv2" --tag _pilot --weight-log
Analysis: python scripts/p2_analysis.py --csv archive/P2_snn_v2/episodes_sensor_0.2_pilot.csv
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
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

OUT = ROOT / "archive" / "P2_snn_v2"
P1_FIELDS = ["controller", "net", "seed", "ep", "reached", "collision", "collision_kind",
             "fell", "steps"]
SHIFT_FIELDS = ["shift", "severity", "onset_s", "shift_params", "layout", "env_seed"]
FIELDS = P1_FIELDS + SHIFT_FIELDS
DEFAULT_CONTROLLERS = ["Frozen SNNv2", "e-prop SNNv2"]
# Hyper-parameters per controller (P1 values where a P1 analogue exists). Override with
# --ctrl-params '{"e-prop SNNv2": {"eta": 0.01}}'. A controller name may carry a variant
# suffix "<base name>@<variant>" (e.g. "e-prop SNNv2@matched"): the class is the base name's,
# the parameters are CTRL_PARAMS[full name] if present (else the base's) + --ctrl-params[full name];
# the full name is what goes into the CSV, so variants pair with every other arm.
CTRL_PARAMS = {
    "Frozen SNNv2": {},
    "e-prop SNNv2": {"eta": 0.005, "anchor": 0.005, "plastic_layers": [0, -1]},
    "e-prop shufTD SNNv2": {"eta": 0.005, "anchor": 0.005, "plastic_layers": [0, -1]},
    "e-prop epreset SNNv2": {"eta": 0.005, "anchor": 0.005, "plastic_layers": [0, -1]},
    "R-STDP SNNv2": {"eta": 0.05, "anchor": 0.005, "plastic_layers": [0, -1]},
    "ThreshAdapt SNNv2": {},
    # update size matched per layer to P1's e-prop (archive/P2_snn_v2/eta_calibration.md)
    # (screening seeds 9900-9901, never evaluated): input layer 18.4, readout 7.82e-4
    "e-prop SNNv2@matched": {"eta": 0.005, "anchor": 0.005, "plastic_layers": [0, -1],
                             "eta_layers": {"0": 18.4, "-1": 7.82e-4}},
}


def params_for(name: str, overrides: dict) -> dict:
    base = name.split("@")[0]
    p = dict(CTRL_PARAMS.get(name, CTRL_PARAMS.get(base, {})))
    p.update(overrides.get(name, {}))
    return {k: v for k, v in p.items() if v is not None}


def env_seed_of(seed: int, ep: int, layout: str, layout_id, layout_map) -> int:
    if layout == "random":
        return seed * 100 + ep
    if layout_id is not None:
        return int(layout_id)
    if layout_map and str(seed) in layout_map:
        return int(layout_map[str(seed)])
    return seed * 100


def run_task(name, net, seed, spec, n_eps, ctrl_params, weight_log, wlog_dir, ckpt_path=None):
    import torch
    torch.set_num_threads(1)
    from p2_shifts import make_env_cfg, make_env, format_params
    from nmc.controllers.snn_v2 import build_controller, snn_v2_path
    cfg = make_env_cfg(spec["shift"], spec["severity"], spec["onset_s"], **spec["params"])
    env = make_env(spec["shift"], cfg)
    # ckpt_path (P4, additive): another checkpoint for this net (e.g. a DR-trained net);
    # default None = the frozen SNN v2 of this net, exactly as before.
    ckpt = snn_v2_path(net) if ckpt_path is None else ckpt_path
    ctrl = build_controller(name.split("@")[0], ckpt, seed=seed, **ctrl_params)
    rows, wlog = [], []
    for ep in range(n_eps):
        es = env_seed_of(seed, ep, spec["layout"], spec["layout_id"], spec["layout_map"])
        obs, _ = env.reset(seed=es)
        ctrl.reset_episode()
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
                     "steps": steps, "shift": spec["shift"], "severity": spec["severity"],
                     "onset_s": spec["onset_s"], "shift_params": format_params(spec["params"]),
                     "layout": spec["layout"], "env_seed": es})
        if weight_log:
            rec = {"ep": ep, "reached": rows[-1]["reached"], **ctrl.weight_norms()}
            td = getattr(ctrl, "td_trace", None)
            if td:
                rec["td_absmean"] = float(np.mean(np.abs(td)))
                ctrl.td_trace = []
            rec["hidden_rate"] = ctrl.mean_hidden_rate()
            wlog.append(rec)
    env.close()
    if weight_log and wlog:
        Path(wlog_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(wlog_dir) / f"{name.replace(' ', '_')}_net{net}_seed{seed}.csv", "w",
                  newline="") as fh:
            keys = list(dict.fromkeys(k for r in wlog for k in r))
            w = csv.DictWriter(fh, keys)
            w.writeheader()
            w.writerows(wlog)
    return rows


def main():
    from p2_shifts import parse_params, format_params, describe, DEFAULT_ONSET_S
    ap = argparse.ArgumentParser(epilog="registered shifts:\n" + describe(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shift", default="sensor")
    ap.add_argument("--severity", type=float, default=0.20)
    ap.add_argument("--onset", type=float, default=None, help=f"shift onset in s (default {DEFAULT_ONSET_S})")
    ap.add_argument("--shift-params", default="", help="k=v,k2=v2 passed to the shift builder")
    ap.add_argument("--layout", choices=("random", "fixed"), default="random")
    ap.add_argument("--layout-id", type=int, default=None,
                    help="fixed mode: env seed / layout id used for EVERY episode of every unit")
    ap.add_argument("--layout-map", default="", help='fixed mode: JSON file {"<seed>": env_seed}')
    ap.add_argument("--nets", default="0,1,2")
    ap.add_argument("--seeds", type=int, default=10, help="evaluation seeds per network")
    ap.add_argument("--seed0", type=int, default=7000)
    ap.add_argument("--eps", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--controllers", default=",".join(DEFAULT_CONTROLLERS))
    ap.add_argument("--ctrl-params", default="", help="JSON {controller: {param: value}} overrides")
    ap.add_argument("--tag", default="", help="suffix for the output CSV")
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--weight-log", action="store_true",
                    help="per-episode ||W - W0|| (or threshold-shift) side-car CSVs")
    args = ap.parse_args()

    params = parse_params(args.shift_params)
    onset = DEFAULT_ONSET_S if args.onset is None else args.onset
    layout_map = json.loads(Path(args.layout_map).read_text()) if args.layout_map else None
    spec = {"shift": args.shift, "severity": args.severity, "onset_s": onset, "params": params,
            "layout": args.layout, "layout_id": args.layout_id, "layout_map": layout_map}
    from p2_shifts import make_env_cfg
    make_env_cfg(args.shift, args.severity, onset, **params)        # fail fast on a bad spec
    ctrls = args.controllers.split(",")
    overrides = json.loads(args.ctrl_params) if args.ctrl_params else {}
    cparams = {c: params_for(c, overrides) for c in ctrls}
    nets = [int(x) for x in args.nets.split(",")]
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pstr = ("_" + format_params(params).replace("=", "").replace(",", "_")) if params else ""
    lstr = "_fixed" if args.layout == "fixed" else ""
    stem = f"{args.shift}_{args.severity:g}{pstr}{lstr}{args.tag}"
    out_csv = out_dir / f"episodes_{stem}.csv"
    wlog_dir = out_dir / "weightlog" / stem

    done = set()
    if out_csv.exists():
        with open(out_csv, newline="") as f:
            per = {}
            for r in csv.DictReader(f):
                if (r["shift"], float(r["severity"]), float(r["onset_s"]), r["layout"]) != \
                        (args.shift, args.severity, onset, args.layout):
                    raise SystemExit(f"{out_csv} holds a different shift spec: {r}")
                k = (r["controller"], int(r["net"]), int(r["seed"]))
                per[k] = per.get(k, 0) + 1
            done = {k for k, n in per.items() if n >= args.eps}
    else:
        with open(out_csv, "w", newline="") as f:
            csv.DictWriter(f, FIELDS).writeheader()
    (out_dir / f"run_{stem}.json").write_text(json.dumps(
        {"spec": spec, "controllers": cparams, "nets": nets, "seeds": [seeds[0], seeds[-1]],
         "eps": args.eps}, indent=1))

    tasks = [(c, n, s) for s in seeds for n in nets for c in ctrls if (c, n, s) not in done]
    print(f"{out_csv.name}: {len(done)} tasks done, {len(tasks)} to run "
          f"({len(tasks) * args.eps} episodes, {args.workers} workers)", flush=True)
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_task, c, n, s, spec, args.eps, cparams[c], args.weight_log,
                          str(wlog_dir)): (c, n, s) for c, n, s in tasks}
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
