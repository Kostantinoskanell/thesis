"""P3 (R4 phase 1) -- adaptation experiments on the frozen SNN v2 navigator.

One resumable queue over several experiments, sharing one process pool. Every experiment is a
set of units (net, seed, env spec) x a set of arms (controller name -> params) x N episodes,
written to archive/P3_adaptation/episodes_<exp>.csv with the P2 runner's columns, so
scripts/p2_analysis.py (P1 statistics) and scripts/p3_analysis.py read it unchanged. The
episode loop is scripts/p2_runner.run_task (imported, not modified): weights persist across
the 30 episodes of a unit, env seed = seed*100 + ep (identical for every arm -> paired).

Experiments (see archive/P3_adaptation/README.md):
  calib_trap   eta screening, E1-type task: 12 trap layouts NOT in E1_LAYOUTS (none is a
               duplicate of an E1 layout), one net each (4 per net), unit seeds 60000+i
  calib_none   eta screening, no shift: 3 nets x unit seeds 50000-50003
  calib_anchor stage B: the chosen eta with the elastic anchor 0.005 (P1) vs 0.0005, on the
               calib_trap + calib_none units (two CSVs: calib_anchor_trap / calib_anchor_none)
  e1           20 E1 layouts x 3 nets, unit seed 31000 + layout index
  steer_bias / cmd_latency / lidar_yaw   3 nets x seeds 8000-8039, onset 3 s, R4_CHOSEN severity
  none         3 nets x seeds 8000-8019 (no-shift arm pair)
  mech_<exp>   mechanism controls of the winning arms on the units of <exp>
  p4_<exp>     (P4, archive/P4_dr_ceiling; additive) the same units as <exp> in {e1, steer_bias,
               cmd_latency, lidar_yaw, none} with the new arms: "Frozen SNNv2@DR" (DR-trained nets
               assets/snn_v2_dr/), "Frozen SNNv2@ceil" (per-shift fine-tuned ceiling nets
               assets/snn_v2_ceil/ceil_<shift>_seed<n>.pt; E1 -> ceil_trap) and, exploratory,
               "ThreshAdapt SNNv2@DR" (eta_choice.json ThreshAdapt parameters on the DR nets).
               Select arms with --arms. Output: --out DIR [--per-exp-dir] (default: P3 folder).
Main arms take their parameters from archive/P3_adaptation/eta_choice.json (frozen before any
main run; the runner refuses to start a main experiment without it).

Run (repo root, Windows env):
  python scripts/p3_runner.py --exp calib_trap,calib_none --workers 14
  python scripts/p3_runner.py --exp e1,steer_bias,cmd_latency,lidar_yaw --workers 14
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

from p2_runner import FIELDS, run_task  # noqa: E402

OUT = ROOT / "archive" / "P3_adaptation"
ETA_CHOICE = OUT / "eta_choice.json"
FOLLOWUP = OUT / "followup.json"     # post-hoc choices (no-shift arm, mechanism arms); eta_choice.json stays frozen
EPS = 30
NETS = (0, 1, 2)
ONSET_S = 3.0                                    # p2_shifts.R4_ONSET_S (the screen's onset)
P1_ANCHOR = 0.005

# ---------------------------------------------------------------- screening (eta) units
# Non-E1 trap candidates (archive/R4_shifts/trap_summary.md) with MPC >= 80% and, for the net
# used, SNN v2 20-60% on the R4 screen seeds; spread over templates; 4 per net. None has a
# TrapLayout.signature() equal to an E1 layout's.
SCREEN_TRAP = [(12, 0), (119, 0), (122, 0), (128, 0),        # U, U, end gap, zigzag
               (118, 1), (80, 1), (39, 1), (82, 1),          # U, end gap, slide door, slide door
               (123, 2), (124, 2), (55, 2), (102, 2)]        # end gap, slide door, V, V
SCREEN_TRAP_SEED0 = 60000
SCREEN_NONE_SEEDS = list(range(50000, 50004))
E1_SEED0 = 31000
E23_SEEDS = list(range(8000, 8040))
NONE_SEEDS = list(range(8000, 8020))

# ---------------------------------------------------------------- eta grids
_r_in, _r_out = 18.4 / 0.005, 7.82e-4 / 0.005     # P1-matched / P1 per layer (P2 eta_calibration)
EPROP_GRID = {f"e-prop SNNv2@{lab}": {"eta": 0.005, "anchor": P1_ANCHOR, "plastic_layers": [0, -1],
                                       "eta_layers": {"0": float(f"{0.005 * _r_in ** t:.4g}"),
                                                      "-1": float(f"{0.005 * _r_out ** t:.4g}")}}
              for lab, t in (("P1", 0.0), ("t1", 1 / 3), ("t2", 2 / 3), ("matched", 1.0))}
RSTDP_GRID = {f"R-STDP SNNv2@{e:g}": {"eta": e, "anchor": P1_ANCHOR, "plastic_layers": [0, -1]}
              for e in (0.0005, 0.005, 0.05, 0.5)}
THRESH_GRID = {f"ThreshAdapt SNNv2@2^{k}": {"eta": 2.0 ** k} for k in (-10, -8, -6, -4)}
CALIB_ARMS = {"Frozen SNNv2": {}, **EPROP_GRID, **RSTDP_GRID, **THRESH_GRID}
RULE_OF = {"e-prop": EPROP_GRID, "R-STDP": RSTDP_GRID, "ThreshAdapt": THRESH_GRID}
P1_ARM = {"e-prop": "e-prop SNNv2@P1", "R-STDP": "R-STDP SNNv2@0.05",
          "ThreshAdapt": "ThreshAdapt SNNv2@2^-8"}
LOW_ANCHOR = 0.0005


P4_DR_CKPT = "assets/snn_v2_dr/snn_v2_dr_seed{net}.pt"          # P4 DR-frozen nets
P4_CEIL_CKPT = "assets/snn_v2_ceil/ceil_{shift}_seed{net}.pt"   # P4 ceiling nets
P4_BASES = ("e1", "steer_bias", "cmd_latency", "lidar_yaw", "none")


def spec_of(shift, severity, onset=ONSET_S, params=None):
    return {"shift": shift, "severity": float(severity), "onset_s": float(onset),
            "params": params or {}, "layout": "random", "layout_id": None, "layout_map": None}


def load_choice() -> dict:
    if not ETA_CHOICE.exists():
        raise SystemExit(f"{ETA_CHOICE} missing: run the eta calibration first (pre-registration)")
    ch = json.loads(ETA_CHOICE.read_text())
    if FOLLOWUP.exists():
        ch.update(json.loads(FOLLOWUP.read_text()))
    return ch


def main_arms(choice) -> dict:
    return {"Frozen SNNv2": {}, **{f"{rule} SNNv2": p for rule, p in choice["chosen_params"].items()}}


def units_e23(seeds, shift, sev):
    return [(n, s, spec_of(shift, sev)) for s in seeds for n in NETS]


def units_e1():
    from nmc.envs.trap_layouts import E1_LAYOUTS
    return [(n, E1_SEED0 + i, spec_of("trap", L)) for i, L in enumerate(E1_LAYOUTS) for n in NETS]


def units_calib_trap():
    return [(n, SCREEN_TRAP_SEED0 + i, spec_of("trap", L)) for i, (L, n) in enumerate(SCREEN_TRAP)]


def units_calib_none():
    return [(n, s, spec_of("none", 0.0)) for s in SCREEN_NONE_SEEDS for n in NETS]


def experiment(name: str) -> dict:
    """{'units': [(net, seed, spec)], 'arms': {name: params}}"""
    from p2_shifts import R4_CHOSEN
    if name == "calib_trap":
        return {"units": units_calib_trap(), "arms": CALIB_ARMS}
    if name == "calib_none":
        return {"units": units_calib_none(), "arms": CALIB_ARMS}
    if name in ("calib_anchor_trap", "calib_anchor_none"):
        ch = load_choice()
        arms = {}
        for rule in ("e-prop", "R-STDP"):
            p = dict(ch["stage_a"][rule]["params"])
            p["anchor"] = LOW_ANCHOR
            arms[f"{ch['stage_a'][rule]['arm']}+anc{LOW_ANCHOR:g}"] = p
        u = units_calib_trap() if name.endswith("trap") else units_calib_none()
        return {"units": u, "arms": arms}
    ch = load_choice()
    if "chosen_params" not in ch:
        raise SystemExit("eta_choice.json is not final (no chosen_params)")
    if name == "e1":
        return {"units": units_e1(), "arms": main_arms(ch)}
    if name in ("steer_bias", "cmd_latency", "lidar_yaw"):
        return {"units": units_e23(E23_SEEDS, name, R4_CHOSEN[name]), "arms": main_arms(ch)}
    if name == "none":
        best = ch.get("none_arm")
        if not best:
            raise SystemExit("set 'none_arm' (best plastic arm) in followup.json first")
        arms = {k: v for k, v in main_arms(ch).items() if k in ("Frozen SNNv2", best)}
        return {"units": [(n, s, spec_of("none", 0.0)) for s in NONE_SEEDS for n in NETS], "arms": arms}
    if name.startswith("p4_") and name[3:] in P4_BASES:
        base = name[3:]
        if base == "none":
            units = [(n, s, spec_of("none", 0.0)) for s in NONE_SEEDS for n in NETS]
        else:
            units = experiment(base)["units"]
        ta = dict(ch["chosen_params"]["ThreshAdapt"])
        arms = {"Frozen SNNv2@DR": {"_ckpt": P4_DR_CKPT},
                "ThreshAdapt SNNv2@DR": {**ta, "_ckpt": P4_DR_CKPT}}
        if base != "none":
            sh = "trap" if base == "e1" else base
            arms["Frozen SNNv2@ceil"] = {"_ckpt": P4_CEIL_CKPT.replace("{shift}", sh)}
        return {"units": units, "arms": arms}
    if name.startswith("mech_"):
        base = name[5:]
        ex = experiment(base)
        cp = ch["chosen_params"]
        want = ch.get("mech", {}).get(base, [])
        arms = {}
        for a in want:
            if a in ("e-prop shufTD SNNv2", "e-prop epreset SNNv2"):
                arms[a] = dict(cp["e-prop"])
            elif a in ("ThreshAdapt epreset SNNv2", "ThreshAdapt shufneuron SNNv2"):
                arms[a] = dict(cp["ThreshAdapt"])
            else:
                raise SystemExit(f"unknown mechanism arm {a}")
        if not arms:
            raise SystemExit(f"no mechanism arms listed for {base} in followup.json['mech']")
        return {"units": ex["units"], "arms": arms}
    raise SystemExit(f"unknown experiment {name}")


def _task(exp, name, net, seed, spec, n_eps, params, wlog_dir):
    t0 = time.time()
    params = dict(params)
    ck = params.pop("_ckpt", None)          # P4: per-arm checkpoint template (None = SNN v2)
    if ck is not None:
        ck = ROOT / ck.format(net=net)
        if not ck.exists():
            raise FileNotFoundError(ck)
    rows = run_task(name, net, seed, spec, n_eps, params, True, wlog_dir, ckpt_path=ck)
    return exp, name, net, seed, rows, time.time() - t0


def done_tasks(csv_path: Path, n_eps: int) -> set:
    if not csv_path.exists():
        return set()
    per = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            k = (r["controller"], int(r["net"]), int(r["seed"]))
            per[k] = per.get(k, 0) + 1
    return {k for k, n in per.items() if n >= n_eps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="comma-separated experiment names (queued in order)")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--eps", type=int, default=EPS)
    ap.add_argument("--dry", action="store_true")
    # P4 additions (defaults = P3 behaviour)
    ap.add_argument("--out", default="", help="output folder (default archive/P3_adaptation)")
    ap.add_argument("--per-exp-dir", action="store_true",
                    help="write each experiment into <out>/<exp>/ (own CSV, run json, weightlog)")
    ap.add_argument("--arms", default="", help="comma-separated subset of the experiment's arms")
    args = ap.parse_args()
    out_base = Path(args.out) if args.out else OUT
    if not out_base.is_absolute():
        out_base = ROOT / out_base
    if out_base.resolve() == OUT.resolve() and args.out:
        raise SystemExit("--out must not be the P3 folder (inputs live there)")
    want_arms = [a for a in args.arms.split(",") if a] if args.arms else None
    import hashlib
    import platform
    import mujoco
    env_meta = {"mujoco": mujoco.__version__, "python": platform.python_version(),
                "platform": platform.platform(),
                "eta_choice_sha256": hashlib.sha256(ETA_CHOICE.read_bytes()).hexdigest()
                if ETA_CHOICE.exists() else None}
    tasks, files, outdir = [], {}, {}
    for exp in args.exp.split(","):
        ex = experiment(exp)
        if want_arms is not None:
            bad = [a for a in want_arms if a not in ex["arms"]]
            if bad:
                raise SystemExit(f"{exp}: unknown arms {bad}; has {list(ex['arms'])}")
            ex = {"units": ex["units"], "arms": {a: ex["arms"][a] for a in want_arms}}
        od = out_base / exp if args.per_exp_dir else out_base
        od.mkdir(parents=True, exist_ok=True)
        outdir[exp] = od
        csv_path = od / f"episodes_{exp}.csv"
        files[exp] = csv_path
        if not csv_path.exists():
            with open(csv_path, "w", newline="") as f:
                csv.DictWriter(f, FIELDS).writeheader()
        done = done_tasks(csv_path, args.eps)
        meta = {"experiment": exp, "eps": args.eps, "arms": ex["arms"], "env": env_meta,
                "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "units": [[n, s, sp["shift"], sp["severity"], sp["onset_s"]] for n, s, sp in ex["units"]]}
        (od / f"run_{exp}.json").write_text(json.dumps(meta, indent=1))
        todo = [(exp, a, n, s, sp) for n, s, sp in ex["units"] for a in ex["arms"]
                if (a, n, s) not in done]
        print(f"{exp}: {len(ex['units'])} units x {len(ex['arms'])} arms, {len(done)} tasks done, "
              f"{len(todo)} to run", flush=True)
        tasks += [(t, ex["arms"][t[1]]) for t in todo]
    if args.dry or not tasks:
        return
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_task, exp, a, n, s, sp, args.eps, p, str(outdir[exp] / "weightlog" / exp))
                for (exp, a, n, s, sp), p in tasks]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            exp, a, n, s, rows, dt = f.result()
            with open(files[exp], "a", newline="") as fh:
                w = csv.DictWriter(fh, FIELDS)
                w.writerows(rows)
            el = time.time() - t0
            print(f"  [{i + 1}/{len(tasks)}] {exp} | {a} net{n} seed{s}: "
                  f"{np.mean([r['reached'] for r in rows]):.2f} ({dt / 60:.1f} min)  "
                  f"elapsed {el / 60:.1f} min, eta {el / (i + 1) * (len(tasks) - i - 1) / 60:.0f} min",
                  flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
