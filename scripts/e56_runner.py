"""E5 / E6 (archive/E56_dose_onset) -- dose-response and onset -> offset -> second-shift blocks for
ThreshAdapt (M14, eta 2^-10) with and without the S4' efference-copy gate (D30), vs Frozen SNN v2.

Additive: nothing shared is modified. E6 cells use scripts/p2_runner.run_task unchanged (as S4b).
E5 needs a shift that changes between episodes of one unit, so `run_block` below is a copy of
run_task's episode loop that takes a list of segments [(n_eps, spec), ...]; env seed = seed*100 + ep
(ep = global episode index in the block), controller state (thresholds, rate EMAs) carried across
all episodes exactly as in run_task; the env is rebuilt at every segment boundary.

Arms / units / severities / sequences come from archive/E56_dose_onset/preregistration.json
(sha256-locked); gate params must equal archive/S4_homeostatic_gate/gate_choice.json.

  python scripts/e56_runner.py --exp bitcheck --workers 3      # must reproduce S4' / S4b units exactly
  python scripts/e56_runner.py --exp e5 --workers 8
  python scripts/e56_runner.py --exp e6 --workers 8
Output: archive/E56_dose_onset/runs/<exp>/episodes_<exp>.csv (+ run_<exp>.json, weightlog/).
Resumable (re-issue the same command).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import platform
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

OUT = ROOT / "archive" / "E56_dose_onset"
PREREG = OUT / "preregistration.json"
PREREG_SHA = OUT / "preregistration.sha256"
GATE_CHOICE = ROOT / "archive" / "S4_homeostatic_gate" / "gate_choice.json"
GATE_CHOICE_SHA = "8974246d9ad4ca1d62c567fba0eb21e92f29ec66ab3952f1136d984892d8af57"
NETS = (0, 1, 2)
ONSET_S = 3.0
F, TA, G = "Frozen SNNv2", "ThreshAdapt SNNv2", "ThreshAdapt gated SNNv2"
E5_FIELDS = FIELDS + ["seq", "window"]


def prereg() -> dict:
    h = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    want = PREREG_SHA.read_text().split()[0]
    if h != want:
        raise SystemExit(f"preregistration.json changed! sha256 {h} != recorded {want}")
    g = hashlib.sha256(GATE_CHOICE.read_bytes()).hexdigest()
    if g != GATE_CHOICE_SHA:
        raise SystemExit(f"gate_choice.json changed! sha256 {g}")
    pr = json.loads(PREREG.read_text())
    gc = json.loads(GATE_CHOICE.read_text())
    if pr["arms"][G] != gc["params"]:
        raise SystemExit("gate parameters differ from gate_choice.json")
    # type guard (a past bug passed learn="Frozen" as a truthy string)
    for arm, p in pr["arms"].items():
        for k, v in p.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise SystemExit(f"arm {arm}: param {k}={v!r} is not a number")
    return pr


def spec_of(shift, severity, onset=ONSET_S, params=None):
    return {"shift": shift, "severity": float(severity), "onset_s": float(onset),
            "params": params or {}, "layout": "random", "layout_id": None, "layout_map": None}


def run_block(name, net, seed, segments, ctrl_params, wlog_dir, seq="", rebuild_every=False):
    """run_task's loop with per-segment env specs. segments = [(n_eps, spec, window_label), ...]."""
    import torch
    torch.set_num_threads(1)
    from p2_shifts import make_env_cfg, make_env, format_params
    from nmc.controllers.snn_v2 import build_controller, snn_v2_path
    ctrl = build_controller(name.split("@")[0], snn_v2_path(net), seed=seed, **ctrl_params)
    rows, wlog = [], []
    ep = 0
    for n_eps, spec, win in segments:
        env = None
        for _ in range(n_eps):
            if env is None or rebuild_every:
                if env is not None:
                    env.close()
                cfg = make_env_cfg(spec["shift"], spec["severity"], spec["onset_s"], **spec["params"])
                env = make_env(spec["shift"], cfg)
            es = seed * 100 + ep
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
                         "layout": spec["layout"], "env_seed": es, "seq": seq, "window": win})
            rec = {"ep": ep, "window": win, "shift": spec["shift"], "reached": rows[-1]["reached"],
                   **ctrl.weight_norms()}
            rec["hidden_rate"] = ctrl.mean_hidden_rate()
            wlog.append(rec)
            ep += 1
        env.close()
    if wlog_dir:
        Path(wlog_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(wlog_dir) / f"{name.replace(' ', '_')}_net{net}_seed{seed}{('_' + seq) if seq else ''}.csv",
                  "w", newline="") as fh:
            keys = list(dict.fromkeys(k for r in wlog for k in r))
            w = csv.DictWriter(fh, keys)
            w.writeheader()
            w.writerows(wlog)
    return rows


def e5_segments(pr, seq):
    out = []
    for w in pr["E5"]["sequences"][seq]:
        out.append((int(w["n_eps"]), spec_of(w["shift"], w["severity"]), w["label"]))
    return out


def experiment(name: str, pr: dict) -> dict:
    arms = pr["arms"]
    if name == "bitcheck":
        return {"kind": "bitcheck"}
    if name == "e5":
        seeds = list(range(pr["E5"]["seeds"][0], pr["E5"]["seeds"][1] + 1))
        return {"kind": "e5", "arms": arms, "seqs": list(pr["E5"]["sequences"]),
                "units": [(n, s) for s in seeds for n in NETS], "eps": pr["E5"]["eps_per_block"]}
    if name == "e6":
        seeds = list(range(pr["E6"]["seeds"][0], pr["E6"]["seeds"][1] + 1))
        cells = [(sh, float(v)) for sh, vs in pr["E6"]["severities"].items() for v in vs]
        return {"kind": "e6", "arms": arms, "cells": cells,
                "units": [(n, s) for s in seeds for n in NETS], "eps": pr["E6"]["eps"]}
    raise SystemExit(f"unknown experiment {name}")


def _task_e6(name, net, seed, spec, n_eps, params, wlog_dir):
    t0 = time.time()
    rows = run_task(name, net, seed, spec, n_eps, params, True, wlog_dir)
    for r in rows:
        r["seq"], r["window"] = "", ""
    return rows, time.time() - t0


def _task_e5(name, net, seed, segs, params, wlog_dir, seq):
    t0 = time.time()
    rows = run_block(name, net, seed, segs, params, wlog_dir, seq=seq)
    return rows, time.time() - t0


def done_tasks(csv_path: Path, key_fields, n_eps: int) -> set:
    if not csv_path.exists():
        return set()
    per = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            k = tuple(r[k] for k in key_fields)
            per[k] = per.get(k, 0) + 1
    return {k for k, n in per.items() if n >= n_eps}


def bitcheck(pr):
    """Reproduce existing PC-2 units with run_block (constant-shift block, env rebuilt every episode
    as a stress test of the segment logic): S4' gated steer_bias net 0 seed 8000; S4b Frozen and TA
    actuator_asym net 0 seed 9200."""
    import pandas as pd
    od = OUT / "bitcheck"
    od.mkdir(parents=True, exist_ok=True)
    arms = pr["arms"]
    cases = [
        (G, 0, 8000, "steer_bias", 0.7,
         ROOT / "archive/S4_homeostatic_gate/runs/ev_steer_bias/episodes_ev_steer_bias.csv",
         ROOT / "archive/S4_homeostatic_gate/runs/ev_steer_bias/weightlog/ThreshAdapt_gated_SNNv2_net0_seed8000.csv"),
        (F, 0, 9200, "actuator_asym", 0.6,
         ROOT / "archive/S4b_gate_heldout/runs/actuator_asym/episodes_actuator_asym.csv", None),
        (TA, 0, 9200, "actuator_asym", 0.6,
         ROOT / "archive/S4b_gate_heldout/runs/actuator_asym/episodes_actuator_asym.csv",
         ROOT / "archive/S4b_gate_heldout/runs/actuator_asym/weightlog/ThreshAdapt_SNNv2_net0_seed9200.csv"),
    ]
    lines = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(run_block, a, n, s, [(30, spec_of(sh, sev), "const")], arms[a],
                            str(od / "weightlog"), "bit", True) for a, n, s, sh, sev, _, _ in cases]
        res = [f.result() for f in futs]
    allok = True
    for (a, n, s, sh, sev, ref_csv, ref_wl), rows in zip(cases, res):
        ref = pd.read_csv(ref_csv)
        ref = ref[(ref.controller == a) & (ref.net == n) & (ref.seed == s)].sort_values("ep")
        cols = ["reached", "collision", "fell", "steps", "env_seed"]
        mine = pd.DataFrame(rows)
        same = sum(all(int(x[c]) == int(y[c]) for c in cols) and str(x["collision_kind"] or "") ==
                   (str(y["collision_kind"]) if isinstance(y["collision_kind"], str) else "")
                   for (_, x), (_, y) in zip(mine.iterrows(), ref.iterrows()))
        ok = same == 30 and len(ref) == 30
        wl_ok = None
        if ref_wl is not None:
            w_ref = pd.read_csv(ref_wl)
            w_me = pd.read_csv(od / "weightlog" / f"{a.replace(' ', '_')}_net{n}_seed{s}_bit.csv")
            common = [c for c in w_ref.columns if c in w_me.columns]
            wl_ok = bool(np.array_equal(w_ref[common].to_numpy(), w_me[common].to_numpy()))
            ok &= wl_ok
        allok &= ok
        lines.append(f"{a} | {sh} {sev} | net {n} seed {s}: {same}/30 episodes identical "
                     f"(reached, collision, collision_kind, fell, steps, env_seed); weightlog identical: {wl_ok}; "
                     f"success mine {mine.reached.mean():.3f} ref {ref.reached.mean():.3f}")
    lines.append(f"ALL OK: {allok}")
    (od / "bitcheck_result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if not allok:
        raise SystemExit("bit-check FAILED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    if args.workers > 8:
        raise SystemExit("at most 8 workers")
    pr = prereg()
    if args.exp == "bitcheck":
        bitcheck(pr)
        return
    import mujoco
    env_meta = {"mujoco": mujoco.__version__, "python": platform.python_version(),
                "platform": platform.platform(), "host": platform.node(),
                "prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest()}
    jobs, files = [], {}
    for exp in args.exp.split(","):
        ex = experiment(exp, pr)
        od = OUT / "runs" / exp
        od.mkdir(parents=True, exist_ok=True)
        csv_path = od / f"episodes_{exp}.csv"
        files[exp] = csv_path
        if not csv_path.exists():
            with open(csv_path, "w", newline="") as f:
                csv.DictWriter(f, E5_FIELDS).writeheader()
        meta_p = od / f"run_{exp}.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {"experiment": exp, "arms": ex["arms"],
                                                                       "launches": []}
        meta["launches"].append({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **env_meta})
        meta_p.write_text(json.dumps(meta, indent=1))
        if ex["kind"] == "e5":
            done = done_tasks(csv_path, ("controller", "net", "seed", "seq"), ex["eps"])
            for n, s in ex["units"]:
                for seq in ex["seqs"]:
                    segs = e5_segments(pr, seq)
                    for a, p in ex["arms"].items():
                        if (a, str(n), str(s), seq) not in done:
                            jobs.append((exp, _task_e5, (a, n, s, segs, p, str(od / "weightlog" / seq), seq)))
        else:
            done = done_tasks(csv_path, ("controller", "net", "seed", "shift", "severity"), ex["eps"])
            # seed-major so complete units accumulate across all cells early
            for n, s in ex["units"]:
                for sh, sev in ex["cells"]:
                    spec = spec_of(sh, sev)
                    for a, p in ex["arms"].items():
                        if (a, str(n), str(s), sh, str(sev)) not in done:
                            jobs.append((exp, _task_e6, (a, n, s, spec, ex["eps"], p,
                                                         str(od / "weightlog" / f"{sh}_{sev:g}"))))
        print(f"{exp}: {sum(1 for j in jobs if j[0] == exp)} tasks to run, {len(done)} done", flush=True)
    if args.dry or not jobs:
        return
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(fn, *a): (exp, a) for exp, fn, a in jobs}
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            exp, a = futs[f]
            rows, dt = f.result()
            with open(files[exp], "a", newline="") as fh:
                csv.DictWriter(fh, E5_FIELDS).writerows(rows)
            el = time.time() - t0
            tag = rows[0]["seq"] or f"{rows[0]['shift']} {rows[0]['severity']:g}"
            print(f"  [{i + 1}/{len(jobs)}] {exp} {tag} | {a[0]} net{a[1]} seed{a[2]}: "
                  f"{np.mean([r['reached'] for r in rows]):.2f} ({dt / 60:.1f} min)  elapsed {el / 60:.1f} min, "
                  f"eta {el / (i + 1) * (len(jobs) - i - 1) / 60:.0f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
