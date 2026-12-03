"""S5 (archive/S5_integral_threshold) -- task-signed integral threshold term (D34(e)) on top of the
D30-gated ThreshAdapt, vs Frozen / ThreshAdapt / D30-gated and a sign-shuffled-loading control.

Additive: episode loop = scripts/p2_runner.run_task (imported, unchanged); the new controllers live in
src/nmc/controllers/thresh_integral.py (registered on import). Execution-only: gc.collect() after
every task (MuJoCo env-per-task leak guard, as scripts/lc_run_gc.py). Units, arms, screening rule and
criteria come from archive/S5_integral_threshold/preregistration.json (sha256-locked).

  python scripts/s5_runner.py --exp loadings --workers 3      # steering loadings k_j (screening units)
  python scripts/s5_runner.py --exp bitcheck --workers 6      # default-path + reference reproduction
  python scripts/s5_runner.py --exp scr_steer,scr_lat,scr_trap,scr_none --workers 6
  python scripts/s5_choose.py                                 # -> integral_choice.json (+ sha256)
  python scripts/s5_runner.py --exp ev_steer_bias,ev_cmd_latency,ev_e1,ev_lidar_yaw,ev_none --workers 6
Resumable (re-issue the same command).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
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

OUT = ROOT / "archive" / "S5_integral_threshold"
PREREG = OUT / "preregistration.json"
PREREG_SHA = OUT / "preregistration.sha256"
CHOICE = OUT / "integral_choice.json"
CHOICE_SHA = OUT / "integral_choice.sha256"
GATE_CHOICE = ROOT / "archive" / "S4_homeostatic_gate" / "gate_choice.json"
GATE_CHOICE_SHA = "8974246d9ad4ca1d62c567fba0eb21e92f29ec66ab3952f1136d984892d8af57"
ETA_CHOICE = ROOT / "archive" / "P3_adaptation" / "eta_choice.json"
NETS = (0, 1, 2)
F, TA, G = "Frozen SNNv2", "ThreshAdapt SNNv2", "ThreshAdapt gated SNNv2"
INT, CTL = "ThreshIntegral SNNv2", "ThreshIntegral signshuf SNNv2"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def typecheck(arms: dict):
    for arm, p in arms.items():
        for k, v in p.items():
            if k == "k_sign":
                if v not in ("true", "shuffled"):
                    raise SystemExit(f"{arm}: bad k_sign {v!r}")
            elif isinstance(v, bool) or not isinstance(v, (int, float)):
                raise SystemExit(f"arm {arm}: param {k}={v!r} is not a number")


def prereg() -> dict:
    if sha(PREREG) != PREREG_SHA.read_text().split()[0]:
        raise SystemExit("preregistration.json changed after it was hash-locked")
    if sha(GATE_CHOICE) != GATE_CHOICE_SHA:
        raise SystemExit("gate_choice.json changed")
    pr = json.loads(PREREG.read_text())
    gc_ = json.loads(GATE_CHOICE.read_text())["params"]
    if pr["reference_arms"][G] != gc_:
        raise SystemExit("gate parameters differ from gate_choice.json")
    eta = json.loads(ETA_CHOICE.read_text())["chosen_params"]["ThreshAdapt"]["eta"]
    if pr["reference_arms"][TA]["eta"] != eta:
        raise SystemExit("ThreshAdapt eta differs from P3 eta_choice.json")
    typecheck(pr["reference_arms"])
    for v in pr["screening"]["variants"].values():
        typecheck({"v": v})
    return pr


def eval_arms(pr) -> dict:
    """Reference arms + the integral arm and its control with the screened parameters."""
    if sha(CHOICE) != CHOICE_SHA.read_text().split()[0]:
        raise SystemExit("integral_choice.json changed after it was hash-locked")
    ch = json.loads(CHOICE.read_text())
    p = ch["params"]
    arms = dict(pr["reference_arms"])
    arms[INT] = dict(p)
    arms[CTL] = {**p, "k_sign": "shuffled"}
    typecheck(arms)
    return arms


def spec_of(shift, severity, onset=3.0, params=None):
    return {"shift": shift, "severity": float(severity), "onset_s": float(onset),
            "params": params or {}, "layout": "random", "layout_id": None, "layout_map": None}


def units_of(block: dict):
    """block: {"shift", "severity", "seeds": [a, b]} or {"shift": "trap", "layouts": [...] , "seed0"}."""
    if block["shift"] == "trap":
        if "layouts_net" in block:     # screening: (layout, net) pairs
            return [(n, block["seed0"] + i, spec_of("trap", L)) for i, (L, n) in enumerate(block["layouts_net"])]
        return [(n, block["seed0"] + i, spec_of("trap", L)) for i, L in enumerate(block["layouts"]) for n in NETS]
    seeds = range(block["seeds"][0], block["seeds"][1] + 1)
    return [(n, s, spec_of(block["shift"], block["severity"])) for s in seeds for n in NETS]


def _task(exp, name, net, seed, spec, n_eps, params, wlog_dir):
    import nmc.controllers.thresh_integral  # noqa: F401  (registers the S5 controllers)
    t0 = time.time()
    rows = run_task(name, net, seed, spec, n_eps, params, True, wlog_dir)
    gc.collect()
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


# ------------------------------------------------------------------ loadings
def _record(net, seeds, n_eps):
    import torch
    torch.set_num_threads(1)
    from p2_shifts import make_env_cfg, make_env
    from nmc.controllers.snn_v2 import snn_v2_path
    from nmc.controllers.thresh_integral import FrozenRecorderSNNv2
    ctrl = FrozenRecorderSNNv2(snn_v2_path(net), seed=seeds[0])
    succ = []
    for s in seeds:
        cfg = make_env_cfg("none", 0.0, 3.0)
        env = make_env("none", cfg)
        for ep in range(n_eps):
            obs, _ = env.reset(seed=s * 100 + ep)
            ctrl.reset_episode()
            while True:
                a = ctrl.act(obs)
                obs, r, term, trunc, info = env.step(a)
                ctrl.observe(r, obs, term or trunc)
                if term or trunc:
                    break
            succ.append(int(info["reached"]))
        env.close()
        gc.collect()
    return net, np.stack(ctrl.recorded), succ


def loadings(pr, workers):
    from nmc.controllers.snn_v2 import snn_v2_path
    from nmc.controllers.thresh_integral import steering_loading, loading_path
    L = pr["loadings"]
    seeds = list(range(L["seeds"][0], L["seeds"][1] + 1))
    od = OUT / "loadings"
    od.mkdir(parents=True, exist_ok=True)
    summary = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, 3)) as pool:
        res = list(pool.map(_record, NETS, [seeds] * 3, [L["eps"]] * 3))
    for net, X, succ in res:
        g = steering_loading(snn_v2_path(net), X)
        out = {}
        for l, gl in g.items():
            m = float(np.max(np.abs(gl)))
            out[f"k_L{l}"] = gl / m if m > 0 else gl
            out[f"g_raw_L{l}"] = gl
        p = loading_path(snn_v2_path(net))
        np.savez(p, n_obs=len(X), **out)
        summary[f"net{net}"] = {"file": p.name, "sha256": sha(p), "n_decisions": int(len(X)),
                                "frozen_success": float(np.mean(succ)),
                                **{f"L{l}": {"max_abs_g": float(np.max(np.abs(gl))),
                                             "frac_pos": float(np.mean(gl > 0)),
                                             "frac_abs_k_gt_0.1": float(np.mean(np.abs(out[f'k_L{l}']) > 0.1)),
                                             "sum_k": float(out[f"k_L{l}"].sum())} for l, gl in g.items()}}
    (od / "loadings_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


# ------------------------------------------------------------------ bit checks
def bitcheck(pr, workers):
    """(1) frozen SNN v2, ThreshAdapt and gated units reproduce archived PC-2 rows through this runner
    (with thresh_integral imported); (2) integral arm with eta_i = 0 == gated arm (episodes + weightlog);
    (3) one P1 unit (Frozen SNN + e-prop SNN, scripts/powered_retest.run_task) == W1 default_check CSV."""
    import pandas as pd
    od = OUT / "bitcheck"
    od.mkdir(parents=True, exist_ok=True)
    gp = pr["reference_arms"][G]
    tap = pr["reference_arms"][TA]
    P4 = ROOT / "archive/P4_dr_ceiling/ref_pc2"
    S4 = ROOT / "archive/S4_homeostatic_gate/runs"
    sb = spec_of("steer_bias", 0.7)
    cases = [  # (label, arm, params, net, seed, spec, n_eps, ref_csv)
        ("frozen_sb", F, {}, 0, 8000, sb, 30, P4 / "steer_bias/episodes_steer_bias.csv"),
        ("ta_sb", TA, tap, 1, 8001, sb, 30, P4 / "steer_bias/episodes_steer_bias.csv"),
        ("gated_sb", G, gp, 0, 8000, sb, 30, S4 / "ev_steer_bias/episodes_ev_steer_bias.csv"),
        ("int_eta0_sb", INT, {**gp, "eta_i": 0.0}, 0, 8000, sb, 30,
         S4 / "ev_steer_bias/episodes_ev_steer_bias.csv"),
    ]
    lines, allok = [], True
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, 5)) as pool:
        futs = [pool.submit(_task, lab, a, n, s, sp, ne, p, str(od / "weightlog" / lab))
                for lab, a, p, n, s, sp, ne, _ in cases]
        from powered_retest import run_task as p1_task
        fp1 = [pool.submit(p1_task, nm, 0, 7000, "sensor", 0.20, 6) for nm in ("Frozen SNN", "e-prop SNN")]
        res = [f.result() for f in futs]
        p1rows = [r for f in fp1 for r in f.result()]
    cols = ["reached", "collision", "fell", "steps", "env_seed"]
    for (lab, a, p, n, s, sp, ne, ref_csv), (_, _, _, _, rows, _) in zip(cases, res):
        ref = pd.read_csv(ref_csv)
        ref_arm = G if lab == "int_eta0_sb" else a
        ref = ref[(ref.controller == ref_arm) & (ref.net == n) & (ref.seed == s)].sort_values("ep")
        mine = pd.DataFrame(rows)
        ck = lambda x: x if isinstance(x, str) else ""
        same = sum(all(int(x[c]) == int(y[c]) for c in cols) and ck(x["collision_kind"]) == ck(y["collision_kind"])
                   for (_, x), (_, y) in zip(mine.iterrows(), ref.iterrows()))
        ok = same == ne and len(ref) == ne
        allok &= ok
        lines.append(f"{lab}: {a} net {n} seed {s} vs {ref_csv.relative_to(ROOT)} [{ref_arm}]: "
                     f"{same}/{ne} episodes identical; success mine {mine.reached.mean():.3f} ref {ref.reached.mean():.3f}")
    # weightlog equality: integral(eta_i=0) vs gated, common columns
    wg = pd.read_csv(od / "weightlog/gated_sb" / f"{G.replace(' ', '_')}_net0_seed8000.csv")
    wi = pd.read_csv(od / "weightlog/int_eta0_sb" / f"{INT.replace(' ', '_')}_net0_seed8000.csv")
    common = [c for c in wg.columns if c in wi.columns]
    wl = bool(np.array_equal(wg[common].to_numpy(), wi[common].to_numpy()))
    allok &= wl
    lines.append(f"weightlog integral(eta_i=0) == gated on {len(common)} common columns: {wl}")
    ref_p1 = (ROOT / "archive/W1_weekend_2026-11-28/default_check/cur_p1.csv").read_text()
    p1cols = ["controller", "net", "seed", "ep", "reached", "collision", "collision_kind", "fell", "steps"]
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, p1cols, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(p1rows)
    (od / "p1_unit.csv").write_text(buf.getvalue())
    p1ok = buf.getvalue().replace("\r\n", "\n") == ref_p1.replace("\r\n", "\n")
    allok &= p1ok
    lines.append(f"P1 unit (Frozen SNN + e-prop SNN, net 0 seed 7000, sensor 0.20, 6 eps) byte-identical to "
                 f"archive/W1_weekend_2026-11-28/default_check/cur_p1.csv: {p1ok}")
    lines.append(f"ALL OK: {allok}")
    (od / "bitcheck_result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if not allok:
        raise SystemExit("bit-check FAILED")


def experiment(name, pr):
    if name.startswith("scr_"):
        blk = pr["screening"]["blocks"][name]
        arms = dict(pr["screening"]["reference_arms"])
        for vn, vp in pr["screening"]["variants"].items():
            arms[f"{INT}@{vn}"] = vp
        return units_of(blk), arms, pr["screening"]["eps"]
    if name.startswith("ev_"):
        blk = pr["evaluation"]["blocks"][name]
        return units_of(blk), eval_arms(pr), pr["evaluation"]["eps"]
    raise SystemExit(f"unknown experiment {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    if args.workers > 6:
        raise SystemExit("at most 6 workers (shared machine)")
    pr = prereg()
    if args.exp == "loadings":
        return loadings(pr, args.workers)
    if args.exp == "bitcheck":
        return bitcheck(pr, args.workers)
    import mujoco
    env_meta = {"mujoco": mujoco.__version__, "python": platform.python_version(),
                "platform": platform.platform(), "host": platform.node(), "prereg_sha256": sha(PREREG)}
    tasks, files, wdirs = [], {}, {}
    for exp in args.exp.split(","):
        units, arms, eps = experiment(exp, pr)
        od = OUT / "runs" / exp
        od.mkdir(parents=True, exist_ok=True)
        csv_path = od / f"episodes_{exp}.csv"
        files[exp], wdirs[exp] = csv_path, od / "weightlog"
        if not csv_path.exists():
            with open(csv_path, "w", newline="") as f:
                csv.DictWriter(f, FIELDS).writeheader()
        done = done_tasks(csv_path, eps)
        meta_p = od / f"run_{exp}.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {"experiment": exp, "eps": eps,
                                                                       "arms": arms, "launches": []}
        meta["units"] = [[n, s, sp["shift"], sp["severity"], sp["onset_s"]] for n, s, sp in units]
        meta["launches"].append({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **env_meta,
                                 **({"choice_sha256": sha(CHOICE)} if exp.startswith("ev_") else {})})
        meta_p.write_text(json.dumps(meta, indent=1))
        todo = [(exp, a, n, s, sp, eps) for n, s, sp in units for a in arms if (a, n, s) not in done]
        print(f"{exp}: {len(units)} units x {len(arms)} arms, {len(done)} tasks done, {len(todo)} to run", flush=True)
        tasks += [(t, arms[t[1]]) for t in todo]
    if args.dry or not tasks:
        return
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_task, exp, a, n, s, sp, eps, p, str(wdirs[exp]))
                for (exp, a, n, s, sp, eps), p in tasks]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            exp, a, n, s, rows, dt = f.result()
            with open(files[exp], "a", newline="") as fh:
                csv.DictWriter(fh, FIELDS).writerows(rows)
            el = time.time() - t0
            print(f"  [{i + 1}/{len(tasks)}] {exp} | {a} net{n} seed{s}: "
                  f"{np.mean([r['reached'] for r in rows]):.2f} ({dt / 60:.1f} min)  elapsed {el / 60:.1f} min, "
                  f"eta {el / (i + 1) * (len(tasks) - i - 1) / 60:.0f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
