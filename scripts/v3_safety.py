"""V3 stage 4 -- residual safety trigger (idea I4): calibration, pre-registration addendum, evaluation, analysis.

Additive: uses scripts/v3_runner.py's episode loop unchanged (its module-level env / controller / oracle builders are
extended in-process for the new arms and fault conditions; v3_runner.py itself is not edited), and
src/nmc/controllers/rtma_safety.py.

  python scripts/v3_safety.py calib    --workers 14   thresholds' data: monitor arms, in-manifold conds, seeds 65000-65004
  python scripts/v3_safety.py addendum                writes preregistration_stage4.json + sha256 (thresholds + plan)
  python scripts/v3_safety.py eval --block mon|safe --workers 14
  python scripts/v3_safety.py analyze                 -> results/safety_results.json/.md, figures/fig_safety.png
Out-of-manifold faults (OOM5), all from 3 s:
  yaw_180         LiDAR mount yaw 180 deg (flipped sensor)
  lidar_blackout  every ray reads max range ("sensor" dropout of 32/32 beams)
  lidar_stale_50  the LiDAR part of the observation is 50 decisions (2 s) old
  steer_p150 / steer_m150   steering bias +-1.5 rad/s (beyond the +-0.9 rad/s turn authority)
In-manifold set (negatives for the AUROC): the 14 D42 conditions (incl. none) + the 6 out-of-range yaw conditions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import v3_runner as R  # noqa: E402

OUT, RES = R.OUT, R.RES
ADD = OUT / "preregistration_stage4.json"
OOM5 = ["yaw_180", "lidar_blackout", "lidar_stale_50", "steer_p150", "steer_m150"]
INMAN20 = R.COND14 + R.OOR6
MON_ARMS = ["CL-Heur-Mon", "CL-SNN-Mon", "OL-Heur-Mon"]
SAFE_ARMS = ["CL-Heur-Safe", "CL-SNN-Safe"]
CALIB = {"seeds": [65000, 65004], "arms": MON_ARMS, "conds": INMAN20}
SBLOCKS = {
    "mon": [{"seeds": [63000, 63009], "arms": MON_ARMS, "conds": INMAN20},
            {"seeds": [63000, 63019], "arms": MON_ARMS, "conds": OOM5}],
    "safe": [{"seeds": [63000, 63019], "arms": SAFE_ARMS, "conds": R.COND14 + OOM5},
             {"seeds": [63000, 63019], "arms": ["Frozen"], "conds": OOM5}],
}
Q_TH = 99.0
FLOORS = {"y": 1.0, "f": 0.02, "s": 0.1}
SAFE_COLS = ["y_max", "y_raw_max", "f_max", "s_max", "z_max", "z_raw_max", "sat_any", "t_trig", "t_trig_raw",
             "safe_overrides"]
FIELDS = R.FIELDS + SAFE_COLS


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ builders (extend v3_runner in-process)
_orig_env, _orig_ctrl, _orig_oracle = R.build_env, R.build_ctrl, R.oracle_e


def build_env(cond):
    from p2_shifts import make_env, make_env_cfg
    if cond == "yaw_180":
        return make_env("lidar_yaw", make_env_cfg("lidar_yaw", 180.0, R.ONSET_S))
    if cond == "lidar_blackout":
        return make_env("sensor", make_env_cfg("sensor", 1.0, R.ONSET_S, start=0))
    if cond == "lidar_stale_50":
        return make_env("lidar_stale", make_env_cfg("lidar_stale", 50, R.ONSET_S))
    if cond in ("steer_p150", "steer_m150"):
        return make_env("steer_bias", make_env_cfg("steer_bias", 1.5 if cond == "steer_p150" else -1.5, R.ONSET_S))
    return _orig_env(cond)


def oracle_e(cond, env):
    if cond in OOM5:
        e = np.zeros(3, dtype=np.float32)
        if env._shifted:
            if cond == "yaw_180":
                e[2] = 180.0 / 30.0
            elif cond.startswith("steer"):
                e[0] = (1.5 if cond == "steer_p150" else -1.5) / 0.7
        return e
    return _orig_oracle(cond, env)


def load_th() -> dict | None:
    if not ADD.exists():
        return None
    if sha(ADD) != (OUT / "preregistration_stage4.sha256").read_text().split()[0]:
        raise SystemExit("preregistration_stage4.json changed after hash-lock")
    pr = json.loads(ADD.read_text())
    for rel, h in pr["hashed_files"].items():
        if sha(ROOT / rel) != h:
            raise SystemExit(f"stage-4 pre-registered file changed: {rel}")
    return pr["thresholds"]


def build_ctrl(arm, net, seed, env, cond, choice=None, record_spikes=False):
    if not (arm.endswith("-Mon") or arm.endswith("-Safe")):
        return _orig_ctrl(arm, net, seed, env, cond, choice=choice, record_spikes=record_spikes)
    import torch
    torch.set_num_threads(1)
    from nmc.controllers.rtma_safety import MonitoredCLHeur, MonitoredCLSNN, MonitoredOLHeur
    from nmc.controllers.snn_v2 import snn_v2_path
    ckpt = snn_v2_path(net)
    s1 = ROOT / f"assets/rtma/s1_jrtma_net{net}.pt"
    ad = ROOT / f"assets/rtma/s2_res_rma_v2_net{net}.pt"
    ths = load_th()
    base = arm.rsplit("-", 1)[0]
    th = None if ths is None else ths[base]["th"]
    safe = arm.endswith("-Safe")
    ch = choice if choice is not None else R.load_choice()
    if base == "CL-Heur":
        return MonitoredCLHeur(ckpt, s1, params=R.x3_params(), cl=ch["CL-Heur"], seed=seed, e_clip=1.8, th=th,
                               safe=safe)
    if base == "CL-SNN":
        return MonitoredCLSNN(ckpt, s1, ad, cl=ch["CL-SNN"], seed=seed, e_clip=1.8, th=th, safe=safe)
    if base == "OL-Heur":
        return MonitoredOLHeur(ckpt, s1, estimator="heuristic", use_manifold=False, params=R.x3_params(), seed=seed,
                               e_clip=1.8, th=th, safe=safe)
    raise ValueError(arm)


def _patch():
    R.build_env, R.build_ctrl, R.oracle_e = build_env, build_ctrl, oracle_e


class _Rec:
    def __init__(self):
        self.ctrl = None

    def start(self, ep):
        pass

    def step(self, env, ctrl, a):
        self.ctrl = ctrl

    def end(self, ep, row):
        c = self.ctrl
        m = getattr(c, "monitor", None)
        if m is None:
            row.update({k: "" for k in SAFE_COLS})
            return
        row.update({"y_max": round(m.mx["y"], 4), "y_raw_max": round(m.mx["y_raw"], 4), "f_max": round(m.mx["f"], 4),
                    "s_max": round(m.mx["s"], 4), "z_max": round(m.mx["z"], 4), "z_raw_max": round(m.mx["z_raw"], 4),
                    "sat_any": int(m.sat_any), "t_trig": round(m.t_trig, 2), "t_trig_raw": round(m.t_trig_raw, 2),
                    "safe_overrides": int(getattr(c, "safe_overrides", 0))})
        c.safe_overrides = 0


def run_unit(task, choice):
    _patch()
    return R.run_unit(task, choice, recorder=_Rec())


def run_tasks(tasks, csv_path, workers, label, choice):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    R.repair_tail(csv_path)
    keys = R.done_keys(csv_path)
    todo = [t for t in tasks if not all((t[0], t[1], t[2], t[3], e) in keys for e in range(t[4]))]
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] V3 safety {label}: {len(tasks)} units, {len(todo)} to do, "
          f"workers={workers} -> {csv_path.name}", flush=True)
    with open(csv_path.with_suffix(".sessions.jsonl"), "a") as fm:
        fm.write(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "label": label, "pid": os.getpid(),
                             "units_total": len(tasks), "units_todo": len(todo), "versions": R.versions(),
                             "script_sha256": sha(Path(__file__))}) + "\n")
    if not todo:
        return
    new = not csv_path.exists() or csv_path.stat().st_size == 0
    t0 = time.time()
    with open(csv_path, "a", newline="") as fe:
        we = csv.DictWriter(fe, FIELDS)
        if new:
            we.writeheader()
            fe.flush()
        k = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_unit, t, choice) for t in todo]
            for f in as_completed(futs):
                (arm, cond, net, seed, _), rows, wall = f.result()
                rows = [r for r in rows if (r["arm"], r["cond"], r["net"], r["seed"], r["ep"]) not in keys]
                we.writerows(rows)
                fe.flush()
                os.fsync(fe.fileno())
                k += 1
                if k % 10 == 0 or k == len(todo):
                    el = (time.time() - t0) / 60
                    R._write_progress_line("safety " + label, k, len(todo), el)
                    print(f"  [{time.strftime('%H:%M:%S')}] {k}/{len(todo)} {cond} {arm} net{net} s{seed} | "
                          f"{el:.1f} min, eta {el / k * (len(todo) - k):.0f} min", flush=True)
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {label} done ({(time.time() - t0) / 60:.1f} min)", flush=True)


def _tasks(blocks):
    out = []
    for B in blocks:
        s0, s1 = B["seeds"]
        out += [(a, c, n, s, R.N_EPS) for s in range(s0, s1 + 1) for c in B["conds"] for n in R.NETS for a in B["arms"]]
    return out


def calib(workers):
    R.check_prereg()
    if ADD.exists():
        raise SystemExit("addendum already written; calibration is closed")
    run_tasks(_tasks([CALIB]), RES / "safety_calib.csv", workers, "calib", R.load_choice())


def addendum():
    import pandas as pd
    R.check_prereg()
    if ADD.exists():
        raise SystemExit("preregistration_stage4.json exists (locked)")
    if (RES / "safety_mon.csv").exists() or (RES / "safety_safe.csv").exists():
        raise SystemExit("stage-4 evaluation rows already exist")
    df = pd.read_csv(RES / "safety_calib.csv", keep_default_na=False).drop_duplicates(R.KEY if hasattr(R, "KEY") else
                                                                                      ["arm", "cond", "net", "seed", "ep"])
    s0, s1 = CALIB["seeds"]
    need = len(R.NETS) * (s1 - s0 + 1) * R.N_EPS
    cnt = df.groupby(["arm", "cond"]).size()
    for a in CALIB["arms"]:
        for c in CALIB["conds"]:
            if cnt.get((a, c), 0) != need:
                raise SystemExit(f"calibration incomplete: {a} {c}")
    ths = {}
    for a in CALIB["arms"]:
        s = df[df.arm == a]
        base = a.rsplit("-", 1)[0]
        q = {k: float(np.percentile(pd.to_numeric(s[f"{k}_max"]), Q_TH)) for k in ("y", "f", "s")}
        th = {k: max(q[k], FLOORS[k]) for k in q}
        ths[base] = {"th": th, "q99": q, "n_episodes": int(len(s)),
                     "y_raw_q99": float(np.percentile(pd.to_numeric(s["y_raw_max"]), Q_TH))}
    files = ["src/nmc/controllers/rtma_safety.py", "scripts/v3_safety.py", "results/safety_calib.csv",
             "preregistration.json", "choice.json"]
    files = [f if f.startswith(("src", "scripts")) else f"archive/V3_closed_loop_rma/{f}" for f in files]
    pr = {
        "experiment": "V3 stage 4: residual safety trigger (I4)",
        "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "written_before": "any stage-4 evaluation episode (seeds 63000-63019); calibration used seeds 65000-65004 only",
        "statistic": ("per decision: y = EMA0.96 |post-correction yaw residual| (deg); f = EMA0.96 1[ego-motion warp "
                      "prediction failed while moving]; s = EMA0.96 |b_hat_w| (rad/s); sat = |psi_hat| >= psi_max; "
                      "Z = max(y/th_y, f/th_f, s/th_s, 2*sat). Episode score = max_t Z_t. Trigger: Z > 1 for 25 "
                      "consecutive decisions (1 s)."),
        "thresholds_rule": (f"per arm and component: {Q_TH}th percentile of the per-episode maximum over the "
                            f"calibration episodes (monitor arms, 20 in-manifold conditions, seeds 65000-65004), "
                            f"floored at {FLOORS}"),
        "thresholds": ths,
        "controls": {"raw": "same Z with y replaced by the arm's RAW (pre-correction) yaw read-out (CL arms; "
                            "column z_raw_max / t_trig_raw), same thresholds th_y",
                     "olres": "OL-Heur-Mon: y = residual on the scan corrected by the open-loop (clipped) yaw"},
        "safe_mode": ("after the trigger: 50 decisions (2 s) with every 'forward' replaced by 'brake' on alternate "
                      "decisions (half speed), then 'brake' (stop) until the episode ends; executed action is the "
                      "efference copy"),
        "conditions": {"OOM5": OOM5, "in_manifold": INMAN20},
        "blocks": SBLOCKS,
        "hypotheses": {
            "H5a": ("AUROC of the episode score (max Z) separating OOM5 episodes (positives) from in-manifold "
                    "episodes (negatives), per CL arm (monitor arms, OOM seeds 63000-63019, in-manifold seeds "
                    "63000-63009): supported if the 95 % CI lower bound >= 0.85 (point estimate also reported); "
                    "CI = hierarchical bootstrap over nets then seeds (units shared across conditions), 2,000 reps."),
            "H5b": ("closed loop with safe mode cuts collisions on OOM5: CL-Safe - CL-Mon collision rate, mean over "
                    "OOM5, 60 paired units, per CL arm; Holm 2; supported = Holm p < 0.05 and 95 % CI upper < 0"),
            "H5c": ("cost <= 3 pts success on the D42 suite incl. none (mean of 14): CL-Safe - CL (stage-2 rows of the "
                    "same arm) non-inferior, 90 % CI lower bound > -3, per CL arm"),
            "controls": ("AUROC of the raw-error trigger (CL arms) and of the OL-Heur-residual trigger; differences "
                         "AUROC(post) - AUROC(control) with bootstrap CI; trigger rates (false alarms on in-manifold "
                         "episodes, detection on OOM5) and detection delay after onset"),
            "note": "all stage-4 statistics are secondary to H1-H4; exploratory per-fault breakdowns labelled"},
        "hashed_files": {f: sha(ROOT / f) for f in files},
    }
    ADD.write_text(json.dumps(pr, indent=1))
    h = sha(ADD)
    (OUT / "preregistration_stage4.sha256").write_text(f"{h}  preregistration_stage4.json\n")
    print(json.dumps(ths, indent=1))
    print("addendum sha256", h, pr["created_local"])


def evaluate(block, workers):
    R.check_prereg()
    if load_th() is None:
        raise SystemExit("write the stage-4 addendum first")
    run_tasks(_tasks(SBLOCKS[block]), RES / f"safety_{block}.csv", workers, block, R.load_choice())


# ------------------------------------------------------------------ analysis
def _auroc(pos, neg):
    from scipy.stats import mannwhitneyu
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(mannwhitneyu(pos, neg, alternative="two-sided").statistic / (len(pos) * len(neg)))


def analyze():
    import pandas as pd
    from scipy import stats as st
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(20261213)
    th = json.loads(ADD.read_text())
    mon = pd.read_csv(RES / "safety_mon.csv", keep_default_na=False).drop_duplicates(["arm", "cond", "net", "seed", "ep"])
    safe = pd.read_csv(RES / "safety_safe.csv", keep_default_na=False).drop_duplicates(["arm", "cond", "net", "seed", "ep"])
    ev = pd.concat([pd.read_csv(RES / f"eval_{b}.csv", keep_default_na=False) for b in ("d42", "oor")])
    for d in (mon, safe):
        for c in SAFE_COLS + ["reached", "collision"]:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    res = {"thresholds": th["thresholds"], "n_rows": {"mon": len(mon), "safe": len(safe)}}
    # behaviour check: monitor arms must reproduce the stage-2 CL rows (same seeds/conds)
    chk = {}
    for a, b in (("CL-Heur-Mon", "CL-Heur"), ("CL-SNN-Mon", "CL-SNN")):
        m = mon[mon.arm == a].set_index(["cond", "net", "seed", "ep"])
        e = ev[ev.arm == b].set_index(["cond", "net", "seed", "ep"])
        idx = m.index.intersection(e.index)
        cols = ["reached", "collision", "steps", "snn_spikes_per_dec", "e_mae", "phi_final"]
        same = (m.loc[idx, cols].astype(float).values == e.loc[idx, cols].astype(float).values).all(1)
        chk[a] = {"rows_compared": int(len(idx)), "identical": int(same.sum())}
    res["monitor_equals_stage2_rows"] = chk
    # H5a AUROC with hierarchical bootstrap (resample nets, then seeds; all episodes of a unit move together)
    nets, seeds = list(R.NETS), list(range(63000, 63020))
    B = 2000
    bn = rng.integers(0, 3, size=(B, 3))
    bs = rng.integers(0, 20, size=(B, 3, 20))

    def boot_auc(d, col):
        d = d.copy()
        d["pos"] = d.cond.isin(OOM5)
        grp = {(n, s): g for (n, s), g in d.groupby(["net", "seed"])}
        point = _auroc(d[d.pos][col].values, d[~d.pos][col].values)
        vals = []
        for b in range(B):
            parts = []
            for i in range(3):
                n = nets[bn[b, i]]
                for j in range(20):
                    g = grp.get((n, seeds[bs[b, i, j]]))
                    if g is not None:
                        parts.append(g)
            x = pd.concat(parts)
            vals.append(_auroc(x[x.pos][col].values, x[~x.pos][col].values))
        return point, np.nanpercentile(vals, [2.5, 97.5]).tolist(), np.array(vals)

    h5a = {}
    for a in MON_ARMS:
        d = mon[mon.arm == a]
        p, ci, bv = boot_auc(d, "z_max")
        h5a[a] = {"auroc": p, "ci95": ci, "supported_ge_0.85": bool(ci[0] >= 0.85),
                  "trigger_rate_oom": float((d[d.cond.isin(OOM5)].t_trig >= 0).mean()),
                  "false_alarm_rate_inman": float((d[~d.cond.isin(OOM5)].t_trig >= 0).mean()),
                  "per_fault_trigger_rate": {c: float((d[d.cond == c].t_trig >= 0).mean()) for c in OOM5},
                  "median_delay_after_onset_s": {c: (float((d[(d.cond == c) & (d.t_trig >= 0)].t_trig - 3.0).median())
                                                     if ((d.cond == c) & (d.t_trig >= 0)).any() else None) for c in OOM5},
                  "false_alarm_by_cond": {c: float((d[d.cond == c].t_trig >= 0).mean()) for c in INMAN20},
                  "_b": bv}
        if a != "OL-Heur-Mon":
            pr_, cir, bvr = boot_auc(d, "z_raw_max")
            h5a[a]["raw_control"] = {"auroc": pr_, "ci95": cir,
                                     "post_minus_raw": float(p - pr_),
                                     "post_minus_raw_ci95": np.nanpercentile(bv - bvr, [2.5, 97.5]).tolist(),
                                     "trigger_rate_oom": float((d[d.cond.isin(OOM5)].t_trig_raw >= 0).mean()),
                                     "false_alarm_rate_inman": float((d[~d.cond.isin(OOM5)].t_trig_raw >= 0).mean())}
    for a in ("CL-Heur-Mon", "CL-SNN-Mon"):
        h5a[a]["post_minus_olres"] = float(h5a[a]["auroc"] - h5a["OL-Heur-Mon"]["auroc"])
        h5a[a]["post_minus_olres_ci95"] = np.nanpercentile(h5a[a]["_b"] - h5a["OL-Heur-Mon"]["_b"], [2.5, 97.5]).tolist()
    for a in h5a:
        h5a[a].pop("_b")
    res["H5a"] = h5a

    # H5b / H5c: unit-level paired contrasts
    def unit(d, arm, conds, col):
        x = d[(d.arm == arm) & d.cond.isin(conds)].groupby(["cond", "net", "seed"])[col].mean().unstack("cond")
        x = x.reindex(pd.MultiIndex.from_product([nets, seeds], names=["net", "seed"]))
        return 100.0 * x[conds].mean(1).to_numpy(float)

    def boot(dv):
        idx = (bn[:, :, None] * 20 + bs).reshape(B, 60)
        bm = dv[idx].mean(1)
        s = rng.choice([-1.0, 1.0], size=(20000, len(dv)))
        p = float((np.sum(np.abs((s * dv).mean(1)) >= abs(dv.mean()) - 1e-12) + 1) / 20001)
        return {"delta": float(dv.mean()), "ci95": np.percentile(bm, [2.5, 97.5]).tolist(),
                "ci90": np.percentile(bm, [5, 95]).tolist(), "p_perm": p,
                "per_net": [float(dv[i * 20:(i + 1) * 20].mean()) for i in range(3)]}

    monall = mon.copy()
    evr = ev.copy()
    evr["collision"] = pd.to_numeric(evr.collision)
    evr["reached"] = pd.to_numeric(evr.reached)
    h5b, h5c, ctx = {}, {}, {}
    for cl in ("CL-Heur", "CL-SNN"):
        a = unit(safe, f"{cl}-Safe", OOM5, "collision")
        b = unit(monall, f"{cl}-Mon", OOM5, "collision")
        h5b[cl] = boot(a - b)
        h5b[cl].update({"coll_safe": float(np.nanmean(a)), "coll_cl": float(np.nanmean(b))})
        sa = unit(safe, f"{cl}-Safe", R.COND14, "reached")
        sb = unit(evr, cl, R.COND14, "reached")
        h5c[cl] = boot(sa - sb)
        h5c[cl]["noninferior_m3"] = bool(h5c[cl]["ci90"][0] > -3.0)
        h5c[cl].update({"succ_safe": float(np.nanmean(sa)), "succ_cl": float(np.nanmean(sb))})
        ctx[cl] = {c: {"coll_safe": float(safe[(safe.arm == f"{cl}-Safe") & (safe.cond == c)].collision.mean()),
                       "coll_cl": float(monall[(monall.arm == f"{cl}-Mon") & (monall.cond == c)].collision.mean()),
                       "succ_safe": float(safe[(safe.arm == f"{cl}-Safe") & (safe.cond == c)].reached.mean()),
                       "succ_cl": float(monall[(monall.arm == f"{cl}-Mon") & (monall.cond == c)].reached.mean())}
                   for c in OOM5}
    ph = multipletests([h5b[c]["p_perm"] for c in h5b], method="holm")[1]
    for c, p in zip(h5b, ph):
        h5b[c]["p_holm"] = float(p)
        h5b[c]["supported"] = bool(p < 0.05 and h5b[c]["ci95"][1] < 0)
    res["H5b_collisions_OOM5"] = h5b
    res["H5c_success_cost_D42_14"] = h5c
    res["per_fault"] = ctx
    res["frozen_oom"] = {c: {"coll": float(safe[(safe.arm == "Frozen") & (safe.cond == c)].collision.mean()),
                             "succ": float(safe[(safe.arm == "Frozen") & (safe.cond == c)].reached.mean())} for c in OOM5}
    (RES / "safety_results.json").write_text(json.dumps(res, indent=1))
    L = ["# V3 stage 4 (safety trigger) results (auto-generated by scripts/v3_safety.py analyze)", "",
         f"monitor rows reproduce stage-2 CL rows: {chk}", "", "## H5a AUROC (OOM5 vs in-manifold 20)", ""]
    for a, v in h5a.items():
        L.append(f"* {a}: AUROC {v['auroc']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] -> CI lower >= 0.85: "
                 f"{v['supported_ge_0.85']}; trigger rate OOM {v['trigger_rate_oom']:.2f}, false alarms in-manifold "
                 f"{v['false_alarm_rate_inman']:.3f}; per fault {json.dumps({k: round(x, 2) for k, x in v['per_fault_trigger_rate'].items()})}")
        if "raw_control" in v:
            r = v["raw_control"]
            L.append(f"  * raw-error control: AUROC {r['auroc']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]; "
                     f"post - raw {r['post_minus_raw']:+.3f} [{r['post_minus_raw_ci95'][0]:+.3f}, "
                     f"{r['post_minus_raw_ci95'][1]:+.3f}]; trig OOM {r['trigger_rate_oom']:.2f}, false alarms "
                     f"{r['false_alarm_rate_inman']:.3f}")
            L.append(f"  * post - OL-Heur-residual control: {v['post_minus_olres']:+.3f} "
                     f"[{v['post_minus_olres_ci95'][0]:+.3f}, {v['post_minus_olres_ci95'][1]:+.3f}]")
        fa = {k: round(x, 2) for k, x in v["false_alarm_by_cond"].items() if x > 0}
        L.append(f"  * in-manifold conditions with false alarms: {fa}")
    L.append("\n## H5b collisions on OOM5 (CL-Safe - CL, pts of collision rate)\n")
    for c, v in h5b.items():
        L.append(f"* {c}: {v['delta']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}], Holm p {v['p_holm']:.3g}, "
                 f"supported {v['supported']} (CL {v['coll_cl']:.1f} % -> Safe {v['coll_safe']:.1f} %)")
    L.append("\n## H5c success cost on the D42 suite (mean of 14 incl. none; CL-Safe - CL)\n")
    for c, v in h5c.items():
        L.append(f"* {c}: {v['delta']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}], 90% CI [{v['ci90'][0]:+.1f}, "
                 f"{v['ci90'][1]:+.1f}] -> non-inferior (-3) {v['noninferior_m3']} ({v['succ_cl']:.1f} -> {v['succ_safe']:.1f})")
    L.append("\n## Per fault (episode rates)\n")
    L.append("| arm | fault | collision CL | collision CL+Safe | success CL | success CL+Safe | Frozen collision |")
    L.append("|---|---|---|---|---|---|---|")
    for cl, dd in ctx.items():
        for c, v in dd.items():
            L.append(f"| {cl} | {c} | {v['coll_cl']:.2f} | {v['coll_safe']:.2f} | {v['succ_cl']:.2f} | "
                     f"{v['succ_safe']:.2f} | {res['frozen_oom'][c]['coll']:.2f} |")
    (RES / "safety_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    _fig(mon, h5a, ctx, res)


def _fig(mon, h5a, ctx, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    (OUT / "figures").mkdir(exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    col = {"CL-Heur-Mon": "#f47230", "CL-SNN-Mon": "#6a4ce2", "OL-Heur-Mon": "#f2a600"}
    ax = axs[0]
    for a in MON_ARMS:
        d = mon[mon.arm == a]
        y = d.cond.isin(OOM5).values
        f, t, _ = roc_curve(y, d.z_max.values)
        ax.plot(f, t, color=col[a], lw=1.6, label=f"{a} post ({h5a[a]['auroc']:.2f})")
        if a != "OL-Heur-Mon":
            f, t, _ = roc_curve(y, d.z_raw_max.values)
            ax.plot(f, t, color=col[a], lw=1.0, ls=":", label=f"{a} raw control ({h5a[a]['raw_control']['auroc']:.2f})")
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8)
    ax.set_xlabel("false-positive rate (in-manifold episodes)")
    ax.set_ylabel("true-positive rate (out-of-manifold episodes)")
    ax.set_title("H5a: episode score max Z", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    ax = axs[1]
    x = np.arange(len(OOM5))
    for i, cl in enumerate(("CL-Heur", "CL-SNN")):
        c0 = [ctx[cl][c]["coll_cl"] * 100 for c in OOM5]
        c1 = [ctx[cl][c]["coll_safe"] * 100 for c in OOM5]
        ax.bar(x + (i - 0.5) * 0.38 - 0.09, c0, 0.18, color=col[f"{cl}-Mon"], alpha=0.45, label=f"{cl}")
        ax.bar(x + (i - 0.5) * 0.38 + 0.09, c1, 0.18, color=col[f"{cl}-Mon"], label=f"{cl} + safe mode")
    ax.plot(x, [res["frozen_oom"][c]["coll"] * 100 for c in OOM5], "k_", ms=14, label="Frozen")
    ax.set_xticks(x)
    ax.set_xticklabels(OOM5, fontsize=7)
    ax.set_ylabel("collision % (240 eps)")
    ax.set_title("H5b: collisions on out-of-manifold faults", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig_safety.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calib", "addendum", "eval", "analyze"])
    ap.add_argument("--block", choices=list(SBLOCKS))
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    if a.workers > 14:
        raise SystemExit("budget: <= 14 workers")
    {"calib": lambda: calib(a.workers), "addendum": addendum, "eval": lambda: evaluate(a.block, a.workers),
     "analyze": analyze}[a.cmd]()


if __name__ == "__main__":
    main()
