"""V3.1 (archive/V3_1_gated_closed_loop) -- gated closed-loop ReS-RMA: resumable runner.

Additive: imports scripts/v3_runner.py (and v3_safety.py's fault builders) UNCHANGED and only extends their builders
in-process (as v3_safety.py did); the episode loop is v3_runner.run_unit verbatim, with a read-only recorder that adds
the V3.1 diagnostic and monitor columns.

Arms
  V3 parents (built by v3_runner.build_ctrl, V3 choice.json hash-checked):
      Frozen, ReS-RMA-v2 (= OL-SNN), Heuristic-Paths (= OL-Heur), Oracle-Paths (e_clip 3.0), CL-Heur, CL-SNN
  V3.1 (src/nmc/controllers/rtma_closed_loop_gated.py, rtma_safety_v2.py):
      CL-Heur-G / CL-SNN-G     gated closed loop, locked choice.json params; built as MonitoredGated* with the
                               stage-2 thresholds and safe=None (read-only monitor; bit-checked to drive identically)
      CL-Heur-G:hK / CL-SNN-G:sK   screening configs (GRID_HEUR / GRID_SNN), unmonitored
      CL-SNN-G-leak            ablation: V3 CL-SNN params + the chosen leak only
      CL-SNN-G-dc              ablation: V3 CL-SNN params + the de-confounded warp only
      CL-Heur-G0 / CL-SNN-G0   bit-check: gated classes with every gate disabled and V3's locked params
      CL-Heur-G:h0+mon / CL-SNN-G:s0+mon   bit-check: monitored with dummy thresholds that fire, safe=None
      CL-{Heur,SNN}-G-{Stop,Evade}         stage 2 safe modes (scripts/v31_safety.py)

  python scripts/v31_runner.py bitcheck --workers 10
  python scripts/v31_runner.py screen   --workers 10
  python scripts/v31_runner.py eval --block d42|oor --workers 10
Resumable: re-issue the same command. Rows are appended per finished unit (flush + fsync); units whose 4 episode keys
(arm, cond, net, seed, ep) are all present are skipped; a truncated last line is cut before appending.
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
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import v3_runner as R  # noqa: E402
import v3_safety as S3  # noqa: E402  (fault-condition builders only)

OUT = ROOT / "archive" / "V3_1_gated_closed_loop"
RES = OUT / "results"
PREREG = OUT / "preregistration.json"
CHOICE = OUT / "choice.json"
ADD = OUT / "preregistration_stage2.json"
MAX_WORKERS = 10

COND14, OOR6, SHIFTS13 = R.COND14, R.OOR6, R.SHIFTS13
OOM5 = S3.OOM5
NETS, N_EPS = R.NETS, R.N_EPS
SCREEN_CONDS = OOR6 + ["none", "steer_pos", "steer_neg"]
HARM_CONDS = ["none", "steer_pos", "steer_neg"]

# ---------------------------------------------------------------- screening grids (2-level designs)
# CL-Heur-G: V3 CL-Heur base (k_i 0.2, deadband 2, psi_max 180) + deconf; full 2^3 in (leak, ev_n, holdoff_s)
HEUR_BASE = {"k_i": 0.2, "deadband_deg": 2.0, "psi_max_deg": 180.0, "lag_comp": False, "deconf": True}
GRID_HEUR = {f"h{i}": {**HEUR_BASE, "leak": lk, "ev_n": n, "holdoff_s": T}
             for i, (lk, n, T) in enumerate([(lk, n, T) for lk in (0.001, 0.004) for n in (1, 3) for T in (1.0, 2.5)])}
# CL-SNN-G: V3 CL-SNN base (k_i 0.1) + deconf; 2^(5-2) resolution-III fraction in A leak {0.002, 0.006},
# B deadband {1.0, 2.5} deg, C ev_n {3, 10}, D = AB holdoff_s {1.0, 2.5}, E = AC psi_max {80, 90}
SNN_BASE = {"k_i": 0.1, "lag_comp": False, "deconf": True}
_LV = {"A": (0.002, 0.006), "B": (1.0, 2.5), "C": (3, 10), "D": (1.0, 2.5), "E": (80.0, 90.0)}
_RUNS = []
for c in (-1, 1):
    for b in (-1, 1):
        for a in (-1, 1):
            _RUNS.append((a, b, c, a * b, a * c))
GRID_SNN = {f"s{i}": {**SNN_BASE, "leak": _LV["A"][(a + 1) // 2], "deadband_deg": _LV["B"][(b + 1) // 2],
                      "ev_n": _LV["C"][(c + 1) // 2], "holdoff_s": _LV["D"][(d + 1) // 2],
                      "psi_max_deg": _LV["E"][(e + 1) // 2]}
            for i, (a, b, c, d, e) in enumerate(_RUNS)}
PARENT = {"CL-Heur-G": "Heuristic-Paths", "CL-SNN-G": "ReS-RMA-v2"}
SCREEN = {"seeds": [66000, 66009], "conds": SCREEN_CONDS,
          "arms": ["Heuristic-Paths", "ReS-RMA-v2"] + [f"CL-Heur-G:{k}" for k in GRID_HEUR]
          + [f"CL-SNN-G:{k}" for k in GRID_SNN]}
EVAL_SEEDS = [66100, 66119]
EVAL_ARMS = ["Frozen", "ReS-RMA-v2", "Heuristic-Paths", "CL-Heur", "CL-SNN", "Oracle-Paths", "CL-Heur-G", "CL-SNN-G",
             "CL-SNN-G-leak", "CL-SNN-G-dc"]
BLOCKS = {"d42": {"seeds": EVAL_SEEDS, "arms": EVAL_ARMS, "conds": COND14},
          "oor": {"seeds": EVAL_SEEDS, "arms": EVAL_ARMS, "conds": OOR6}}
BITCHECK_UNITS = [(0, 63000), (1, 63007), (2, 63014)]
BITCHECK_ARMS = ["Frozen", "ReS-RMA-v2", "Heuristic-Paths", "Oracle-Paths", "CL-Heur", "CL-SNN", "CL-Heur-G0",
                 "CL-SNN-G0", "CL-Heur-G:h0", "CL-Heur-G:h0+mon", "CL-SNN-G:s0", "CL-SNN-G:s0+mon"]
DUMMY_TH = {"y": 1.0, "f": 0.02, "s": 0.1, "st": 0.5}      # fires often: tests that the monitor is read-only
SEED_RANGES_USED_BEFORE = {
    "D42 eval/dose": "63000-63100", "X1": "63000-63019, 63300-63359", "X3": "63000-63019, 63100-63109, 64000-64004, "
    "64900-64901", "V3 screen / stage-4 calib": "65000-65009", "V3 probe": "65900-65901", "V3 eval": "63000-63019",
    "RTMA (D34)": "61000-61019, 62000", "S4/S5/E-series": "60000-60029", "BL/E2b/E4/LC": "86000-88999 (+77000-77019, "
    "80000-85999, 89000-89999, 90000-96699)", "X2": "71000-75039, 77000-77019", "LRTMA": "71000, 72000",
    "RTMA training episodes": ">= 11,000,000 (env seeds)"}
V31_SEEDS = {"probe (exploratory, before prereg)": "66900-66902", "screen": "66000-66009",
             "stage-2 calibration": "66000-66004 (screening seeds)", "evaluation": "66100-66119",
             "bit-check vs V3 (identity only)": "63000, 63007, 63014", "env seed": "100 * seed + ep"}

V31_DIAG = ["phi_abs_mean", "phi_abs_mean_post", "phi_absmax", "overshoot", "clip_any", "ev_blocked_frac",
            "post_rate_comp", "ad_rate_comp", "n_comp_dec"]
MON_COLS = ["m_y", "m_f", "m_s", "m_st", "sat_any", "satres_any", "z_max", "t_trig", "trig_comp", "safe_overrides",
            "dodge_steps"]
FIELDS = R.FIELDS + V31_DIAG + MON_COLS


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- locks
def check_prereg() -> dict:
    if not PREREG.exists() or sha(PREREG) != (OUT / "preregistration.sha256").read_text().split()[0]:
        raise SystemExit("V3.1 preregistration.json missing or changed after hash-lock")
    pr = json.loads(PREREG.read_text())
    for rel, h in pr["hashed_files"].items():
        if sha(ROOT / rel) != h:
            raise SystemExit(f"pre-registered file changed: {rel}")
    if pr["grid_heur"] != GRID_HEUR or pr["grid_snn"] != GRID_SNN or pr["screen"] != SCREEN or \
            pr["blocks"] != BLOCKS:
        raise SystemExit("design differs from the pre-registration")
    return pr


def load_choice() -> dict:
    if not CHOICE.exists():
        raise SystemExit("choice.json missing: run the screen and v31_choose.py first")
    if sha(CHOICE) != (OUT / "choice.sha256").read_text().split()[0]:
        raise SystemExit("choice.json changed after hash-lock")
    return json.loads(CHOICE.read_text())["params"]


def load_th() -> dict | None:
    if not ADD.exists():
        return None
    if sha(ADD) != (OUT / "preregistration_stage2.sha256").read_text().split()[0]:
        raise SystemExit("preregistration_stage2.json changed after hash-lock")
    pr = json.loads(ADD.read_text())
    for rel, h in pr["hashed_files"].items():
        if sha(ROOT / rel) != h:
            raise SystemExit(f"stage-2 pre-registered file changed: {rel}")
    return pr["thresholds"]


def ctx(need_choice: bool, need_th: bool) -> dict:
    c = {"v3": R.load_choice(), "v31": None, "th": None}
    if need_choice:
        c["v31"] = load_choice()
    if need_th:
        c["th"] = load_th()
        if c["th"] is None:
            raise SystemExit("stage-2 addendum (thresholds) missing")
    return c


# ---------------------------------------------------------------- builders
def g_params(arm: str, c: dict) -> tuple[str, dict]:
    """-> (estimator 'Heur'|'SNN', params) for every gated arm name."""
    base = arm.split("+")[0]
    est = "Heur" if base.startswith("CL-Heur") else "SNN"
    if ":" in base:
        k = base.split(":")[1]
        return est, dict((GRID_HEUR if est == "Heur" else GRID_SNN)[k])
    v3 = c["v3"]["CL-Heur" if est == "Heur" else "CL-SNN"]
    if base in ("CL-Heur-G0", "CL-SNN-G0"):
        return est, {**v3, "deconf": False, "ev_n": 1, "holdoff_s": 0.0}
    if base == "CL-SNN-G-leak":
        return est, {**v3, "leak": c["v31"]["CL-SNN-G"]["leak"], "deconf": False, "ev_n": 1, "holdoff_s": 0.0}
    if base == "CL-SNN-G-dc":
        return est, {**v3, "deconf": True, "ev_n": 1, "holdoff_s": 0.0}
    for g in ("CL-Heur-G", "CL-SNN-G"):
        if base == g or base.startswith(g + "-"):
            return est, dict(c["v31"][g])
    raise ValueError(arm)


def build_ctrl(arm, net, seed, env, cond, choice=None, record_spikes=False):
    c = choice
    if not arm.startswith("CL-") or arm in ("CL-Heur", "CL-SNN"):
        return R._v31_orig_ctrl(arm, net, seed, env, cond, choice=c["v3"] if c else None, record_spikes=record_spikes)
    import torch
    torch.set_num_threads(1)
    from nmc.controllers.rtma_closed_loop_gated import GatedClosedLoopHeuristicController, GatedClosedLoopSNNController
    from nmc.controllers.rtma_safety_v2 import MonitoredGatedCLHeur, MonitoredGatedCLSNN
    from nmc.controllers.snn_v2 import snn_v2_path
    ckpt = snn_v2_path(net)
    s1 = ROOT / f"assets/rtma/s1_jrtma_net{net}.pt"
    ad = ROOT / f"assets/rtma/s2_res_rma_v2_net{net}.pt"
    est, p = g_params(arm, c)
    monitored, th, safe = False, None, None
    if arm.endswith("+mon"):
        monitored, th = True, DUMMY_TH
    elif arm in ("CL-Heur-G", "CL-SNN-G"):
        monitored, th = True, c["th"][arm] if c["th"] else None
    elif arm.endswith("-Stop") or arm.endswith("-Evade"):
        monitored, th, safe = True, c["th"][arm.rsplit("-", 1)[0]], arm.rsplit("-", 1)[1].lower()
    if est == "Heur":
        kw = dict(params=R.x3_params(), cl=p, closed_loop=True, seed=seed, e_clip=1.8)
        if monitored:
            return MonitoredGatedCLHeur(ckpt, s1, th=th, safe=safe, **kw)
        return GatedClosedLoopHeuristicController(ckpt, s1, **kw)
    kw = dict(cl=p, closed_loop=True, seed=seed, e_clip=1.8, record_spikes=record_spikes)
    if monitored:
        return MonitoredGatedCLSNN(ckpt, s1, ad, th=th, safe=safe, **kw)
    return GatedClosedLoopSNNController(ckpt, s1, ad, **kw)


def build_env(cond):
    return S3.build_env(cond)       # OOM5 faults, else v3_runner.build_env (V3 / D42 conditions)


def oracle_e(cond, env):
    return S3.oracle_e(cond, env)


def patch():
    if not hasattr(R, "_v31_orig_ctrl"):
        R._v31_orig_ctrl = R.build_ctrl
    R.build_ctrl, R.build_env, R.oracle_e = build_ctrl, build_env, oracle_e


# ---------------------------------------------------------------- read-only recorder (extra columns)
class Rec:
    def __init__(self, cond):
        self.cond = cond

    def start(self, ep):
        self.phi, self.true, self.sh = [], [], []
        self.pst, self.psl, self.ast, self.asl = [], [], [], []
        self.ctrl = None

    def step(self, env, ctrl, a):
        self.ctrl = ctrl
        self.phi.append(R.applied_yaw(ctrl))
        self.true.append(float(oracle_e(self.cond, env)[2]) * 30.0)
        self.sh.append(bool(env._shifted))
        self.pst.append(getattr(ctrl, "post_spikes_total", 0.0))
        self.psl.append(getattr(ctrl, "post_slots_total", 0))
        self.ast.append(getattr(ctrl, "adapter_spikes_total", 0.0))
        self.asl.append(getattr(ctrl, "adapter_slots_total", 0))

    def end(self, ep, row):
        c = self.ctrl
        phi, true, sh = np.array(self.phi), np.array(self.true), np.array(self.sh, bool)
        n = len(phi)
        row["phi_abs_mean"] = round(float(np.abs(phi).mean()), 3) if n else 0.0
        row["phi_abs_mean_post"] = round(float(np.abs(phi[sh]).mean()), 3) if sh.any() else ""
        row["phi_absmax"] = round(float(np.abs(phi).max()), 3) if n else 0.0
        nz = np.abs(true) > 1e-6
        row["overshoot"] = round(float(max(0.0, np.max(np.sign(true[nz]) * (phi[nz] - true[nz])))), 3) if nz.any() else ""
        if hasattr(c, "cl_trace") and c.cl_trace:
            ps = np.array([x[2] for x in c.cl_trace])
            row["clip_any"] = int(np.any(np.abs(ps) >= c.psi_max - 1e-9))
        else:
            row["clip_any"] = ""
        row["ev_blocked_frac"] = round(getattr(c, "ev_blocked", 0) / max(n, 1), 4) if hasattr(c, "ev_blocked") else ""
        # firing after compensation (first post-onset decision with |phi - true| < 5 and true != 0)
        hit = np.nonzero((np.abs(phi - true) < 5.0) & sh & nz)[0]
        if len(hit) and n > hit[0] + 1:
            k = int(hit[0])
            pst = np.array(self.pst + [getattr(c, "post_spikes_total", 0.0)])
            psl = np.array(self.psl + [getattr(c, "post_slots_total", 0)])
            ast = np.array(self.ast + [getattr(c, "adapter_spikes_total", 0.0)])
            asl = np.array(self.asl + [getattr(c, "adapter_slots_total", 0)])
            # pst[i] = cumulative AFTER decision i; spikes of decisions k+1..end
            row["post_rate_comp"] = round(float((pst[-1] - pst[k]) / max(psl[-1] - psl[k], 1)), 5) if psl[-1] > psl[k] else ""
            row["ad_rate_comp"] = round(float((ast[-1] - ast[k]) / max(asl[-1] - asl[k], 1)), 5) if asl[-1] > asl[k] else ""
            row["n_comp_dec"] = n - 1 - k
        else:
            row["post_rate_comp"] = row["ad_rate_comp"] = ""
            row["n_comp_dec"] = 0
        m = getattr(c, "monitor", None)
        if m is None:
            row.update({k: "" for k in MON_COLS})
            return
        row.update({"m_y": round(m.mx["y"], 4), "m_f": round(m.mx["f"], 4), "m_s": round(m.mx["s"], 4),
                    "m_st": round(m.mx["st"], 4), "sat_any": int(m.sat_any), "satres_any": int(m.satres_any),
                    "z_max": round(m.mx["z"], 4) if m.th is not None else "",
                    "t_trig": round(m.t_trig, 2), "trig_comp": m.trig_comp,
                    "safe_overrides": int(getattr(c, "safe_overrides", 0)), "dodge_steps": int(getattr(c, "dodge_steps", 0))})
        c.safe_overrides = 0
        c.dodge_steps = 0


def run_unit(task, choice):
    patch()
    return R.run_unit(task, choice, recorder=Rec(task[1]))


# ---------------------------------------------------------------- resumable CSV
def heartbeat(label: str, k: int, n: int, el_min: float):
    p = OUT / "logs" / "heartbeat.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"label": label, "done": k, "todo": n, "elapsed_min": round(el_min, 1),
                             "time": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid()}))


def run_tasks(tasks: list, csv_path: Path, workers: int, label: str, choice: dict, fields=None, unit_fn=None):
    fields = fields or FIELDS
    unit_fn = unit_fn or run_unit
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    R.repair_tail(csv_path)
    keys = R.done_keys(csv_path)
    todo = [t for t in tasks if not all((t[0], t[1], t[2], t[3], e) in keys for e in range(t[4]))]
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] V3.1 {label}: {len(tasks)} units, {len(todo)} to do, "
          f"workers={workers}, MuJoCo {R.versions()['mujoco']} -> {csv_path.name}", flush=True)
    with open(csv_path.with_suffix(".sessions.jsonl"), "a") as fm:
        fm.write(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "label": label, "pid": os.getpid(),
                             "workers": workers, "units_total": len(tasks), "units_todo": len(todo),
                             "versions": R.versions(), "runner_sha256": sha(Path(__file__))}) + "\n")
    if not todo:
        heartbeat(label + " (complete)", len(tasks), len(tasks), 0.0)
        return
    new = not csv_path.exists() or csv_path.stat().st_size == 0
    t0 = time.time()
    with open(csv_path, "a", newline="") as fe:
        we = csv.DictWriter(fe, fields)
        if new:
            we.writeheader()
            fe.flush()
        k = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(unit_fn, t, choice) for t in todo]
            for f in as_completed(futs):
                (arm, cond, net, seed, _), rows, wall = f.result()
                rows = [r for r in rows if (r["arm"], r["cond"], r["net"], r["seed"], r["ep"]) not in keys]
                we.writerows(rows)
                fe.flush()
                os.fsync(fe.fileno())
                k += 1
                if k % 10 == 0 or k == len(todo):
                    el = (time.time() - t0) / 60
                    heartbeat(label, k, len(todo), el)
                    print(f"  [{time.strftime('%H:%M:%S')}] {k}/{len(todo)} {cond} {arm} net{net} s{seed} "
                          f"succ {np.mean([r['reached'] for r in rows]) if rows else float('nan'):.2f} | "
                          f"{el:.1f} min, eta {el / k * (len(todo) - k):.0f} min", flush=True)
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {label} done ({(time.time() - t0) / 60:.1f} min)", flush=True)


def tasks_for(seeds, arms, conds, n_eps=N_EPS):
    s0, s1 = seeds
    return [(a, c, n, s, n_eps) for s in range(s0, s1 + 1) for c in conds for n in NETS for a in arms]


# ---------------------------------------------------------------- modes
def bitcheck(workers: int):
    import pandas as pd
    od = OUT / "bitcheck"
    tasks = [(a, c, n, s, N_EPS) for c in COND14 + OOR6 for n, s in BITCHECK_UNITS for a in BITCHECK_ARMS]
    run_tasks(tasks, od / "bitcheck_rows.csv", workers, "bitcheck", ctx(False, False))
    got = pd.read_csv(od / "bitcheck_rows.csv", keep_default_na=False).drop_duplicates(["arm", "cond", "net", "seed", "ep"])
    v3 = pd.concat([pd.read_csv(R.RES / f, keep_default_na=False) for f in ("eval_d42.csv", "eval_oor.csv")],
                   ignore_index=True)
    d42 = pd.read_csv(R.D42_CSV, keep_default_na=False)
    x3 = pd.concat([pd.read_csv(p, keep_default_na=False) for p in R.X3_CSVS], ignore_index=True)
    allcols = [c for c in R.FIELDS if c not in ("arm", "cond", "net", "seed", "ep")]
    d42cols = [c for c in R.D42_COLS if c not in ("arm", "cond", "net", "seed", "ep")]
    checks = []   # (label, got arm, ref df, ref arm, conds, cols)
    for a in ("Frozen", "ReS-RMA-v2", "Heuristic-Paths", "Oracle-Paths"):
        checks.append((f"{a} oor6 vs V3 eval_oor", a, v3, a, OOR6, allcols))
    for a in ("Frozen", "ReS-RMA-v2"):
        checks.append((f"{a} D42-14 vs D42 rows", a, d42, a, COND14, d42cols))
    for a in ("Heuristic-Paths", "Oracle-Paths"):
        checks.append((f"{a} D42-14 vs X3 rows", a, x3, a, COND14, d42cols + R.X3_DIAG))
    for a in ("CL-Heur", "CL-SNN"):
        checks.append((f"{a} 20 conds vs V3 eval_d42/oor", a, v3, a, COND14 + OOR6, allcols))
        checks.append((f"{a}-G0 (gates off) 20 conds vs V3 {a}", f"{a}-G0", v3, a, COND14 + OOR6, allcols))
    for a in ("CL-Heur-G:h0", "CL-SNN-G:s0"):
        checks.append((f"{a}+mon (dummy thresholds, read-only) vs {a}", f"{a}+mon", got, a, COND14 + OOR6,
                       allcols + V31_DIAG))
    lines, allok = [], True
    for label, ga, ref, ra, conds, cols in checks:
        g = got[(got.arm == ga) & got.cond.isin(conds)].set_index(["cond", "net", "seed", "ep"]).sort_index()
        r = ref[(ref.arm == ra) & ref.cond.isin(conds)].drop_duplicates(["cond", "net", "seed", "ep"]).set_index(
            ["cond", "net", "seed", "ep"])
        idx = g.index.intersection(r.index)
        need = len(conds) * len(BITCHECK_UNITS) * N_EPS
        same = (g.loc[idx, cols].astype(str).values == r.loc[idx, cols].astype(str).values).all(1)
        ok = len(idx) == need and bool(same.all())
        allok &= ok
        lines.append(f"{label:62s}: {int(same.sum())}/{len(idx)} rows identical (need {need}) on {len(cols)} columns"
                     + ("" if ok else "  <-- FAIL"))
        if not ok and len(idx):
            bad = g.loc[idx][~same].head(3).reset_index()[["cond", "net", "seed", "ep"]]
            lines.append("    first mismatches: " + bad.to_json(orient="records"))
    trig = got[got.arm.str.endswith("+mon")]
    lines.append(f"monitor dummy-threshold triggers fired in {int((pd.to_numeric(trig.t_trig) >= 0).sum())}/{len(trig)} "
                 f"+mon episodes (the read-only check is non-trivial only if > 0)")
    v = R.versions()
    lines.append(f"units {BITCHECK_UNITS} x {len(COND14 + OOR6)} conditions x {N_EPS} eps; MuJoCo {v['mujoco']} "
                 f"torch {v['torch']} numpy {v['numpy']} {v['os']}")
    lines.append(f"ALL OK: {allok}")
    (od / "bitcheck_result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def screen(workers: int):
    check_prereg()
    run_tasks(tasks_for(SCREEN["seeds"], SCREEN["arms"], SCREEN["conds"]), RES / "screen.csv", workers, "screen",
              ctx(False, False))


def evaluate(block: str, workers: int):
    check_prereg()
    B = BLOCKS[block]
    run_tasks(tasks_for(B["seeds"], B["arms"], B["conds"]), RES / f"eval_{block}.csv", workers, f"eval {block}",
              ctx(True, True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bitcheck", "screen", "eval"])
    ap.add_argument("--block", choices=list(BLOCKS))
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    a = ap.parse_args()
    if a.workers > MAX_WORKERS:
        raise SystemExit(f"budget: <= {MAX_WORKERS} workers (CPU shared with the FPGA work)")
    {"bitcheck": lambda: bitcheck(a.workers), "screen": lambda: screen(a.workers),
     "eval": lambda: evaluate(a.block, a.workers)}[a.cmd]()


if __name__ == "__main__":
    main()
