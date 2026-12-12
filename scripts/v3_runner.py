"""V3 (archive/V3_closed_loop_rma) -- closed-loop predictive-coding LiDAR-yaw RMA: resumable runner.

Additive: nothing shared is edited. D42 environments / oracle / arms come from scripts/rtma_v2_eval.py (imported,
unchanged); X3's Heuristic-Paths is rebuilt exactly as scripts/x3_runner.py builds it (X3 choice.json params).
New arms (src/nmc/controllers/rtma_closed_loop.py):
  CL-Heur        ClosedLoopHeuristicController (X3 Heuristic-Paths + closed-loop yaw), params choice.json
  CL-SNN         ClosedLoopSNNController (D42 ReS-RMA-v2 + closed-loop yaw from a 2nd frozen adapter copy)
  CL-Heur:cK / CL-SNN:cK   screening configs (CL_GRID)
  CL-Heur-OL / CL-SNN-OL   bit-check: closed_loop=False, k_i=0 (CL machinery runs, open-loop yaw applied)
  Oracle-Paths   X3 Oracle-Paths with e_clip 3.0 (identical to X3's e_clip 1.8 on the D42 suite, where |e| <= 1.5;
                 unclipped on the out-of-range yaw set, where 60 / 75 deg = 2.0 / 2.5 normalised)
New conditions (additive env subclasses / existing Go2NavConfig fields): yaw_p60, yaw_m60, yaw_p75, yaw_ramp
(0 -> +60 deg linearly from 3 s to 60 s), yaw_flip_45 (+45 -> -45 at 12 s); yaw_m45 / yaw_p15 = D42's specs.

  python scripts/v3_runner.py bitcheck --workers 14
  python scripts/v3_runner.py probe    --workers 14      (exploratory, seeds 65900-65901, before the prereg)
  python scripts/v3_runner.py screen   --workers 14
  python scripts/v3_runner.py eval --block d42|oor|dose --workers 14
Resumable: re-issue the same command. Rows are appended per finished unit (flushed + fsync); units whose episode keys
(arm, cond, net, seed, ep) are all present are skipped; a truncated last line is cut before appending.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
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

OUT = ROOT / "archive" / "V3_closed_loop_rma"
RES = OUT / "results"
PREREG = OUT / "preregistration.json"
CHOICE = OUT / "choice.json"
D42_CSV = ROOT / "archive/RTMA_v2_heavy/eval_v2_primary.csv"
X3_DIR = ROOT / "archive/X3_nav_heuristic_control"
X3_CSVS = [X3_DIR / "results/eval_primary.csv", X3_DIR / "results/eval_optional.csv"]

COND14 = ["none", "steer_pos", "steer_neg", "steer_extreme", "lidar_yaw_pos", "lidar_yaw_neg", "lidar_yaw_45",
          "cmd_latency", "compound_sb_lat", "compound_sb_yaw", "triple_shift", "steer_flip", "yaw_flip",
          "onset_offset_onset"]
SHIFTS13 = [c for c in COND14 if c != "none"]
OOR6 = ["yaw_p60", "yaw_m60", "yaw_p75", "yaw_m45", "yaw_ramp", "yaw_flip_45"]
D42_YAW4 = ["lidar_yaw_pos", "lidar_yaw_neg", "lidar_yaw_45", "yaw_flip"]
DOSE = ["yaw_p15"]
NETS = (0, 1, 2)
N_EPS = 4
ONSET_S = 3.0
ORACLE_E_CLIP = 3.0

# Extra lidar_yaw severities not in D42's COND_SPECS (yaw_m45 / yaw_p15 are D42 specs and are built by D42 code)
V3_STD_YAW = {"yaw_p60": 60.0, "yaw_m60": -60.0, "yaw_p75": 75.0}
V3_SCHED = ("yaw_ramp", "yaw_flip_45")

# Fixed before the screen from the exploratory probe (design/probe_summary.txt).
CL_FIXED = {"lag_comp": False}
# Screening grid: k_i (3 levels) x a 2^(3-1) half fraction of (deadband, psi_max, leak) with leak = -(deadband*psi_max)
# in +-1 coding -> 12 configs per closed-loop arm. Units: k_i per decision (25 Hz), deadband / psi_max in deg,
# leak per decision.
_HALF = [(0.5, 90.0, 0.0), (0.5, 180.0, 0.002), (2.0, 90.0, 0.002), (2.0, 180.0, 0.0)]
CL_GRID = {f"c{i}": {"k_i": k, "deadband_deg": db, "psi_max_deg": pm, "leak": lk, **CL_FIXED}
           for i, (k, (db, pm, lk)) in enumerate([(k, h) for k in (0.1, 0.2, 0.4) for h in _HALF])}
SCREEN = {"seeds": [65000, 65009], "conds": OOR6 + D42_YAW4 + ["none"],
          "arms": ["Heuristic-Paths", "ReS-RMA-v2"] + [f"CL-Heur:{k}" for k in CL_GRID]
          + [f"CL-SNN:{k}" for k in CL_GRID]}
BLOCKS = {
    "d42": {"seeds": [63000, 63019], "arms": ["CL-Heur", "CL-SNN"], "conds": COND14},
    "oor": {"seeds": [63000, 63019],
            "arms": ["Frozen", "ReS-RMA-v2", "Heuristic-Paths", "CL-Heur", "CL-SNN", "Oracle-Paths"],
            "conds": OOR6},
    "dose": {"seeds": [63000, 63019],
             "arms": ["Frozen", "ReS-RMA-v2", "Heuristic-Paths", "CL-Heur", "CL-SNN", "Oracle-Paths"],
             "conds": DOSE},
}
BITCHECK_UNITS = [(0, 63000), (1, 63007), (2, 63014)]
# bit-check arm -> (reference arm, reference source)
BITCHECK = {"Frozen": ("Frozen", "d42"), "ReS-RMA-v2": ("ReS-RMA-v2", "d42"),
            "Heuristic-Paths": ("Heuristic-Paths", "x3"), "Oracle-Paths": ("Oracle-Paths", "x3"),
            "CL-Heur-OL": ("Heuristic-Paths", "x3"), "CL-SNN-OL": ("ReS-RMA-v2", "d42")}
PROBE = {"seeds": [65900, 65901], "conds": ["yaw_p60", "yaw_m45", "yaw_flip_45", "none", "steer_pos"],
         "arms": [f"CL-{e}:p{i}" for e in ("Heur", "SNN") for i in range(4)]}
PROBE_GRID = {f"p{i}": {"k_i": k, "deadband_deg": 0.5, "psi_max_deg": 180.0, "leak": 0.0, "lag_comp": lc}
              for i, (k, lc) in enumerate([(0.1, False), (0.1, True), (0.4, False), (0.4, True)])}

D42_COLS = ["arm", "cond", "net", "seed", "ep", "env_seed", "reached", "collision", "collision_kind", "fell",
            "steps", "snn_spikes_per_dec", "adapter_rate", "mean_z_norm", "e_mae"]
X3_DIAG = ["pA_frac", "pB_frac", "e0_mean", "e1_mean", "e2_mean"]
V3_DIAG = ["yaw_true_post", "phi_mean_post", "phi_final", "yaw_abs_err_post", "t_comp", "osc_sign_per_s",
           "osc_rev_per_s", "gate_duty", "gate_duty_post", "post_rate", "dpc_mean", "dpc_max", "sat_frac",
           "res_abs_mean_post"]
FIELDS = D42_COLS + X3_DIAG + V3_DIAG


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ environments + oracle
def _yaw_sched_env_cls():
    from nmc.envs.go2_nav_env import Go2NavConfig, Go2NavEnv

    class YawScheduleEnv(Go2NavEnv):
        """lidar_yaw with a time-varying mount angle (additive subclass; the angle is set right before each
        raycast from the env time of that observation)."""

        def __init__(self, mode: str, onset_s: float = ONSET_S):
            self.v3_mode = str(mode)
            self.v3_onset = float(onset_s)
            super().__init__(Go2NavConfig(shift_type="lidar_yaw", lidar_yaw_deg=0.0, shift_time_s=onset_s,
                                          episode_len_s=60.0))

        def yaw_at(self, t: float) -> float:
            if self.v3_mode == "yaw_ramp":
                return 60.0 * float(np.clip((t - self.v3_onset) / (60.0 - self.v3_onset), 0.0, 1.0))
            if self.v3_mode == "yaw_flip_45":
                return 45.0 if t < 12.0 else -45.0
            raise ValueError(self.v3_mode)

        def _raycast_lidar(self):
            self.cfg.lidar_yaw_deg = self.yaw_at(self.t)
            return super()._raycast_lidar()

        def current_yaw_deg(self) -> float:
            return self.yaw_at(self.t) if self._shifted else 0.0

    return YawScheduleEnv


def build_env(cond: str):
    from rtma_v2_eval import COND_SPECS
    from rtma_v2_eval import build_env as d42_build_env
    from p2_shifts import make_env, make_env_cfg
    if cond in COND_SPECS:
        return d42_build_env(cond)
    if cond in V3_STD_YAW:
        return make_env("lidar_yaw", make_env_cfg("lidar_yaw", V3_STD_YAW[cond], ONSET_S))
    if cond in V3_SCHED:
        return _yaw_sched_env_cls()(cond)
    raise ValueError(f"unknown condition {cond!r}")


def oracle_e(cond: str, env) -> np.ndarray:
    from nmc.controllers.rtma import PRIV_SCALES
    from rtma_v2_eval import COND_SPECS, oracle_e_phys
    if cond in COND_SPECS:
        return oracle_e_phys(cond, env)
    if cond in V3_STD_YAW:
        if not env._shifted:
            return np.zeros(3, dtype=np.float32)
        return np.array([0.0, 0.0, V3_STD_YAW[cond] / PRIV_SCALES[2]], dtype=np.float32)
    if cond in V3_SCHED:
        return np.array([0.0, 0.0, env.current_yaw_deg() / PRIV_SCALES[2]], dtype=np.float32)
    raise ValueError(cond)


# ------------------------------------------------------------------ controllers
def x3_params() -> dict:
    ch = X3_DIR / "choice.json"
    if sha(ch) != (X3_DIR / "choice.sha256").read_text().split()[0]:
        raise SystemExit("X3 choice.json changed after its hash-lock")
    return json.loads(ch.read_text())["params"]


def load_choice() -> dict:
    if not CHOICE.exists():
        raise SystemExit("choice.json missing: run the screen and v3_choose.py first")
    if sha(CHOICE) != (OUT / "choice.sha256").read_text().split()[0]:
        raise SystemExit("choice.json changed after hash-lock")
    return json.loads(CHOICE.read_text())["params"]


def check_prereg() -> dict:
    if not PREREG.exists() or sha(PREREG) != (OUT / "preregistration.sha256").read_text().split()[0]:
        raise SystemExit("preregistration.json missing or changed after hash-lock")
    pr = json.loads(PREREG.read_text())
    for rel, h in pr["hashed_files"].items():
        if sha(ROOT / rel) != h:
            raise SystemExit(f"pre-registered file changed: {rel}")
    if pr["cl_grid"] != CL_GRID or pr["blocks"] != BLOCKS or pr["screen"] != SCREEN:
        raise SystemExit("design differs from the pre-registration")
    return pr


def cl_params(arm: str, choice: dict | None) -> dict:
    base, _, cfg = arm.partition(":")
    if cfg:
        return (CL_GRID if cfg in CL_GRID else PROBE_GRID)[cfg]
    if base.endswith("-OL"):
        return {**CL_GRID["c0"], "k_i": 0.0}
    ch = choice if choice is not None else load_choice()
    return ch[base]


def build_ctrl(arm: str, net: int, seed: int, env, cond: str, choice: dict | None = None,
               record_spikes: bool = False):
    import torch
    torch.set_num_threads(1)
    from nmc.controllers.snn_v2 import snn_v2_path
    ckpt = snn_v2_path(net)
    s1 = ROOT / f"assets/rtma/s1_jrtma_net{net}.pt"
    ad = ROOT / f"assets/rtma/s2_res_rma_v2_net{net}.pt"
    if arm in ("Frozen", "ReS-RMA-v2"):
        from rtma_v2_eval import build_controller
        return build_controller(arm, net, seed, env, cond, record_spikes=record_spikes)
    from nmc.controllers.rtma_heuristic import HeuristicRTMAController
    if arm == "Heuristic-Paths":
        return HeuristicRTMAController(ckpt, s1, estimator="heuristic", use_manifold=False, params=x3_params(),
                                       seed=seed, e_clip=1.8)
    if arm == "Oracle-Paths":
        return HeuristicRTMAController(ckpt, s1, estimator="oracle", use_manifold=False, seed=seed,
                                       e_clip=ORACLE_E_CLIP, oracle_fn=lambda: oracle_e(cond, env))
    from nmc.controllers.rtma_closed_loop import ClosedLoopHeuristicController, ClosedLoopSNNController
    base = arm.split(":")[0]
    closed = not base.endswith("-OL")
    p = cl_params(arm, choice)
    if base.startswith("CL-Heur"):
        return ClosedLoopHeuristicController(ckpt, s1, params=x3_params(), cl=p, closed_loop=closed, seed=seed,
                                             e_clip=1.8)
    if base.startswith("CL-SNN"):
        return ClosedLoopSNNController(ckpt, s1, ad, cl=p, closed_loop=closed, seed=seed, e_clip=1.8,
                                       record_spikes=record_spikes)
    raise ValueError(f"unknown arm {arm!r}")


def applied_yaw(ctrl) -> float:
    """Pathway-A correction (deg) applied at the last decision, for every arm type."""
    if hasattr(ctrl, "applied_yaw_deg"):
        return float(ctrl.applied_yaw_deg())
    if getattr(ctrl, "sensory_realign", False) and hasattr(ctrl, "last_e_hat"):
        from nmc.controllers.rtma import PRIV_SCALES
        p = float(np.clip(ctrl.last_e_hat[2], -ctrl.e_clip, ctrl.e_clip)) * float(PRIV_SCALES[2])
        return p if abs(p) >= 2.0 else 0.0
    return 0.0


def _sign_changes(x: np.ndarray, eps: float = 0.0) -> int:
    s = np.sign(x[np.abs(x) > eps])
    return int(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0


# ------------------------------------------------------------------ episode loop
def run_unit(task: tuple, choice: dict | None = None, recorder=None):
    """D42 _run_unit loop (+ X3 diagnostics) + read-only V3 diagnostics. task = (arm, cond, net, seed, n_eps)."""
    from nmc.controllers.rtma import PRIV_SCALES
    arm, cond, net_id, seed, n_eps = task
    t0 = time.time()
    env = build_env(cond)
    ctrl = build_ctrl(arm, net_id, seed, env, cond, choice=choice)
    is_cl = hasattr(ctrl, "cl_trace")
    rows = []
    for ep in range(n_eps):
        env_seed = 100 * seed + ep
        obs, _ = env.reset(seed=env_seed)
        ctrl.reset_episode()
        sp0 = getattr(ctrl, "adapter_spikes_total", 0.0)
        sl0 = getattr(ctrl, "adapter_slots_total", 0)
        ps0 = getattr(ctrl, "post_spikes_total", 0.0)
        pl0 = getattr(ctrl, "post_slots_total", 0)
        done = False
        steps = 0
        coll, ckind = False, ""
        e_errs, z_norms, e_hats = [], [], []
        pa = pb = 0
        phis, trues, shifted = [], [], []
        info = {"reached": False, "collision": False, "fell": False, "collision_kind": None}
        if recorder is not None:
            recorder.start(ep)
        while not done:
            a = ctrl.act(obs)
            e_true = None
            if hasattr(ctrl, "last_e_hat"):
                e_true = oracle_e(cond, env)
                if np.linalg.norm(e_true) > 1e-6:
                    e_errs.append(np.abs(ctrl.last_e_hat - e_true))
                z_norms.append(float(np.linalg.norm(ctrl.last_z)))
                eh = ctrl.last_e_hat
                e_hats.append(eh.copy())
                if applied_yaw(ctrl) != 0.0 and getattr(ctrl, "sensory_realign", False):
                    pa += 1
                if getattr(ctrl, "_jac_k", None) is not None and \
                        abs(float(np.clip(eh[0], -ctrl.e_clip, ctrl.e_clip))) >= 0.08:
                    pb += 1
            if e_true is None:
                e_true = oracle_e(cond, env)
            phis.append(applied_yaw(ctrl))
            trues.append(float(e_true[2]) * float(PRIV_SCALES[2]))
            shifted.append(bool(env._shifted))
            if recorder is not None:
                recorder.step(env, ctrl, a)
            obs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, obs, term or trunc)
            steps += 1
            if info.get("collision"):
                coll, ckind = True, info.get("collision_kind") or ""
            done = bool(term or trunc)
        sp_d = getattr(ctrl, "adapter_spikes_total", 0.0) - sp0
        sl_d = getattr(ctrl, "adapter_slots_total", 0) - sl0
        st = ctrl.spike_stats()
        em = np.mean(e_hats, 0) if e_hats else np.zeros(3)
        phis_a, trues_a, sh_a = np.array(phis), np.array(trues), np.array(shifted, bool)
        dur = steps * 0.04
        err = np.abs(phis_a - trues_a)
        t_comp = -1.0
        if sh_a.any() and np.abs(trues_a[sh_a]).max() > 1e-6:
            k_on = int(np.argmax(sh_a))
            hit = np.nonzero((err < 5.0) & sh_a)[0]
            if len(hit):
                t_comp = round((int(hit[0]) - k_on) * 0.04, 2)
        if is_cl:
            tr = ctrl.cl_trace
            res = np.array([x[1] for x in tr])
            psi_next = np.array([x[2] for x in tr])
            act = np.array([x[3] for x in tr], bool)
            dpc = np.zeros(len(res))
            acc = 0.0
            for i, v in enumerate(np.abs(res)):
                acc = 0.96 * acc + 0.04 * v
                dpc[i] = acc
            inc = np.diff(np.concatenate([[0.0], psi_next]))
            osc_rev = _sign_changes(inc, eps=0.05)
            gate = float(act.mean()) if len(act) else 0.0
            gate_post = float(act[sh_a].mean()) if sh_a.any() else 0.0
            sat = float(np.mean(np.abs(psi_next) >= ctrl.psi_max - 1e-9)) if len(psi_next) else 0.0
            res_post = float(np.abs(res[sh_a]).mean()) if sh_a.any() else 0.0
            dpc_mean, dpc_max = float(dpc.mean()), float(dpc.max())
        else:
            osc_rev = _sign_changes(np.diff(np.concatenate([[0.0], phis_a])), eps=0.05)
            gate = gate_post = sat = res_post = dpc_mean = dpc_max = 0.0
        pr = (getattr(ctrl, "post_spikes_total", 0.0) - ps0) / max(getattr(ctrl, "post_slots_total", 0) - pl0, 1)
        rows.append({
            "arm": arm, "cond": cond, "net": net_id, "seed": seed, "ep": ep, "env_seed": env_seed,
            "reached": int(bool(info.get("reached"))), "collision": int(coll), "collision_kind": ckind,
            "fell": int(bool(info.get("fell"))), "steps": steps,
            "snn_spikes_per_dec": round(float(st["spikes_per_decision"]), 2),
            "adapter_rate": round(sp_d / max(sl_d, 1), 5),
            "mean_z_norm": round(float(np.mean(z_norms)) if z_norms else 0.0, 4),
            "e_mae": round(float(np.mean(e_errs)) if e_errs else 0.0, 4),
            "pA_frac": round(pa / steps, 4), "pB_frac": round(pb / steps, 4),
            "e0_mean": round(float(em[0]), 4), "e1_mean": round(float(em[1]), 4), "e2_mean": round(float(em[2]), 4),
            "yaw_true_post": round(float(trues_a[sh_a].mean()) if sh_a.any() else 0.0, 3),
            "phi_mean_post": round(float(phis_a[sh_a].mean()) if sh_a.any() else 0.0, 3),
            "phi_final": round(float(phis_a[-1]), 3),
            "yaw_abs_err_post": round(float(err[sh_a].mean()) if sh_a.any() else 0.0, 3),
            "t_comp": t_comp,
            "osc_sign_per_s": round(_sign_changes(phis_a) / dur, 4),
            "osc_rev_per_s": round(osc_rev / dur, 4),
            "gate_duty": round(gate, 4), "gate_duty_post": round(gate_post, 4),
            "post_rate": round(float(pr), 5),
            "dpc_mean": round(dpc_mean, 4), "dpc_max": round(dpc_max, 4), "sat_frac": round(sat, 4),
            "res_abs_mean_post": round(res_post, 4),
        })
        if recorder is not None:
            recorder.end(ep, rows[-1])
    env.close()
    del ctrl, env
    gc.collect()
    return task, rows, time.time() - t0


# ------------------------------------------------------------------ resumable CSV
def repair_tail(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return
    b = path.read_bytes()
    if not b.endswith(b"\n"):
        cut = b.rfind(b"\n")
        path.write_bytes(b[:cut + 1] if cut >= 0 else b"")
        print(f"repaired truncated tail of {path.name}", flush=True)


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    keys = set()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                keys.add((r["arm"], r["cond"], int(r["net"]), int(r["seed"]), int(r["ep"])))
            except (TypeError, ValueError, KeyError):
                continue
    return keys


def versions() -> dict:
    import mujoco
    import torch
    return {"mujoco": mujoco.__version__, "torch": torch.__version__, "numpy": np.__version__,
            "python": platform.python_version(), "host": platform.node(), "os": platform.platform(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}


def _write_progress_line(label: str, k: int, n: int, el_min: float):
    p = OUT / "logs" / "heartbeat.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"label": label, "done": k, "todo": n, "elapsed_min": round(el_min, 1),
                             "time": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid()}))


def run_tasks(tasks: list, csv_path: Path, workers: int, label: str, choice: dict | None = None):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    repair_tail(csv_path)
    keys = done_keys(csv_path)
    todo = [t for t in tasks if not all((t[0], t[1], t[2], t[3], e) in keys for e in range(t[4]))]
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] V3 {label}: {len(tasks)} units, {len(todo)} to do, "
          f"workers={workers}, MuJoCo {versions()['mujoco']} -> {csv_path.name}", flush=True)
    meta_path = csv_path.with_suffix(".sessions.jsonl")
    with open(meta_path, "a") as fm:
        fm.write(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "label": label, "pid": os.getpid(),
                             "workers": workers, "units_total": len(tasks), "units_todo": len(todo),
                             "versions": versions(), "runner_sha256": sha(Path(__file__))}) + "\n")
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
                # a unit may be partially present after a crash between flushes: write only missing episodes
                rows = [r for r in rows if (r["arm"], r["cond"], r["net"], r["seed"], r["ep"]) not in keys]
                we.writerows(rows)
                fe.flush()
                os.fsync(fe.fileno())
                k += 1
                if k % 10 == 0 or k == len(todo):
                    el = (time.time() - t0) / 60
                    _write_progress_line(label, k, len(todo), el)
                    print(f"  [{time.strftime('%H:%M:%S')}] {k}/{len(todo)} {cond} {arm} net{net} s{seed} "
                          f"succ {np.mean([r['reached'] for r in rows]) if rows else float('nan'):.2f} | "
                          f"{el:.1f} min, eta {el / k * (len(todo) - k):.0f} min", flush=True)
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {label} done ({(time.time() - t0) / 60:.1f} min)", flush=True)


# ------------------------------------------------------------------ modes
def _ref_rows():
    import pandas as pd
    d42 = pd.read_csv(D42_CSV, keep_default_na=False)
    x3 = pd.concat([pd.read_csv(p, keep_default_na=False) for p in X3_CSVS], ignore_index=True)
    return {"d42": d42, "x3": x3}


def bitcheck(workers: int):
    import pandas as pd
    od = OUT / "bitcheck"
    tasks = [(a, c, n, s, N_EPS) for c in COND14 for n, s in BITCHECK_UNITS for a in BITCHECK]
    run_tasks(tasks, od / "bitcheck_rows.csv", workers, "bitcheck")
    got = pd.read_csv(od / "bitcheck_rows.csv", keep_default_na=False).drop_duplicates(
        ["arm", "cond", "net", "seed", "ep"])
    refs = _ref_rows()
    lines, allok = [], True
    for a, (ra, src) in BITCHECK.items():
        ref = refs[src]
        g = got[got.arm == a].set_index(["cond", "net", "seed", "ep"]).sort_index()
        r = ref[ref.arm == ra].set_index(["cond", "net", "seed", "ep"])
        r = r.loc[g.index]
        cols = [c for c in D42_COLS if c not in ("arm", "cond", "net", "seed", "ep")]
        if src == "x3":
            cols = cols + X3_DIAG
        same = (g[cols].astype(str).values == r[cols].astype(str).values).all(1)
        n_ok, n = int(same.sum()), len(g)
        ok = n_ok == n and n == len(COND14) * len(BITCHECK_UNITS) * N_EPS
        allok &= ok
        lines.append(f"{a:16s} vs {src.upper()} {ra:16s}: {n_ok}/{n} episode rows identical on {cols}")
        if n_ok < n:
            bad = g[~same].head(5)
            lines.append("   first mismatches: " + bad.reset_index()[["cond", "net", "seed", "ep"]].to_json(
                orient="records"))
    v = versions()
    lines.append(f"units: {BITCHECK_UNITS} x 14 conditions x {N_EPS} eps; MuJoCo {v['mujoco']} torch {v['torch']} "
                 f"numpy {v['numpy']} {v['os']}")
    lines.append(f"ALL OK: {allok}")
    (od / "bitcheck_result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def probe(workers: int):
    if PREREG.exists():
        raise SystemExit("probe is exploratory and must precede the pre-registration")
    s0, s1 = PROBE["seeds"]
    tasks = [(a, c, n, s, 2) for c in PROBE["conds"] for s in range(s0, s1 + 1) for n in NETS for a in PROBE["arms"]]
    run_tasks(tasks, OUT / "design" / "probe_rows.csv", workers, "probe")


def screen(workers: int):
    check_prereg()
    s0, s1 = SCREEN["seeds"]
    # interleave so a partial screen is informative: seed-major
    tasks = [(a, c, n, s, N_EPS) for s in range(s0, s1 + 1) for c in SCREEN["conds"] for n in NETS
             for a in SCREEN["arms"]]
    run_tasks(tasks, RES / "screen.csv", workers, "screen")


def evaluate(block: str, workers: int):
    check_prereg()
    choice = load_choice()
    B = BLOCKS[block]
    s0, s1 = B["seeds"]
    tasks = [(a, c, n, s, N_EPS) for s in range(s0, s1 + 1) for c in B["conds"] for n in NETS for a in B["arms"]]
    run_tasks(tasks, RES / f"eval_{block}.csv", workers, f"eval {block}", choice=choice)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bitcheck", "probe", "screen", "eval"])
    ap.add_argument("--block", choices=list(BLOCKS))
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    if a.workers > 14 or a.workers > max(1, (os.cpu_count() or 4) - 2):
        raise SystemExit("budget: <= 14 workers and >= 2 cores free")
    {"bitcheck": lambda: bitcheck(a.workers), "probe": lambda: probe(a.workers),
     "screen": lambda: screen(a.workers), "eval": lambda: evaluate(a.block, a.workers)}[a.cmd]()


if __name__ == "__main__":
    main()
