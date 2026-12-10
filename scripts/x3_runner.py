"""X3 (archive/X3_nav_heuristic_control) -- heuristic-estimator controls for D42's navigation spiking RMA.

Additive: nothing shared is edited. Environments, oracle e and the D42 arms (Frozen, ReS-RMA-v2, Oracle-TM)
come from scripts/rtma_v2_eval.py (imported, unchanged). New arms:
  Heuristic-TM        HeuristicRTMAController(estimator="heuristic", use_manifold=True)   (choice.json params)
  Heuristic-Paths     HeuristicRTMAController(estimator="heuristic", use_manifold=False)  (z = 0)
  ReS-RMA-v2-NoPaths  RTMAController(res_rma_v2 adapter, sensory_realign=False, jacobian_alpha=0.0) (z only)
  Oracle-Paths        HeuristicRTMAController(estimator="oracle", use_manifold=False)     (optional)
  Oracle-TM-sub       HeuristicRTMAController(estimator="oracle", use_manifold=True)      (check: == Oracle-TM)
  H:c0..H:c7          screening configurations of Heuristic-TM (preregistration.json "screen_grid")
Episode loop = D42 `_run_unit` (env seed 100*seed+ep, controller seed = unit seed, reset_episode() between the
unit's episodes) plus extra diagnostic columns that only READ controller state.

  python scripts/x3_runner.py bitcheck --workers 14
  python scripts/x3_runner.py screen   --workers 14
  python scripts/x3_runner.py eval --block primary  --workers 14
  python scripts/x3_runner.py eval --block optional --workers 14
Resumable: re-issue the same command. Rows are appended per finished unit (flushed); units whose 4 episode keys
(arm, cond, net, seed, ep) are already present are skipped; a truncated last line is cut before appending.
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

OUT = ROOT / "archive" / "X3_nav_heuristic_control"
RES = OUT / "results"
PREREG = OUT / "preregistration.json"
CHOICE = OUT / "choice.json"
D42_CSV = ROOT / "archive/RTMA_v2_heavy/eval_v2_primary.csv"

COND14 = ["none", "steer_pos", "steer_neg", "steer_extreme", "lidar_yaw_pos", "lidar_yaw_neg", "lidar_yaw_45",
          "cmd_latency", "compound_sb_lat", "compound_sb_yaw", "triple_shift", "steer_flip", "yaw_flip",
          "onset_offset_onset"]
NETS = (0, 1, 2)
N_EPS = 4
D42_ARMS = ("Frozen", "ReS-RMA-v2", "Oracle-TM")

# Screening grid: 2^(4-1) fractional factorial (D = ABC), A = k_s, B = lam_s, C = tau_y, D = k_l.
# Fixed: s_y = +1, k_y = 1, tau_l = 0.02 (from the exploratory probe, design/probe_summary.txt).
_FIXED = {"s_y": 1.0, "k_y": 1.0, "tau_l": 0.02}
SCREEN_GRID = {
    "c0": {"k_s": 1.00, "lam_s": 0.00, "tau_y": 0.03, "k_l": 1.0, **_FIXED},
    "c1": {"k_s": 1.15, "lam_s": 0.00, "tau_y": 0.03, "k_l": 2.0, **_FIXED},
    "c2": {"k_s": 1.00, "lam_s": 0.95, "tau_y": 0.03, "k_l": 2.0, **_FIXED},
    "c3": {"k_s": 1.15, "lam_s": 0.95, "tau_y": 0.03, "k_l": 1.0, **_FIXED},
    "c4": {"k_s": 1.00, "lam_s": 0.00, "tau_y": 0.08, "k_l": 2.0, **_FIXED},
    "c5": {"k_s": 1.15, "lam_s": 0.00, "tau_y": 0.08, "k_l": 1.0, **_FIXED},
    "c6": {"k_s": 1.00, "lam_s": 0.95, "tau_y": 0.08, "k_l": 1.0, **_FIXED},
    "c7": {"k_s": 1.15, "lam_s": 0.95, "tau_y": 0.08, "k_l": 2.0, **_FIXED},
}
SCREEN = {"seeds": [64000, 64004], "arms": ["Frozen"] + [f"H:{k}" for k in SCREEN_GRID], "conds": COND14}
BLOCKS = {
    "primary": {"seeds": [63000, 63019], "arms": ["Heuristic-TM", "Heuristic-Paths", "ReS-RMA-v2-NoPaths"],
                "conds": COND14},
    "optional": {"seeds": [63000, 63019], "arms": ["Oracle-Paths"], "conds": COND14},
}
# Bit-check units: one seed per net, all 14 conditions.
BITCHECK_UNITS = [(0, 63000), (1, 63007), (2, 63014)]

D42_COLS = ["arm", "cond", "net", "seed", "ep", "env_seed", "reached", "collision", "collision_kind", "fell",
            "steps", "snn_spikes_per_dec", "adapter_rate", "mean_z_norm", "e_mae"]
DIAG_COLS = ["pA_frac", "pB_frac", "e0_mean", "e1_mean", "e2_mean"]
FIELDS = D42_COLS + DIAG_COLS


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_choice() -> dict:
    if not CHOICE.exists():
        raise SystemExit("choice.json missing: run the screen and x3_choose.py first")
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
    if pr["screen_grid"] != SCREEN_GRID or pr["blocks"] != BLOCKS or pr["screen"] != SCREEN:
        raise SystemExit("design differs from the pre-registration")
    return pr


def build_ctrl(arm: str, net: int, seed: int, env, cond: str, params: dict | None = None,
               record_spikes: bool = False):
    import torch
    torch.set_num_threads(1)
    from rtma_v2_eval import build_controller, oracle_e_phys
    if arm in D42_ARMS:
        return build_controller(arm, net, seed, env, cond, record_spikes=record_spikes)
    from nmc.controllers.rtma import RTMAController
    from nmc.controllers.rtma_heuristic import HeuristicRTMAController
    from nmc.controllers.snn_v2 import snn_v2_path
    ckpt = snn_v2_path(net)
    s1 = ROOT / f"assets/rtma/s1_jrtma_net{net}.pt"
    if arm == "ReS-RMA-v2-NoPaths":
        ad = ROOT / f"assets/rtma/s2_res_rma_v2_net{net}.pt"
        return RTMAController(ckpt, s1, ad, adapter_kind="res_rma_v2", seed=seed, e_clip=1.8,
                              sensory_realign=False, jacobian_alpha=0.0, record_spikes=record_spikes)
    ofn = (lambda: oracle_e_phys(cond, env))
    if arm == "Oracle-Paths":
        return HeuristicRTMAController(ckpt, s1, estimator="oracle", use_manifold=False, seed=seed,
                                       e_clip=1.8, oracle_fn=ofn)
    if arm == "Oracle-TM-sub":
        return HeuristicRTMAController(ckpt, s1, estimator="oracle", use_manifold=True, seed=seed,
                                       e_clip=1.8, oracle_fn=ofn)
    if arm.startswith("H:"):
        return HeuristicRTMAController(ckpt, s1, estimator="heuristic", use_manifold=True,
                                       params=SCREEN_GRID[arm[2:]], seed=seed, e_clip=1.8)
    if arm in ("Heuristic-TM", "Heuristic-Paths"):
        p = params if params is not None else load_choice()
        return HeuristicRTMAController(ckpt, s1, estimator="heuristic", use_manifold=(arm == "Heuristic-TM"),
                                       params=p, seed=seed, e_clip=1.8)
    raise ValueError(f"unknown arm {arm!r}")


def run_unit(task: tuple, params: dict | None = None, recorder=None):
    """D42 _run_unit loop + read-only diagnostics. task = (arm, cond, net, seed, n_eps)."""
    from rtma_v2_eval import build_env, oracle_e_phys
    from nmc.controllers.rtma import PRIV_SCALES
    arm, cond, net_id, seed, n_eps = task
    t0 = time.time()
    env = build_env(cond)
    ctrl = build_ctrl(arm, net_id, seed, env, cond, params=params)
    rows = []
    for ep in range(n_eps):
        env_seed = 100 * seed + ep
        obs, _ = env.reset(seed=env_seed)
        ctrl.reset_episode()
        sp0 = getattr(ctrl, "adapter_spikes_total", 0.0)
        sl0 = getattr(ctrl, "adapter_slots_total", 0)
        done = False
        steps = 0
        coll, ckind = False, ""
        e_errs, z_norms, e_hats = [], [], []
        pa = pb = 0
        info = {"reached": False, "collision": False, "fell": False, "collision_kind": None}
        if recorder is not None:
            recorder.start(ep)
        while not done:
            a = ctrl.act(obs)
            if hasattr(ctrl, "last_e_hat"):
                e_true = oracle_e_phys(cond, env)
                if np.linalg.norm(e_true) > 1e-6:
                    e_errs.append(np.abs(ctrl.last_e_hat - e_true))
                z_norms.append(float(np.linalg.norm(ctrl.last_z)))
                eh = ctrl.last_e_hat
                e_hats.append(eh.copy())
                if getattr(ctrl, "sensory_realign", False) and \
                        abs(float(np.clip(eh[2], -ctrl.e_clip, ctrl.e_clip)) * float(PRIV_SCALES[2])) >= 2.0:
                    pa += 1
                if getattr(ctrl, "_jac_k", None) is not None and \
                        abs(float(np.clip(eh[0], -ctrl.e_clip, ctrl.e_clip))) >= 0.08:
                    pb += 1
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
        })
        if recorder is not None:
            recorder.end(ep, rows[-1])
    env.close()
    del ctrl, env
    gc.collect()
    return task, rows, time.time() - t0


def _run_unit_d42(task):
    from rtma_v2_eval import _run_unit
    return task, _run_unit(task)


# ------------------------------------------------------------------ resumable CSV
def repair_tail(path: Path) -> None:
    """Cut a truncated last line (process killed mid-write)."""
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


def run_tasks(tasks: list, csv_path: Path, workers: int, label: str, params: dict | None = None):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    repair_tail(csv_path)
    keys = done_keys(csv_path)
    todo = [t for t in tasks if not all((t[0], t[1], t[2], t[3], e) in keys for e in range(t[4]))]
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] X3 {label}: {len(tasks)} units, {len(todo)} to do, "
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
            futs = [ex.submit(run_unit, t, params) for t in todo]
            for f in as_completed(futs):
                (arm, cond, net, seed, _), rows, wall = f.result()
                we.writerows(rows)
                fe.flush()
                os.fsync(fe.fileno())
                k += 1
                if k % 10 == 0 or k == len(todo):
                    el = (time.time() - t0) / 60
                    print(f"  [{time.strftime('%H:%M:%S')}] {k}/{len(todo)} {cond} {arm} net{net} s{seed} "
                          f"succ {np.mean([r['reached'] for r in rows]):.2f} | {el:.1f} min, "
                          f"eta {el / k * (len(todo) - k):.0f} min", flush=True)
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {label} done ({(time.time() - t0) / 60:.1f} min)", flush=True)


# ------------------------------------------------------------------ modes
def bitcheck(workers: int):
    """(1) This runner's loop reproduces D42 rows for Frozen / ReS-RMA-v2 / Oracle-TM on 42 units each;
    (2) the subclass with the oracle estimator (Oracle-TM-sub) reproduces Oracle-TM rows exactly."""
    import pandas as pd
    od = OUT / "bitcheck"
    tasks = [(a, c, n, s, N_EPS) for c in COND14 for n, s in BITCHECK_UNITS for a in D42_ARMS + ("Oracle-TM-sub",)]
    run_tasks(tasks, od / "bitcheck_rows.csv", workers, "bitcheck")
    got = pd.read_csv(od / "bitcheck_rows.csv", keep_default_na=False)
    got = got.drop_duplicates(["arm", "cond", "net", "seed", "ep"])
    ref = pd.read_csv(D42_CSV, keep_default_na=False)
    cols = [c for c in D42_COLS if c not in ("arm",)]
    lines, allok = [], True
    for a in D42_ARMS + ("Oracle-TM-sub",):
        ra = "Oracle-TM" if a == "Oracle-TM-sub" else a
        g = got[got.arm == a].set_index(["cond", "net", "seed", "ep"]).sort_index()
        r = ref[ref.arm == ra].set_index(["cond", "net", "seed", "ep"]).loc[g.index]
        cmp_cols = [c for c in cols if c not in ("cond", "net", "seed", "ep")]
        if a == "Oracle-TM-sub":
            cmp_cols = [c for c in cmp_cols]  # all D42 columns incl. e_mae / z norm
        same_rows = (g[cmp_cols].astype(str).values == r[cmp_cols].astype(str).values).all(1)
        n_ok, n = int(same_rows.sum()), len(g)
        allok &= (n_ok == n and n == len(COND14) * len(BITCHECK_UNITS) * N_EPS)
        lines.append(f"{a:14s} vs D42 {ra:10s}: {n_ok}/{n} episode rows identical on {cmp_cols}")
        if n_ok < n:
            bad = g[~same_rows].head(5)
            lines.append("   first mismatches: " + bad.reset_index()[["cond", "net", "seed", "ep"]].to_json(orient="records"))
    v = versions()
    lines.append(f"units: {BITCHECK_UNITS} x 14 conditions x {N_EPS} eps; MuJoCo {v['mujoco']} torch {v['torch']} "
                 f"numpy {v['numpy']} {v['os']}")
    lines.append(f"ALL OK: {allok}")
    (od / "bitcheck_result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def screen(workers: int):
    check_prereg()
    s0, s1 = SCREEN["seeds"]
    tasks = [(a, c, n, s, N_EPS) for c in SCREEN["conds"] for s in range(s0, s1 + 1) for n in NETS
             for a in SCREEN["arms"]]
    run_tasks(tasks, RES / "screen.csv", workers, "screen")


def evaluate(block: str, workers: int):
    pr = check_prereg()
    params = load_choice()
    B = BLOCKS[block]
    s0, s1 = B["seeds"]
    # ordering: focus conditions interleaved so a partial run is still informative
    tasks = [(a, c, n, s, N_EPS) for s in range(s0, s1 + 1) for c in B["conds"] for n in NETS for a in B["arms"]]
    run_tasks(tasks, RES / f"eval_{block}.csv", workers, f"eval {block}", params=params)
    _ = pr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bitcheck", "screen", "eval"])
    ap.add_argument("--block", choices=list(BLOCKS))
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    if a.workers > 14:
        raise SystemExit("budget: <= 14 workers")
    {"bitcheck": lambda: bitcheck(a.workers), "screen": lambda: screen(a.workers),
     "eval": lambda: evaluate(a.block, a.workers)}[a.cmd]()


if __name__ == "__main__":
    main()
