"""X1 (archive/X1_d34_rebaseline) -- re-baseline of D42's "D34-Integral" comparator on the D42
14-condition suite with the LOCKED D34 (S5 integral_choice.json) and the LOCKED D30 (S4' gate_choice.json),
next to the parameter variants that the RTMA scripts actually used.

Additive: nothing shared is edited. Environments come from scripts/rtma_v2_eval.build_env (imported,
unchanged; the exact D42 condition definitions); controllers from nmc.controllers.snn_v2.build_controller
(nmc.controllers.thresh_integral registers the D34 class on import). Episode loop = the D42 _run_unit loop
(env seed 100*seed+ep, controller seed = unit seed, controller state carried across the unit's episodes,
reset_episode() between episodes) minus the RTMA-only e_hat bookkeeping, plus a per-episode gc.collect()
(execution-only, scripts/lc_run_gc.py pattern) and a per-episode weight_norms() side record.

  python scripts/x1_runner.py bitcheck                  # S5 rows reproduced (Frozen / D30 / D34 locked)
  python scripts/x1_prereg.py                           # writes preregistration.json + .sha256
  python scripts/x1_runner.py eval --block primary --workers 4
  python scripts/x1_runner.py eval --block focus_ext --workers 4
Resumable: re-issue the same command (complete units are skipped).
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import resource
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

OUT = ROOT / "archive" / "X1_d34_rebaseline"
PREREG = OUT / "preregistration.json"
PREREG_SHA = OUT / "preregistration.sha256"
D34_CHOICE = ROOT / "archive/S5_integral_threshold/integral_choice.json"
D34_CHOICE_SHA = "6b3f11d3b5709b25f966e535d932559c60cea1216057d326f619638831b4c224"
D30_CHOICE = ROOT / "archive/S4_homeostatic_gate/gate_choice.json"
D30_CHOICE_SHA = "8974246d9ad4ca1d62c567fba0eb21e92f29ec66ab3952f1136d984892d8af57"

COND14 = ["none", "steer_pos", "steer_neg", "steer_extreme", "lidar_yaw_pos", "lidar_yaw_neg",
          "lidar_yaw_45", "cmd_latency", "compound_sb_lat", "compound_sb_yaw", "triple_shift",
          "steer_flip", "yaw_flip", "onset_offset_onset"]
NETS = (0, 1, 2)


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def locked_params() -> tuple[dict, dict]:
    if sha(D34_CHOICE) != D34_CHOICE_SHA:
        raise SystemExit("integral_choice.json changed")
    if sha(D30_CHOICE) != D30_CHOICE_SHA:
        raise SystemExit("gate_choice.json changed")
    return json.loads(D34_CHOICE.read_text())["params"], json.loads(D30_CHOICE.read_text())["params"]


def arm_table() -> dict:
    """arm label -> (registered controller name, kwargs). The *-RTMAvar kwargs are copied verbatim from
    scripts/rtma_v2_eval.py:244 (D34) and scripts/rtma_eval.py:162 (D30); everything they do not pass
    takes the class default, exactly as in those scripts."""
    d34, d30 = locked_params()
    return {
        "Frozen": ("Frozen SNNv2", {}),
        "D34-locked": ("ThreshIntegral SNNv2", dict(d34)),
        "D34-RTMAvar": ("ThreshIntegral SNNv2", dict(eta=2.0 ** -10, gate_beta=0.05, gate_lo=0.25,
                                                     gate_hi=0.50, eta_i=2.0 ** -9, lam_i=2.0 ** -8,
                                                     i_max=2.0 ** -3)),
        "D30-locked": ("ThreshAdapt gated SNNv2", dict(d30)),
        "D30-RTMAvar": ("ThreshAdapt gated SNNv2", dict(eta=2.0 ** -10, gate_beta=0.05, gate_lo=0.25,
                                                        gate_hi=0.50)),
    }


BLOCKS = {
    "primary": {"conds": COND14, "arms": ["Frozen", "D34-locked", "D34-RTMAvar", "D30-locked", "D30-RTMAvar"],
                "seeds": [63000, 63019], "eps": 4},
    "focus_ext": {"conds": ["cmd_latency", "none"], "arms": ["Frozen", "D34-locked", "D34-RTMAvar"],
                  "seeds": [63300, 63359], "eps": 4},
}
# primary block: the two focus conditions first, then the D42 order
PRIMARY_ORDER = ["cmd_latency", "none"] + [c for c in COND14 if c not in ("cmd_latency", "none")]

EFF_KEYS = ["alpha", "eta", "lam", "dmax", "z_clip", "gate_gain", "gate_beta", "gate_lo", "gate_hi",
            "gate_rev", "eta_i", "lam_i", "i_max", "k_sign"]
WN_KEYS = ["dth_absmean_L0", "dth_absmean_L1", "gate_m_mean", "gate_closed_frac", "s_motor_end",
           "I_absmean_L0", "I_absmean_L1", "I_kproj_L0", "I_kproj_L1", "I_frac_sat_L0", "I_frac_sat_L1",
           "i_drive_mean"]
FIELDS = ["arm", "cond", "net", "seed", "ep", "env_seed", "reached", "collision", "collision_kind", "fell",
          "timeout", "steps", "snn_spikes_per_dec"] + WN_KEYS


def make_ctrl(arm: str, net: int, seed: int):
    import torch
    torch.set_num_threads(1)
    import nmc.controllers.thresh_integral  # noqa: F401  (registers "ThreshIntegral SNNv2")
    from nmc.controllers.snn_v2 import build_controller, snn_v2_path
    name, kw = arm_table()[arm]
    return build_controller(name, snn_v2_path(net), seed=seed, **kw)


def effective_params(ctrl) -> dict:
    return {k: (getattr(ctrl, k) if isinstance(getattr(ctrl, k), str) else float(getattr(ctrl, k)))
            for k in EFF_KEYS if hasattr(ctrl, k)}


def run_unit(task: tuple) -> tuple:
    """(arm, cond, net, seed, n_eps) -> (task, rows, wall_s, maxrss_MB)."""
    from rtma_v2_eval import build_env
    arm, cond, net, seed, n_eps = task
    t0 = time.time()
    env = build_env(cond)
    ctrl = make_ctrl(arm, net, seed)
    rows = []
    for ep in range(n_eps):
        env_seed = 100 * seed + ep
        obs, _ = env.reset(seed=env_seed)
        ctrl.reset_episode()
        steps, coll, ckind = 0, False, ""
        info = {"reached": False, "collision": False, "fell": False}
        while True:
            a = ctrl.act(obs)
            obs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, obs, term or trunc)
            steps += 1
            if info.get("collision"):
                coll, ckind = True, info.get("collision_kind") or ""
            if term or trunc:
                break
        st = ctrl.spike_stats()
        wn = ctrl.weight_norms()
        reached, fell = int(bool(info.get("reached"))), int(bool(info.get("fell")))
        rows.append({"arm": arm, "cond": cond, "net": net, "seed": seed, "ep": ep, "env_seed": env_seed,
                     "reached": reached, "collision": int(coll), "collision_kind": ckind, "fell": fell,
                     "timeout": int(not reached and not coll and not fell), "steps": steps,
                     "snn_spikes_per_dec": round(float(st["spikes_per_decision"]), 2),
                     **{k: (round(float(wn[k]), 6) if k in wn else "") for k in WN_KEYS}})
        gc.collect()
    env.close()
    del ctrl, env
    gc.collect()
    return task, rows, time.time() - t0, rss_now_mb()


def rss_now_mb() -> float:
    """Current resident set size of this process (VmRSS), MB."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def mem_available_mb() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return 0


def versions() -> dict:
    import mujoco
    import torch
    return {"mujoco": mujoco.__version__, "torch": torch.__version__, "numpy": np.__version__,
            "python": platform.python_version(), "host": platform.node(), "machine": "PC 2",
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}


# ------------------------------------------------------------------ prereg check
def check_prereg() -> dict:
    if not PREREG.exists() or sha(PREREG) != PREREG_SHA.read_text().split()[0]:
        raise SystemExit("preregistration.json missing or changed after hash-lock")
    pr = json.loads(PREREG.read_text())
    for rel, h in pr["hashed_files"].items():
        if sha(ROOT / rel) != h:
            raise SystemExit(f"pre-registered file changed: {rel}")
    at = arm_table()
    for a, spec in pr["arms"].items():
        if [spec["controller"], spec["kwargs"]] != [at[a][0], at[a][1]]:
            raise SystemExit(f"arm {a} differs from the pre-registration")
    return pr


# ------------------------------------------------------------------ eval
def done_units(path: Path, n_eps: int) -> set:
    if not path.exists():
        return set()
    cnt = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            k = (r["arm"], r["cond"], int(r["net"]), int(r["seed"]))
            cnt[k] = cnt.get(k, 0) + 1
    return {k for k, n in cnt.items() if n >= n_eps}


def evaluate(block: str, workers: int):
    pr = check_prereg()
    B = BLOCKS[block]
    if B != pr["blocks"][block]:
        raise SystemExit("block differs from the pre-registration")
    od = OUT / "runs" / block
    od.mkdir(parents=True, exist_ok=True)
    csv_path = od / f"episodes_{block}.csv"
    units_path = od / f"units_{block}.csv"
    n_eps = B["eps"]
    conds = PRIMARY_ORDER if block == "primary" else B["conds"]
    seeds = range(B["seeds"][0], B["seeds"][1] + 1)
    tasks = [(a, c, n, s, n_eps) for c in conds for s in seeds for n in NETS for a in B["arms"]]
    done = done_units(csv_path, n_eps)
    todo = [t for t in tasks if (t[0], t[1], t[2], t[3]) not in done]
    while mem_available_mb() < 8000:
        print(f"MemAvailable {mem_available_mb()} MB < 8000 MB, waiting 60 s", flush=True)
        time.sleep(60)
    # effective params as built (one instance per arm, net 0)
    eff = {a: effective_params(make_ctrl(a, 0, 0)) for a in B["arms"]}
    meta_path = od / f"run_{block}.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"sessions": []}
    meta.update({"experiment": "X1", "block": block, **B, "nets": list(NETS), "n_units_total": len(tasks),
                 "arms_kwargs": {a: arm_table()[a][1] for a in B["arms"]},
                 "arms_controller": {a: arm_table()[a][0] for a in B["arms"]},
                 "arms_effective_params": eff, "versions": versions(),
                 "prereg_sha256": sha(PREREG), "runner_sha256": sha(Path(__file__)),
                 "env_seed_rule": "100*seed+ep", "controller_seed_rule": "unit seed",
                 "condition_source": "scripts/rtma_v2_eval.py build_env (sha in preregistration)"})
    sess = {"start": time.strftime("%Y-%m-%d %H:%M:%S"), "workers": workers, "units_skipped": len(tasks) - len(todo),
            "units_todo": len(todo), "pid": os.getpid()}
    meta["sessions"].append(sess)
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"X1 {block}: {len(tasks)} units, {len(todo)} to do, workers={workers}, "
          f"MuJoCo {meta['versions']['mujoco']}", flush=True)
    new_csv = not csv_path.exists()
    new_units = not units_path.exists()
    t0 = time.time()
    with open(csv_path, "a", newline="") as fe, open(units_path, "a", newline="") as fu:
        we = csv.DictWriter(fe, FIELDS)
        wu = csv.writer(fu)
        if new_csv:
            we.writeheader()
        if new_units:
            wu.writerow(["arm", "cond", "net", "seed", "wall_s", "worker_rss_MB", "success", "finished"])
        k = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_unit, t) for t in todo]
            for f in as_completed(futs):
                (arm, cond, net, seed, _), rows, wall, rss = f.result()
                we.writerows(rows)
                fe.flush()
                succ = float(np.mean([r["reached"] for r in rows]))
                wu.writerow([arm, cond, net, seed, round(wall, 2), round(rss, 1), succ,
                             time.strftime("%H:%M:%S")])
                fu.flush()
                k += 1
                if k % 20 == 0 or k == len(todo):
                    el = (time.time() - t0) / 60
                    print(f"  [{k}/{len(todo)}] {cond} {arm} net{net} s{seed}: {succ:.2f} | "
                          f"{el:.1f} min, eta {el / k * (len(todo) - k):.0f} min | worker rss {rss:.0f} MB | "
                          f"MemAvailable {mem_available_mb()} MB", flush=True)
    sess["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    sess["wall_min"] = round((time.time() - t0) / 60, 2)
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"done in {sess['wall_min']} min", flush=True)


# ------------------------------------------------------------------ bitcheck
def bitcheck():
    """This runner's episode loop + arm construction reproduce archived PC-2 S5 rows (MuJoCo 3.17.0):
    ev_cmd_latency and ev_none, first 8 episodes of a 30-episode unit (state carried, so a prefix of a
    unit is itself a valid unit), Frozen / D30-locked (= S5 'ThreshAdapt gated SNNv2') / D34-locked
    (= S5 'ThreshIntegral SNNv2')."""
    import pandas as pd
    S5 = ROOT / "archive/S5_integral_threshold/runs"
    od = OUT / "bitcheck"
    od.mkdir(parents=True, exist_ok=True)
    name = {"Frozen": "Frozen SNNv2", "D30-locked": "ThreshAdapt gated SNNv2", "D34-locked": "ThreshIntegral SNNv2"}
    cases = [("cmd_latency", "ev_cmd_latency", 0, 4200), ("cmd_latency", "ev_cmd_latency", 2, 4211),
             ("none", "ev_none", 1, 4203)]
    n = 8
    tasks = [(a, c, net, s, n) for c, _, net, s in cases for a in name]
    lines, allok = [], True
    cols = ["reached", "collision", "fell", "steps", "env_seed"]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(run_unit, tasks))
    for (a, c, net, s, _), rows, wall, rss in res:
        blk = [b for cc, b, nn, ss in cases if (cc, nn, ss) == (c, net, s)][0]
        ref = pd.read_csv(S5 / blk / f"episodes_{blk}.csv")
        ref = ref[(ref.controller == name[a]) & (ref.net == net) & (ref.seed == s)].sort_values("ep").head(n)
        same = sum(all(int(x[k]) == int(y[k]) for k in cols) and (x["collision_kind"] or "") ==
                   (y["collision_kind"] if isinstance(y["collision_kind"], str) else "")
                   for x, (_, y) in zip(rows, ref.iterrows()))
        ok = same == n and len(ref) == n
        allok &= ok
        lines.append(f"{a:11s} {c:12s} net {net} seed {s}: {same}/{n} episodes identical to S5 {blk} "
                     f"[{name[a]}] (wall {wall:.1f} s, {wall / n:.2f} s/ep, worker rss {rss:.0f} MB)")
    lines.append(f"MuJoCo {versions()['mujoco']}; ALL OK: {allok}")
    (od / "bitcheck_result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bitcheck", "eval"])
    ap.add_argument("--block", choices=list(BLOCKS))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.workers > 4:
        raise SystemExit("X1 budget: <= 4 workers")
    if a.cmd == "bitcheck":
        bitcheck()
    else:
        evaluate(a.block, a.workers)


if __name__ == "__main__":
    main()
