"""I8 pilot: offline tracker tuning on PILOT seeds only (84904-84909; never evaluation seeds).

Stage "log": MPC-exact (AV's privileged MPC; its behaviour does not depend on any tracker) drives 10 episodes per
(seed, condition); every decision logs the scan (from the observation), the pose, the static map, the ray geom ids
and the true mover states -> results/tune/log_<cond>_s<seed>.npz.
Stage "grid": every tracker configuration of GRID is replayed offline on the logs (ScanTracker = MPC-obs's
tracker, IdentityTracker = MPC-PA's). Objective (mechanical, fixed here before the grid is run):
  J = RMSE over (decision, true mover within 3 m with >= 1 ray hit) of the velocity error |v_est - v_true|,
      where a mover without a matched CONFIRMED track (Hungarian, gate 1 m) counts with v_est = 0
      (a missed or not-yet-confirmed mover is planned as standing still).
  Chosen = argmin J of ScanTracker; ties (< 0.002 m/s) -> grid order. MPC-PA uses the same parameters.
Output: tracker_params.json (+ results/tune/grid.json).

  python scripts/i8_tune.py log --workers 6 ; python scripts/i8_tune.py grid --workers 6
"""
from __future__ import annotations

import concurrent.futures
import itertools
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

OUT = ROOT / "archive" / "I8_observable_velocity_mpc"
TD = OUT / "results" / "tune"
SEEDS = list(range(84904, 84910))
CONDS = ("none", "fast_movers", "pursuer", "crowd")
NEP = 10
GRID = [dict(q=q, sig1=s1, n_confirm=nc, max_coast_s=mc)
        for q, s1, nc, mc in itertools.product((0.5, 2.0, 8.0), (0.1, 0.2, 0.35), (2, 3), (0.4, 0.8))]


def _log_task(seed, cond):
    import i8_runner as I
    I._install()
    import av_runner as AV
    from nmc.controllers.mpc_variants import MoverModelMPC
    from nmc.controllers.observable_mpc import cast_ids
    LOG = []

    class LogMPC(MoverModelMPC):
        def act(self, obs, env):
            pos, yaw, goal, obst = env.privileged_state()
            n_s, n_d = len(env._active_s), len(env._active_d)
            _, ids = cast_ids(env)
            gid2 = {env.model.geom(f"obst_{d['name']}_g").id: int(d["name"][1:]) for d in env._active_d}
            LOG.append({"ep": self.ep, "ranges": np.asarray(obs[:32], float) * 8.0, "pos": np.array(pos, float),
                        "yaw": float(yaw), "statics": np.array([o[:3] for o in obst[:n_s]], float),
                        "movers": np.array([[int(d["name"][1:]), *o] for d, o in
                                            zip(env._active_d, obst[n_s:n_s + n_d])], float).reshape(-1, 6),
                        "ray_ids": np.array([gid2.get(int(g), -1) for g in ids])})
            return super().act(obs, env)

        def reset(self, seed=0):
            super().reset(seed)
            self.ep = int(seed) % 100

    orig = AV.build_priv
    AV.build_priv = lambda arm: LogMPC("exact") if arm == AV.MX else orig(arm)
    rows = AV.run_task(AV.MX, -1, seed, AV.spec(cond), NEP)
    TD.mkdir(parents=True, exist_ok=True)
    np.save(TD / f"log_{cond}_s{seed}.npy", np.array(LOG, dtype=object), allow_pickle=True)
    return seed, cond, len(LOG), [(r["reached"], r["collision_kind"]) for r in rows]


def replay(cfg, log, ident=False, dt=0.04, r_diag=3.0):
    """Returns per-record arrays (dist, n_rays, err) for movers within r_diag with >= 1 ray hit."""
    from scipy.optimize import linear_sum_assignment
    from nmc.controllers.scan_tracker import IdentityTracker, ScanTracker
    out = []
    trk, ep = None, None
    for st in log:
        if st["ep"] != ep:
            ep = st["ep"]
            trk = (IdentityTracker if ident else ScanTracker)(dt, 32, 5.0, **cfg)
        pose = (st["pos"], st["yaw"])
        if ident:
            est = trk.update_ids(st["ranges"], pose, st["ray_ids"])
        else:
            est = trk.update(st["ranges"], pose, [tuple(s) for s in st["statics"]])
        conf = [tr.confirmed for tr in trk.tracks]
        M = st["movers"]
        if not len(M):
            continue
        d = np.hypot(M[:, 1] - st["pos"][0], M[:, 2] - st["pos"][1])
        nr = np.array([(st["ray_ids"] == int(m[0])).sum() for m in M])
        sel = np.flatnonzero((d < r_diag) & (nr > 0))
        if not len(sel):
            continue
        match = {}
        if ident:
            for k, tr in enumerate(trk.tracks):
                for j in sel:
                    if int(M[j, 0]) == tr.tid:
                        match[j] = k
        elif est:
            E = np.array([e[:2] for e in est])
            C = np.hypot(M[sel, 1][:, None] - E[None, :, 0], M[sel, 2][:, None] - E[None, :, 1])
            ri, ci = linear_sum_assignment(np.where(C < 1.0, C, 1e6))
            match = {int(sel[a]): int(b) for a, b in zip(ri, ci) if C[a, b] < 1.0}
        for j in sel:
            vt = M[j, 4:6]
            if j in match and conf[match[j]]:
                e = est[match[j]]
                err = float(np.hypot(e[3] - vt[0], e[4] - vt[1]))
            else:
                err = float(np.hypot(*vt))
            out.append((d[j], nr[j], err))
    return np.array(out).reshape(-1, 3)


def _grid_task(i, ident):
    logs = []
    for p in sorted(TD.glob("log_*.npy")):
        logs.append(list(np.load(p, allow_pickle=True)))
    recs = np.concatenate([replay(GRID[i], lg, ident) for lg in logs])
    return i, ident, float(np.sqrt(np.mean(recs[:, 2] ** 2))), float(np.median(recs[:, 2])), len(recs)


def main():
    stage = sys.argv[1]
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6
    assert workers <= 6
    t0 = time.time()
    if stage == "log":
        todo = [(s, c) for s in SEEDS for c in CONDS if not (TD / f"log_{c}_s{s}.npy").exists()]
        with concurrent.futures.ProcessPoolExecutor(workers) as pool:
            for f in concurrent.futures.as_completed([pool.submit(_log_task, *t) for t in todo]):
                print(f.result()[:3], f"{(time.time() - t0) / 60:.1f} min", flush=True)
    elif stage == "grid":
        res = {}
        with concurrent.futures.ProcessPoolExecutor(workers) as pool:
            futs = [pool.submit(_grid_task, i, idn) for i in range(len(GRID)) for idn in (False, True)]
            for f in concurrent.futures.as_completed(futs):
                i, idn, rmse, med, n = f.result()
                res[f"{i}_{'pa' if idn else 'obs'}"] = {"cfg": GRID[i], "rmse": rmse, "median": med, "n": n}
                print(i, idn, round(rmse, 4), round(med, 4), n, flush=True)
        obs = sorted(range(len(GRID)), key=lambda i: res[f"{i}_obs"]["rmse"])
        best = obs[0]
        for i in range(len(GRID)):          # ties (< 0.002) -> grid order
            if res[f"{i}_obs"]["rmse"] - res[f"{best}_obs"]["rmse"] < 0.002:
                best = i
                break
        (TD / "grid.json").write_text(json.dumps({"objective": __doc__, "results": res}, indent=1))
        out = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "chosen_index": best, "params": GRID[best],
               "rmse_obs": res[f"{best}_obs"]["rmse"], "rmse_pa_same_cfg": res[f"{best}_pa"]["rmse"],
               "default_index_rmse_obs": {str(i): res[f"{i}_obs"]["rmse"] for i in range(len(GRID))},
               "rule": "argmin RMSE of ScanTracker on pilot logs (seeds 84904-84909); ties < 0.002 -> grid order"}
        (OUT / "tracker_params.json").write_text(json.dumps(out, indent=1))
        print(json.dumps({k: out[k] for k in ("chosen_index", "params", "rmse_obs", "rmse_pa_same_cfg")}))
    print(f"{stage} done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
