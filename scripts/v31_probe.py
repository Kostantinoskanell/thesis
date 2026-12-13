"""V3.1 design probe (EXPLORATORY, before the pre-registration; seeds 66900-66902): where does the spurious
post-correction yaw residual on nominal / steer episodes come from?

Drives X3 Heuristic-Paths (open loop, so psi_hat = 0 and post contrasts == raw contrasts) and, at every decision,
recomputes the D42 5-hypothesis warp contrasts under ground-truth-assisted variants:
  A  D42 arithmetic (measured trapezoid rotation 0.5 (w_prev + w) DT; chord angle psi + dth/2 as in rtma.py)
  B  A with the chord half-angle sign corrected (sensor-frame translation angle = dth/2 - psi)
  C  B with the rotation replaced by the IMU heading increment over the inter-scan interval (base-orientation yaw
     difference between the two scan instants; an onboard gyro-integral quantity)
  D  C with the translation replaced by the true body-frame displacement (incl. lateral slip) -- privileged, for
     diagnosis only
For each variant: contrast EMA (D42 constants) -> X3 vertex read-out psi (deg). Also logged: rotation error of the
trapezoid vs the heading increment, body-frame sideslip angle, measured / nominal yaw rate, b_hat_w.
Output: archive/V3_1_gated_closed_loop/design/probe_*.npz + probe_summary.txt (printed).

  python scripts/v31_probe.py --workers 10
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402

OUT = ROOT / "archive" / "V3_1_gated_closed_loop" / "design"
CONDS = ["none", "steer_pos", "steer_neg", "cmd_latency", "lidar_yaw_pos", "yaw_p60"]
SEEDS = [66900, 66901, 66902]


def _contrasts(near_prev, near, d, ty_lat, dth, chord_sign):
    from nmc.controllers.rtma import YAW_PSIS
    from nmc.encoding.lidar_events import warp_predict
    errs = np.zeros(5)
    for j, psi in enumerate(YAW_PSIS):
        if ty_lat is None:
            if chord_sign < 0:   # D42
                tx = d * math.cos(float(psi) + 0.5 * dth)
                ty = -d * math.sin(float(psi) + 0.5 * dth)
            else:
                tx = d * math.cos(0.5 * dth - float(psi))
                ty = d * math.sin(0.5 * dth - float(psi))
        else:                    # true body displacement (d = dx, ty_lat = dy), rotated into the hypothesis frame
            c, s = math.cos(-float(psi)), math.sin(-float(psi))
            tx, ty = c * d - s * ty_lat, s * d + c * ty_lat
        pred, _ = warp_predict(near_prev, tx, ty, dth, 0.15, "nearest")
        res = np.abs(near - pred)
        valid = (near > 0.05) & (pred > 0.05) & (res < 0.15)
        if int(valid.sum()) < 6:
            return None
        errs[j] = float(np.mean(res[valid]))
    return np.array([errs[0] - errs[2], errs[1] - errs[2], errs[3] - errs[2], errs[4] - errs[2]])


def run_unit(task):
    import torch
    torch.set_num_threads(1)
    import v3_runner as R
    from nmc.controllers.rtma_closed_loop import heuristic_residual_deg
    from nmc.encoding.lidar_events import DT, N_LIDAR
    cond, net, seed, n_eps = task
    env = R.build_env(cond)
    ctrl = R.build_ctrl("Heuristic-Paths", net, seed, env, cond)
    tau = float(ctrl.h_params["tau_y"])
    recs = []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=100 * seed + ep)
        ctrl.reset_episode()
        ema = {k: np.zeros(4) for k in "ABCD"}
        prev = None
        done = False
        k = 0
        while not done:
            pos, yaw = env._robot_pose()
            cur = {"obs": np.asarray(obs, np.float32).copy(), "pos": np.asarray(pos, float).copy(), "yaw": float(yaw)}
            row = {"t": env.t, "shifted": bool(env._shifted)}
            if prev is not None:
                o, p = cur["obs"], prev["obs"]
                near = np.clip(1.0 - o[:N_LIDAR], 0.0, 1.0).astype(np.float64)
                near_prev = np.clip(1.0 - p[:N_LIDAR], 0.0, 1.0).astype(np.float64)
                v_mid = 0.5 * (float(p[35]) + float(o[35]))
                w_mid = 0.5 * (float(p[36]) + float(o[36]))
                dth_meas = w_mid * DT
                dth_true = math.atan2(math.sin(cur["yaw"] - prev["yaw"]), math.cos(cur["yaw"] - prev["yaw"]))
                dp = cur["pos"] - prev["pos"]
                cy, sy = math.cos(prev["yaw"]), math.sin(prev["yaw"])
                dx, dy = cy * dp[0] + sy * dp[1], -sy * dp[0] + cy * dp[1]
                row.update(w_mid=w_mid, v_mid=v_mid, dth_meas=dth_meas, dth_true=dth_true, dx=dx, dy=dy,
                           beta=math.degrees(math.atan2(dy, dx)) if math.hypot(dx, dy) > 1e-4 else 0.0,
                           b_hat_w=float(ctrl.reaff_ext.b_hat_w), prev_act=-1 if ctrl._prev_act is None else ctrl._prev_act)
                if abs(v_mid) > 0.14:
                    d = v_mid * DT
                    var = {"A": (d, None, dth_meas, -1), "B": (d, None, dth_meas, +1), "C": (d, None, dth_true, +1),
                           "D": (dx, dy, dth_true, +1)}
                    for key, (dd, lat, th, sg) in var.items():
                        c = _contrasts(near_prev, near, dd, lat, th, sg)
                        if c is not None:
                            ema[key] = 0.96 * ema[key] + 0.04 * np.clip(c * 500.0, -5.0, 5.0)
                else:
                    for key in ema:
                        ema[key] *= 0.995
            for key in ema:
                row[f"psi_{key}"] = heuristic_residual_deg(ema[key].astype(np.float32), tau)
            a = ctrl.act(obs)
            # check: variant A reproduces the extractor's EMA (same arithmetic)
            row["psi_ext"] = heuristic_residual_deg(ctrl.reaff_ext.yaw_ema, tau)
            recs.append({**row, "ep": ep, "k": k})
            prev = cur
            obs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, obs, term or trunc)
            done = bool(term or trunc)
            k += 1
    env.close()
    keys = sorted({kk for r in recs for kk in r})
    arr = {kk: np.array([r.get(kk, np.nan) for r in recs], dtype=float) for kk in keys}
    np.savez_compressed(OUT / f"probe_{cond}_net{net}_s{seed}.npz", **arr)
    return task


def summarize():
    L = ["V3.1 design probe (EXPLORATORY; Heuristic-Paths drives; psi = X3 vertex of the contrast EMA; deg)", ""]
    for cond in CONDS:
        fs = sorted(OUT.glob(f"probe_{cond}_net*_s*.npz"))
        if not fs:
            continue
        D = {}
        for f in fs:
            z = np.load(f)
            for k in z.files:
                D.setdefault(k, []).append(z[k])
        D = {k: np.concatenate(v) for k, v in D.items()}
        ok = ~np.isnan(D["dth_meas"])
        rot_err = np.degrees(D["dth_meas"][ok] - D["dth_true"][ok])
        mv = ok & (np.abs(D["v_mid"]) > 0.14)
        L.append(f"## {cond}: {len(fs)} units, {int(ok.sum())} decisions")
        L.append(f"  extractor EMA reproduced by variant A: max |psi_A - psi_ext| = "
                 f"{np.nanmax(np.abs(D['psi_A'] - D['psi_ext'])):.2e}")
        L.append(f"  rotation error trapezoid - heading increment per scan (deg): mean {rot_err.mean():+.3f}, "
                 f"sd {rot_err.std():.3f}, |err| p95 {np.percentile(np.abs(rot_err), 95):.3f}; "
                 f"corr with w_mid {np.corrcoef(rot_err, D['w_mid'][ok])[0, 1]:+.2f}")
        L.append(f"  body sideslip beta while moving (deg): mean {D['beta'][mv].mean():+.2f}, sd {D['beta'][mv].std():.2f}, "
                 f"corr with w_mid {np.corrcoef(D['beta'][mv], D['w_mid'][mv])[0, 1]:+.2f}; true heading change per "
                 f"scan sd {np.degrees(D['dth_true'][ok]).std():.2f}")
        sh = D["shifted"] > 0.5
        for key in "ABCD":
            p = D[f"psi_{key}"]
            ps = p[sh]
            L.append(f"  psi_{key} post-onset: mean {ps.mean():+6.2f}  mean|.| {np.abs(ps).mean():5.2f}  "
                     f"frac|.|>5 {np.mean(np.abs(ps) > 5):.2f}  frac|.|>10 {np.mean(np.abs(ps) > 10):.2f}  "
                     f"corr(psi, w_mid) {np.corrcoef(np.nan_to_num(p[ok]), D['w_mid'][ok])[0, 1]:+.2f}  "
                     f"| pre-onset t<3s mean|.| {np.abs(p[~sh]).mean():.2f}")
        L.append("")
    txt = "\n".join(L)
    (OUT / "probe_summary.txt").write_text(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if (ROOT / "archive/V3_1_gated_closed_loop/preregistration.json").exists():
        raise SystemExit("probe is exploratory and must precede the pre-registration")
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.summary:
        tasks = [(c, n, s, 2) for c in CONDS for n in (0, 1, 2) for s in SEEDS
                 if not (OUT / f"probe_{c}_net{n}_s{s}.npz").exists()]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=min(a.workers, 10)) as ex:
            for t in ex.map(run_unit, tasks):
                print(t, f"{time.time() - t0:.0f}s", flush=True)
    summarize()




# ---------------------------------------------------------------- part 2: closed-loop traces of the V3 CL arms
CL_CONDS = ["none", "steer_pos", "steer_neg", "yaw_p60", "yaw_m45"]


def run_cl_unit(task):
    import torch
    torch.set_num_threads(1)
    import v3_runner as R
    arm, cond, net, seed, n_eps = task
    env = R.build_env(cond)
    ctrl = R.build_ctrl(arm, net, seed, env, cond)      # V3 locked choice (CL-Heur c7 / CL-SNN c0)
    recs = []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=100 * seed + ep)
        ctrl.reset_episode()
        done, k, wbar = False, 0, 0.0
        while not done:
            a = ctrl.act(obs)
            o = np.asarray(obs, np.float32)
            if ctrl.post.last_state == "move":
                wbar = 0.96 * wbar + 0.04 * float(o[36])
            ep_ = getattr(ctrl, "e_post", np.zeros(3))
            recs.append({"ep": ep, "k": k, "t": env.t, "shifted": float(env._shifted), "w": float(o[36]),
                         "wbar": wbar, "b_hat_w": float(ctrl.reaff_ext.b_hat_w), "r": ctrl.psi_res,
                         "psi_hat": ctrl.psi_hat, "phi": ctrl._phi_t, "state": {"init": 0, "move": 1, "fail": 2,
                                                                                "still": 3}[ctrl.post.last_state],
                         "e_post0": float(ep_[0]), "e_ol0": float(ctrl.e_hat_ol[0]), "e_ol2": float(ctrl.e_hat_ol[2]),
                         "true": float(R.oracle_e(cond, env)[2]) * 30.0, "act": a})
            obs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, obs, term or trunc)
            done = bool(term or trunc)
            k += 1
        recs[-1]["reached"] = float(info.get("reached", False))
    env.close()
    keys = sorted({kk for r in recs for kk in r})
    arr = {kk: np.array([r.get(kk, np.nan) for r in recs], dtype=float) for kk in keys}
    np.savez_compressed(OUT / f"probecl_{arm}_{cond}_net{net}_s{seed}.npz", **arr)
    return task


def summarize_cl():
    L = ["", "# Part 2: V3 closed-loop arms (locked V3 configs), per-decision traces (EXPLORATORY)", ""]
    for arm in ("CL-Heur", "CL-SNN"):
        for cond in CL_CONDS:
            fs = sorted(OUT.glob(f"probecl_{arm}_{cond}_net*_s*.npz"))
            if not fs:
                continue
            D = {}
            for f in fs:
                z = np.load(f)
                for k in z.files:
                    D.setdefault(k, []).append(z[k])
            D = {k: np.concatenate(v) for k, v in D.items()}
            t = D["t"]
            early = t < 3.0
            nz = np.abs(D["r"]) > 0
            # regression of the residual on onboard motion signals (nominal-only meaning: true residual is 0)
            X = np.c_[np.ones(len(t)), D["wbar"], D["b_hat_w"]]
            m = ~early & np.isfinite(D["r"])
            beta = np.linalg.lstsq(X[m], D["r"][m], rcond=None)[0]
            pred = X[m] @ beta
            r2 = 1 - np.var(D["r"][m] - pred) / max(np.var(D["r"][m]), 1e-12)
            L.append(f"## {arm} {cond}: {len(fs)} units; |phi| mean early(t<3) {np.abs(D['phi'][early]).mean():.2f} "
                     f"late {np.abs(D['phi'][~early]).mean():.2f}; |phi|>10 frac late {np.mean(np.abs(D['phi'][~early]) > 10):.2f}; "
                     f"|psi_hat - true| late {np.abs(D['psi_hat'][~early] - D['true'][~early]).mean():.2f}")
            L.append(f"   residual r: mean {D['r'][~early].mean():+.2f}, sd {D['r'][~early].std():.2f}, nonzero {nz.mean():.2f}; "
                     f"early mean|r| {np.abs(D['r'][early]).mean():.2f}; r ~ 1 + wbar + b_hat_w: coef "
                     f"{beta[0]:+.2f} {beta[1]:+.2f} {beta[2]:+.2f}, R2 {r2:.3f}")
            # sign persistence of r: fraction of nonzero r whose sign equals the previous 4 nonzero
            s = np.sign(D["r"])
            run = np.zeros(len(s))
            for i in range(1, len(s)):
                run[i] = run[i - 1] + 1 if (s[i] != 0 and s[i] == s[i - 1] and D["k"][i] > 0) else (1 if s[i] != 0 else 0)
            L.append(f"   sign-run length of r (decisions, nonzero r): median {np.median(run[run > 0]) if (run > 0).any() else 0:.0f}, "
                     f"p90 {np.percentile(run[run > 0], 90) if (run > 0).any() else 0:.0f}; frac decisions with run>=10: "
                     f"{np.mean(run >= 10):.2f}, >=25: {np.mean(run >= 25):.2f}")
    txt = "\n".join(L)
    with open(OUT / "probe_summary.txt", "a") as f:
        f.write(txt + "\n")
    print(txt)


def main_cl(workers):
    tasks = [(a, c, n, s, 2) for a in ("CL-Heur", "CL-SNN") for c in CL_CONDS for n in (0, 1, 2) for s in SEEDS
             if not (OUT / f"probecl_{a}_{c}_net{n}_s{s}.npz").exists()]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, 10)) as ex:
        for t in ex.map(run_cl_unit, tasks):
            print(t, f"{time.time() - t0:.0f}s", flush=True)
    summarize_cl()


if __name__ == "__main__":
    if "--p3" in sys.argv:
        pass
    elif "--cl" in sys.argv:
        if (ROOT / "archive/V3_1_gated_closed_loop/preregistration.json").exists():
            raise SystemExit("probe is exploratory and must precede the pre-registration")
        main_cl(10)
    else:
        main()


# ---------------------------------------------------------------- part 3: safety-v2 component smoke probe
P3_CONDS = ["none", "steer_pos", "yaw_p60", "yaw_m45", "lidar_stale_50", "lidar_blackout", "yaw_180", "steer_p150"]
P3_ARMS = ["CL-Heur-G:h3+mon", "CL-SNN-G:s0+mon"]


def main_p3(workers):
    import pandas as pd
    import v31_runner as V
    tasks = [(a, c, n, s, 2) for c in P3_CONDS for n in (0, 1, 2) for s in SEEDS for a in P3_ARMS]
    V.run_tasks(tasks, OUT / "probe3_rows.csv", workers, "probe3 (exploratory)", V.ctx(False, False))
    d = pd.read_csv(OUT / "probe3_rows.csv", keep_default_na=False)
    for c in ["m_y", "m_f", "m_s", "m_st", "reached", "collision", "phi_abs_mean", "satres_any", "sat_any"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    g = d.groupby(["arm", "cond"])[["m_y", "m_f", "m_s", "m_st", "sat_any", "reached", "phi_abs_mean"]].agg(
        ["mean", "max"]).round(3)
    txt = "\n# Part 3: safety-v2 component maxima per episode (EXPLORATORY smoke probe; 18 eps per cell)\n" + \
        g.to_string()
    with open(OUT / "probe_summary.txt", "a") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__" and "--p3" in sys.argv:
    if (ROOT / "archive/V3_1_gated_closed_loop/preregistration.json").exists():
        raise SystemExit("probe is exploratory and must precede the pre-registration")
    main_p3(10)
