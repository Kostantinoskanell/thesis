"""I8 EXPLORATORY (not pre-registered; written 2026-12-16 after seeing the first interim): why does MPC-obs lose on
fast movers? Uses only the logged tracker records (results/eval/track/*.npz) and episode rows.

(a) velocity error of the matched estimate vs time since the shift onset (decision k - 75), fast_movers condition,
    MPC-obs vs MPC-PA, movers within 4 m (unmatched/unconfirmed counted as error = true speed);
(b) the impacting mover in MPC-obs / MPC-PA moving collisions: the record of the closest mover over the last 1 s before
    impact (tracked? confirmed? velocity / closing-speed error), per condition.
Output: analysis/explore.json, figures/fig_i8_explore_fast.png

  python scripts/i8_explore.py [seed_max]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "I8_observable_velocity_mpc"
TD = OUT / "results" / "eval" / "track"
CONDS = ("none", "fast_movers", "pursuer", "crowd")
COL = {"MPC-obs": "#f47230", "MPC-PA": "#00b894", "MPC-vis": "#6a4ce2"}
smax = int(sys.argv[1]) if len(sys.argv) > 1 else 10**9


def recs(arm, cond):
    out = []
    for p in TD.glob(f"{arm}_{cond}_s*.npz"):
        s = int(p.stem.split("_s")[-1])
        if s <= smax:
            r = np.load(p)["rec"]
            out.append(np.concatenate([np.full((len(r), 1), s, np.float32), r], axis=1))
    return np.concatenate(out) if out else np.zeros((0, 11), np.float32)
# columns: seed, ep, k, dist, n_rays, confirmed, pos_err, vel_err, speed_true, closing_true, closing_est


rows = [json.loads(l) for l in open(OUT / "results" / "eval" / "episodes.jsonl") if l.strip()]
res = {"a_fast_vel_err_vs_time": {}, "b_impact": {}}
fig, ax = plt.subplots(figsize=(7, 3.8))
edges = np.array([-75, -25, 0, 5, 10, 25, 50, 100, 200, 400, 1500])
for arm in ("MPC-obs", "MPC-PA"):
    R = recs(arm, "fast_movers")
    if not len(R):
        continue
    k = R[:, 2] - 75
    err = np.where(R[:, 5] == 1, R[:, 7], R[:, 8])
    mid, rmse, med = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (k >= lo) & (k < hi) & np.isfinite(err)
        if m.sum() < 20:
            continue
        mid.append((lo + hi) / 2 * 0.04); rmse.append(float(np.sqrt(np.mean(err[m] ** 2))))
        med.append(float(np.median(err[m])))
    res["a_fast_vel_err_vs_time"][arm] = {"t_mid_s": mid, "rmse": rmse, "median": med}
    ax.plot(mid, rmse, "-o", color=COL[arm], lw=2, ms=5, label=f"{arm} RMSE")
    ax.plot(mid, med, "--", color=COL[arm], lw=1.5, label=f"{arm} median")
ax.axvline(0, color="#666666", lw=1)
ax.text(0.1, ax.get_ylim()[1] * 0.92, "onset: movers ×5", fontsize=8, color="#191919")
ax.set_xscale("symlog", linthresh=1)
ax.set_xlabel("time since shift onset (s)", fontsize=9)
ax.set_ylabel("|v_est − v_true| (m/s), movers < 4 m\n(missed/unconfirmed = true speed)", fontsize=8.5)
ax.set_title("EXPLORATORY: tracker velocity error around the fast-mover onset", fontsize=10)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(fontsize=7.5, frameon=False)
fig.tight_layout()
(OUT / "figures").mkdir(exist_ok=True)
fig.savefig(OUT / "figures" / "fig_i8_explore_fast.png", dpi=140)

for arm in ("MPC-obs", "MPC-PA", "MPC-vis"):
    for c in CONDS:
        R = recs(arm, c)
        if not len(R):
            continue
        hits = [(int(r["seed"]), int(r["ep"]), int(r["steps"])) for r in rows if r["controller"] == arm
                and r["cond"] == c and r["collision_kind"] == "dynamic" and int(r["seed"]) <= smax]
        agg = {"n": len(hits), "tracked_1s": [], "confirmed_1s": [], "vel_err_med": [], "close_err_med": [],
               "close_true_med": [], "nrays_med": []}
        for s, e, steps in hits:
            m = (R[:, 0] == s) & (R[:, 1] == e) & (R[:, 2] >= steps - 26)
            if not m.any():
                continue
            Q = R[m]
            # closest mover at each decision
            ks = np.unique(Q[:, 2])
            sel = np.array([Q[Q[:, 2] == kk][np.argmin(Q[Q[:, 2] == kk][:, 3])] for kk in ks])
            agg["tracked_1s"].append(float(np.mean(sel[:, 5] >= 0)))
            agg["confirmed_1s"].append(float(np.mean(sel[:, 5] == 1)))
            if np.isfinite(sel[:, 7]).any():
                agg["vel_err_med"].append(float(np.nanmedian(sel[:, 7])))
                agg["close_err_med"].append(float(np.nanmedian(np.abs(sel[:, 10] - sel[:, 9]))))
            agg["close_true_med"].append(float(np.median(sel[:, 9])))
            agg["nrays_med"].append(float(np.median(sel[:, 4])))
        res["b_impact"][f"{arm}|{c}"] = {k: (float(np.median(v)) if isinstance(v, list) and v else v)
                                          for k, v in agg.items()}
(OUT / "analysis" / "explore.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
