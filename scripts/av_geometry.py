"""AV: scripted geometric avoidability test of Frozen SNN v2 moving collisions (velocity-obstacle style).

Input: per-decision trajectories of Frozen SNN v2 episodes logged by av_runner --exp bitcheck (replays of E4
evaluation units whose rows are bit-identical to E4's). For every moving collision, at each lead time L before
the impact decision, the robot's logged state (x, y, yaw, v, w) and the movers' TRUE futures are taken and the
question is: did ANY admissible robot motion exist that stays collision-free from t_imp - L until t_imp + 1 s?

Movers' futures: normal movers = logged positions (their motion does not depend on the robot), continued after
the episode end with the env's constant-velocity + bounce rule; the pursuer = the env's pure-pursuit law rolled
out against EACH candidate robot trajectory. Static discs and the arena walls count too.

Two motion sets:
  A "unicycle" (realistic): the T1 sysid unicycle (first-order lags; nmc.controllers.mpc_teacher) under
     piecewise-constant sequences of the robot's 4 discrete actions: the T1 4^4 lattice (0.32 + 3 x 0.96 s)
     + every 2-segment sequence (a1 for n1 steps, then a2; n1 in 0..N step 2) + every 3-segment sequence on a
     0.24 s grid for the first two switches. Footprint = T1's two circles (r 0.27 m at +-0.17 m).
  B "holonomic" (optimistic upper bound on avoidability): a disc of radius 0.35 m that may instantly take
     any constant velocity |u| <= 0.51 m/s (forward speed of the walked robot), 48 headings x 4 speeds,
     or stand still.
A collision is called GEOMETRICALLY UNAVOIDABLE at lead L under a set if no member is collision-free.

Collision-model calibration (reported): the model clearance of the ACTUAL logged trajectory at the impact
decision. Pre-registered margin rule: hard margin m = 0 (primary) and m = the median calibration clearance
when positive (sensitivity: the model then calls the logged impact a collision in half the cases).

  .venv/bin/python scripts/av_geometry.py -> archive/AV_avoidability/analysis/geometry.{json,md}
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from nmc.controllers.mpc_teacher import _load_sysid  # noqa: E402

OUT = ROOT / "archive" / "AV_avoidability"
DT = 0.04
LEADS = (0.5, 1.0, 1.5, 2.0)
POST = 1.0                       # must survive this long past the original impact
ARENA, MARGIN, OBST_R = 10.0, 0.8, 0.4
OFFS, CR = np.array([0.17, -0.17]), 0.27
HOLO_R, VMAX = 0.35, 0.51


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def sequences(N):
    seqs = set()
    for s in itertools.product(range(4), repeat=4):           # T1 lattice
        seqs.add(tuple(np.repeat(s, [8, 24, 24, 24])[:N].tolist() + [s[-1]] * max(0, N - 80)))
    for a1, a2 in itertools.product(range(4), repeat=2):
        for n1 in range(0, N + 1, 2):
            seqs.add(tuple([a1] * n1 + [a2] * (N - n1)))
    for a1, a2, a3 in itertools.product(range(4), repeat=3):
        for n1 in range(0, N, 6):
            for n2 in range(n1 + 6, N, 6):
                seqs.add(tuple([a1] * n1 + [a2] * (n2 - n1) + [a3] * (N - n2)))
    return np.array(sorted(seqs), dtype=int)


def unicycle(acts, x0, y0, th0, v0, w0):
    V, W, tv, tw = _load_sysid()
    V, W = np.array(V), np.array(W)
    av, aw = DT / tv, DT / tw
    S, N = acts.shape
    X = np.empty((S, N)); Y = np.empty((S, N)); TH = np.empty((S, N))
    x = np.full(S, x0); y = np.full(S, y0); th = np.full(S, th0); v = np.full(S, v0); w = np.full(S, w0)
    for k in range(N):
        v += av * (V[acts[:, k]] - v)
        w += aw * (W[acts[:, k]] - w)
        x = x + v * np.cos(th) * DT
        y = y + v * np.sin(th) * DT
        th = th + w * DT
        X[:, k], Y[:, k], TH[:, k] = x, y, th
    return X, Y, TH


def mover_futures(ep, k0, N):
    """Normal movers' true centres for decisions k0+1 .. k0+N: (N, M, 2), plus pursuer info."""
    mov, vel, pur = ep["movers"], ep["mvel"], ep["pursue"]
    T = mov.shape[0]
    M = mov.shape[1]
    out = np.full((N, M, 2), np.nan)
    lim = ARENA / 2 - MARGIN
    for j in range(M):
        if pur[min(k0, T - 1), j] > 0:
            continue
        p = v = None
        for i in range(N):
            k = k0 + 1 + i
            if k < T and not np.isnan(mov[k, j, 0]):
                out[i, j] = mov[k, j]
            elif k >= T and not np.isnan(mov[T - 1, j, 0]):
                # continue past the episode end with the env rule (2 ticks per decision)
                if p is None:
                    p, v = mov[T - 1, j].astype(float).copy(), vel[T - 1, j].astype(float).copy()
                for _ in range(2):
                    for ax in (0, 1):
                        if abs(p[ax]) > lim:
                            v[ax] = -abs(v[ax]) if p[ax] > 0 else abs(v[ax])
                    p = p + v * DT / 2
                out[i, j] = p
    # movers present at k0 only (those injected later are also in the log; the robot cannot know them,
    # but they are real hazards -> keep them, they are part of the true future)
    keep = ~np.isnan(out).all(axis=(0, 2))
    pidx = [j for j in range(M) if pur[min(k0, T - 1), j] > 0]
    P0 = [(mov[k0, j].astype(float), float(pur[k0, j])) for j in pidx]
    return out[:, keep], P0


def pursuit(P0, speed, x0, y0, X, Y):
    S, N = X.shape
    h = DT / 2
    P = np.tile(np.asarray(P0, float)[None], (S, 1))
    out = np.empty((S, N, 2))
    px, py = np.full(S, x0), np.full(S, y0)
    for k in range(N):
        for rx, ry in ((px, py), (0.5 * (px + X[:, k]), 0.5 * (py + Y[:, k]))):
            dx, dy = rx - P[:, 0], ry - P[:, 1]
            n = np.hypot(dx, dy)
            f = np.where(n > 1e-9, speed * h / np.maximum(n, 1e-12), 0.0)
            P = P + np.stack([dx * f, dy * f], 1)
        out[:, k] = P
        px, py = X[:, k], Y[:, k]
    return out


def clearance_unicycle(X, Y, TH, fut, P_fut, statics):
    CX = X[..., None] + OFFS * np.cos(TH)[..., None]
    CY = Y[..., None] + OFFS * np.sin(TH)[..., None]
    lim = ARENA / 2
    clear = lim - np.maximum(np.abs(CX), np.abs(CY)) - CR                     # (S, N, 2)
    obs = []
    if fut.shape[1]:
        obs.append(np.broadcast_to(fut[None], (X.shape[0],) + fut.shape))
    for pf in P_fut:
        obs.append(pf[:, :, None, :])
    if len(statics):
        st = np.broadcast_to(statics[None, None], (X.shape[0], X.shape[1]) + statics.shape)
        obs.append(st)
    if obs:
        O = np.concatenate(obs, axis=2)                                        # (S, N, M, 2)
        dx = CX[..., None] - O[:, :, None, :, 0]
        dy = CY[..., None] - O[:, :, None, :, 1]
        d = np.sqrt(dx * dx + dy * dy) - OBST_R - CR
        clear = np.minimum(clear, np.nanmin(d, axis=3))
    return clear.min(axis=2).min(axis=1)                                       # (S,)


def holo(x0, y0, fut, P0, statics, N):
    hd = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    sp = np.array([VMAX / 3, 2 * VMAX / 3, VMAX])
    U = np.concatenate([[[0.0, 0.0]], np.array([[s * np.cos(h), s * np.sin(h)] for s in sp for h in hd])])
    t = (np.arange(N) + 1) * DT
    X = x0 + U[:, 0:1] * t[None]
    Y = y0 + U[:, 1:2] * t[None]
    lim = ARENA / 2
    clear = lim - np.maximum(np.abs(X), np.abs(Y)) - HOLO_R
    obs = []
    if fut.shape[1]:
        obs.append(np.broadcast_to(fut[None], (len(U),) + fut.shape))
    for p0, s in P0:
        obs.append(pursuit(p0, s, x0, y0, X, Y)[:, :, None, :])
    if len(statics):
        obs.append(np.broadcast_to(statics[None, None], (len(U), N) + statics.shape))
    if obs:
        O = np.concatenate(obs, axis=2)
        d = np.hypot(X[..., None] - O[..., 0], Y[..., None] - O[..., 1]) - OBST_R - HOLO_R
        clear = np.minimum(clear, np.nanmin(d, axis=2))
    return clear.min(axis=1)


def load_episodes():
    """Frozen moving collisions in the bitcheck trajectories (net 0 seeds 53000-53009, all 4 conditions)."""
    df = pd.read_csv(OUT / "runs/bitcheck/episodes_bitcheck.csv", keep_default_na=False)
    df = df[(df.net == 0) & (df.collision_kind == "dynamic")].sort_values(["shift", "seed", "ep"])
    return df


def main():
    df = load_episodes()
    seq_cache = {}
    recs = []
    for _, r in df.iterrows():
        z = np.load(OUT / f"runs/bitcheck/traj/Frozen_SNNv2_{r['shift']}_net0_seed{r['seed']}.npz")
        e = r["ep"]
        ep = {k: z[f"ep{e}_{k}"] for k in ("t", "robot", "act", "movers", "mvel", "pursue", "statics", "goal")}
        T = len(ep["t"])
        assert T == r["steps"], (T, r["steps"])
        statics = ep["statics"].astype(float)
        # calibration: model clearance of the logged pose at the impact decision
        rb = ep["robot"][T - 1].astype(float)
        mv = ep["movers"][T - 1].astype(float)
        mv = mv[~np.isnan(mv[:, 0])]
        cx = rb[0] + OFFS * np.cos(rb[2]); cy = rb[1] + OFFS * np.sin(rb[2])
        calib = float(np.min(np.hypot(cx[:, None] - mv[None, :, 0], cy[:, None] - mv[None, :, 1]) - OBST_R - CR))
        cal_h = float(np.min(np.hypot(rb[0] - mv[:, 0], rb[1] - mv[:, 1]) - OBST_R - HOLO_R))
        rec = {"shift": r["shift"], "seed": int(r["seed"]), "ep": int(e), "t_imp": float(ep["t"][-1]),
               "coll_src": r["coll_src"], "calib_clear_unicycle": round(calib, 3), "calib_clear_holo": round(cal_h, 3)}
        for L in LEADS:
            nL = int(round(L / DT))
            k0 = T - 1 - nL
            if k0 < 0:
                rec[f"L{L}"] = None
                continue
            N = nL + int(round(POST / DT))
            if N not in seq_cache:
                seq_cache[N] = sequences(N)
            acts = seq_cache[N]
            x0, y0, th0, v0, w0 = ep["robot"][k0].astype(float)
            fut, P0 = mover_futures(ep, k0, N)
            X, Y, TH = unicycle(acts, x0, y0, th0, v0, w0)
            Pf = [pursuit(p0, s, x0, y0, X, Y) for p0, s in P0]
            cu = clearance_unicycle(X, Y, TH, fut, Pf, statics)
            ch = holo(x0, y0, fut, P0, statics, N)
            rec[f"L{L}"] = {"best_clear_unicycle": round(float(cu.max()), 3),
                            "n_free_unicycle": int((cu >= 0).sum()), "n_seq": int(len(cu)),
                            "best_clear_holo": round(float(ch.max()), 3), "n_free_holo": int((ch >= 0).sum()),
                            "logged_actions_clear": None}
        recs.append(rec)
        print(rec["shift"], rec["seed"], rec["ep"], rec["calib_clear_unicycle"],
              {L: (rec[f"L{L}"] or {}).get("best_clear_unicycle") for L in LEADS}, flush=True)
    cal = np.array([x["calib_clear_unicycle"] for x in recs])
    m_sens = float(max(0.0, np.median(cal)))
    summ = {}
    for sh in ("none", "fast_movers", "pursuer", "crowd"):
        rs = [x for x in recs if x["shift"] == sh]
        summ[sh] = {"n_collisions": len(rs)}
        for L in LEADS:
            v = [x[f"L{L}"] for x in rs if x[f"L{L}"] is not None]
            n = len(v)
            ku = sum(x["best_clear_unicycle"] < 0 for x in v)
            ku2 = sum(x["best_clear_unicycle"] < m_sens for x in v)
            kh = sum(x["best_clear_holo"] < 0 for x in v)
            summ[sh][f"L{L}"] = {"n": n,
                                 "unavoidable_unicycle_pct": round(100 * ku / n, 1) if n else None,
                                 "ci_unicycle": wilson(ku, n),
                                 "unavoidable_unicycle_margin_pct": round(100 * ku2 / n, 1) if n else None,
                                 "ci_unicycle_margin": wilson(ku2, n),
                                 "unavoidable_holo_pct": round(100 * kh / n, 1) if n else None,
                                 "ci_holo": wilson(kh, n)}
        if sh == "pursuer":
            rp = [x for x in rs if x["coll_src"] == "pursuer"]
            summ[sh]["pursuer_hits_only"] = {f"L{L}": {"n": len(rp), "unavoidable_unicycle_pct": round(
                100 * np.mean([x[f'L{L}']['best_clear_unicycle'] < 0 for x in rp if x[f'L{L}']]), 1) if rp else None}
                for L in LEADS}
    allv = {L: [x[f"L{L}"] for x in recs if x[f"L{L}"] is not None] for L in LEADS}
    summ["pooled"] = {f"L{L}": {"n": len(v), "unavoidable_unicycle_pct": round(100 * np.mean([x["best_clear_unicycle"] < 0 for x in v]), 1),
                                "ci_unicycle": wilson(sum(x["best_clear_unicycle"] < 0 for x in v), len(v)),
                                "unavoidable_holo_pct": round(100 * np.mean([x["best_clear_holo"] < 0 for x in v]), 1),
                                "ci_holo": wilson(sum(x["best_clear_holo"] < 0 for x in v), len(v))}
                      for L, v in allv.items()}
    res = {"leads_s": LEADS, "post_s": POST, "calibration": {
        "unicycle_clear_at_impact_median": round(float(np.median(cal)), 3),
        "unicycle_clear_at_impact_p10_p90": [round(float(np.percentile(cal, 10)), 3), round(float(np.percentile(cal, 90)), 3)],
        "holo_clear_at_impact_median": round(float(np.median([x["calib_clear_holo"] for x in recs])), 3),
        "sensitivity_margin_m": round(m_sens, 3)},
        "summary": summ, "records": recs}
    (OUT / "analysis").mkdir(parents=True, exist_ok=True)
    (OUT / "analysis/geometry.json").write_text(json.dumps(res, indent=1))
    L = ["# AV geometric avoidability of Frozen SNN v2 moving collisions (scripted VO test)", "",
         f"Sample: every Frozen SNN v2 moving collision in net 0 x seeds 53000-53009 (E4 evaluation units, replay "
         f"bit-identical), all 4 conditions; {len(recs)} collisions. Survive until t_imp + {POST} s.", "",
         f"Calibration: model (two-circle) clearance of the logged pose at the impact decision: median "
         f"{res['calibration']['unicycle_clear_at_impact_median']} m, p10-p90 {res['calibration']['unicycle_clear_at_impact_p10_p90']}; "
         f"sensitivity margin {m_sens:.3f} m.", "",
         "| condition | n | lead | unavoidable, unicycle (4 actions) | same, margin | unavoidable, holonomic (optimistic) |",
         "|---|---|---|---|---|---|"]
    for sh in ("none", "fast_movers", "pursuer", "crowd", "pooled"):
        for Ld in LEADS:
            s = summ[sh][f"L{Ld}"]
            if sh == "pooled":
                L.append(f"| pooled | {s['n']} | {Ld} s | {s['unavoidable_unicycle_pct']} {s['ci_unicycle']} | | "
                         f"{s['unavoidable_holo_pct']} {s['ci_holo']} |")
            else:
                L.append(f"| {sh} | {s['n']} | {Ld} s | {s['unavoidable_unicycle_pct']} {s['ci_unicycle']} | "
                         f"{s['unavoidable_unicycle_margin_pct']} {s['ci_unicycle_margin']} | {s['unavoidable_holo_pct']} {s['ci_holo']} |")
    (OUT / "analysis/geometry.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
