"""L-B statistics on block units.

Unit = (walker seed k, block b); arms are paired by (k, b) (for walkers with different weights, by
seed index and block: same episodes, same commands). Per-episode outcomes:
  taskfail  = fell OR planar error > 0.35 m/s (L9b TASK_FAIL_XY). Defined for EVERY episode
              (an episode that fell is a failure whatever its error) - never conditioned on survival
              (the L9b erratum, docs/debug-log/2026-12-03_l9b-taskfail-both-survived.md).
  fell
  drift     = |mean yaw rate - commanded yaw rate| after the 2-s settle (rad/s); defined where the
              episode lasted > 2 s. `drift_surv` = the same on survived episodes only.
  speed_err = |mean body vx - commanded vx| on fwd / back commands (m/s), likewise.
Unit outcome = mean over the unit's episodes in a window (late = episodes 10-19, early = 0-9, all).
CIs: hierarchical bootstrap (seeds, then blocks within the drawn seeds; same block draw for every
seed), 10,000 replicates, percentile 95 % (and 90 % for TOST). p: two-sided sign-flip permutation
test on the unit differences (units exchangeable; 20,000 flips). Holm over a declared family.
"""
from __future__ import annotations

import json

import numpy as np

TASK_FAIL_XY = 0.35
SETTLE_S = 2.0
N_BOOT = 10_000
N_PERM = 20_000
WINDOWS = {"late": range(10, 20), "early": range(0, 10), "all": range(0, 20)}


def load_rows(paths):
    rows = []
    for p in paths if isinstance(paths, (list, tuple)) else [paths]:
        with open(p) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    return rows


def ep_metric(r, metric):
    if metric == "taskfail":
        return float(r["fell"] or not (r["xy_err"] <= TASK_FAIL_XY))   # NaN error (fell < 2 s) -> failure
    if metric == "fell":
        return float(r["fell"])
    long_enough = r["steps"] * 0.02 > SETTLE_S + 0.02
    if metric in ("drift", "drift_surv"):
        if metric == "drift_surv" and r["fell"]:
            return np.nan
        if r["tag"] == "switch" or not long_enough:
            return np.nan
        return abs(r["wz_mean"] - r["cmd"][2])
    if metric in ("speed_err", "speed_err_surv"):
        if metric == "speed_err_surv" and r["fell"]:
            return np.nan
        if not long_enough or abs(r["cmd"][0]) < 0.2 or r["cmd"][1] != 0:
            return np.nan
        return abs(r["vx_body"] - r["cmd"][0])
    if metric == "xy_err_surv":
        return np.nan if r["fell"] else r["xy_err"]
    v = r.get(metric, np.nan)
    return np.nan if v is None else float(v)


def unit_table(rows, arm, shift_name, metric, window="late", n_seeds=None, n_blocks=None, hp_tag=None):
    """(n_seeds, n_blocks) array of unit means; NaN where a unit has no defined episode."""
    sel = [r for r in rows if r["arm"] == arm and r["shift"] == shift_name and (hp_tag is None or r.get("hp_tag", "") == hp_tag)]
    if not sel:
        raise KeyError(f"no rows for arm={arm} shift={shift_name} hp_tag={hp_tag}")
    nb = n_blocks or (max(r["block"] for r in sel) + 1)
    n_seeds = n_seeds or (max(r["wseed"] for r in sel) + 1)
    S = np.zeros((n_seeds, nb)); C = np.zeros((n_seeds, nb)); N = np.zeros((n_seeds, nb))
    eps = set(WINDOWS[window])
    for r in sel:
        if r["ep"] not in eps:
            continue
        v = ep_metric(r, metric)
        N[r["wseed"], r["block"]] += 1
        if np.isfinite(v):
            S[r["wseed"], r["block"]] += v; C[r["wseed"], r["block"]] += 1
    expected = len(eps)
    if not np.all(N == expected):
        raise ValueError(f"{arm}/{shift_name}/{metric}: incomplete units (episode counts {np.unique(N)})")
    with np.errstate(invalid="ignore"):
        return np.where(C > 0, S / np.maximum(C, 1), np.nan)


def curve(rows, arm, shift_name, metric, n_seeds=None):
    """Per-episode-index mean over units (and 95 % bootstrap over units) -> (mean (20,), lo, hi)."""
    sel = [r for r in rows if r["arm"] == arm and r["shift"] == shift_name]
    nb = max(r["block"] for r in sel) + 1
    n_seeds = n_seeds or (max(r["wseed"] for r in sel) + 1)
    M = np.full((20, n_seeds * nb), np.nan)
    for r in sel:
        M[r["ep"], r["wseed"] * nb + r["block"]] = ep_metric(r, metric)
    m = np.nanmean(M, 1)
    rng = np.random.default_rng(0)
    U = M.shape[1]
    bs = np.array([np.nanmean(M[:, rng.integers(0, U, U)], 1) for _ in range(2000)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    return m, lo, hi


def boot_ci(D, seed=0):
    S, B = D.shape
    rng = np.random.default_rng(seed)
    boots = np.empty(N_BOOT)
    for i in range(N_BOOT):
        si = rng.integers(0, S, S)
        bi = rng.integers(0, B, B)
        boots[i] = np.nanmean(D[np.ix_(si, bi)])
    return np.nanpercentile(boots, [2.5, 97.5]), np.nanpercentile(boots, [5, 95])


def perm_p(d, seed=0):
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan")
    rng = np.random.default_rng(seed + 1)
    flips = rng.choice([-1.0, 1.0], size=(N_PERM, d.size))
    null = (flips * d).mean(1)
    return float((np.abs(null) >= abs(d.mean()) - 1e-15).mean())


def contrast(UA, UB, margin=None, seed=0):
    """Paired difference of unit tables A - B. Units missing on either side are dropped."""
    D = UA - UB
    est = float(np.nanmean(D))
    ci95, ci90 = boot_ci(D, seed)
    out = dict(est=est, ci95=[float(ci95[0]), float(ci95[1])], ci90=[float(ci90[0]), float(ci90[1])],
               p_perm=perm_p(D.ravel(), seed), n_units=int(np.isfinite(D).sum()),
               mean_A=float(np.nanmean(UA)), mean_B=float(np.nanmean(UB)),
               per_seed=[float(np.nanmean(D[i])) for i in range(D.shape[0])],
               sd_unit=float(np.nanstd(D, ddof=1)))
    if margin is not None:
        out["margin"] = margin
        out["tost_equivalent"] = bool(ci90[0] > -margin and ci90[1] < margin)
    return out


def did(rows, arm, ref, shift_name, metric, ref_shift=None, seed=0):
    """(late - early)_arm - (late - early)_ref, paired by unit."""
    rs = ref_shift or shift_name
    LA = unit_table(rows, arm, shift_name, metric, "late"); EA = unit_table(rows, arm, shift_name, metric, "early")
    LR = unit_table(rows, ref, rs, metric, "late"); ER = unit_table(rows, ref, rs, metric, "early")
    return contrast(LA - EA, LR - ER, seed=seed)


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def pooled_rate(rows, arm, shift_name, metric, window="late"):
    """Pooled mean over all episodes in the window (cross-check against paired deltas)."""
    eps = set(WINDOWS[window])
    v = [ep_metric(r, metric) for r in rows if r["arm"] == arm and r["shift"] == shift_name and r["ep"] in eps]
    v = np.array(v, float)
    return float(np.nanmean(v)), int(np.isfinite(v).sum())


def fmt(c, pct=True):
    f = (lambda x: f"{100 * x:+.1f}") if pct else (lambda x: f"{x:+.3f}")
    s = f"{f(c['est'])} [{f(c['ci95'][0])}, {f(c['ci95'][1])}]"
    if c.get("tost_equivalent"):
        s += " ≡"
    return s
