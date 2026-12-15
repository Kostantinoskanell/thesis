"""T1 statistics helpers (repo conventions: hierarchical bootstrap over training seeds then episodes,
paired by episode key; one-sided bounds for non-inferiority; Holm over pre-declared families).

An "arm kind" (teacher, p_snn, ...) has one or more training seeds (arm names <kind>_s<k>; the teacher
has one). Episodes are keyed by (cell, env): every arm sees the same spawns and tiles in a given tag.
"""
from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np


def load_rows(path, tag=None):
    rows = [r for r in csv.DictReader(open(path)) if tag is None or r["tag"] == tag]
    return rows


def matrix(rows, kind, cells, metric="success"):
    """-> (M [n_seeds, n_eps] float with NaN for missing, seed names, episode keys)."""
    by = defaultdict(dict)
    for r in rows:
        if r["kind"] != kind or r["cell"] not in cells:
            continue
        v = r[metric]
        by[r["arm"]][(r["cell"], int(r["env"]))] = float(v) if v not in ("", None) else np.nan
    seeds = sorted(by)
    keys = sorted({k for d in by.values() for k in d})
    M = np.array([[by[s].get(k, np.nan) for k in keys] for s in seeds], dtype=float)
    return M, seeds, keys


def _boot_means(M, ep_w, seed_idx):
    # M: (S, E); ep_w: (R, E) episode resampling weights; seed_idx: (R, S) resampled seed indices
    Mz = np.nan_to_num(M)
    valid = (~np.isnan(M)).astype(float)
    num = Mz @ ep_w.T          # (S, R)
    den = valid @ ep_w.T
    per_seed = num / np.maximum(den, 1e-12)
    R = ep_w.shape[0]
    return per_seed[seed_idx.T, np.arange(R)].mean(0)   # (R,)


def boot_diff(MA, MB, c=1.0, n=10000, rng=None, alpha=0.05):
    """Hierarchical bootstrap of mean(A) - c * mean(B); A and B share the episode axis (paired by episode).
    Returns dict(est, lo, hi (two-sided 95 %), lo90/hi90, p_le0 = one-sided P(diff <= 0))."""
    rng = rng or np.random.default_rng(12345)
    E = MA.shape[1]
    assert MB.shape[1] == E
    ep = rng.integers(0, E, size=(n, E))
    ep_w = np.zeros((n, E))
    np.add.at(ep_w, (np.repeat(np.arange(n), E), ep.ravel()), 1.0)
    sa = rng.integers(0, MA.shape[0], size=(n, MA.shape[0]))
    sb = rng.integers(0, MB.shape[0], size=(n, MB.shape[0]))
    da = _boot_means(MA, ep_w, sa)
    db = _boot_means(MB, ep_w, sb)
    d = da - c * db
    est = np.nanmean(np.nanmean(MA, 1)) - c * np.nanmean(np.nanmean(MB, 1))
    q = lambda p: float(np.quantile(d, p))  # noqa: E731
    return dict(est=float(est), lo=q(alpha / 2), hi=q(1 - alpha / 2), lo90=q(0.05), hi90=q(0.95),
                p_le0=float((d <= 0).mean() + 1.0 / n), n_eps=E)


def boot_mean(M, n=10000, rng=None):
    rng = rng or np.random.default_rng(12345)
    E = M.shape[1]
    ep = rng.integers(0, E, size=(n, E))
    ep_w = np.zeros((n, E))
    np.add.at(ep_w, (np.repeat(np.arange(n), E), ep.ravel()), 1.0)
    s = rng.integers(0, M.shape[0], size=(n, M.shape[0]))
    m = _boot_means(M, ep_w, s)
    return dict(est=float(np.nanmean(np.nanmean(M, 1))), lo=float(np.quantile(m, 0.025)), hi=float(np.quantile(m, 0.975)))


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out
