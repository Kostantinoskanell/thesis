"""L9 statistics: paired comparisons over (training seed x evaluation episode) units.

Unit = one held-out episode (fixed reset seed + command) run by one training seed of an arm.
Comparisons are paired by episode (and by training seed when both sides have seeds).
CIs: hierarchical bootstrap (resample training seeds, then episodes; the same episode draw is
used for every seed), 10,000 replicates, 95 % percentile CI; TOST = 90 % CI inside +-margin.
p-values (for Holm): sign-flip permutation test on the per-episode mean difference (episodes as
the exchangeable unit; 20,000 flips).
"""
from __future__ import annotations

import numpy as np

N_BOOT = 10_000


def _key(e):
    return (e["tag"], e["seed"])


def episode_table(results: list, metric: str, cond=None):
    """results: list of walk-test dicts of ONE arm (one per training seed, same episode set).
    Returns keys (episode ids) and an (n_seeds, n_eps) array (nan where undefined)."""
    keys = [_key(e) for e in results[0]["episodes"]]
    M = np.full((len(results), len(keys)), np.nan)
    for i, r in enumerate(results):
        idx = {_key(e): e for e in r["episodes"]}
        for j, k in enumerate(keys):
            e = idx[k]
            if cond is not None and not cond(e):
                continue
            v = float(e["fell"]) if metric == "fell" else e[metric]
            M[i, j] = v if v is not None else np.nan
    return keys, M


def paired(A: list, B: list, metric: str, cond=None, both_survive: bool = True, seed: int = 0,
           margin: float | None = None):
    """Difference A - B. A, B: lists of walk-test dicts (seeds); a single-element B (teacher) is
    broadcast to every seed of A; equal-length lists are paired seed by seed.
    For metrics other than 'fell', only episodes in which both sides survived are used."""
    kA, MA = episode_table(A, metric, cond)
    kB, MB = episode_table(B, metric, cond)
    assert kA == kB, "episode sets differ"
    if MB.shape[0] == 1:
        MB = np.repeat(MB, MA.shape[0], 0)
    if metric != "fell" and both_survive:
        _, FA = episode_table(A, "fell"); _, FB = episode_table(B, "fell")
        if FB.shape[0] == 1:
            FB = np.repeat(FB, FA.shape[0], 0)
        bad = (FA > 0) | (FB > 0)
        MA = np.where(bad, np.nan, MA); MB = np.where(bad, np.nan, MB)
    D = MA - MB
    S, E = D.shape
    est = float(np.nanmean(D))
    per_seed = [float(np.nanmean(D[i])) if np.isfinite(D[i]).any() else float("nan") for i in range(S)]
    rng = np.random.default_rng(seed)
    boots = np.empty(N_BOOT)
    for b in range(N_BOOT):
        si = rng.integers(0, S, S) if S > 1 else np.zeros(1, int)
        ei = rng.integers(0, E, E)
        boots[b] = np.nanmean(D[np.ix_(si, ei)])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    lo90, hi90 = np.nanpercentile(boots, [5, 95])
    # permutation p (episodes exchangeable; per-episode mean over seeds)
    de = np.nanmean(D, 0)
    de = de[np.isfinite(de)]
    if de.size:
        flips = rng.choice([-1.0, 1.0], size=(20_000, de.size))
        null = (flips * de).mean(1)
        p = float((np.abs(null) >= abs(de.mean()) - 1e-15).mean())
    else:
        p = float("nan")
    out = dict(metric=metric, est=est, ci95=[float(lo), float(hi)], ci90=[float(lo90), float(hi90)],
               per_seed=per_seed, n_units=int(np.isfinite(D).sum()), n_eps=int(np.isfinite(de).size), p_perm=p,
               mean_A=float(np.nanmean(MA)), mean_B=float(np.nanmean(MB)))
    if margin is not None:
        out["tost_margin"] = margin
        out["tost_equivalent"] = bool(lo90 > -margin and hi90 < margin)
    return out


def holm(ps: list) -> list:
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def fmt(d, scale=1.0, pct=False):
    f = (lambda x: f"{100 * x:+.1f}") if pct else (lambda x: f"{x * scale:+.3f}")
    s = f"{f(d['est'])} [{f(d['ci95'][0])}, {f(d['ci95'][1])}]"
    if "tost_equivalent" in d:
        s += " ≡" if d["tost_equivalent"] else ""
    return s
