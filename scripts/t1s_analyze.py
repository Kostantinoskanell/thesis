"""T1-S analysis (preregistration.json hypotheses; also usable on screening sweeps, marked exploratory).

Rows from t1_eval CSVs. Upper bootstrap level = terrain seed (one tag per seed), lower = episodes (cell, env) within it;
arms are paired by (tag, cell, env) (same tiles and spawns). 10,000 reps (scripts/t1_stats.py conventions).

  python scripts/t1s_analyze.py --csv assets/t1_terrain/t1s_final/final.csv --tags t1s_final_5001,t1s_final_5002,t1s_final_5003 \
     --star S_star --blind blind_s1 --out archive/T1_terrain_walker/t1s/final_results
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t1_stats import _boot_means, holm  # noqa: E402

ROUGH = ["rough_02", "rough_04", "rough_06"]
SLOPES = ["slope_up_10", "slope_up_20", "slope_up_30", "slope_down_10", "slope_down_20", "slope_down_30"]
STAIRS_LE15 = ["stairs_up_05", "stairs_up_10", "stairs_up_15", "stairs_down_05", "stairs_down_10", "stairs_down_15"]
N = 10000


def mat(rows, arm, tags, cells, metric):
    """(n_tags, n_keys) matrix; keys = (cell, env), NaN where missing."""
    by = defaultdict(dict)
    for r in rows:
        if r["arm"] == arm and r["tag"] in tags and r["cell"] in cells:
            v = r[metric]
            by[r["tag"]][(r["cell"], int(r["env"]))] = float(v) if v not in ("", None) else np.nan
    keys = sorted({k for d in by.values() for k in d})
    return np.array([[by[t].get(k, np.nan) for k in keys] for t in tags if t in by], dtype=float), keys


def _weights(E, rng):
    ep = rng.integers(0, E, size=(N, E))
    w = np.zeros((N, E))
    np.add.at(w, (np.repeat(np.arange(N), E), ep.ravel()), 1.0)
    return w


def boot(M, rng=None):
    rng = rng or np.random.default_rng(12345)
    w = _weights(M.shape[1], rng)
    s = rng.integers(0, M.shape[0], size=(N, M.shape[0]))
    b = _boot_means(M, w, s)
    q = lambda p: float(np.quantile(b, p))  # noqa: E731
    return dict(est=float(np.nanmean(M)), lo=q(0.025), hi=q(0.975), p05=q(0.05), p95=q(0.95), n=int((~np.isnan(M)).sum()))


def boot_diff(MA, MB, rng=None):
    rng = rng or np.random.default_rng(12345)
    assert MA.shape == MB.shape
    w = _weights(MA.shape[1], rng)
    s = rng.integers(0, MA.shape[0], size=(N, MA.shape[0]))
    d = _boot_means(MA, w, s) - _boot_means(MB, w, s)
    q = lambda p: float(np.quantile(d, p))  # noqa: E731
    return dict(est=float(np.nanmean(MA) - np.nanmean(MB)), lo=q(0.025), hi=q(0.975), p05=q(0.05), p95=q(0.95),
                p_le0=float((d <= 0).mean() + 1.0 / N))


def fmt(b):
    return f"{b['est']:.2f} [{b['lo']:.2f}, {b['hi']:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--tags", required=True)
    ap.add_argument("--star", default="S_star")
    ap.add_argument("--blind", default="blind_s1")
    ap.add_argument("--rma", default="s4_rma_snn,s4_rma_gru,s4_plain")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    tags = a.tags.split(",")
    rows = [r for r in csv.DictReader(open(a.csv)) if r["tag"] in tags]
    arms = sorted({r["arm"] for r in rows}, key=lambda x: (x != "teacher", x))
    cells = []
    for r in rows:
        if r["cell"] not in cells:
            cells.append(r["cell"])
    fam = {r["cell"]: (r["family"], float(r["level"])) for r in rows}
    res = {"tags": tags, "label": a.label, "per_cell": {}, "hyp": {}}
    for arm in arms:
        for c in cells:
            S, _ = mat(rows, arm, tags, [c], "success")
            F, _ = mat(rows, arm, tags, [c], "fall")
            if S.size:
                res["per_cell"][f"{arm}|{c}"] = dict(success=boot(S), fall=boot(F))
    # ---- H1 (S_star success bar)
    st = a.star
    if any(r["arm"] == st for r in rows):
        h1a = boot(mat(rows, st, tags, ["stairs_up_10"], "success")[0])
        h1b = boot(mat(rows, st, tags, ROUGH, "fall")[0])
        h1c = boot(mat(rows, st, tags, SLOPES, "fall")[0])
        res["hyp"]["H1a_stairs_up_10_success"] = dict(**h1a, criterion="p05 >= 0.80", met=h1a["p05"] >= 0.80)
        res["hyp"]["H1b_rough_fall"] = dict(**h1b, criterion="p95 <= 0.20", met=h1b["p95"] <= 0.20)
        res["hyp"]["H1c_slope_fall"] = dict(**h1c, criterion="p95 <= 0.20", met=h1c["p95"] <= 0.20)
    # ---- H2 (highest level per family with success >= 0.5)
    h2 = {}
    for arm in arms:
        best = defaultdict(lambda: None)
        for c in cells:
            k = f"{arm}|{c}"
            if k in res["per_cell"] and res["per_cell"][k]["success"]["est"] >= 0.5:
                f, lv = fam[c]
                if best[f] is None or lv > best[f]:
                    best[f] = lv
        h2[arm] = dict(best)
    res["hyp"]["H2_highest_level_success_ge_0.5"] = h2
    # ---- H4 (RMA)
    rs, rg, rp = (a.rma.split(",") + [None, None, None])[:3]
    if all(any(r["arm"] == x for r in rows) for x in (rs, rg, rp)):
        cs = STAIRS_LE15 + ROUGH + SLOPES
        MS, ks = mat(rows, rs, tags, cs, "success")
        MP, kp = mat(rows, rp, tags, cs, "success")
        MG, kg = mat(rows, rg, tags, cs, "success")
        assert ks == kp == kg
        d4a, d4b = boot_diff(MS, MP), boot_diff(MS, MG)
        p = holm({"H4a": d4a["p_le0"], "H4b": min(1.0, 2 * min(d4b["p_le0"], 1 - d4b["p_le0"] + 1.0 / N))})
        res["hyp"]["H4a_rma_snn_minus_plain"] = dict(**d4a, p_holm=p["H4a"], confirmed=d4a["p05"] > 0)
        res["hyp"]["H4b_rma_snn_minus_gru"] = dict(**d4b, p_holm=p["H4b"], excludes0=d4b["p05"] > 0 or d4b["p95"] < 0)
    json.dump(res, open(a.out + ".json", "w"), indent=1, default=float)
    # ---- markdown
    L = [f"# T1-S results {a.label}", "", f"tags: {', '.join(tags)}; bootstrap 10,000 over terrain seed then episode; "
         "cells: success mean [95 % CI] / fall mean", ""]
    L.append("| cell | " + " | ".join(arms) + " |")
    L.append("|---|" + "---|" * len(arms))
    for c in cells:
        cs = []
        for arm in arms:
            k = f"{arm}|{c}"
            cs.append(f"{fmt(res['per_cell'][k]['success'])} / {res['per_cell'][k]['fall']['est']:.2f}" if k in res["per_cell"] else "")
        L.append(f"| {c} | " + " | ".join(cs) + " |")
    L += ["", "## Hypotheses", "", "```", json.dumps(res["hyp"], indent=1, default=float), "```"]
    open(a.out + ".md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
