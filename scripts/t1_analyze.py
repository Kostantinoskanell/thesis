"""T1 final analysis: pre-registered hypotheses (preregistration.json, PLAN 7.4) + per-cell tables.

  python scripts/t1_analyze.py --csv archive/T1_terrain_walker/results/final_eval.csv --tag final \
      --energy archive/T1_terrain_walker/results/energy_final.json

Writes results/final_stats.json and results/final_summary.md. Hierarchical bootstrap (training seeds, then
episodes; paired by (cell, env); 10,000 reps). One-sided 95 % bounds = 5th / 95th percentiles; Holm over the
secondary family. Arms are grouped by `kind` (teacher, p_mlp, b_mlp, b_gru, failed-stop-rule SNN kinds).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from t1_stats import _boot_means, boot_mean, holm, load_rows, matrix  # noqa: E402

N_BOOT = 10000


def boot_samples(MA, MB, c=1.0, n=N_BOOT, seed=12345):
    """Bootstrap distribution of mean(A) - c * mean(B), paired by episode key (same key order required)."""
    rng = np.random.default_rng(seed)
    E = MA.shape[1]
    ep = rng.integers(0, E, size=(n, E))
    ep_w = np.zeros((n, E))
    np.add.at(ep_w, (np.repeat(np.arange(n), E), ep.ravel()), 1.0)
    sa = rng.integers(0, MA.shape[0], size=(n, MA.shape[0]))
    sb = rng.integers(0, MB.shape[0], size=(n, MB.shape[0]))
    d = _boot_means(MA, ep_w, sa) - c * _boot_means(MB, ep_w, sb)
    est = np.nanmean(np.nanmean(MA, 1)) - c * np.nanmean(np.nanmean(MB, 1))
    return float(est), d


def paired(rows, ka, kb, cells, metric="success"):
    A, _, keys_a = matrix(rows, ka, cells, metric)
    B, _, keys_b = matrix(rows, kb, cells, metric)
    if A.ndim < 2 or B.ndim < 2 or A.size == 0 or B.size == 0:
        raise ValueError(f"no paired episodes for {ka} vs {kb} on {cells}")
    common = sorted(set(keys_a) & set(keys_b))
    ia = [keys_a.index(k) for k in common]
    ib = [keys_b.index(k) for k in common]
    return A[:, ia], B[:, ib], len(common)


def summ(est, d, n):
    q = lambda p: float(np.quantile(d, p))  # noqa: E731
    return dict(est=est, ci95=[q(0.025), q(0.975)], lo90_one_sided=q(0.05), hi90_one_sided=q(0.95),
                p_le0=float((d <= 0).mean()), p_ge0=float((d >= 0).mean()), n_eps=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="archive/T1_terrain_walker/results/final_eval.csv")
    ap.add_argument("--tag", default="final")
    ap.add_argument("--prereg", default="archive/T1_terrain_walker/preregistration.json")
    ap.add_argument("--energy", default="")
    ap.add_argument("--out", default="archive/T1_terrain_walker/results")
    a = ap.parse_args()
    rows = load_rows(a.csv, a.tag)
    pr = json.load(open(a.prereg))
    X = pr["X_m"]
    in_dist = pr["final_eval"]["in_distribution_cells"]
    kinds = sorted({r["kind"] for r in rows}, key=lambda k: ("teacher", "p_mlp", "b_mlp", "b_gru").index(k)
                   if k in ("teacher", "p_mlp", "b_mlp", "b_gru") else 9)
    cells, seen = [], set()
    for r in rows:
        if r["cell"] not in seen:
            seen.add(r["cell"]); cells.append((r["cell"], r["family"], float(r["level"])))
    cname = [c for c, _, _ in cells]
    fam = {c: (f, lv) for c, f, lv in cells}
    sel = lambda f, test: [c for c in cname if fam[c][0] in f and test(fam[c][1])]  # noqa: E731

    res = dict(tag=a.tag, X_m=X, kinds=kinds, per_cell={}, hypotheses={})
    # ---- per-cell table
    for c in cname:
        res["per_cell"][c] = {}
        for k in kinds:
            M, seeds, _ = matrix(rows, k, [c], "success")
            if M.size == 0:
                continue
            ent = dict(n_seeds=len(seeds), n_eps=int(np.sum(~np.isnan(M))), success=boot_mean(M, n=2000))
            for m in ("fall", "vel_err", "t_cross", "cot", "height"):
                Mm, _, _ = matrix(rows, k, [c], m)
                if m == "t_cross":
                    Mm = np.where(Mm < 0, np.nan, Mm)
                ent[m] = float(np.nanmean(Mm)) if np.isfinite(Mm).any() else None
            res["per_cell"][c][k] = ent

    H = res["hypotheses"]
    st_up_X = sel(("stairs_up",), lambda v: v <= X + 1e-9)
    # H1
    A, B, n = paired(rows, "p_mlp", "teacher", st_up_X)
    est, d = boot_samples(A, B, c=0.8)
    s = summ(est, d, n)
    s["verdict"] = "CONFIRMED" if s["lo90_one_sided"] > 0 else ("SUPPORTED" if est > 0 else "NOT SUPPORTED")
    s["cells"] = st_up_X
    s["p_mlp"] = float(np.nanmean(A)); s["teacher"] = float(np.nanmean(B))
    H["H1"] = s
    # H2
    h2c = st_up_X + [c for c in ("boxes_05", "boxes_10") if c in cname]
    A, B, n = paired(rows, "p_mlp", "b_mlp", h2c)
    est, d = boot_samples(A, B)
    s = summ(est, d, n); s["cells"] = h2c
    s["verdict"] = "CONFIRMED" if s["lo90_one_sided"] > 0 else ("SUPPORTED" if est > 0 else "NOT SUPPORTED")
    H["H2"] = s
    # H4 exploratory (point estimates)
    easy = [c for c in ("rough_02", "rough_04", "rough_06") if c in cname] + \
        sel(("stairs_up", "stairs_down"), lambda v: v <= 0.10 + 1e-9)
    hard = sel(("stairs_up", "stairs_down"), lambda v: v >= 0.15 - 1e-9 and v <= 0.20 + 1e-9)
    h4 = {}
    for nm, cs in (("easy", easy), ("hard", hard)):
        Bm, _, _ = matrix(rows, "b_mlp", cs); T, _, _ = matrix(rows, "teacher", cs)
        h4[nm] = dict(cells=cs, b_mlp=float(np.nanmean(Bm)), teacher=float(np.nanmean(T)),
                      ratio=float(np.nanmean(Bm) / max(np.nanmean(T), 1e-9)))
    h4["verdict"] = "SUPPORTED (exploratory)" if (h4["easy"]["ratio"] >= 0.8 and h4["hard"]["ratio"] < 0.5) \
        else "NOT SUPPORTED (exploratory)"
    H["H4_exploratory"] = h4
    # secondary family (Holm)
    sec, pv = {}, {}
    A, B, n = paired(rows, "p_mlp", "teacher", in_dist)
    est, d = boot_samples(A, B)
    s = summ(est, d, n); s["test"] = "non-inferiority, margin -0.10"
    s["p"] = float((d <= -0.10).mean() + 1 / N_BOOT); sec["P-MLP vs teacher (in-dist)"] = s
    A, B, n = paired(rows, "b_gru", "b_mlp", in_dist)
    est, d = boot_samples(A, B)
    s = summ(est, d, n); s["test"] = "two-sided"
    s["p"] = float(min(1.0, 2 * min(s["p_le0"], s["p_ge0"]) + 1 / N_BOOT)); sec["B-GRU - B-MLP (in-dist)"] = s
    try:
        A, B, n = paired(rows, "p_mlp", "b_mlp", hard)
        est, d = boot_samples(A, B)
        s = summ(est, d, n); s["test"] = "two-sided"
        s["p"] = float(min(1.0, 2 * min(s["p_le0"], s["p_ge0"]) + 1 / N_BOOT)); sec["P-MLP - B-MLP (stairs >= 15 cm)"] = s
    except ValueError as e:
        print("[t1_analyze] skipped:", e)
    adj = holm({k: v["p"] for k, v in sec.items()})
    for k in sec:
        sec[k]["p_holm"] = adj[k]
    H["secondary_holm"] = sec
    if a.energy:
        res["energy"] = json.load(open(a.energy))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(res, open(Path(a.out) / "final_stats.json", "w"), indent=1)

    # ---- markdown
    L = [f"# T1 final evaluation (`{a.tag}`): success per cell (95 % hierarchical-bootstrap CI)", "",
         f"X (H1 stair height) = {X} m. Cells after `gap_*` / `obstacles_*` / rough_08 / stairs 25 cm / boxes_15 are "
         "out of the teacher's training distribution.", "",
         "| cell | " + " | ".join(kinds) + " |", "|---|" + "---|" * len(kinds)]
    for c in cname:
        cellv = []
        for k in kinds:
            e = res["per_cell"][c].get(k)
            cellv.append("–" if e is None else
                         f"{e['success']['est']:.2f} [{e['success']['lo']:.2f}, {e['success']['hi']:.2f}]")
        L.append(f"| {c} | " + " | ".join(cellv) + " |")
    L += ["", "## Hypotheses", ""]
    h = H["H1"]
    L.append(f"* **H1** P-MLP − 0.8 × teacher on {', '.join(h['cells'])}: {h['est']:+.3f}, 95 % CI "
             f"[{h['ci95'][0]:+.3f}, {h['ci95'][1]:+.3f}], one-sided 5th pct {h['lo90_one_sided']:+.3f} "
             f"(P-MLP {h['p_mlp']:.2f}, teacher {h['teacher']:.2f}) → **{h['verdict']}**")
    h = H["H2"]
    L.append(f"* **H2** P-MLP − B-MLP on {', '.join(h['cells'])}: {h['est']:+.3f}, 95 % CI "
             f"[{h['ci95'][0]:+.3f}, {h['ci95'][1]:+.3f}], one-sided 5th pct {h['lo90_one_sided']:+.3f} → **{h['verdict']}**")
    h = H["H4_exploratory"]
    L.append(f"* **H4 (exploratory)** B-MLP / teacher: easy {h['easy']['b_mlp']:.2f} / {h['easy']['teacher']:.2f} "
             f"(ratio {h['easy']['ratio']:.2f}); hard {h['hard']['b_mlp']:.2f} / {h['hard']['teacher']:.2f} "
             f"(ratio {h['hard']['ratio']:.2f}) → {h['verdict']}")
    L += ["", "Secondary family (Holm):", "", "| comparison | test | estimate | 95 % CI | p | p (Holm) |",
          "|---|---|---|---|---|---|"]
    for k, v in sec.items():
        L.append(f"| {k} | {v['test']} | {v['est']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | "
                 f"{v['p']:.4f} | {v['p_holm']:.4f} |")
    L += ["", "## Other metrics per cell (mean over seeds and episodes)", "",
          "| cell | arm | falls | vel err (m/s) | t_cross (s) | CoT | height (m) |", "|---|---|---|---|---|---|---|"]
    f2 = lambda x, p=2: "–" if x is None else f"{x:.{p}f}"  # noqa: E731
    for c in cname:
        for k in kinds:
            e = res["per_cell"][c].get(k)
            if e:
                L.append(f"| {c} | {k} | {f2(e['fall'])} | {f2(e['vel_err'], 3)} | {f2(e['t_cross'], 1)} | "
                         f"{f2(e['cot'])} | {f2(e['height'], 3)} |")
    (Path(a.out) / "final_summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
