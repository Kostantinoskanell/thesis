"""X3 analysis (plan: archive/X3_nav_heuristic_control/preregistration.json -> "statistics").

  python scripts/x3_analysis.py   -> results/results.json, results/results.md, results/units.csv, figures/*.png

Unit = (net, seed), 60 per cell; unit success = mean of its 4 episodes (pts); all contrasts paired on units.
95 % / 90 % CIs: hierarchical bootstrap (resample nets, then seeds within each resampled net; 10,000 reps; the same
resamples for every contrast). p: two-sided sign-flip permutation on the 60 unit differences (20,000 flips),
Holm within each family. Verdict "improves"/"harms" = Holm p < 0.05 AND the 95 % CI excludes 0; "equivalent" =
90 % CI inside +-5 pts (TOST); otherwise "n.s.".
Rows: D42 Frozen / ReS-RMA-v2 / Oracle-TM from archive/RTMA_v2_heavy/eval_v2_primary.csv (reused only if
bitcheck/bitcheck_result.txt says ALL OK: True), X3 arms from results/eval_primary.csv (+ eval_optional.csv);
duplicates on (arm, cond, net, seed, ep) are dropped (first kept).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from x3_runner import COND14, D42_CSV, NETS, OUT, RES  # noqa: E402

SHIFTS13 = [c for c in COND14 if c != "none"]
SEEDS = list(range(63000, 63020))
MARGIN = 5.0
B_BOOT = 10000
N_PERM = 20000
KEY = ["arm", "cond", "net", "seed", "ep"]
F, R, O, H, HP, RN, OP = ("Frozen", "ReS-RMA-v2", "Oracle-TM", "Heuristic-TM", "Heuristic-Paths",
                          "ReS-RMA-v2-NoPaths", "Oracle-Paths")


def load_rows() -> pd.DataFrame:
    bc = (OUT / "bitcheck" / "bitcheck_result.txt").read_text()
    if "ALL OK: True" not in bc:
        raise SystemExit("bit-check failed: D42 rows may not be reused (re-run the D42 arms instead)")
    d42 = pd.read_csv(D42_CSV, keep_default_na=False)
    d42 = d42[d42.arm.isin([F, R, O]) & d42.seed.isin(SEEDS)]
    parts = [d42]
    for name in ("eval_primary.csv", "eval_optional.csv"):
        p = RES / name
        if p.exists():
            parts.append(pd.read_csv(p, keep_default_na=False))
    df = pd.concat(parts, ignore_index=True)
    n0 = len(df)
    df = df.drop_duplicates(KEY, keep="first")
    df.attrs["n_dupes_dropped"] = n0 - len(df)
    return df


def unit_matrix(df: pd.DataFrame) -> dict:
    """arm -> cond -> (60,) unit success in pts, ordered (net, seed). Only complete cells."""
    U = {}
    g = df.groupby(["arm", "cond", "net", "seed"]).reached.agg(["mean", "size"]).reset_index()
    for (arm, cond), s in g.groupby(["arm", "cond"]):
        s = s.set_index(["net", "seed"])
        idx = [(n, sd) for n in NETS for sd in SEEDS]
        if not all(i in s.index for i in idx) or (s.loc[idx, "size"] < 4).any():
            continue
        U.setdefault(arm, {})[cond] = 100.0 * s.loc[idx, "mean"].to_numpy(float)
    for arm, d in U.items():
        if all(c in d for c in SHIFTS13):
            d["mean13"] = np.mean([d[c] for c in SHIFTS13], axis=0)
    return U


def boot_index(rng) -> np.ndarray:
    """(B, 60) hierarchical resample indices into the (net, seed) unit order."""
    nn, ns = len(NETS), len(SEEDS)
    nets = rng.integers(0, nn, size=(B_BOOT, nn))
    seeds = rng.integers(0, ns, size=(B_BOOT, nn, ns))
    return (nets[:, :, None] * ns + seeds).reshape(B_BOOT, nn * ns)


def perm_p(d: np.ndarray, rng) -> float:
    if np.all(np.abs(d) < 1e-12):
        return 1.0
    s = rng.choice([-1.0, 1.0], size=(N_PERM, len(d)))
    return float((np.sum(np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12) + 1) / (N_PERM + 1))


def contrast(a: np.ndarray, b: np.ndarray, BI: np.ndarray, rng, n_family: int = 1) -> dict:
    d = a - b
    bm = d[BI].mean(1)
    sd = float(d.std(ddof=1))
    n = len(d)
    z80 = stats.norm.ppf(0.8)
    return {"delta": float(d.mean()), "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "ci95": np.percentile(bm, [2.5, 97.5]).tolist(), "ci90": np.percentile(bm, [5, 95]).tolist(),
            "p_perm": perm_p(d, rng), "sd_d": sd, "n_units": n,
            "per_net": [float(d[i * len(SEEDS):(i + 1) * len(SEEDS)].mean()) for i in range(len(NETS))],
            "mde80": float((stats.norm.ppf(1 - 0.05 / 2) + z80) * sd / np.sqrt(n)),
            "mde80_holm": float((stats.norm.ppf(1 - 0.05 / (2 * n_family)) + z80) * sd / np.sqrt(n))}


def verdict(c: dict) -> str:
    lo, hi = c["ci95"]
    if c.get("p_holm", c["p_perm"]) < 0.05 and (lo > 0 or hi < 0):
        return "improves" if c["delta"] > 0 else "harms"
    l9, h9 = c["ci90"]
    if l9 > -MARGIN and h9 < MARGIN:
        return "equivalent"
    return "n.s."


def family(U, a, b, conds, BI, rng) -> dict:
    out = {}
    for c in conds:
        if c in U.get(a, {}) and c in U.get(b, {}):
            out[c] = contrast(U[a][c], U[b][c], BI, rng, n_family=len(conds))
    if out:
        ps = [out[c]["p_perm"] for c in out]
        ph = multipletests(ps, method="holm")[1]
        for c, p in zip(out, ph):
            out[c]["p_holm"] = float(p)
            out[c]["verdict"] = verdict(out[c])
    return out


def share(U, x, BI) -> dict | None:
    if not all(k in U and "mean13" in U[k] for k in (x, F, O)):
        return None
    num = U[x]["mean13"] - U[F]["mean13"]
    den = U[O]["mean13"] - U[F]["mean13"]
    bs = num[BI].mean(1) / den[BI].mean(1)
    return {"share": float(num.mean() / den.mean()), "ci95": np.percentile(bs, [2.5, 97.5]).tolist(),
            "_boot": bs}


def main():
    rng = np.random.default_rng(20261210)
    df = load_rows()
    U = unit_matrix(df)
    BI = boot_index(rng)
    res = {"n_rows": int(len(df)), "n_dupes_dropped": int(df.attrs["n_dupes_dropped"]),
           "arms_complete": {a: sorted(U[a]) for a in U}}
    # rates
    res["rates"] = {a: {c: float(U[a][c].mean()) for c in U[a]} for a in U}
    # Family A (primary, Holm 2): P1, P2 on mean13
    fa = {"P1_HTM_minus_Frozen_mean13": contrast(U[H]["mean13"], U[F]["mean13"], BI, rng, 2),
          "P2_ReS_minus_HTM_mean13": contrast(U[R]["mean13"], U[H]["mean13"], BI, rng, 2)}
    ph = multipletests([v["p_perm"] for v in fa.values()], method="holm")[1]
    for (k, v), p in zip(fa.items(), ph):
        v["p_holm"] = float(p)
        v["verdict"] = verdict(v)
        v["tost5"] = bool(v["ci90"][0] > -MARGIN and v["ci90"][1] < MARGIN)
    res["family_A"] = fa
    # Family B (primary, Holm 14): ReS-RMA-v2 - Heuristic-TM per condition (+ TOST +-5)
    res["family_B_ReS_minus_HTM"] = family(U, R, H, COND14, BI, rng)
    # P1 per shift (secondary, Holm 13)
    res["P1_per_shift_HTM_minus_Frozen"] = family(U, H, F, SHIFTS13, BI, rng)
    # P3 headroom shares
    sh = {x: share(U, x, BI) for x in (H, R, HP, RN, OP)}
    p3 = {x: {k: v for k, v in s.items() if k != "_boot"} for x, s in sh.items() if s is not None}
    if sh[H] is not None and sh[R] is not None:
        dd = sh[R]["_boot"] - sh[H]["_boot"]
        p3["ReS_minus_HTM_share"] = {"diff": p3[R]["share"] - p3[H]["share"],
                                    "ci95": np.percentile(dd, [2.5, 97.5]).tolist()}
    res["P3_headroom_shares_mean13"] = p3
    # exploratory per-condition shares
    pcs = {}
    for c in SHIFTS13:
        den = U[O][c].mean() - U[F][c].mean()
        pcs[c] = {"oracle_headroom": float(den),
                  **{x: (float((U[x][c].mean() - U[F][c].mean()) / den) if (x in U and c in U[x] and abs(den) > 1e-9)
                         else None) for x in (H, R, HP, RN)}}
    res["exploratory_per_condition_shares"] = pcs
    # secondary: pathway decomposition (each Holm 14) + mean13
    dec = {}
    pairs = [(HP, F), (H, HP), (RN, F), (R, RN), (R, HP), (OP, F), (O, OP), (H, F), (R, F), (O, F)]
    for a, b in pairs:
        if a in U and b in U:
            k = f"{a} - {b}"
            dec[k] = family(U, a, b, COND14, BI, rng)
            if "mean13" in U[a] and "mean13" in U[b]:
                m = contrast(U[a]["mean13"], U[b]["mean13"], BI, rng)
                m["verdict"] = verdict(m)
                dec[k]["mean13"] = m
    res["decomposition"] = dec
    # nominal safety
    res["nominal_TOST5_vs_Frozen"] = {}
    for x in (H, HP, RN, OP, R, O):
        if x in U and "none" in U[x]:
            c = contrast(U[x]["none"], U[F]["none"], BI, rng)
            c["tost5"] = bool(c["ci90"][0] > -MARGIN and c["ci90"][1] < MARGIN)
            res["nominal_TOST5_vs_Frozen"][x] = c
    # diagnostics from X3 rows
    diag = {}
    for (arm, cond), s in df[df.arm.isin([H, HP, RN, OP])].groupby(["arm", "cond"]):
        diag.setdefault(arm, {})[cond] = {k: float(pd.to_numeric(s[k]).mean())
                                         for k in ("pA_frac", "pB_frac", "e0_mean", "e1_mean", "e2_mean", "e_mae",
                                                   "mean_z_norm")}
    res["diagnostics"] = diag
    # e_mae comparison (estimator accuracy, D42 column) per cond
    res["e_mae"] = {a: {c: float(pd.to_numeric(df[(df.arm == a) & (df.cond == c)].e_mae).mean()) for c in SHIFTS13}
                    for a in (R, H) if a in U}
    (RES / "results.json").write_text(json.dumps(res, indent=1))
    # units CSV
    rows = []
    for a in U:
        for c in U[a]:
            if c == "mean13":
                continue
            for i, (n, s) in enumerate([(n, s) for n in NETS for s in SEEDS]):
                rows.append({"arm": a, "cond": c, "net": n, "seed": s, "unit_success_pts": U[a][c][i]})
    pd.DataFrame(rows).to_csv(RES / "units.csv", index=False)
    write_md(res, U)
    figures(res, U)
    print((RES / "results.md").read_text())


def fmt(c, tost=False):
    s = f"{c['delta']:+.1f} [{c['ci95'][0]:+.1f}, {c['ci95'][1]:+.1f}]"
    if "p_holm" in c:
        s += f" p_holm {c['p_holm']:.3g}"
    if "verdict" in c:
        s += f" **{c['verdict']}**"
    return s


def write_md(res, U):
    L = ["# X3 results (auto-generated by scripts/x3_analysis.py)", ""]
    L.append(f"rows {res['n_rows']}, duplicates dropped {res['n_dupes_dropped']}")
    arms = [a for a in (F, H, HP, RN, R, OP, O) if a in U]
    L.append("\n## Success % (60 units x 4 eps = 240 eps per cell)\n")
    L.append("| condition | " + " | ".join(arms) + " |")
    L.append("|---|" + "---:|" * len(arms))
    for c in COND14 + ["mean13"]:
        L.append(f"| {c} | " + " | ".join(f"{U[a][c].mean():.1f}" if c in U[a] else "" for a in arms) + " |")
    L.append("\n## Family A (primary, Holm 2)\n")
    for k, v in res["family_A"].items():
        L.append(f"* {k}: {fmt(v)}; 90% CI [{v['ci90'][0]:+.1f}, {v['ci90'][1]:+.1f}], TOST+-5 {v['tost5']}; "
                 f"per net {', '.join(f'{x:+.1f}' for x in v['per_net'])}; MDE80 {v['mde80']:.1f}")
    L.append("\n## Family B (primary, Holm 14): ReS-RMA-v2 - Heuristic-TM\n")
    L.append("| cond | delta [95% CI] | 90% CI | p_holm | verdict | MDE80 (Holm) |")
    L.append("|---|---|---|---|---|---|")
    for c, v in res["family_B_ReS_minus_HTM"].items():
        L.append(f"| {c} | {v['delta']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}] | "
                 f"[{v['ci90'][0]:+.1f}, {v['ci90'][1]:+.1f}] | {v['p_holm']:.3g} | {v['verdict']} | {v['mde80_holm']:.1f} |")
    L.append("\n## P1 per shift: Heuristic-TM - Frozen (Holm 13)\n")
    for c, v in res["P1_per_shift_HTM_minus_Frozen"].items():
        L.append(f"* {c}: {fmt(v)}")
    L.append("\n## P3 headroom shares (mean of 13 shifts; share of Oracle-TM - Frozen)\n")
    for k, v in res["P3_headroom_shares_mean13"].items():
        if "share" in v:
            L.append(f"* {k}: {100 * v['share']:.1f} % [{100 * v['ci95'][0]:.1f}, {100 * v['ci95'][1]:.1f}]")
        else:
            L.append(f"* {k}: {100 * v['diff']:+.1f} pts of share [{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}]")
    L.append("\n## Decomposition (each Holm 14; mean13 separately)\n")
    for k, fam in res["decomposition"].items():
        m = fam.get("mean13")
        L.append(f"### {k}" + (f": mean13 {fmt(m)}" if m else ""))
        L.append(", ".join(f"{c} {v['delta']:+.1f} ({v['verdict']})" for c, v in fam.items() if c != "mean13"))
    L.append("\n## Nominal safety (none, TOST +-5 vs Frozen)\n")
    for k, v in res["nominal_TOST5_vs_Frozen"].items():
        L.append(f"* {k}: {v['delta']:+.1f}, 90% CI [{v['ci90'][0]:+.1f}, {v['ci90'][1]:+.1f}] -> "
                 f"{'equivalent' if v['tost5'] else 'not shown equivalent'}")
    (RES / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")


COLORS = {F: "#666666", H: "#f47230", HP: "#f2a600", RN: "#00b894", R: "#257de0", OP: "#ee7fac", O: "#6a4ce2"}


def figures(res, U):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = OUT / "figures"
    fd.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    # forest: deltas vs Frozen per condition for H-TM, ReS-RMA-v2, Oracle-TM (+ mean13)
    conds = COND14 + ["mean13"]
    arms = [a for a in (H, HP, RN, R, O) if a in U]
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    off = np.linspace(-0.3, 0.3, len(arms))
    BI = boot_index(np.random.default_rng(7))
    for j, a in enumerate(arms):
        for i, c in enumerate(conds):
            if c not in U[a]:
                continue
            d = U[a][c] - U[F][c]
            bm = d[BI].mean(1)
            lo, hi = np.percentile(bm, [2.5, 97.5])
            y = i + off[j]
            ax.plot([lo, hi], [y, y], color=COLORS[a], lw=1.6, solid_capstyle="round")
            ax.plot(d.mean(), y, "o", ms=4.5, color=COLORS[a], mec="white", mew=0.8,
                    label=a if i == 0 else None)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels([c if c != "mean13" else "MEAN 13 shifts" for c in conds])
    ax.invert_yaxis()
    ax.set_xlabel("success - Frozen (pts), 95 % hierarchical bootstrap CI")
    ax.set_title("X3: change in success vs Frozen, per condition (60 units each)", fontsize=10)
    ax.grid(axis="x", color="#eeeeee")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fd / "fig_forest.png", dpi=150)
    plt.close(fig)
    # P2 forest: ReS - HTM per condition with TOST band
    fb = res["family_B_ReS_minus_HTM"]
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.axvspan(-MARGIN, MARGIN, color="#eeeeee", label="TOST margin +-5")
    for i, c in enumerate(fb):
        v = fb[c]
        ax.plot(v["ci95"], [i, i], color=COLORS[R], lw=1.6)
        ax.plot(v["ci90"], [i, i], color=COLORS[R], lw=3.2, alpha=0.5)
        ax.plot(v["delta"], i, "o", color=COLORS[R], ms=5, mec="white")
        ax.text(max(v["ci95"][1], MARGIN) + 0.8, i, v["verdict"], va="center", fontsize=7.5, color="#444444")
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_yticks(range(len(fb)))
    ax.set_yticklabels(list(fb))
    ax.invert_yaxis()
    ax.set_xlabel("ReS-RMA-v2 - Heuristic-TM (pts); thin 95 %, thick 90 % CI")
    ax.set_title("P2: does the spiking estimator beat the heuristic? (Holm 14)", fontsize=10)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fd / "fig_p2_res_vs_heuristic.png", dpi=150)
    plt.close(fig)
    # headroom shares
    p3 = res["P3_headroom_shares_mean13"]
    ks = [k for k in (H, HP, RN, R, OP) if k in p3]
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    for i, k in enumerate(ks):
        v = p3[k]
        ax.barh(i, 100 * v["share"], color=COLORS[k], height=0.55)
        ax.plot([100 * v["ci95"][0], 100 * v["ci95"][1]], [i, i], color="#191919", lw=1.2)
        ax.text(100 * v["ci95"][1] + 2, i, f"{100 * v['share']:.0f} %", va="center", fontsize=8)
    ax.axvline(100, color="#999999", lw=0.8, ls="--")
    ax.set_yticks(range(len(ks)))
    ax.set_yticklabels(ks)
    ax.invert_yaxis()
    ax.set_xlabel("share of Oracle-TM headroom, mean of 13 shifts (%), 95 % CI")
    ax.set_title("Headroom captured (Oracle-TM is a reference, not a ceiling)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fd / "fig_headroom.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
