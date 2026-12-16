"""I8 figures (from analysis/main.json or interim.json + results/eval/track/*.npz).

  python scripts/i8_figures.py [--interim]
fig_i8_moving.png   moving-collision % per arm, one panel per condition, seed-bootstrap 95 % CI
fig_i8_rho.png      rho = share of the privileged reduction recovered (H1 bar at 0.5), MPC-obs / MPC-PA / MPC-vis /
                    MPC-pos / loom
fig_i8_tracker.png  tracker vs truth: median velocity error (confirmed tracks) and recall by distance, MPC-obs vs
                    MPC-PA, per condition
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "I8_observable_velocity_mpc"
sys.path.insert(0, str(ROOT / "scripts"))
from i8_analysis import CONDS, F, LOOM, MP, MT, MX, OBS, PA, REF, VIS, load, out5  # noqa: E402

# fixed categorical order (dataviz reference palette, light), colour follows the arm
COL = {F: "#257de0", OBS: "#f47230", PA: "#00b894", MP: "#f2a600", LOOM: "#ee7fac", "ref": "#008a17",
       VIS: "#6a4ce2", MX: "#008a17", MT: "#008a17"}
CN = {"none": "no shift", "fast_movers": "fast movers ×5", "pursuer": "pursuer 0.45 m/s", "crowd": "crowd +9"}
SHORT = {F: "Frozen\nSNN v2", LOOM: "Frozen\n+loom", MP: "MPC\npos-only", OBS: "MPC\nobservable", PA: "MPC\nperf.-assoc.",
         VIS: "MPC\nvis-oracle", MX: "MPC\nprivileged", MT: "MPC\npriv. (T1)"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TXT2)
    ax.tick_params(colors=TXT2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def seed_moving(rows, arm, cond, seeds):
    per = {s: [] for s in seeds}
    for r in rows:
        if r["controller"] == arm and r["cond"] == cond and int(r["seed"]) in per:
            per[int(r["seed"])].append(out5(r) == "moving")
    if not all(per[s] for s in seeds):
        return None
    return np.array([100 * np.mean(per[s]) for s in seeds])


def main():
    interim = "--interim" in sys.argv
    res = json.loads((OUT / "analysis" / ("interim.json" if interim else "main.json")).read_text())
    seeds = res["seeds"]
    rows = load(res["exp"])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(seeds), size=(10_000, len(seeds)))
    tag = " (INTERIM, %d seeds)" % len(seeds) if interim else " (%d seeds)" % len(seeds)
    (OUT / "figures").mkdir(exist_ok=True)

    # 1. moving-collision % per arm
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
    for ax, c in zip(axs, CONDS):
        arms = [F, LOOM, MP, OBS, PA, VIS, REF[c]] + ([MX] if c == "pursuer" else [])
        xs, k = [], 0
        for a in arms:
            m = seed_moving(rows, a, c, seeds)
            if m is None:
                continue
            mb = m[idx].mean(1)
            lo, hi = np.percentile(mb, [2.5, 97.5])
            col = COL["ref"] if a in (MX, MT) else COL[a]
            ax.bar(k, m.mean(), width=0.72, color=col, edgecolor="white", linewidth=2)
            ax.errorbar(k, m.mean(), yerr=[[m.mean() - lo], [hi - m.mean()]], color=TXT, lw=1, capsize=3)
            ax.text(k, hi + 1.0, f"{m.mean():.1f}", ha="center", va="bottom", fontsize=7.5, color=TXT)
            xs.append((k, SHORT[a] + ("\n(pursuit law)" if a == MX and c == "pursuer" else "")))
            k += 1
        ax.set_xticks([x for x, _ in xs]); ax.set_xticklabels([s for _, s in xs], fontsize=7)
        ax.set_title(CN[c], fontsize=10, color=TXT)
        style(ax)
    axs[0].set_ylabel("episodes ending in a moving collision (%)", color=TXT, fontsize=9)
    fig.suptitle("I8: moving collisions per arm, seed-bootstrap 95 % CI" + tag, fontsize=11, color=TXT)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / ("fig_i8_moving%s.png" % ("_interim" if interim else "")), dpi=140)
    plt.close(fig)

    # 2. rho
    fig, ax = plt.subplots(figsize=(10, 4.2))
    keys = [("H1_obs", OBS, "MPC observable (H1)"), ("S1_pa", PA, "MPC perfect-association"),
            ("X_vis", VIS, "MPC vis-oracle"), ("X_pos", MP, "MPC pos-only"), ("X_loom", LOOM, "Frozen + loom")]
    w = 0.16
    for j, (key, a, nm) in enumerate(keys):
        for i, c in enumerate(CONDS):
            d = res["conds"][c].get(key)
            if d is None:
                continue
            x = i + (j - 2) * w
            ax.bar(x, d["rho"], width=w * 0.9, color=COL[a], edgecolor="white", linewidth=1.5,
                   label=nm if i == 0 else None)
            ax.errorbar(x, d["rho"], yerr=[[d["rho"] - d["ci"][0]], [d["ci"][1] - d["rho"]]], color=TXT, lw=0.9,
                        capsize=2)
    ax.axhline(0.5, color=TXT, ls="--", lw=1)
    ax.text(3.45, 0.52, "H1 bar 0.5", fontsize=8, color=TXT, ha="right")
    ax.axhline(1.0, color=TXT2, ls=":", lw=1)
    ax.axhline(0.0, color=TXT2, lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels([CN[c] for c in CONDS], fontsize=9)
    ax.set_ylabel("ρ = R(arm) / R(privileged)", color=TXT, fontsize=9)
    ax.set_title("Share of the privileged MPC's moving-collision reduction recovered, 95 % CI" + tag, fontsize=10,
                 color=TXT)
    ax.legend(fontsize=8, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / ("fig_i8_rho%s.png" % ("_interim" if interim else "")), dpi=140)
    plt.close(fig)

    # 3. tracker vs truth
    td = OUT / "results" / res["exp"] / "track"
    bins = np.array([0, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.5), sharex=True)
    for i, c in enumerate(CONDS):
        for a in (OBS, PA):
            recs = [np.load(p)["rec"] for p in td.glob(f"{a}_{c}_s*.npz")
                    if int(p.stem.split("_s")[-1]) in seeds]
            if not recs:
                continue
            R = np.concatenate(recs)
            d, conf, ve, nr = R[:, 2], R[:, 4], R[:, 6], R[:, 3]
            mids, med, q25, q75, rec = [], [], [], [], []
            for lo, hi in zip(bins[:-1], bins[1:]):
                m = (d >= lo) & (d < hi)
                mc = m & (conf == 1) & np.isfinite(ve)
                mids.append((lo + hi) / 2)
                med.append(np.median(ve[mc]) if mc.any() else np.nan)
                q25.append(np.percentile(ve[mc], 25) if mc.any() else np.nan)
                q75.append(np.percentile(ve[mc], 75) if mc.any() else np.nan)
                rec.append(100 * np.mean(conf[m] == 1) if m.any() else np.nan)
            nm = "observable (scan tracker)" if a == OBS else "perfect association"
            axs[0, i].plot(mids, med, "-o", color=COL[a], lw=2, ms=5, label=nm)
            axs[0, i].fill_between(mids, q25, q75, color=COL[a], alpha=0.15, lw=0)
            axs[1, i].plot(mids, rec, "-o", color=COL[a], lw=2, ms=5, label=nm)
        axs[0, i].set_title(CN[c], fontsize=10, color=TXT)
        axs[1, i].set_xlabel("true distance robot–mover centre (m)", fontsize=8, color=TXT)
        axs[1, i].set_ylim(0, 102)
        style(axs[0, i]); style(axs[1, i])
    axs[0, 0].set_ylabel("|v_est − v_true| (m/s), confirmed\nmedian, IQR band", fontsize=8.5, color=TXT)
    axs[1, 0].set_ylabel("movers with a confirmed\nmatched track (%)", fontsize=8.5, color=TXT)
    axs[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("I8: tracker estimate vs simulator truth (every decision, movers within 4 m)" + tag, fontsize=11,
                 color=TXT)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / ("fig_i8_tracker%s.png" % ("_interim" if interim else "")), dpi=140)
    plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
