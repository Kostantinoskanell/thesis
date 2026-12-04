"""M12f figures (descriptive; the numbers that decide come from analysis/offline + choice.json):
  fig_m12f_agree_vs_ttc.png  agreement with T1 vs constant-velocity mover TTC bin (confirmation half), for Frozen SNN v2,
                             T1's own re-plan (label-noise ceiling), and per input the 8 stage-A recipes (thin) + the
                             stage-B net (thick); seed means.
  fig_m12f_grid.png          selection-half ttc<2 s agreement of every stage-A / B cell (3 seeds) vs Frozen.
Colours: validated default categorical order (dataviz skill): Frozen blue, trace orange, sd aqua, T1 yellow.
  python scripts/m12f_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m12f_offline as O  # noqa: E402

OUT = ROOT / "archive/M12f_imitation_fidelity"
C = {"frozen": "#257de0", "trace": "#f47230", "sd": "#00b894", "t1": "#f2a600"}
RECIPES = [f"S{s}_W{w}_L{l}" for s in ("short", "long") for w in (1, 4) for l in ("soft", "sharp")]
BINS = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, np.inf]
LAB = ["<0.5", "0.5-1", "1-1.5", "1.5-2", "2-3", "3-5", "5-10", "none"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})


def binned(pred, v, half="conf"):
    m0 = v["half"] == half
    ag = pred == v["a_teacher"]
    out, n = [], []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = m0 & (v["ttc"] >= lo) & (v["ttc"] < hi) if np.isfinite(hi) else m0 & ~np.isfinite(v["ttc"])
        out.append(ag[m].mean()); n.append(int(m.sum()))
    return np.array(out), n


def seedmean(paths, v):
    return np.mean([binned(O.predict(p), v)[0] for p in paths], 0)


def main():
    v = O.load_val()
    ch = json.loads((OUT / "choiceA.json").read_text())
    r_star = ch["r_star"]
    x = np.arange(len(LAB))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    _, n = binned(v["a_teacher"], v)
    rt, _ = binned(v["a_retest"].astype(np.int64), v)
    fz = seedmean([f"assets/snn_v2/snn_v2_seed{s}.pt" for s in (0, 1, 2)], v)
    res = {"bins": LAB, "n_conf": n, "t1_retest": rt.tolist(), "frozen": fz.tolist()}
    for j, inp in enumerate(("sd", "trace")):
        a = ax[j]
        a.plot(x, rt, color=C["t1"], lw=2, marker="o", ms=5, label="T1 re-plan (label-noise ceiling)")
        a.plot(x, fz, color=C["frozen"], lw=2, marker="o", ms=5, label="Frozen SNN v2")
        for r in RECIPES:
            y = seedmean([f"assets/m12f/A/{inp}_{r}_seed{s}.pt" for s in (0, 1, 2)], v)
            res[f"{inp}_{r}"] = y.tolist()
            a.plot(x, y, color=C[inp], lw=0.8, alpha=0.55, label="stage-A recipes (8)" if r == RECIPES[0] else None)
        bp = [ROOT / f"assets/m12f/B/{inp}_{r_star}_B_seed{s}.pt" for s in (0, 1, 2)]
        if all(p.exists() for p in bp):
            y = seedmean([str(p.relative_to(ROOT)) for p in bp], v)
            res[f"{inp}_{r_star}_B"] = y.tolist()
            a.plot(x, y, color=C[inp], lw=2.2, marker="s", ms=5, label=f"stage B ({r_star})")
        r0 = seedmean([f"assets/m12p/{'ctrl' if inp == 'sd' else 'motion'}_r0_seed{s}.pt" for s in (0, 1, 2)], v)
        res[f"m12p_{inp}_r0"] = r0.tolist()
        a.plot(x, r0, color="#666666", lw=1.5, ls="--", label="M12p r0 net (1 epoch, early-stopped; exploratory)")
        a.set_xticks(x, [f"{l}\nn={c}" for l, c in zip(LAB, n)])
        a.set_xlabel("mover time to collision (s), constant velocity; confirmation half")
        a.set_title(f"input: {'SNN v2 (sd events)' if inp == 'sd' else 'sd events + slow trace'}")
        a.axvspan(-0.5, 3.5, color="#f2f2f2", zorder=0)
        a.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax[0].set_ylabel("agreement with T1's label")
    fig.suptitle("M12f: agreement with T1 vs time to collision (shaded = the < 2 s subset); seed means", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "figures/fig_m12f_agree_vs_ttc.png", dpi=150)
    plt.close(fig)
    (OUT / "analysis/agree_vs_ttc.json").write_text(json.dumps(res, indent=1))
    # grid figure
    final = json.loads((OUT / "choice.json").read_text()) if (OUT / "choice.json").exists() else None
    rows = (final or ch)["table"]
    fzm = (final or ch)["frozen_sel"]["sel|ttc2"][0]
    fig, a = plt.subplots(figsize=(9, 4))
    labels = [f"{r['cell'][0]} {r['cell'][1]} {r['cell'][2]}" for r in rows]
    for i, r in enumerate(rows):
        a.bar(i, 100 * (r["M_sel"] - fzm), color=C[r["cell"][0]], width=0.8,
              alpha=1.0 if r["admissible"] else 0.35)
    a.axhline(0, color="#666666", lw=1)
    a.axhline(5, color="#666666", lw=0.8, ls="--")
    a.text(len(rows) - 0.5, 5.2, "offline margin +5 pts (tested on the confirmation half)", ha="right", fontsize=7.5)
    a.set_xticks(range(len(rows)), labels, rotation=70, ha="right", fontsize=7)
    a.set_ylabel("selection-half ttc<2 s agreement\nminus Frozen (pts), seed mean")
    a.set_title("M12f grid (faded = inadmissible: overall agreement < Frozen - 1 pt); aqua = sd input, orange = trace")
    fig.tight_layout()
    fig.savefig(OUT / "figures/fig_m12f_grid.png", dpi=150)
    plt.close(fig)
    print(json.dumps(res, indent=1)[:2000])


if __name__ == "__main__":
    main()
