"""M12g figures (descriptive):
  fig_m12g_agree_vs_ttc.png  confirmation-half agreement with T1's stored label vs mover TTC bin: T1 re-plan, Frozen,
                             and the 4 data/label cells per input (seed means)
  fig_m12g_cells.png         confirmation-half Delta vs Frozen at ttc < 2 s per cell and seed, with the +10-pt target
Colours: dataviz default categorical order: Frozen blue, D1 orange, D2-L0 aqua, D2-La yellow, D2-Lb magenta; T1 grey.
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
from m12f_figures import BINS, LAB, binned  # noqa: E402

OUT = ROOT / "archive/M12g_label_consistency"
CELLS = ["D1", "D2-L0", "D2-La", "D2-Lb"]
COL = {"frozen": "#257de0", "D1": "#f47230", "D2-L0": "#00b894", "D2-La": "#f2a600", "D2-Lb": "#ee7fac", "t1": "#666666"}
NAME = {"D1": "D1: teacher data only", "D2-L0": "D2: + DAgger, original labels", "D2-La": "D2: + DAgger, consistent (a)",
        "D2-Lb": "D2: + DAgger, averaged (b)"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})


def seedmean(paths, v):
    return np.mean([binned(O.predict(p), v)[0] for p in paths], 0)


def main():
    v = O.load_val()
    x = np.arange(len(LAB))
    _, n = binned(v["a_teacher"], v)
    rt, _ = binned(v["a_retest"].astype(np.int64), v)
    fz = seedmean([f"assets/snn_v2/snn_v2_seed{s}.pt" for s in (0, 1, 2)], v)
    res = {"bins": LAB, "n_conf": n, "t1_retest": rt.tolist(), "frozen": fz.tolist()}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for j, inp in enumerate(("sd", "trace")):
        a = ax[j]
        a.axvspan(-0.5, 3.5, color="#f2f2f2", zorder=0)
        a.plot(x, rt, color=COL["t1"], lw=1.5, ls="--", label="T1 re-plan (label-noise ceiling)")
        a.plot(x, fz, color=COL["frozen"], lw=2.2, marker="o", ms=5, label="Frozen SNN v2")
        for c in CELLS:
            y = seedmean([f"assets/m12g/{inp}_{c}_seed{s}.pt" for s in (0, 1, 2)], v)
            res[f"{inp}_{c}"] = y.tolist()
            a.plot(x, y, color=COL[c], lw=1.8, marker="o", ms=4, label=NAME[c])
        a.set_xticks(x, [f"{l}\nn={k}" for l, k in zip(LAB, n)])
        a.set_xlabel("mover time to collision (s); confirmation half")
        a.set_title(f"input: {'SNN v2 (sd events)' if inp == 'sd' else 'sd events + slow trace'}")
    ax[0].set_ylabel("agreement with T1's stored label")
    ax[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.suptitle("M12g: agreement vs time to collision (shaded = < 2 s); seed means; early-stopped nets", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "figures/fig_m12g_agree_vs_ttc.png", dpi=150)
    plt.close(fig)
    (OUT / "analysis/agree_vs_ttc.json").write_text(json.dumps(res, indent=1))
    ch = json.loads((OUT / "choice.json").read_text())
    fig, a = plt.subplots(figsize=(8, 3.8))
    for k, r in enumerate(ch["table"]):
        d = 100 * np.array(r["conf_d_ttc2"])
        a.bar(k, d.mean(), color=COL[r["cell"][1]], width=0.75, alpha=1.0 if r["admissible"] else 0.4)
        a.plot([k] * 3, d, "o", color="#191919", ms=3.5)
    a.axhline(0, color="#666666", lw=1)
    a.axhline(10, color="#666666", lw=0.8, ls="--")
    a.text(len(ch["table"]) - 0.5, 10.3, "pre-registered target +10 pts", ha="right", fontsize=7.5)
    a.set_xticks(range(len(ch["table"])), [f"{r['cell'][0]}\n{r['cell'][1]}" for r in ch["table"]], fontsize=7.5)
    a.set_ylabel("confirmation-half ttc<2 s agreement\nminus Frozen (pts); dots = seeds")
    a.set_title("M12g cells (faded = inadmissible on the selection half)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "figures/fig_m12g_cells.png", dpi=150)
    plt.close(fig)
    print(json.dumps(res)[:800])


if __name__ == "__main__":
    main()
