"""M11 summary figure: final validation accuracy of the 12 leave-one-family-out
domain-randomised ALIF navigators (4 held-out families x 3 seeds), parsed from the
training logs. Writes archive/M11_dr_alif/fig_m11_val_acc.png and m11_val_acc.gif."""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "M11_dr_alif"
FAMS = ["dropout", "sensor_bias", "sensor_range", "goal_drift"]
SEEDS = [0, 1, 2]
BASE_M3 = 0.63  # M3 ALIF val_acc on the clean (un-augmented) validation split


def curve(fam, seed):
    txt = (OUT / f"train_ho-{fam}_seed{seed}.log").read_text()
    return [(int(e), float(a)) for e, a in re.findall(r"epoch\s+(\d+):.*?val_acc ([\d.]+)", txt)]


curves = {(f, s): curve(f, s) for f in FAMS for s in SEEDS}
colors = dict(zip(FAMS, ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]))

fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=85)


def draw(k):
    ax.clear()
    for i, (f, s) in enumerate(curves):
        if i > k:
            break
        xs, ys = zip(*curves[(f, s)])
        ax.plot(xs, ys, "-o", ms=3, color=colors[f], alpha=0.85,
                label=f"held out: {f}" if s == 0 else None)
    ax.axhline(BASE_M3, ls="--", color="grey", lw=1)
    ax.text(0.1, BASE_M3 + 0.003, "M3 ALIF (clean val)", color="grey", fontsize=8)
    ax.set_xlim(-0.3, 8.5)
    ax.set_ylim(0.5, 0.66)
    ax.set_xlabel("epoch (3x-augmented data)")
    ax.set_ylabel("val accuracy (augmented split)")
    ax.set_title("M11: domain-randomised ALIF navigators, leave-one-family-out (3 seeds each)", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")


draw(len(curves) - 1)
fig.tight_layout()
fig.savefig(OUT / "fig_m11_val_acc.png")
anim = FuncAnimation(fig, draw, frames=list(range(len(curves))) + [len(curves) - 1] * 4)
anim.save(OUT / "m11_val_acc.gif", writer=PillowWriter(fps=3))
for (f, s), c in curves.items():
    print(f, s, c[-1][1])
