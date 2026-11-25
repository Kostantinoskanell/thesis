"""M14: plot the mechanism signal of each new arm over the smoke episode.

Reads archive/M14_new_arms/smoke_trace.npz (scripts/smoke_new_arms.py) and writes
archive/M14_new_arms/arms_mechanism.png and arms_mechanism.gif (85 dpi).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "archive" / "M14_new_arms"
z = np.load(D / "smoke_trace.npz")
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"      # categorical slots 1-3 (validated set)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

shift = int(z["ThreshAdapt_SNN__shift_at"])


def tot(prefix):
    ks = [k for k in z.files if k.startswith(prefix + "__dW_L")]
    return np.sqrt(sum(z[k] ** 2 for k in ks))


panels = [
    ("ThreshAdapt SNN: mean |threshold shift|", "|dth| (v_th units)",
     [("hidden L0", z["ThreshAdapt_SNN__dth_absmean_L0"], C1),
      ("hidden L1", z["ThreshAdapt_SNN__dth_absmean_L1"], C2)]),
    ("e-prop readout SNN: readout ||W - W0||", "Frobenius norm",
     [("readout L2", z["eprop_readout_SNN__dW_L2"], C1)]),
    ("Meta SNN: ||W - W0|| (L0 + L2)", "Frobenius norm",
     [("true modulator", tot("Meta_SNN_ref"), C1),
      ("shuffled (shufmod)", tot("Meta_SNN_shufmod"), C2)]),
    ("Decisions differing from Frozen SNN", "cumulative count",
     [("ThreshAdapt", np.cumsum(z["ThreshAdapt_SNN__diff_vs_frozen"]), C1),
      ("e-prop readout (0 = same actions)", np.cumsum(z["eprop_readout_SNN__diff_vs_frozen"]), C2),
      ("Meta eta0 / shufmod (0)", np.cumsum(z["Meta_SNN_eta0__diff_vs_frozen"]
                                        + z["Meta_SNN_shufmod__diff_vs_frozen"]), C3)]),
]

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.2), dpi=85)
lines = []
for ax, (title, ylab, series) in zip(axes.flat, panels):
    n = max(len(s[1]) for s in series)
    ymax = max(float(np.max(s[1])) for s in series)
    ax.set_xlim(0, n)
    ax.set_ylim(0, ymax * 1.15 if ymax > 0 else 1)
    ax.axvline(shift, color=INK2, lw=1, ls="--")
    ax.text(shift + 2, ax.get_ylim()[1] * 0.03, "LiDAR dropout onset", color=INK2, fontsize=7)
    ax.set_title(title, fontsize=9, loc="left", color=INK)
    ax.set_ylabel(ylab)
    ax.grid(axis="y", color=GRID, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for lab, y, c in series:
        (ln,) = ax.plot([], [], color=c, lw=2, label=lab)
        lines.append((ln, y))
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=7,
                  loc="upper left" if title.startswith("Decisions") else "center left")
for ax in axes[1]:
    ax.set_xlabel("decision (25 Hz)")
axes[0, 1].annotate("time-limit step: TD treats\ntruncation as terminal", xy=(199, 0.0083),
                    xytext=(120, 0.0062), fontsize=7, color=INK2,
                    arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
fig.suptitle("M14 smoke episode (net 0, sensor dropout 0.20): new arms' mechanism signals",
             fontsize=10, x=0.01, ha="left")
fig.tight_layout()


def draw(k):
    for ln, y in lines:
        m = min(k, len(y))
        ln.set_data(np.arange(m), y[:m])
    return [ln for ln, _ in lines]


draw(10 ** 6)
fig.savefig(D / "arms_mechanism.png", dpi=110)
n = max(len(y) for _, y in lines)
frames = list(range(10, n + 1, 10)) + [n] * 5
FuncAnimation(fig, draw, frames=frames, blit=False).save(
    D / "arms_mechanism.gif", writer=PillowWriter(fps=6), dpi=85)
print({p.name: p.stat().st_size // 1024 for p in (D / "arms_mechanism.png", D / "arms_mechanism.gif")}, "KB")
