"""L-A figures: walking GIFs (MuJoCo kinematic replay of the Isaac closed-loop trajectories,
same renderer as L8) and the energy-vs-gait chart.

  python scripts/la_figures.py walk  <name_a> <name_b> ...   # tiles, one GIF per dumped command
  python scripts/la_figures.py chart                          # fig_energy_cot.png from energy_*.json
Trajectories: data/la_traj/la_<name>_ep<k>.npz (la_walktest.py --dump-episodes).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "archive" / "LA_cpg_residual"
TRAJ = ROOT / "data" / "la_traj"

import numpy as np

# env index -> command in the 17-env list of wsl_la_walk_final.sh (0-4 fwd 0.5, 5-7 fwd 1.0, 8-10 diag,
# 11-13 arc, 14-16 back)
CMD_LABEL = {0: "fwd 0.5", 11: "arc 0.5+yaw 0.6", 14: "back -0.4"}


def walk(names, labels, eps=(0, 14), steps=(300, 412), stride=4):
    from l8_figures import render_tiles
    for k in eps:
        specs = [(f"{lab} | {CMD_LABEL.get(k, k)}", TRAJ / f"la_{n}_ep{k}.npz") for n, lab in zip(names, labels)]
        gif = OUT / f"walk_{CMD_LABEL[k].split()[0]}_{k}.gif"
        render_tiles(specs, gif, gif.with_suffix(".png"), steps=steps, stride=stride, w=180, h=135)
        print(gif, f"{gif.stat().st_size/1024:.0f} KB")


def chart(json_path):
    """Compute energy (x, log) vs forward-0.5 CoT and vs falls on the 17-episode command set."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = json.loads(Path(json_path).read_text())
    INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    col = {"mlp": "#52514e", "l8": "#2a78d6", "direct": "#8e5bd6", "cpg_snn": "#eb6834", "cpg_mlp": "#1baf7a"}
    def grp(r):
        if r["kind"] == "mlp":
            return "mlp"
        if r["name"].startswith("l8_"):
            return "l8"
        if r["name"].startswith("direct_"):
            return "direct"
        return "cpg_snn" if "synops" in r else "cpg_mlp"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=90)
    for ax, key, lab in ((axes[0], "cot_fwd05", "mechanical CoT at fwd 0.5 (mean of surviving replicates)"),
                         (axes[1], "falls", "falls on the command set (of 17 episodes)")):
        for r in rows:
            if r["kind"] == "cpgonly" or r.get(key) is None or (isinstance(r[key], float) and np.isnan(r[key])):
                continue
            g = grp(r)
            ok = r["cmds_passed"] == r["n_cmds"]
            ax.scatter(r["e_int8_regs_nj"], r[key], s=46, color=col[g] if ok else "white",
                       edgecolor=col[g], linewidth=1.6, zorder=3)
            short = r["name"].replace("snncpg_fb_", "cpg ").replace("direct_", "dir ").replace("_carry", "c")
            ax.annotate(short, (r["e_int8_regs_nj"], r[key]), fontsize=6, color=MUTED,
                        xytext=(3, 3), textcoords="offset points")
        ax.axvline(127.4, color=INK, lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("compute energy per control step (nJ, log): int8, SRAM weights, state in registers",
                      fontsize=8, color=MUTED)
        ax.set_title(lab, fontsize=9, loc="left", color=INK)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.tick_params(labelsize=8, colors=MUTED)
    axes[0].axhline(0.18, color="#c0392b", lw=1, ls=":")
    axes[0].text(700, 0.181, "HL bound CoT 0.18", fontsize=7, color="#c0392b", ha="right", va="bottom")
    axes[0].text(129, axes[0].get_ylim()[1], "int8 MLP 127 nJ", fontsize=7, color=INK, va="top")
    axes[1].set_ylim(-0.5, 17.5)
    handles = [plt.Line2D([], [], color=c, marker="o", lw=0, label=l) for l, c in
               (("MLP teacher", col["mlp"]), ("CPG + MLP residual", col["cpg_mlp"]),
                ("CPG + spiking residual", col["cpg_snn"]), ("no CPG, same data (L8 recipe)", col["direct"]),
                ("L8 walkers", col["l8"]))]
    handles.append(plt.Line2D([], [], color=MUTED, marker="o", markerfacecolor="white", lw=0,
                              label="hollow = fails >= 1 command"))
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=8)
    fig.suptitle("L-A: compute energy vs gait cost and robustness (batched 5-command test, 17 episodes per policy)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(OUT / "fig_energy_cot.png")
    print("wrote", OUT / "fig_energy_cot.png")


if __name__ == "__main__":
    if sys.argv[1] == "walk":
        names = sys.argv[2::2]; labels = sys.argv[3::2]
        walk(names, labels)
    else:
        chart(sys.argv[2] if len(sys.argv) > 2 else OUT / "energy_walk_final.json")
