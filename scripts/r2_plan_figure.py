"""R2 plan-change map: the thesis pipeline as boxes; each frame highlights one box and
lists the 2025-2026 papers / plan changes attached to it.
Writes archive/R2_literature_2026-11-25/plan_changes.gif and plan_changes.png."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "R2_literature_2026-11-25"
OUT.mkdir(parents=True, exist_ok=True)

BOXES = [  # name, (x, y), notes
    ("Teacher\n(privileged)", (0.10, 0.62), [
        "T1: A* (62%) -> sampling-MPC teacher",
        "exact obstacle futures + Go2 sysid model",
        "soft labels Q(a) for all 4 actions",
        "refs: DRA-MPPI 2025, SICNav, DRL-VO,",
        "      MPC-SafeGIL 2025, A2D, Student-Informed 2025"]),
    ("Student SNN\n(LiDAR navigator)", (0.36, 0.62), [
        "T2: fault-aware on-policy DAgger, clean labels",
        "KL on soft labels; dLiDAR ON/OFF channel",
        "aux head: obstacle velocity / TTC",
        "M13: T in {1,2,5,10,20} + membrane carry (CRPI)",
        "refs: Swamy 2022, Hart 2021, TAME-Nav 2026,",
        "      Proxy Target 2025, OT-SAN 2026, CRPI 2026"]),
    ("Adaptation\n(plasticity)", (0.62, 0.62), [
        "M10 meta-ES ABCD rule + new controls:",
        "  eta=0 at test, zeroed/shuffled modulator,",
        "  weight trajectories per fault family",
        "M14 (new): neuromodulated threshold/gain",
        "readout-only e-prop retest",
        "refs: Plastic Transformers 2025, SPACE 2025,",
        "      Ambrosini 2026 (DYNAP-SE e-prop)"]),
    ("Energy /\nFPGA", (0.88, 0.62), [
        "E1c: QNN twin, ceil(log2(T+1))-bit acts",
        "break-even rate 5.7% at T=5 (Yan TCAD 2026)",
        "INA228: static vs dynamic, +/- host I/O,",
        "  energy/inference, latency, EDP, task cost",
        "baselines: Spiker-LL 2026, FireFly-P",
        "refs: Loihi 2 Astrobee 2025, Kranzlmuller 2026"]),
    ("Locomotion\n(spiking walker)", (0.36, 0.22), [
        "L7 option: CPG + residual spiking policy",
        "report cost of transport next to compute energy",
        "refs: Wang et al. Nat Commun 2026 (plateau CPG,",
        "      open-loop playback in code), Han & Sengupta",
        "      2026, AllGaits, Visual CPG-RL"]),
]
W, H = 0.20, 0.17

fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=85)


def draw(k):
    ax.clear()
    ax.set_xlim(-0.03, 1.02)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("R2 (2026-11-25): what the new literature changes in each part of the thesis",
                 fontsize=10)
    for i, (name, (x, y), _) in enumerate(BOXES):
        hl = i == k
        ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0.01",
                                    fc="#f4a261" if hl else "#e9ecef",
                                    ec="#c0392b" if hl else "#6c757d", lw=2 if hl else 1))
        ax.text(x, y, name, ha="center", va="center", fontsize=9,
                fontweight="bold" if hl else "normal")
    arrow = dict(arrowstyle="->", color="#495057", lw=1.3)
    for a, b in ((0, 1), (1, 2), (2, 3)):
        ax.annotate("", xy=(BOXES[b][1][0] - W / 2, BOXES[b][1][1]),
                    xytext=(BOXES[a][1][0] + W / 2, BOXES[a][1][1]), arrowprops=arrow)
    ax.annotate("", xy=(0.36, 0.22 + H / 2), xytext=(0.36, 0.62 - H / 2), arrowprops=arrow)
    ax.text(0.375, 0.42, "velocity\ncommands", fontsize=7, color="#495057")
    if 0 <= k < len(BOXES):
        notes = BOXES[k][2]
        ax.text(0.50, 0.40, "\n".join(notes), ha="left", va="top", fontsize=7.6,
                family="monospace",
                bbox=dict(fc="#fff8f0", ec="#f4a261", boxstyle="round,pad=0.4"))


frames = list(range(len(BOXES))) + [len(BOXES) - 1]
draw(len(BOXES) - 1)
fig.savefig(OUT / "plan_changes.png")
anim = FuncAnimation(fig, draw, frames=[0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
anim.save(OUT / "plan_changes.gif", writer=PillowWriter(fps=0.7))
print("ok")
