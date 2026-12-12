"""New explanatory figures (Greek labels) for paper_el.tex.

Every number below is copied from an archive README (path in the comment next to it);
nothing is recomputed from raw data. Run from anywhere:
    python docs/meeting_hatzilygeroudis/greek/src/make_figures.py
Writes PDFs into docs/meeting_hatzilygeroudis/greek/figs/.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figs"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",  # has Greek glyphs
    "font.size": 9,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_SNN = "#2a6fdb"     # spiking parts
C_HAND = "#e8772e"    # hand-designed parts
C_ENV = "#5b6770"     # robot / environment
C_ORA = "#7b4fd6"     # oracle
C_OK = "#2e9e5b"
C_GREY = "#9aa3ab"


def box(ax, x, y, w, h, text, color, fs=8.2, fill_alpha=0.12, lw=1.6, weight="normal"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                       linewidth=lw, edgecolor=color,
                       facecolor=(*matplotlib.colors.to_rgb(color), fill_alpha))
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight=weight)


def arrow(ax, x0, y0, x1, y1, color="#333333", text=None, dy=0.12, fs=7.2, style="-|>", ls="-"):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=11,
                        color=color, lw=1.3, linestyle=ls)
    ax.add_patch(a)
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=fs,
                color=color)


# ---------------------------------------------------------------------------------------
# 1. Full system pipeline
# ---------------------------------------------------------------------------------------
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8.3)
    ax.axis("off")
    fs = 7.0
    # navigation layer (25 Hz)
    ax.text(0.1, 7.95, "Επίπεδο πλοήγησης (25 Hz, 40 ms ανά απόφαση)", fontsize=8.2, weight="bold",
            color=C_SNN)
    box(ax, 0.1, 5.0, 2.6, 2.2, "LiDAR (raycast)\n+ στόχος\n(105 είσοδοι\nσυνολικά)", C_ENV, fs=fs)
    box(ax, 3.3, 5.0, 2.9, 2.2, "Κωδικοποιητής\nσίγμα-δέλτα\n(events μόνο\nόταν αλλάζει\nη σκηνή)", C_SNN, fs=fs)
    box(ax, 6.8, 5.0, 3.9, 2.2, "SNN v2 (ALIF)\n105→512→512→4, T = 5\n317,952 βάρη, παγωμένα\n"
        "80.9 % επιτυχία\n881 nJ / απόφαση", C_SNN, fs=fs, weight="bold")
    box(ax, 11.3, 5.0, 2.6, 2.2, "4 διακριτές\nενέργειες\n→ εντολή\nταχύτητας\n(vx, ω)", C_SNN, fs=fs)
    arrow(ax, 2.7, 6.1, 3.3, 6.1)
    arrow(ax, 6.2, 6.1, 6.8, 6.1)
    ax.text(6.5, 6.35, "events", fontsize=6.2, ha="center")
    arrow(ax, 10.7, 6.1, 11.3, 6.1)
    ax.text(11.0, 6.35, "spikes", fontsize=6.2, ha="center")

    # locomotion layer (50 Hz)
    ax.text(6.8, 4.25, "Επίπεδο βάδισης (50 Hz)", fontsize=8.2, weight="bold", color=C_SNN)
    box(ax, 11.3, 1.4, 2.6, 2.5, "Spiking walker\nPopSAN t2c_sp\nT = 2, carry\n26.3 nJ / βήμα\n0/420 πτώσεις", C_SNN,
        fs=fs, weight="bold")
    box(ax, 14.3, 1.4, 1.65, 2.5, "Unitree\nGo2\n(MuJoCo)\n12 στόχοι\nαρθρώσεων\n→ PD", C_ENV, fs=6.6)
    box(ax, 6.8, 1.4, 3.9, 2.5, "Αρθρώσεις + IMU\n(proprioception)\n+ εντολή ταχύτητας", C_ENV, fs=fs)
    arrow(ax, 12.6, 5.0, 12.6, 3.9)
    arrow(ax, 13.9, 2.65, 14.3, 2.65)
    arrow(ax, 10.7, 2.65, 11.3, 2.65)
    arrow(ax, 15.1, 1.4, 15.1, 0.9, color=C_ENV, style="-")
    arrow(ax, 15.1, 0.9, 8.75, 0.9, color=C_ENV, style="-")
    arrow(ax, 8.75, 0.9, 8.75, 1.4, color=C_ENV)
    arrow(ax, 15.1, 3.9, 15.1, 7.45, color=C_ENV, style="-")
    arrow(ax, 15.1, 7.45, 1.4, 7.45, color=C_ENV, style="-")
    arrow(ax, 1.4, 7.45, 1.4, 7.2, color=C_ENV)
    ax.text(10.6, 7.52, "κόσμος: στατικά + κινούμενα εμπόδια, μετατοπίσεις (shifts)", fontsize=6.4,
            color=C_ENV, ha="center", va="bottom")

    # adapters + hardware
    box(ax, 0.1, 2.5, 2.9, 1.7, "Track 3 (πλοήγηση)\nReS-RMA-v2\n96 νευρώνες\n0 εγγραφές βαρών", C_HAND, fs=6.6)
    box(ax, 3.4, 2.5, 2.9, 1.7, "Track 3 (βάδιση)\nL-ReS-RMA\n96 νευρώνες\n0 εγγραφές βαρών", C_HAND, fs=6.6)
    arrow(ax, 1.55, 4.2, 7.3, 5.0, color=C_HAND, ls="--")
    arrow(ax, 6.3, 3.35, 6.8, 3.35, color=C_HAND, ls="--")
    box(ax, 0.1, 0.15, 6.2, 1.8, "FPGA (επόμενο βήμα): int8 πυρήνας F1\n+ μηχανή πλαστικότητας F2\n"
        "bit-exact σε C-sim, χωρίς σύνθεση ακόμη", C_GREY, fs=6.6)
    ax.text(10.0, 0.35, "μπλε: spiking   πορτοκαλί: προσαρμογή (Track 3)   γκρι: περιβάλλον / υλικό",
            fontsize=6.2, color="#444444", ha="center")
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "fig_pipeline.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# 2. Adaptation pathways and what X2/X3 showed
# ---------------------------------------------------------------------------------------
def fig_pathways():
    fig = plt.figure(figsize=(7.2, 3.9))
    ax = fig.add_axes([0.0, 0.0, 0.50, 1.0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10.4)
    ax.axis("off")
    fs = 6.6
    box(ax, 0.05, 7.4, 2.7, 2.5, "Reafference:\nεντολή που\nδόθηκε vs.\nκίνηση που\nμετρήθηκε", C_ENV, fs=fs)
    box(ax, 3.3, 8.75, 3.3, 1.35, "Spiking ReS-RMA-v2\n96 ALIF, 0 εγγραφές", C_SNN, fs=fs)
    box(ax, 3.3, 7.15, 3.3, 1.35, "Heuristic (X3)\nχωρίς εκπαίδευση", C_HAND, fs=fs)
    box(ax, 3.3, 5.55, 3.3, 1.35, "Oracle\nαληθινή μετατόπιση", C_ORA, fs=fs)
    arrow(ax, 2.75, 9.0, 3.3, 9.4)
    arrow(ax, 2.75, 8.2, 3.3, 7.8)
    box(ax, 7.15, 6.3, 2.8, 3.2, "εκτίμηση ê\n(steer,\nlatency,\nyaw)", "#333333", fs=7.0)
    arrow(ax, 6.6, 9.4, 7.15, 8.9)
    arrow(ax, 6.6, 7.8, 7.15, 7.8)
    arrow(ax, 6.6, 6.2, 7.15, 6.7)
    box(ax, 0.05, 2.7, 3.1, 2.1, "Pathway A\nαντι-περιστροφή\nLiDAR κατά\nτην εκτιμ. yaw", C_HAND, fs=fs)
    box(ax, 3.45, 2.7, 3.1, 2.1, "Pathway B\nJacobian trim\nκατωφλίων από\nτην εκτιμ. steer", C_HAND, fs=fs)
    box(ax, 6.85, 2.7, 3.1, 2.1, "Threshold\nmanifold z\n(εκπαιδευμένο,\nμόνο latency)", C_SNN, fs=fs)
    for xx in (1.6, 5.0, 8.4):
        arrow(ax, 8.55, 6.3, xx, 4.8, color="#555555")
    box(ax, 1.0, 0.2, 8.0, 1.6, "Παγωμένο SNN v2 navigator\n(κανένα βάρος δεν αλλάζει online)", C_SNN,
        fs=7.0, weight="bold")
    for xx in (1.6, 5.0, 8.4):
        arrow(ax, xx, 2.7, min(max(xx, 1.6), 8.4), 1.8, color="#555555")
    ax.text(0.05, 10.15, "πορτοκαλί = σχεδιασμένο με το χέρι", fontsize=6.0, color=C_HAND)

    ax2 = fig.add_axes([0.66, 0.57, 0.32, 0.36])
    labels = ["Oracle-Paths", "Oracle-TM", "ReS-RMA-v2", "Heuristic-TM", "ReS-RMA-v2\nχωρίς paths"]
    # archive/X3_nav_heuristic_control/README.md (Oracle-TM, ReS-RMA-v2 = D42 rows)
    vals = [19.0, 18.2, 15.5, 14.6, 2.1]
    lo = [16.4, None, None, 10.5, 0.4]
    hi = [21.3, None, None, 18.8, 3.9]
    cols = [C_ORA, C_ORA, C_SNN, C_HAND, C_SNN]
    y = list(range(len(vals)))[::-1]
    ax2.barh(y, vals, color=cols, alpha=0.85, height=0.7)
    for yi, v, l, h in zip(y, vals, lo, hi):
        if l is not None:
            ax2.plot([l, h], [yi, yi], color="black", lw=1)
        ax2.text(max(v, h or 0) + 0.8, yi, f"+{v:.1f}", va="center", fontsize=6.6)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=6.4)
    ax2.set_xlim(0, 27)
    ax2.set_xlabel("Δ επιτυχίας vs Frozen (μον.)\nμέσος όρος 13 shifts", fontsize=6.6)
    ax2.set_title("Πλοήγηση (D42 + X3)", fontsize=7.6, weight="bold")
    ax2.tick_params(labelsize=6.5)

    ax3 = fig.add_axes([0.66, 0.11, 0.32, 0.27])
    # archive/X2_pathwayA_controls/README.md
    labels3 = ["Heuristic-A\n(μία γραμμή)", "L-ReS-RMA\n(spiking, D43)*", "Constant-A\n(σταθερή ενίσχ.)"]
    v3 = [76.9, 65.5, 64.2]
    l3 = [66.8, 55.6, 54.4]
    h3 = [83.9, 75.4, 74.5]
    y3 = [2, 1, 0]
    ax3.barh(y3, v3, color=[C_HAND, C_SNN, C_GREY], alpha=0.85, height=0.7)
    for yi, v, l, h in zip(y3, v3, l3, h3):
        ax3.plot([l, h], [yi, yi], color="black", lw=1)
        ax3.text(h + 2, yi, f"{v:.1f} %", va="center", fontsize=6.6)
    ax3.set_yticks(y3)
    ax3.set_yticklabels(labels3, fontsize=6.4)
    ax3.set_xlim(0, 110)
    ax3.set_xlabel("% του κέρδους του oracle (task failure)", fontsize=6.6)
    ax3.set_title("Βάδιση (X2)   *έμμεση σύγκριση", fontsize=7.6, weight="bold")
    ax3.tick_params(labelsize=6.5)
    fig.savefig(OUT / "fig_pathways.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# 3. Energy comparison (all analytic, 45 nm / E1-v2 int8 model)
# ---------------------------------------------------------------------------------------
def fig_energy():
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 4.6))
    axs = axs.ravel()

    def panel(ax, names, vals, cols, title, unit, notes=None, err=None):
        x = range(len(vals))
        ax.bar(x, vals, color=cols, alpha=0.9)
        if err:
            for xi, e in err.items():
                ax.plot([xi, xi], e, color="black", lw=1.2)
        for xi, v in zip(x, vals):
            lab = notes.get(xi, f"{v:g}") if notes else f"{v:g}"
            ax.text(xi, v * 1.04, lab, ha="center", va="bottom", fontsize=6.8)
        ax.set_xticks(list(x))
        ax.set_xticklabels(names, fontsize=6.6, rotation=0)
        ax.set_title(title, fontsize=7.6, weight="bold")
        ax.set_ylabel(unit, fontsize=7)
        ax.tick_params(axis="y", labelsize=6.5)
        ax.set_ylim(0, max(vals) * 1.22)

    # archive/P2_snn_v2/README.md
    panel(axs[0], ["SNN v2", "αραιό\nint8 MLP", "πυκνό\nint8 MLP", "3-bit QNN\nδίδυμο"],
          [881, 1204, 2376, 709], [C_SNN, C_GREY, C_GREY, "#c0c6cc"],
          "Navigator (SNN v2)", "nJ / απόφαση", err={3: (709, 762)}, notes={3: "709–762"})
    # archive/L9_mujoco_spiking_walker/README.md
    panel(axs[1], ["t2c_sp\n(spiking)", "int8 MLP\nμαθητής", "int8 MLP\nδάσκαλος"],
          [26.3, 127.4, 1143.2], [C_SNN, C_GREY, C_GREY], "Walker (βάδιση)", "nJ / βήμα ελέγχου")
    # archive/RTMA_v2_heavy/README.md (corrected: streaming CNN ~27.8 nJ)
    panel(axs[2], ["ReS-RMA-v2\n(spiking)", "CNN\nstreaming*", "CNN-RMA\n(όπως υλοπ.)"],
          [9.54, 27.8, 124.5], [C_SNN, "#c0c6cc", C_GREY], "Adapter πλοήγησης (Track 3)", "nJ / απόφαση")
    # archive/LC_full_stack/README.md
    panel(axs[3], ["όλο\nspiking", "SNN v2 +\nMLP walker", "μόνο nav.\n(κινηματ.)"],
          [59, 170, 42], [C_SNN, C_GREY, "#c0c6cc"], "Πλήρης στοίβα", "µJ / μέτρο")
    fig.text(0.5, 0.005, "Όλα αναλυτικές εκτιμήσεις (μοντέλο E1-v2, int8, 45 nm), καμία μέτρηση σε υλικό.\n"
             "*Εκτίμηση του audit για causal streaming CNN, όχι υλοποιημένο δίκτυο.", ha="center", fontsize=6.8,
             color="#444444")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "fig_energy.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# 4. Threshold adaptation: the sign depends on the shift
# ---------------------------------------------------------------------------------------
def fig_threshold():
    shifts = ["E1 (παγίδες)", "cmd_latency", "steer_bias", "lidar_yaw"]
    # (value, lo, hi) or None.  P3_adaptation (PC 1), S4_homeostatic_gate, S5_integral_threshold
    arms = {
        "ThreshAdapt (P3)": ([(19.9, 12.4, 27.6), (3.5, 1.9, 5.2), (-25.8, -27.5, -24.2), (0.4, None, None)],
                             "#d1495b"),
        "+ πύλη S4′ (D30)": ([(19.8, 13.1, 27.0), (1.4, 0.1, 2.7), (0.9, -0.3, 2.0), None], C_HAND),
        "+ ολοκλήρωμα S5 (D34)": ([(15.4, 6.7, 23.9), (-3.1, -4.7, -1.6), (12.9, 10.9, 14.9), (2.1, None, None)],
                                  C_OK),
    }
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    ax.axvspan(-5, 5, color="#e6e6e6", zorder=0)
    ax.axvline(0, color="black", lw=0.8)
    n = len(arms)
    for i, (name, (rows, col)) in enumerate(arms.items()):
        for j, r in enumerate(rows):
            if r is None:
                continue
            y = len(shifts) - 1 - j + (1 - i) * 0.24
            v, lo, hi = r
            ax.plot(v, y, "o", color=col, ms=4.5, label=name if j == 0 else None)
            if lo is not None:
                ax.plot([lo, hi], [y, y], color=col, lw=1.4)
    # BL escape reflex on E1 (archive/BL_deadlock_baselines/README.md)
    ax.plot(11.5, 3 - 0.48, "s", color="black", ms=4, label="απλό escape reflex (BL)")
    ax.plot([6.2, 17.6], [3 - 0.48, 3 - 0.48], color="black", lw=1)
    ax.set_yticks(range(len(shifts)))
    ax.set_yticklabels(shifts[::-1], fontsize=7.5)
    ax.set_xlabel("Δ επιτυχίας vs Frozen SNN v2 (μον.), 95 % CI", fontsize=7.5)
    ax.tick_params(axis="x", labelsize=7)
    ax.legend(fontsize=6.4, loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=2, frameon=False)
    ax.set_xlim(-30, 30)
    fig.tight_layout()
    fig.savefig(OUT / "fig_threshold.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_pipeline()
    fig_pathways()
    fig_energy()
    fig_threshold()
    print("ok")
