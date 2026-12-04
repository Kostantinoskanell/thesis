"""E4 figures from analysis/main.json (+ choice.json):
(1) 5-way outcome bars per arm and condition; (2) forest of Δ success (primary) and Δ moving collisions (HB2);
(3) screening dose curves (Frozen success and moving-collision % vs severity)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = Path(__file__).resolve().parents[1] / "archive" / "E4_world_shifts"
res = json.loads((D / "analysis" / "main.json").read_text())
ch = json.loads((D / "choice.json").read_text())
(D / "figures").mkdir(exist_ok=True)
CATS = ["success", "timeout", "static", "moving", "fall"]
COL = {"success": "#2a9d8f", "timeout": "#e9c46a", "static": "#e76f51", "moving": "#8d5fd3", "fall": "#555555"}
SHORT = {"Frozen SNNv2": "Frozen", "ThreshAdapt SNNv2": "ThreshAdapt", "ThreshAdapt gated SNNv2": "D30 gated",
         "ThreshIntegral SNNv2": "D34 integral", "Frozen SNNv2+escape": "Frozen+escape", "Frozen SNNv2@DR": "DR-frozen",
         "Frozen SNN": "Frozen (old)", "e-prop SNN": "e-prop (old)"}
ORDER = list(SHORT)
CONDS = ["none", "fast_movers", "pursuer", "crowd"]
TITLE = {"none": "no shift"} | {k: f"{k} {v['severity']:g}" for k, v in ch["chosen"].items()}

fig, axes = plt.subplots(1, 4, figsize=(13, 4.2), sharey=True, dpi=90)
for ax, c in zip(axes, CONDS):
    arms = [a for a in ORDER if f"{c}|{a}" in res["summary"]]
    for i, a in enumerate(arms):
        s, b = res["summary"][f"{c}|{a}"], 0
        for k in CATS:
            v = s[k]
            ax.bar(i, v, bottom=b, color=COL[k], width=0.75,
                   label=("moving collision" if k == "moving" else "static collision" if k == "static" else k)
                   if (i == 0 and c == "none") else None)
            if v >= 6:
                ax.text(i, b + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white")
            b += v
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([SHORT[a] for a in arms], rotation=45, ha="right", fontsize=8)
    ax.set_title(TITLE[c], fontsize=9)
axes[0].set_ylabel("% of episodes (unit means)")
fig.legend(loc="upper center", ncol=5, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(D / "figures" / "fig_e4_outcomes.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 0.32 * 24 + 1.5), dpi=90)
for ax, key, xl in ((axes[0], "primary", "Δ success vs Frozen (pts)"), (axes[1], "HB2", "Δ moving-collision % vs Frozen (pts)")):
    rows = [r for r in res[key]]
    rows = sorted(rows, key=lambda r: (CONDS.index(r["cond"]), ORDER.index(r["arm"])))
    for i, r in enumerate(rows[::-1]):
        col = "#264653" if r["arm"] in ("ThreshAdapt SNNv2", "ThreshAdapt gated SNNv2", "ThreshIntegral SNNv2",
                                        "e-prop SNN") else "#e76f51"
        ax.errorbar(r["delta"], i, xerr=[[r["delta"] - r["ci"][0]], [r["ci"][1] - r["delta"]]], fmt="o", ms=4,
                    color=col, capsize=2, mfc="white" if r.get("p_holm", 1) >= 0.05 else col)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['cond']}: {SHORT[r['arm']]}" for r in rows[::-1]], fontsize=7)
    ax.axvline(0, color="k", lw=0.8)
    for b in (-5, 5):
        ax.axvline(b, color="grey", lw=0.6, ls="--")
    ax.set_xlabel(xl + "\nbootstrap 95 % CI; filled = Holm p < 0.05; dashed = TOST ±5", fontsize=8)
axes[0].set_title("primary (H1′): dark = plasticity arms", fontsize=9)
axes[1].set_title("HB2: does any arm move the moving-obstacle floor?", fontsize=9)
fig.tight_layout()
fig.savefig(D / "figures" / "fig_e4_forest.png")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), dpi=90)
tab = {**ch["screening_table_round1"], **ch.get("screening_table_round2", {})}
base = tab["none=0"]
for ax, fam, xl in zip(axes, ["fast_movers", "pursuer", "crowd"], ["speed ×", "pursuer speed (m/s)", "extra movers"]):
    xs = sorted(float(k.split("=")[1]) for k in tab if k.startswith(fam + "="))
    x0 = 1.0 if fam == "fast_movers" else 0.0
    ys = [base["success"]] + [tab[f"{fam}={x:g}"]["success"] for x in xs]
    ms = [base["moving_coll"]] + [tab[f"{fam}={x:g}"]["moving_coll"] for x in xs]
    ax.plot([x0] + xs, ys, "o-", color="#2a9d8f", label="success")
    ax.plot([x0] + xs, ms, "s-", color="#8d5fd3", label="moving collision")
    ax.axhspan(20, 60, color="grey", alpha=0.12)
    ax.axvline(ch["chosen"][fam]["severity"], color="k", ls=":", lw=1)
    ax.set_xlabel(xl)
    ax.set_title(f"{fam} (screen, Frozen, 24 units)", fontsize=9)
    ax.set_ylim(0, 100)
axes[0].set_ylabel("% of episodes")
axes[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(D / "figures" / "fig_e4_screen_dose.png")
print("ok")
