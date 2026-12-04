"""BL figures from analysis/main.json: (1) 5-way outcome bars per arm and experiment, (2) forest of contrasts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(__file__).resolve().parents[1] / "archive" / "BL_deadlock_baselines"
res = json.loads((D / "analysis" / "main.json").read_text())
CATS = ["success", "timeout", "static", "dynamic", "fall"]
COL = {"success": "#2a9d8f", "timeout": "#e9c46a", "static": "#e76f51", "dynamic": "#8d5fd3", "fall": "#555555"}
NAMES = {"dynamic": "moving collision", "static": "static collision"}
PL = {"e1": "ThreshAdapt", "drop": "e-prop", "cmd_latency": "ThreshAdapt", "steer_bias": "ThreshAdapt", "none": "ThreshAdapt"}

exps = list(res["arm_rates"])
fig, axes = plt.subplots(1, len(exps), figsize=(3.0 * len(exps), 3.8), sharey=True, dpi=85)
for ax, exp in zip(axes, exps):
    arms = list(res["arm_rates"][exp])
    for i, a in enumerate(arms):
        b = 0
        for c in CATS:
            v = res["arm_rates"][exp][a][c]
            ax.bar(i, v, bottom=b, color=COL[c], width=0.75, label=NAMES.get(c, c) if (i == 0 and ax is axes[0]) else None)
            if v >= 6:
                ax.text(i, b + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white")
            b += v
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([PL[exp] if a == "plastic" else a for a in arms], rotation=40, ha="right", fontsize=8)
    ax.set_title({"drop": "P1 dropout 0.20 (old nets)", "e1": "E1 trap maps"}.get(exp, exp), fontsize=9)
axes[0].set_ylabel("% of episodes")
fig.legend(loc="upper center", ncol=5, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(D / "figures" / "fig_bl_outcomes.png")

rows = []
for k, c in res.get("primary", {}).items():
    rows.append((k, c["success"]))
for k, c in res.get("S1", {}).items():
    rows.append(("e1 (S1): " + k, c["success"]))
for k, c in res.get("S4", {}).items():
    rows.append(("(S4) " + k, c["success"]))
fig, ax = plt.subplots(figsize=(7.5, 0.33 * len(rows) + 1.2), dpi=85)
for i, (k, s) in enumerate(rows[::-1]):
    ax.errorbar(s["diff"], i, xerr=[[s["diff"] - s["ci"][0]], [s["ci"][1] - s["diff"]]], fmt="o", ms=4,
                color="#264653" if "plastic" in k or "TA+" in k else "#e76f51", capsize=2)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([k.replace("plastic", "plastic arm") for k, _ in rows[::-1]], fontsize=7)
ax.axvline(0, color="k", lw=0.8)
for b in (-5, 5):
    ax.axvline(b, color="grey", lw=0.6, ls="--")
ax.set_xlabel("Δ success (pts), paired units, bootstrap 95 % CI\n(dashed: TOST bounds ±5)")
fig.tight_layout()
fig.savefig(D / "figures" / "fig_bl_forest.png")
print("ok")
