"""E7b figures: ES curves of both runs (pilot + dr3 continuation) and the held-out outcome split."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = Path(__file__).resolve().parents[1] / "archive" / "E7_heldout_family" / "e7b"
sm = lambda v, k=5: np.convolve(v, np.ones(k) / k, mode="valid")
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
for run, c in (("dr3", "#e76f51"), ("snnv2", "#2a9d8f")):
    L = [json.loads(l) for l in open(D / "es" / run / "log.jsonl")]
    g = np.arange(len(L))
    for ax, k, t in ((axs[0], "F_pop_mean", "population mean fitness R - max(R_shuf, R_frozen)"),
                     (axs[1], "mean_minus_shuf", "mean theta: R - R_shuf (reward-dependent part)")):
        y = np.array([r[k] for r in L]); ax.plot(g, y, ".", color=c, alpha=0.4, ms=4)
        ax.plot(g[4:], sm(y), color=c, label=f"run {run}" + (" (stopped at pilot)" if run == "snnv2" else "")); ax.set_title(t, fontsize=9)
    axs[2].plot(g, [r["drift"] for r in L], color=c, label=f"drift, run {run}")
for ax in axs[:2]:
    ax.axhline(0, color="k", lw=0.6); ax.axvline(14.5, color="grey", ls=":", lw=0.8); ax.set_xlabel("generation")
axs[0].legend(fontsize=7); axs[2].set_title("||W - W0|| / ||W0|| at end of lifetime", fontsize=9); axs[2].set_xlabel("generation"); axs[2].legend(fontsize=7)
fig.suptitle("E7b meta-ES (training families only); dotted line = end of the 15-gen pilot (stop rule)", fontsize=10)
fig.tight_layout(); fig.savefig(D / "figures" / "fig_e7b_meta_es.png", dpi=130); plt.close(fig)
res = json.loads((D / "analysis" / "results.json").read_text())
order = ["Frozen SNNv2", "Frozen SNNv2@DR3", "Meta SNNv2@DR3", "Meta7b SNNv2@DR3", "Meta7b SNNv2@DR3 shufmod", "Frozen SNNv2@ceil"]
lab = ["Frozen SNN v2", "DR3-frozen", "E7 rule on DR3", "E7b rule on DR3", "E7b rule,\nshuffled reward", "offline ceiling"]
cats = [("success", "#2a9d8f"), ("static", "#e76f51"), ("dynamic", "#f4a261"), ("timeout", "#8d99ae"), ("fall", "#264653")]
fig, ax = plt.subplots(figsize=(9, 4.4)); x = np.arange(len(order)); b = np.zeros(len(order))
for k, c in cats:
    v = np.array([res["arms"][a][k][0] for a in order]); ax.bar(x, v, bottom=b, color=c, label={"dynamic": "moving collision", "static": "static collision"}.get(k, k), width=0.7); b += v
for i, a in enumerate(order):
    s = res["arms"][a]["success"]; ax.errorbar(i, s[0], yerr=[[s[0] - s[1]], [s[2] - s[0]]], color="k", capsize=3, lw=1)
    ax.text(i, s[0] / 2, f"{s[0]:.1f}", ha="center", color="white", fontweight="bold", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8); ax.set_ylim(0, 100); ax.set_ylabel("% of episodes")
ax.set_title("E7b held-out steer_bias (120 units x 30 eps): outcome split, 95% CI of success", fontsize=10)
ax.legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
fig.tight_layout(); fig.savefig(D / "figures" / "fig_e7b_outcomes.png", dpi=130); plt.close(fig); print("ok")
