"""E7 figures: (1) outcome split per arm, (2) meta-ES curves, (3) per-episode success curves."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "archive" / "E7_heldout_family"
res = json.loads((D / "analysis" / "results.json").read_text())
order = ["Frozen SNNv2", "Frozen SNNv2@DR3", "Meta SNNv2@DR3", "Meta SNNv2@DR3 shufmod", "ThreshAdapt SNNv2",
         "ThreshAdapt gated SNNv2", "BL:Frozen SNNv2+escape", "BL:Frozen SNNv2+noise", "Meta SNNv2@SNNv2 (expl)",
         "Frozen SNNv2@DR4", "Frozen SNNv2@ceil"]
lab = {"Frozen SNNv2": "Frozen SNN v2", "Frozen SNNv2@DR3": "DR3-frozen\n(steer held out)", "Meta SNNv2@DR3": "M10 rule\non DR3",
       "Meta SNNv2@DR3 shufmod": "M10 on DR3\nshuffled mod.", "ThreshAdapt SNNv2": "ThreshAdapt", "ThreshAdapt gated SNNv2": "D30 gated*",
       "BL:Frozen SNNv2+escape": "escape\nreflex (BL)", "BL:Frozen SNNv2+noise": "action\nnoise (BL)",
       "Meta SNNv2@SNNv2 (expl)": "M10 rule on\nSNN v2 (expl.)", "Frozen SNNv2@DR4": "DR4-frozen\n(saw steer)", "Frozen SNNv2@ceil": "offline\nceiling"}
arms = [a for a in order if a in res["arms"]]
cats = [("success", "#2a9d8f", "success"), ("static", "#e76f51", "static collision"), ("dynamic", "#f4a261", "moving collision"),
        ("timeout", "#8d99ae", "timeout"), ("fall", "#264653", "fall")]
fig, ax = plt.subplots(figsize=(13, 4.8))
x = np.arange(len(arms)); bottom = np.zeros(len(arms))
for k, c, name in cats:
    v = np.array([res["arms"][a][k][0] for a in arms])
    ax.bar(x, v, bottom=bottom, color=c, label=name, width=0.7, edgecolor="white", linewidth=0.5)
    bottom += v
for i, a in enumerate(arms):
    s = res["arms"][a]["success"]
    ax.errorbar(i, s[0], yerr=[[s[0] - s[1]], [s[2] - s[0]]], color="k", capsize=3, lw=1)
    ax.text(i, s[0] / 2, f"{s[0]:.1f}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels([lab[a] for a in arms], fontsize=8)
ax.set_ylabel("% of episodes"); ax.set_ylim(0, 100)
ax.set_title("E7: held-out family steer_bias 0.7 rad/s — outcome split per arm (120 units x 30 episodes; bars = 95% bootstrap CI of success)", fontsize=10)
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8, frameon=False)
fig.text(0.01, 0.01, "* D30 gate was designed from a steer_bias diagnosis: not held out for this family", fontsize=7)
fig.tight_layout(); fig.savefig(D / "figures" / "fig_e7_outcomes.png", dpi=130); plt.close(fig)

L = [json.loads(l) for l in open(D / "es" / "ho-steer_bias_dr3" / "log.jsonl")]
g = np.array([r["gen"] for r in L])
sm = lambda v, k=8: np.convolve(v, np.ones(k) / k, mode="valid")
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
gain = np.array([r["gain_vs_frozen"] for r in L]); ds = 100 * np.array([r["mean_succ"] - r["frozen_succ"] for r in L])
axs[0].plot(g, gain, ".", color="#999", ms=4, label="per generation (3 lifetimes)"); axs[0].plot(g[7:], sm(gain), color="#2a9d8f", label="8-gen moving mean")
axs[0].axhline(0, color="k", lw=0.6); axs[0].set_title("mean-theta return - frozen (paired, CRN)", fontsize=9); axs[0].set_xlabel("generation"); axs[0].legend(fontsize=7)
axs[1].plot(g, ds, ".", color="#999", ms=4); axs[1].plot(g[7:], sm(ds), color="#e76f51"); axs[1].axhline(0, color="k", lw=0.6)
axs[1].set_title("success, mean theta - frozen (pts)", fontsize=9); axs[1].set_xlabel("generation")
th = np.array([r["theta"] for r in L])
axs[2].plot(g, [r["drift"] for r in L], color="#264653", label="drift ||W-W0||/||W0|| (end of lifetime)")
axs[2].plot(g, th[:, 4], "--", color="#2a9d8f", label="log10 eta, input layer"); axs[2].plot(g, th[:, 14], "--", color="#e76f51", label="log10 eta, readout")
axs[2].plot(g, th[:, 6], ":", color="#2a9d8f", label="log10 kappa, input"); axs[2].plot(g, th[:, 16], ":", color="#e76f51", label="log10 kappa, readout")
axs[2].set_title("rule strength over meta-training", fontsize=9); axs[2].set_xlabel("generation"); axs[2].legend(fontsize=6)
fig.suptitle("M10 meta-ES on the 3 training families (cmd_latency, lidar_yaw, training traps); steer_bias never simulated", fontsize=10)
fig.tight_layout(); fig.savefig(D / "figures" / "fig_e7_meta_es.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
cols = {"Frozen SNNv2": "#1d3557", "Frozen SNNv2@DR3": "#2a9d8f", "Meta SNNv2@DR3": "#e76f51", "ThreshAdapt SNNv2": "#6a4c93",
        "ThreshAdapt gated SNNv2": "#e9c46a", "Frozen SNNv2@ceil": "#555555", "Frozen SNNv2@DR4": "#a8dadc"}
for a, c in cols.items():
    if a in res.get("curves", {}):
        ax.plot(np.arange(2, 30), sm(np.array(res["curves"][a]), 3), color=c, label=lab[a].replace("\n", " "))
ax.set_xlabel("episode within unit (plastic state carried)"); ax.set_ylabel("success % (3-episode moving mean)")
ax.set_title("E7 steer_bias: success per episode (120 units)", fontsize=10); ax.legend(fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(D / "figures" / "fig_e7_curves.png", dpi=130); plt.close(fig)
print("ok")
