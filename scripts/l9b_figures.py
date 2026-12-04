"""L9b figures (reference dataviz palette: blue #257de0, orange #f47230, aqua #00b894; text #191919/#666666).
usage: l9b_figures.py qat|gate|ppo"""
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A = os.path.join(ROOT, "archive", "L9b_walker_followups"); R = os.path.join(A, "results"); FG = os.path.join(A, "figures")
C = ["#257de0", "#f47230", "#00b894"]; TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True})


def out(name):
    p = os.path.join(FG, name)
    if os.path.exists(p):
        raise SystemExit(f"refusing to overwrite {p}")
    return p


def rate(rs, key):
    from nmc.locomotion.l9b_protocol import TASK_FAIL_XY
    v = []
    for r in rs:
        for e in r["episodes"]:
            if key == "fell":
                v.append(e["fell"])
            else:
                x = e["xy_err"]
                v.append(bool(e["fell"]) or (x is not None and np.isfinite(x) and x > TASK_FAIL_XY))
    return 100 * np.mean(v)


def qat():
    S = "heldout"
    files = {"base (L9 t2c_sp)": f"base_dev_{S}.json", "dq16 (fine-tuned at L16)": f"dq16_dev_{S}.json",
             "dq32 (fine-tuned at L32)": f"dq32_dev_{S}.json"}
    devs = ["float", "L64", "L32", "L32 s2 d5", "L16", "L16 s2 d5", "L8"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, key, ttl in ((axs[0], "fell", "falls"), (axs[1], "task", "task failures (fell or planar err > 0.35 m/s)")):
        x = np.arange(len(devs)); w = 0.26
        for i, (lab, f) in enumerate(files.items()):
            g = defaultdict(list)
            for r in json.load(open(os.path.join(R, "heldout", f))):
                g["float" if r["variant"] == "" else r["variant"][4:].rsplit("@", 1)[0]].append(r)
            ys = [rate(g[d], key) if d in g else np.nan for d in devs]
            ax.bar(x + (i - 1) * w, ys, w * 0.92, color=C[i], label=lab)
        ax.set_xticks(x, devs, rotation=0); ax.set_title(f"held-out {ttl}", color=TXT, fontsize=9, loc="left")
        ax.set_xlabel("weight programming (levels, c2c %, d2d %)")
    axs[0].set_ylabel("% of episodes (3 seeds; noisy devices: 5 chips)")
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out("fig_qat_falls.png"), dpi=150)


def gate():
    rs = json.load(open(os.path.join(R, "gate", "gate_heldout.json")))
    fam = lambda sh: "weak leg RL ×0.6" if "weak_gain" in sh else ("payload 7 kg" if "payload_kg" in sh else ("friction 0.35" if "friction" in sh else "no shift"))
    V = [("", "Frozen"), ("ta", "ThreshAdapt"), ("tag", "gate: L/R mirror (L9)"), ("tagfa", "gate: fore-aft"),
         ("tagld", "gate: leg deviation"), ("tagpe", "gate: servo tracking error")]
    F = ["weak leg RL ×0.6", "payload 7 kg", "friction 0.35"]
    g = defaultdict(list)
    for r in rs:
        g[(fam(r["shift"]), r["variant"])].append(r)
    cols = ["#999999", C[1], "#cccccc", "#bbbbbb", "#aaaaaa", C[0]]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(F)); w = 0.13
    for i, (v, lab) in enumerate(V):
        ax.bar(x + (i - 2.5) * w, [rate(g[(f, v)], "fell") for f in F], w * 0.9, color=cols[i], label=lab)
    ax.set_xticks(x, F); ax.set_ylabel("held-out falls, % (3 seeds × 140)")
    ax.legend(frameon=False, fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(out("fig_gate_falls.png"), dpi=150)


def ppo():
    fig, axs = plt.subplots(1, 3, figsize=(10, 3))
    for k in range(3):
        d = json.load(open(os.path.join(ROOT, "data", "l9b_ppo", f"t2c_sp_s{k}_ppofp_ppo.json")))["log"]
        it = np.array([r["it"] for r in d])
        sm = lambda y: np.convolve(y, np.ones(20) / 20, mode="valid")
        for ax, key, lab in ((axs[0], "reward_per_step", "reward / s"), (axs[1], "power", "mean joint power W"),
                             (axs[2], "falls", "falls per iteration (256 envs × 48 steps)")):
            y = np.array([r[key] for r in d], float)
            ax.plot(it[19:], sm(y), color=C[k], lw=1.5, label=f"seed {k}"); ax.set_title(lab, fontsize=9, loc="left", color=TXT)
    for ax in axs:
        ax.set_xlabel("PPO iteration")
    axs[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(out("fig_ppo_training.png"), dpi=150)


if __name__ == "__main__":
    {"qat": qat, "gate": gate, "ppo": ppo}[sys.argv[1]]()
