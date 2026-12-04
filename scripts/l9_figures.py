"""L9 figures: (1) energy vs tracking per arm and seed (held-out); (2) weight precision / device levels vs falls."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from l9_energy import energy_row
A = os.path.join(ROOT, "archive", "L9_mujoco_spiking_walker")
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
ARMS = [("teacher", "MLP teacher"), ("mlp", "MLP student"), ("t2c", "SNN T2 λ.015"), ("t1c_sp", "SNN T1 λ.1"),
        ("t2c_sp", "SNN T2 λ.3"), ("cpg_t2c_sp", "CPG+SNN T2 λ.3"), ("cpg_t3c_sp", "CPG+SNN T3 λ.3")]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
res = json.load(open(f"{A}/results/heldout/walk_ho_final.json")) + json.load(open(f"{A}/results/heldout/walk_ho_teacher.json"))
fig, ax = plt.subplots(figsize=(6.4, 4.0))
for (arm, lab), c in zip(ARMS, COL):
    rs = [r for r in res if (r["name"] == "teacher" if arm == "teacher" else r["name"].rsplit("_s", 1)[0] == arm)]
    xs = [energy_row(r)["e_int8_regs_nj"] for r in rs]
    ys = [np.nanmean([e["xy_err"] for e in r["episodes"] if not e["fell"]]) for r in rs]
    fr = [sum(e["fell"] for e in r["episodes"]) for r in rs]
    ax.scatter(xs, ys, s=40, color=c, edgecolor="white", linewidth=1.5, label=f"{lab} (falls {'/'.join(map(str, fr))} of 140)", zorder=3)
ax.set_xscale("log"); ax.set_xlabel("compute energy per 50 Hz step, int8 E1-v2 (nJ, log)")
ax.set_ylabel("held-out planar velocity error (m/s)"); ax.grid(alpha=0.25, zorder=0)
ax.axvline(127.4, color="#666666", lw=1, ls=":"); ax.text(122, 0.09, "int8 MLP student 127 nJ", color="#666666", ha="right")
ax.legend(frameon=False, fontsize=7.5, loc="upper right"); ax.set_title("L9: spiking Go2 walkers in MuJoCo (one dot per training seed)")
fig.tight_layout(); fig.savefig(f"{A}/figures/fig_energy_vs_tracking.png", dpi=150)

fx = json.load(open(f"{A}/results/phase2/fixed_t2c_sp.json"))
dv = json.load(open(f"{A}/results/phase2/device_t2c_sp.json")) + json.load(open(f"{A}/results/phase2/device_explore_zero_level.json"))
def rate(rs): return 100 * sum(e["fell"] for r in rs for e in r["episodes"]) / sum(len(r["episodes"]) for r in rs)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
q = {"q4": 15, "q6": 63, "q8": 255}
xs = [q[v] for v in q]; ys = [rate([r for r in fx if r["variant"] == v]) for v in q]
ax.plot(xs, ys, "-o", color=COL[0], lw=2, ms=8, label="int-b weights, per tensor (levels = 2^b − 1)")
lv = {"L8": 8, "L9": 9, "L15": 15, "L16": 16, "L17": 17, "L64": 64}
xs = sorted(lv.values()); ys = [rate([r for r in dv if r["variant"].split("@")[0] == f"dev:L{x}"]) for x in xs]
ax.plot(xs, ys, "-s", color=COL[1], lw=2, ms=8, label="memristive programming, L levels (no noise)")
ax.axhline(0, color="#666666", lw=1, ls=":")
ax.annotate("L9: no falls, but it\x27s standing still\n(planar error 0.39 m/s)", (9, 0), (22, 52), fontsize=7.5, color="#666666", arrowprops=dict(arrowstyle="->", color="#666666"))
ax.set_xscale("log", base=2); ax.set_xlabel("number of weight levels"); ax.set_ylabel("held-out falls (%)")
ax.set_title("t2c_sp walker, 3 seeds × 140 episodes (L9 floats: 0 %)"); ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(f"{A}/figures/fig_levels_vs_falls.png", dpi=150)
print("ok")
