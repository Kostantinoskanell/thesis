"""M12p figures: training curves (logs), outcome bars and primary forest (analysis/main.json).
Colours: the validated default categorical order (dataviz skill palette) in fixed arm order
Frozen blue, Motion orange, control aqua, T1 yellow.
  python scripts/m12p_figures.py
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive/M12p_motion_input"
L = OUT / "logs"
FIG = OUT / "figures"
COL = {"Frozen SNNv2": "#257de0", "Motion SNNv2@M12p": "#f47230", "Frozen SNNv2@M12p-ctrl": "#00b894", "T1": "#f2a600"}
NAME = {"Frozen SNNv2": "Frozen SNN v2", "Motion SNNv2@M12p": "Motion (trace)", "Frozen SNNv2@M12p-ctrl": "Same-recipe control",
        "T1": "T1 teacher"}
ARMC = {"motion": "#f47230", "ctrl": "#00b894"}
CONDS = ("none", "fast_movers", "crowd", "pursuer")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})


def last_json(p):
    for line in reversed(p.read_text().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    return None


def training_curves():
    rows = {}
    for arm, ai in (("motion", 0), ("ctrl", 1)):
        for s in (0, 1, 2):
            val, onp_succ, onp_mov = [], [], []
            for k in (0, 1, 2):
                p = L / f"train_{arm}_r{k}_seed{s}.log"
                if p.exists() and last_json(p):
                    val.append(last_json(p)["val_reset"])
            for k in (1, 2):
                p = L / f"collect_round{1200 + 10 * (1 + 3 * ai + s) + k}.log"
                j = last_json(p) if p.exists() else None
                if j:
                    onp_succ.append(100 * j["reached"]); onp_mov.append(100 * j["moving"])
            rows[(arm, s)] = (val, onp_succ, onp_mov)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for (arm, s), (val, su, mo) in rows.items():
        kw = dict(color=ARMC[arm], lw=2, marker="o", ms=5, alpha=0.9, label=f"{'motion' if arm == 'motion' else 'control'}" if s == 0 else None)
        ax[0].plot(range(len(val)), val, **kw)
        ax[1].plot([1, 2][:len(su)], su, **kw)
        ax[2].plot([1, 2][:len(mo)], mo, **kw)
    ax[0].set(title="Best-val accuracy (val_reset) per round", xlabel="training round", xticks=[0, 1, 2])
    ax[1].set(title="On-policy success while collecting (%)", xlabel="DAgger round (driver = previous net)", xticks=[1, 2])
    ax[2].set(title="On-policy moving collisions (%)", xlabel="DAgger round (driver = previous net)", xticks=[1, 2])
    ax[0].legend(frameon=False)
    fig.suptitle("M12p training: 3 seeds per arm (one line per seed)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig_m12p_training.png", dpi=150)
    plt.close(fig)
    return {f"{a}_seed{s}": {"val_reset": v, "onpolicy_success": su, "onpolicy_moving": mo} for (a, s), (v, su, mo) in rows.items()}


def outcomes(res):
    arms = list(COL)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3), sharey=False)
    for j, m in enumerate(("success", "moving", "static")):
        x = np.arange(len(CONDS))
        w = 0.2
        for i, a in enumerate(arms):
            v = [res["split"][c][a][m] for c in CONDS]
            ax[j].bar(x + (i - 1.5) * w, v, w * 0.92, color=COL[a], label=NAME[a] if j == 0 else None)
        ax[j].set_xticks(x, ["none", "fast x5", "crowd +9", "pursuer\n(held out)"])
        ax[j].set_title({"success": "Success (%)", "moving": "Moving collisions (%)", "static": "Static collisions (%)"}[m])
    fig.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "fig_m12p_outcomes.png", dpi=150)
    plt.close(fig)


def forest(res):
    rr = res["primary"] + [r for r in res["secondary"] if r["cond"] == "pursuer"]
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(rr) + 1.2))
    xr = max(max(abs(r["ci"][0]), abs(r["ci"][1])) for r in rr) + 0.5
    for i, r in enumerate(rr[::-1]):
        c = "#f47230" if r["contrast"] == "motion - Frozen" else "#00b894"
        ax.plot(r["ci"], [i, i], color=c, lw=2)
        ax.plot([r["delta"]], [i], "o", color=c, ms=6)
        ax.text(xr + 0.3, i, f"{r['delta']:+.1f}  Holm p {r['p_holm']:.2g}", va="center", fontsize=7.5,
                color="#191919")
    ax.set_yticks(range(len(rr)), [f"{r['cond']}: {r['contrast']} ({r['metric']})" for r in rr[::-1]])
    ax.axvline(0, color="#666666", lw=1)
    ax.set_xlim(-xr, xr)
    ax.set_xlabel("delta (pts), seed-bootstrap 95 % CI\norange = vs Frozen, aqua = vs same-recipe control")
    ax.set_title("M12p primary contrasts (top 9, in-distribution) + held-out pursuer (secondary)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig_m12p_forest.png", dpi=150)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    tc = training_curves()
    (OUT / "analysis/training_curves.json").write_text(json.dumps(tc, indent=1))
    p = OUT / "analysis/main.json"
    if p.exists():
        res = json.loads(p.read_text())
        outcomes(res)
        forest(res)
    print(json.dumps(tc, indent=1))


if __name__ == "__main__":
    main()
