"""I3 stage 1: tables, criterion check and figures from results/confirm.jsonl (exploratory).

Unit = (walker, block) = mean over the 16 commands; 95 % CI = hierarchical bootstrap (walkers, then blocks within
walker; 10,000 reps), as in X2. Criterion: archive/I3_dead_leg/STAGE1_CRITERION.md.
Usage: python scripts/i3_analysis.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from nmc.locomotion.deadleg_core import FWD_TAGS, load_rows  # noqa: E402

ARCH = ROOT / "archive/I3_dead_leg"
RES = ARCH / "results"
PRIV = ("Oracle-A", "Cross-c1", "Cross-c1w", "Cross-c1-posture", "Cross-c2-cmd", "Resid-c3", "Retrain-c4")
BASE_FAM = ("Frozen", "Heuristic-A")
RL_GRID = ["RL_0.6", "RL_0.35", "RL_0.2", "RL_0.1", "RL_0"]
FL_GRID = ["FL_0.6", "FL_0.35", "FL_0.2", "FL_0.1", "FL_0"]
G_OF = {"0.6": 0.6, "0.35": 0.35, "0.2": 0.2, "0.1": 0.1, "0": 0.0}


def load_all() -> list[dict]:
    """All confirmation-set rows: confirm.jsonl plus per-arm files confirm_*.jsonl (separate files so that two
    concurrent writers never share one file)."""
    rows = []
    for p in sorted(RES.glob("confirm*.jsonl")):
        rows += load_rows(str(p))
    return rows


def family(arm: str) -> str:
    return arm.split("@")[0]


def hier_boot(units: dict, n_rep: int = 10000, seed: int = 0):
    """units: {walker: np.array(block means)} -> (mean, lo, hi) of the pooled mean."""
    rng = np.random.default_rng(seed)
    ws = sorted(units)
    pt = float(np.mean(np.concatenate([units[w] for w in ws])))
    reps = np.empty(n_rep)
    for k in range(n_rep):
        wpick = rng.choice(ws, size=len(ws), replace=True)
        vals = []
        for w in wpick:
            u = units[w]
            vals.append(u[rng.integers(0, len(u), len(u))])
        reps[k] = np.mean(np.concatenate(vals))
    return pt, float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))


def walk_success(r: dict) -> int:
    """EXPLORATORY, defined post hoc (2026-12-14, after seeing that the c4 walker stands still): success_up AND real
    progress. The L9b task-failure threshold (0.35 m/s) lets a robot that stands still pass 8 of the 16 commands
    (stop, both yaw-in-place, and the five |v| <= 0.3 commands; yaw tracking is not in task failure). Here every
    commanded component must be at least half achieved: planar err < 0.5 |v_cmd| if |v_cmd| >= 0.29, and
    yaw err < 0.5 |wz_cmd| if |wz_cmd| >= 0.4 (mean |v - c| bounds |mean v - c|, so this implies >= 50 % progress
    along the command). `stop` needs only success_up."""
    from nmc.locomotion.deadleg_core import ALL_CMDS
    if not r["success_up"]:
        return 0
    vx, vy, wz = ALL_CMDS[r["cmd_tag"]]
    v = (vx * vx + vy * vy) ** 0.5
    if v >= 0.29 and not r["xy_err"] < 0.5 * v:
        return 0
    if abs(wz) >= 0.4 and not r["wz_err"] < 0.5 * abs(wz):
        return 0
    return 1


def cell_stats(rows: list[dict], boot: bool = True) -> dict:
    for r in rows:
        r["walk_success"] = walk_success(r)
    out = {"n": len(rows)}
    for m in ("success_up", "success", "fell", "task_fail", "walk_success"):
        out[m] = 100 * float(np.mean([r[m] for r in rows]))
    if boot:
        units = defaultdict(lambda: defaultdict(list))
        for r in rows:
            units[r["walker_seed"]][r["block"]].append(r["success_up"])
        u = {w: np.array([100 * np.mean(v) for _, v in sorted(units[w].items())]) for w in units}
        _, lo, hi = hier_boot(u)
        out["success_up_ci"] = [lo, hi]
        out["success_up_per_walker"] = [100 * float(np.mean([r["success_up"] for r in rows if r["walker_seed"] == w]))
                                        for w in (0, 1, 2)]
    fw = [r for r in rows if r["cmd_tag"] in FWD_TAGS]
    if fw:
        out["fwd_success_up"] = 100 * float(np.mean([r["success_up"] for r in fw]))
        out["fwd_dist_m"] = float(np.mean([r["fwd_dist"] for r in fw]))
        out["fwd_vx"] = float(np.mean([r["vx_mean"] for r in fw]))
        sv = [r for r in fw if not r["fell"]]
        out["fwd_cot_survivors"] = float(np.median([r["cot_mech"] for r in sv])) if sv else None
    out["h_mean"] = float(np.mean([r["h_mean"] for r in rows]))
    out["belly_frac"] = float(np.mean([r["belly_frac"] for r in rows]))
    sf = [r["sat_fault"] for r in rows if r.get("sat_fault") is not None]
    out["sat_fault"] = float(np.mean(sf)) if sf else None
    out["sat_healthy"] = float(np.mean([r["sat_healthy"] for r in rows]))
    out["moving_success_up"] = 100 * float(np.mean([r["success_up"] for r in rows if r["cmd_tag"] != "stop"]))
    return out


def main():
    rows = load_all()
    cells = defaultdict(list)
    for r in rows:
        cells[(family(r["arm"]), r["fault"])].append(r)
    stats = {f"{a}|{f}": cell_stats(v) for (a, f), v in sorted(cells.items())}
    fams = sorted({a for a, _ in cells}, key=lambda a: (["Frozen", "Heuristic-A", "Oracle-A"] + list(PRIV)).index(a)
                  if a in ["Frozen", "Heuristic-A", "Oracle-A"] + list(PRIV) else 99)
    faults = sorted({f for _, f in cells}, key=lambda f: (["none"] + RL_GRID + FL_GRID).index(f)
                    if f in ["none"] + RL_GRID + FL_GRID else 99)
    # ---- criterion
    crit = {}
    for f in ["RL_0.35", "RL_0.2", "RL_0.1", "RL_0"]:
        base_ok = all(stats.get(f"{b}|{f}", {}).get("success_up", 100) < 20 for b in BASE_FAM)
        best = None
        for a in fams:
            if a not in PRIV or f"{a}|{f}" not in stats:
                continue
            s = stats[f"{a}|{f}"]
            c1 = s["success_up"] >= 50 and s["success_up_ci"][0] >= 40
            c2 = sum(x >= 40 for x in s["success_up_per_walker"]) >= 2
            ok = bool(c1 and c2 and base_ok)
            cand = {"arm": a, "success_up": s["success_up"], "ci": s["success_up_ci"],
                    "per_walker": s["success_up_per_walker"], "cond1": bool(c1), "cond2": bool(c2),
                    "cond3_baselines_below_20": bool(base_ok), "passes_1_3": ok}
            if best is None or (ok, s["success_up"]) > (best["passes_1_3"], best["success_up"]):
                best = cand
        crit[f] = best
    passing = [f for f, b in crit.items() if b and b["passes_1_3"]]
    if any(f in ("RL_0.1", "RL_0") for f in passing):
        verdict = "PASS-dead (pending video gate)"
    elif passing:
        verdict = "PASS-saturated (pending video gate)"
    else:
        verdict = "FAIL"
    gate, final_pass = {}, []
    if (RES / "video_gate.json").exists():
        vg = json.load(open(RES / "video_gate.json"))
        for f in passing:
            g = vg.get(f, {})
            ok = g.get("arm", "").split("@")[0] == crit[f]["arm"] and g.get("gate", "").startswith("PASS")
            gate[f] = g.get("gate", "not rendered")
            if ok:
                final_pass.append(f)
        if any(f in ("RL_0.1", "RL_0") for f in final_pass):
            final = "PASS-dead"
        elif final_pass:
            final = "PASS-saturated"
        else:
            final = "FAIL" + (" (conditions 1-3 met at " + ", ".join(passing) + " but voided by the video gate)"
                              if passing else "")
    else:
        final = verdict
    json.dump({"cells": stats, "criterion": crit, "verdict_conditions_1_3": verdict, "passing_faults": passing,
               "video_gate": gate, "final_verdict": final},
              open(RES / "summary.json", "w"), indent=1)
    # ---- markdown tables
    L = ["| controller | " + " | ".join(faults) + " |", "|---|" + "---|" * len(faults)]
    for a in fams:
        cellsx = []
        for f in faults:
            s = stats.get(f"{a}|{f}")
            cellsx.append("" if s is None else f"{s['success_up']:.1f} / {s['fell']:.1f} / {s['task_fail']:.1f}")
        L.append(f"| {a} | " + " | ".join(cellsx) + " |")
    L += ["", "_cells: success_up % / falls % / task failure %; 384 episodes per cell (3 walkers x 8 blocks x 16 "
          "commands), seeds 78100-78107_", ""]
    L += ["Exploratory (post hoc) **walk_success** % (success_up AND >= 50 % of every commanded component achieved):", "",
          "| controller | " + " | ".join(faults) + " |", "|---|" + "---|" * len(faults)]
    for a in fams:
        L.append(f"| {a} | " + " | ".join("" if stats.get(f"{a}|{f}") is None else
                                          f"{stats[f'{a}|{f}']['walk_success']:.1f}" for f in faults) + " |")
    L += [""]
    L += ["| controller | fault | success_up [95 % CI] | per walker | success (no guard) | fwd success_up | "
          "fwd dist m | fwd vx | CoT (fwd, survivors) | h mean | belly | sat faulty leg | sat healthy |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in fams:
        for f in faults:
            s = stats.get(f"{a}|{f}")
            if s is None:
                continue
            ci = s["success_up_ci"]
            pw = "/".join(f"{x:.0f}" for x in s["success_up_per_walker"])
            cot = "-" if s.get("fwd_cot_survivors") is None else f"{s['fwd_cot_survivors']:.2f}"
            sat = "-" if s["sat_fault"] is None else f"{100 * s['sat_fault']:.1f} %"
            L.append(f"| {a} | {f} | {s['success_up']:.1f} [{ci[0]:.1f}, {ci[1]:.1f}] | {pw} | {s['success']:.1f} | "
                     f"{s.get('fwd_success_up', 0):.1f} | {s.get('fwd_dist_m', 0):.2f} | {s.get('fwd_vx', 0):.2f} | "
                     f"{cot} | {s['h_mean']:.3f} | {100 * s['belly_frac']:.1f} % | {sat} | "
                     f"{100 * s['sat_healthy']:.2f} % |")
    L += ["", f"**Criterion (conditions 1-3):** {verdict}; passing faults: {passing or 'none'}",
          f"**Video gate (item 4):** {gate or 'n/a'}", f"**Final stage-1 verdict:** {final}", ""]
    for f, b in crit.items():
        if b:
            L.append(f"* {f}: best privileged = {b['arm']} success_up {b['success_up']:.1f} "
                     f"[{b['ci'][0]:.1f}, {b['ci'][1]:.1f}], per walker {[round(x, 1) for x in b['per_walker']]}; "
                     f"cond1 {b['cond1']} cond2 {b['cond2']} baselines<20 {b['cond3_baselines_below_20']}")
    open(RES / "table.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    figures(stats, fams)


def figures(stats, fams):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (ARCH / "figures").mkdir(exist_ok=True)
    colors = {"Frozen": "#7f7f7f", "Heuristic-A": "#1f77b4", "Oracle-A": "#2ca02c", "Cross-c1": "#d62728",
              "Cross-c1-posture": "#ff9896", "Cross-c1w": "#ff7f0e", "Cross-c2-cmd": "#e377c2", "Resid-c3": "#9467bd",
              "Retrain-c4": "#8c564b"}
    for metric, ylab, fn in (("success_up", "success (upright guard) %", "fig_success_vs_scale.png"),
                             ("walk_success", "walk_success % (exploratory: >= 50 % of command achieved)",
                              "fig_walk_success_vs_scale.png"),
                             ("fell", "falls %", "fig_falls_vs_scale.png")):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, grid, leg in ((axes[0], RL_GRID, "RL"), (axes[1], FL_GRID, "FL")):
            for a in fams:
                xs, ys, lo, hi = [], [], [], []
                for f in grid:
                    s = stats.get(f"{a}|{f}")
                    if s is None:
                        continue
                    xs.append(G_OF[f.split("_")[1]]); ys.append(s[metric])
                    if metric == "success_up":
                        lo.append(s[metric] - s["success_up_ci"][0]); hi.append(s["success_up_ci"][1] - s[metric])
                if not xs:
                    continue
                kw = dict(marker="o", label=a, color=colors.get(a))
                if metric == "success_up":
                    ax.errorbar(xs, ys, yerr=[lo, hi], capsize=3, **kw)
                else:
                    ax.plot(xs, ys, **kw)
            nm = stats.get(f"Frozen|none")
            if nm is not None:
                ax.axhline(nm[metric], color="k", ls=":", lw=1, label="Frozen, healthy")
            if metric == "success_up":
                ax.axhline(50, color="r", ls="--", lw=0.8)
                ax.axhline(20, color="b", ls="--", lw=0.8)
                ax.text(0.62, 51, "criterion 50 % = also the 'stand still' ceiling (8/16 commands)", fontsize=7,
                        color="r")
            ax.set_xlabel(f"{leg} torque scale g (kp, kd, torque limit x g)")
            ax.set_title(f"faulty leg {leg}")
            ax.invert_xaxis()
            ax.grid(alpha=0.3)
        axes[0].set_ylabel(ylab)
        hs, ls_ = {}, []
        for ax in axes:
            for h_, l_ in zip(*ax.get_legend_handles_labels()):
                hs.setdefault(l_, h_)
        fig.legend(list(hs.values()), list(hs.keys()), loc="lower center", ncol=min(len(hs), 5), fontsize=8)
        fig.suptitle(f"I3 stage 1 (exploratory): {ylab} vs torque scale, 384 episodes per point")
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.savefig(ARCH / "figures" / fn, dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
