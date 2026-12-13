"""F5: tables of the closed-loop validation (scripts/f5_validate.py results).

Paired comparisons by (walker seed, episode) with scripts/l9_stats.paired (hierarchical bootstrap over walker seeds
then episodes, 10,000 reps; TOST via the 90 % CI). Margins as L9 phase 2a: falls +-5 pts, planar error +-0.03 m/s;
yaw error +-0.03 rad/s (added here).
Run: python scripts/f5_analysis.py [--dir archive/F5_walker_fpga/results]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

from l9_stats import fmt, paired

ARMS = [("float", "float"), ("q8", "q8 (L9 int8 weights, float state)"),
        ("q8s16", "q8+s16 (L9 int8 + int16 state grid)"), ("int_M3_FZ8", "**int (F5 integer-only = the IP)**")]
CATS = {
    "forward": ["fwd0.3", "fwd0.6", "fwd1.0", "fwd0.8"],
    "backward": ["back0.5", "back0.3"],
    "turn": ["yawL0.8", "yawR0.8"],
    "lateral": ["latL0.4", "latR0.4"],
    "stand (stop)": ["stop"],
    "combined / novel": ["arc0.6", "diag0.4/0.3", "arcR0.3", "backarc", "latyaw"],
    "switch": ["switch"],
}


def load(d, tag):
    out = []
    for s in range(3):
        p = os.path.join(d, f"validate_{tag}_s{s}.json")
        if os.path.exists(p):
            out.append(json.load(open(p)))
    return out


def cat_stats(R, tags):
    eps = [e for r in R for e in r["episodes"] if e["tag"] in tags]
    alive = [e for e in eps if not e["fell"]]
    cmd = np.array([e["cmd"] for e in alive]) if alive else np.zeros((0, 3))
    vx = np.array([e["vx_body"] for e in alive]); wz = np.array([e["wz_mean"] for e in alive])
    return dict(n=len(eps), falls=sum(e["fell"] for e in eps),
                xy=float(np.nanmean([e["xy_err"] for e in alive])) if alive else float("nan"),
                wz=float(np.nanmean([e["wz_err"] for e in alive])) if alive else float("nan"),
                vx_cmd=float(cmd[:, 0].mean()) if alive else float("nan"), vx=float(np.nanmean(vx)) if alive else float("nan"),
                wz_cmd=float(cmd[:, 2].mean()) if alive else float("nan"), wz_m=float(np.nanmean(wz)) if alive else float("nan"))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "archive", "F5_walker_fpga", "results"))
    a = ap.parse_args()
    R = {tag: load(a.dir, tag) for tag, _ in ARMS}
    L = []
    L.append("## Closed-loop validation (F5 set: 72 episodes x 3 walkers = 216 per arm)\n")
    L.append("| arm | falls | falls per walker | planar err m/s | yaw err rad/s | height m | min-foot steps Hz | "
             "hidden rate L0/L1/L2 | out rate |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    summ = {}
    for tag, name in ARMS:
        rs = R[tag]
        if not rs:
            continue
        eps = [e for r in rs for e in r["episodes"]]
        al = [e for e in eps if not e["fell"]]
        rates = np.mean([r["rates"] for r in rs], 0)
        mf = np.mean([min(e["touchdown_hz"]) for e in al])
        row = dict(falls=sum(e["fell"] for e in eps), n=len(eps), per=[sum(e["fell"] for e in r["episodes"]) for r in rs],
                   xy=float(np.nanmean([e["xy_err"] for e in al])), wz=float(np.nanmean([e["wz_err"] for e in al])),
                   h=float(np.mean([e["height_mean"] for e in al])), minfoot=float(mf), rates=rates.tolist())
        summ[tag] = row
        L.append(f"| {name} | {row['falls']}/{row['n']} | {'/'.join(map(str, row['per']))} | {row['xy']:.3f} | "
                 f"{row['wz']:.3f} | {row['h']:.3f} | {row['minfoot']:.2f} | "
                 f"{rates[1]:.3f}/{rates[2]:.3f}/{rates[3]:.3f} | {rates[4]:.3f} |")
    L.append("")
    L.append("### Paired differences (95 % CI; ≡ = TOST-equivalent: falls ±5 pts, planar ±0.03 m/s, yaw ±0.03 rad/s)\n")
    L.append("| comparison | Δ falls (pts) | Δ planar err (m/s) | Δ yaw err (rad/s) |")
    L.append("|---|---|---|---|")
    pairs = [("int_M3_FZ8", "float"), ("int_M3_FZ8", "q8s16"), ("int_M3_FZ8", "q8"), ("q8s16", "float"), ("q8", "float")]
    pj = {}
    for A, B in pairs:
        if not (R[A] and R[B]):
            continue
        f = paired(R[A], R[B], "fell", margin=0.05)
        x = paired(R[A], R[B], "xy_err", margin=0.03)
        w = paired(R[A], R[B], "wz_err", margin=0.03)
        pj[f"{A}-{B}"] = dict(fell=f, xy_err=x, wz_err=w)
        L.append(f"| {A} − {B} | {fmt(f, pct=True)} | {fmt(x)} | {fmt(w)} |")
    L.append("")
    L.append("### Tracking per command (survived episodes, pooled over the 3 walkers): falls, planar / yaw error, and "
             "achieved body vx, vy, yaw rate vs the command (the switch schedule changes its command every 4 s, so only "
             "its errors are shown)\n")
    L.append("| command (vx, vy, wz) | " + " | ".join(n.replace("**", "") for _, n in ARMS) + " |")
    L.append("|---|" + "---|" * len(ARMS))
    cats = {}
    order = []
    for r in R[ARMS[0][0]]:
        for e in r["episodes"]:
            if e["tag"] not in order:
                order.append(e["tag"])
    for c in order:
        cells, cmd_s = [], ""
        for tag, _ in ARMS:
            if not R[tag]:
                cells.append("–"); continue
            eps = [e for r in R[tag] for e in r["episodes"] if e["tag"] == c]
            alive = [e for e in eps if not e["fell"]]
            st = dict(n=len(eps), falls=sum(e["fell"] for e in eps),
                      xy=float(np.mean([e["xy_err"] for e in alive])) if alive else float("nan"),
                      wz=float(np.mean([e["wz_err"] for e in alive])) if alive else float("nan"),
                      vx=float(np.mean([e["vx_body"] for e in alive])) if alive else float("nan"),
                      vy=float(np.mean([e["vy_body"] for e in alive])) if alive else float("nan"),
                      wzm=float(np.mean([e["wz_mean"] for e in alive])) if alive else float("nan"))
            cats.setdefault(c, {})[tag] = st
            cm = eps[0]["cmd"]
            cmd_s = f"{c} ({cm[0]:g}, {cm[1]:g}, {cm[2]:g})" if c != "switch" else "switch (schedule)"
            if c == "switch":
                cells.append(f"{st['falls']}/{st['n']}; {st['xy']:.3f} / {st['wz']:.3f}")
            else:
                cells.append(f"{st['falls']}/{st['n']}; {st['xy']:.3f} / {st['wz']:.3f}; "
                             f"{st['vx']:+.2f}, {st['vy']:+.2f}, {st['wzm']:+.2f}")
        L.append(f"| {cmd_s} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("### Decision agreement on the same observation stream (acting arm's closed loop, shadow fed the same obs)\n")
    L.append("| acting arm vs shadow | env-steps | mean \\|Δa\\| (12 joints) | median | p99 of max-joint \\|Δa\\| | "
             "steps with max \\|Δa\\| < 0.05 | < 0.1 | spike-count agreement per neuron L0/L1/L2/L3 | steps with every "
             "L3 neuron equal |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    agree = {}
    for tag, _ in ARMS:
        for r in R[tag]:
            for sh, st in r.get("agreement", {}).items():
                agree.setdefault((tag, sh), []).append(st)
    for (tag, sh), sts in agree.items():
        n = sum(s["n_steps"] for s in sts)
        wavg = lambda k: sum(s[k] * s["n_steps"] for s in sts) / n
        sa = np.sum([np.array(s["spike_agree_layer"]) * s["n_steps"] for s in sts], 0) / n
        se = np.sum([np.array(s["spike_agree_all_equal_frac"]) * s["n_steps"] for s in sts], 0) / n
        row = dict(n=n, mean=wavg("mean_abs_da"), med=wavg("p50_mean_abs_da"), p99=wavg("p99_max_abs_da"),
                   lt05=wavg("frac_steps_max_da_lt_0p05"), lt1=wavg("frac_steps_max_da_lt_0p1"), spk=sa.tolist(),
                   all_eq=se.tolist())
        agree[(tag, sh)] = row
        L.append(f"| {tag} vs {sh} | {n} | {row['mean']:.4f} | {row['med']:.4f} | {row['p99']:.3f} | {100 * row['lt05']:.1f} % | "
                 f"{100 * row['lt1']:.1f} % | {' / '.join(f'{100 * x:.2f}' for x in sa)} % | {100 * se[3]:.1f} % |")
    L.append("")
    ir = [r for r in R["int_M3_FZ8"]]
    if ir:
        L.append("Integer model: saturation events " + ", ".join(str(r["int_saturations"]) for r in ir) +
                 "; observation saturations " + ", ".join(str(r["obs_saturations"]) for r in ir) + " (per walker).")
        rg = {}
        for r in ir:
            for k, v in r["int_ranges"].items():
                rg[k] = [min(rg.get(k, v)[0], v[0]), max(rg.get(k, v)[1], v[1])]
        L.append("Measured ranges (all 216 episodes, all env-steps incl. after a fall): " +
                 ", ".join(f"{k} [{v[0]}, {v[1]}]" for k, v in rg.items()))
    txt = "\n".join(L)
    open(os.path.join(a.dir, "validation_table.md"), "w", encoding="utf-8").write(txt + "\n")
    json.dump(dict(summary=summ, paired=pj, categories=cats, agreement={f"{k[0]}|{k[1]}": v for k, v in agree.items()}),
              open(os.path.join(a.dir, "validation_summary.json"), "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()
