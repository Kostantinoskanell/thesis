"""D-A figures: memristive pulse-response curves + pilot results (one PNG).

  python scripts/da_figures.py [--csv archive/DA_device_plasticity/episodes_pilot.csv]
Writes archive/DA_device_plasticity/fig_da_pilot.png and pilot_table.md (paired deltas vs the
float frozen net and vs the matched device-programmed frozen arm; "gain retained" = device
e-prop minus its matched frozen, divided by ideal e-prop minus float frozen).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nmc.controllers.eprop_device import pulse_response

OUTD = ROOT / "archive" / "DA_device_plasticity"
# reference categorical palette (dataviz skill, light mode), fixed order
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

ARMS = ["Frozen SNN", "Frozen dev L16 nl2 s2 d5 SNN", "Frozen dev L8 nl3 s5 d5 SNN",
        "e-prop SNN", "e-prop dev L64 SNN", "e-prop dev L16 nl2 s2 d5 SNN",
        "e-prop dev L8 nl3 s5 d5 SNN", "Anchor dev L16 nl2 s2 d5 SNN"]
COL = {"Frozen SNN": "#8f8e88", "Frozen dev L16 nl2 s2 d5 SNN": "#b9b8b1",
       "Frozen dev L8 nl3 s5 d5 SNN": "#d6d5cf", "e-prop SNN": C[0], "e-prop dev L64 SNN": C[2],
       "e-prop dev L16 nl2 s2 d5 SNN": C[1], "e-prop dev L8 nl3 s5 d5 SNN": C[6],
       "Anchor dev L16 nl2 s2 d5 SNN": C[3]}
SHORT = {"Frozen SNN": "Frozen (float)", "Frozen dev L16 nl2 s2 d5 SNN": "Frozen dev L16",
         "Frozen dev L8 nl3 s5 d5 SNN": "Frozen dev L8", "e-prop SNN": "e-prop (ideal)",
         "e-prop dev L64 SNN": "e-prop L64 lin", "e-prop dev L16 nl2 s2 d5 SNN": "e-prop L16 nl2 s2",
         "e-prop dev L8 nl3 s5 d5 SNN": "e-prop L8 nl3 s5",
         "Anchor dev L16 nl2 s2 d5 SNN": "anchor-only L16 nl2 s2"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def sweep(P, nu_p, nu_d, c2c=0.0, rng=None):
    u, tr = np.array([0.0]), [0.0]
    for n in [1] * P + [-1] * P:
        u = pulse_response(u, np.array([n]), P, nu_p, nu_d)
        if c2c:
            u = np.clip(u + rng.normal(0, c2c), 0, 1)
        tr.append(float(u[0]))
    return np.array(tr)


def load_pilot(path):
    per = defaultdict(lambda: defaultdict(list))     # arm -> (net,seed) -> [reached by ep]
    curve = defaultdict(lambda: defaultdict(list))   # arm -> ep -> [reached]
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            per[r["controller"]][(r["net"], r["seed"])].append(int(r["reached"]))
            curve[r["controller"]][int(r["ep"])].append(int(r["reached"]))
    return per, curve


def paired(per, a, b):
    ks = sorted(set(per[a]) & set(per[b]))
    d = np.array([np.mean(per[a][k]) - np.mean(per[b][k]) for k in ks]) * 100
    if len(d) < 2:
        return float("nan"), (float("nan"), float("nan")), len(d)
    from scipy import stats
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), (float(d.mean() - h), float(d.mean() + h)), len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(OUTD / "episodes_pilot.csv"))
    ap.add_argument("--merge", action="store_true",
                    help="rebuild episodes_pilot.csv from the part files: a (e-prop arms) + b "
                         "(Frozen SNN rows ONLY; its 'Frozen dev' rows are invalid, see README) + "
                         "b2 (re-run Frozen dev arms) + c (anchor-only)")
    args = ap.parse_args()
    if args.merge:
        import pandas as pd
        parts = [pd.read_csv(OUTD / "episodes_pilot_a.csv")]
        b = pd.read_csv(OUTD / "episodes_pilot_b.csv")
        parts.append(b[b.controller == "Frozen SNN"])
        for f in ("episodes_pilot_b2.csv", "episodes_pilot_c.csv"):
            if (OUTD / f).exists():
                parts.append(pd.read_csv(OUTD / f))
        pd.concat(parts).to_csv(OUTD / "episodes_pilot.csv", index=False)

    fig, axs = plt.subplots(1, 5, figsize=(21, 4.4), gridspec_kw={"width_ratios": [1.15, 1, 1.25, 1, 1]})
    # (a) pulse-response curves, N = 16
    ax = axs[0]; style(ax)
    P = 15
    for j, nu in enumerate([0, 1, 2, 3, 5]):
        tr = sweep(P, nu, nu)
        ax.plot(np.arange(len(tr)), tr, "-o", ms=2.5, lw=1.6, color=C[j], label=f"nu = {nu}")
    tr = sweep(P, 2, 2, c2c=0.02, rng=np.random.default_rng(1))
    ax.plot(np.arange(len(tr)), tr, lw=1.0, color=INK2, ls=":", label="nu = 2, c2c 2%")
    ax.axvline(P, color=INK2, lw=0.8, ls="--")
    ax.text(P / 2, 1.04, "potentiation", ha="center", fontsize=8, color=INK2)
    ax.text(1.5 * P, 1.04, "depression", ha="center", fontsize=8, color=INK2)
    ax.set_xlabel("pulse number (15 up, then 15 down)", fontsize=9, color=INK)
    ax.set_ylabel("normalised conductance (G-Gmin)/(Gmax-Gmin)", fontsize=9, color=INK)
    ax.set_title("(a) pulse response, N = 16 levels", fontsize=10, color=INK, loc="left")
    ax.set_ylim(-0.03, 1.1)
    ax.legend(fontsize=7, frameon=False, loc="lower center")

    # (b) programming-only effect (verify.json)
    ax = axs[1]; style(ax)
    vj = OUTD / "verify.json"
    if vj.exists():
        rows = json.loads(vj.read_text())["programming"]
        labs = [r["config"].replace("Frozen dev ", "").replace(" SNN", "") for r in rows]
        vals = [100 * (1 - r["agree_mean"]) for r in rows]
        y = np.arange(len(rows))
        ax.barh(y, vals, color=C[0], height=0.6)
        for yy, v in zip(y, vals):
            ax.text(v + 0.3, yy, f"{v:.1f}", va="center", fontsize=7, color=INK2)
        ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xlabel("actions changed by programming alone (%)", fontsize=9, color=INK)
    ax.set_title("(b) programming the pretrained weights", fontsize=10, color=INK, loc="left")

    # (c) pilot success per arm, (d) learning curves / weight drift
    p = Path(args.csv)
    table = []
    if p.exists():
        per, curve = load_pilot(p)
        arms = [a for a in ARMS if a in per]
        ax = axs[2]; style(ax)
        for j, a in enumerate(arms):
            m = np.array([np.mean(v) for v in per[a].values()]) * 100
            ax.bar(j, m.mean(), color=COL[a], width=0.62)
            ax.scatter(np.full(len(m), j) + np.random.default_rng(j).uniform(-0.18, 0.18, len(m)), m,
                       s=10, color=INK, zorder=3, lw=0)
            ax.text(j, m.mean() + 1.0, f"{m.mean():.1f}", ha="center", fontsize=8, color=INK)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([SHORT.get(a, a) for a in arms], rotation=30, ha="right", fontsize=7.5)
        ax.set_ylabel("success (%), unit means (dots = seeds)", fontsize=9, color=INK)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        n_units = len(next(iter(per.values())))
        ax.set_title(f"(c) pilot: dropout 0.20, net 0, {n_units} seeds x 30 eps", fontsize=10,
                     color=INK, loc="left")
        wl = OUTD / "weightlog" / "sensor_0.2"
        k = 0
        for a in arms:
            if a.startswith("Frozen"):
                continue
            fs = sorted(wl.glob(a.replace(" ", "_") + "_net*_seed*.csv")) if wl.exists() else []
            if not fs:
                continue
            drift, pulses = [], []
            for fpath in fs:
                with open(fpath, newline="") as fh:
                    rr = list(csv.DictReader(fh))
                norm0 = float(rr[0]["dW_L0"]) / max(float(rr[0]["dWrel_L0"]), 1e-300)
                key = "dWprog_L0" if "dWprog_L0" in rr[0] else "dW_L0"
                drift.append([float(r[key]) / norm0 for r in rr])
                if "pulses_L0" in rr[0]:
                    c = np.array([float(r["pulses_L0"]) for r in rr]) / (512 * 73)
                    pulses.append(np.diff(np.r_[0.0, c]))
            drift = np.array(drift) * 100
            axs[3].plot(np.arange(drift.shape[1]), drift.mean(0), lw=2, color=COL[a], label=SHORT.get(a, a))
            if pulses:
                pulses = np.array(pulses)
                axs[4].plot(np.arange(pulses.shape[1]), pulses.mean(0), lw=2, color=COL[a],
                            label=SHORT.get(a, a))
            k += 1
        for ax in axs[3:]:
            style(ax)
            ax.set_xlabel("adaptation episode", fontsize=9, color=INK)
            if k:
                ax.legend(fontsize=7, frameon=False)
        axs[3].set_ylabel("||W - W_start|| / ||W0||, input layer (%)", fontsize=9, color=INK)
        axs[3].set_title("(d) drift from the start state (end of episode)", fontsize=10, color=INK, loc="left")
        axs[4].set_ylabel("pulses per device per episode, input layer", fontsize=9, color=INK)
        axs[4].set_title("(e) write activity", fontsize=10, color=INK, loc="left")
        # table
        for a in arms:
            m = np.array([np.mean(v) for v in per[a].values()]) * 100
            d_f = paired(per, a, "Frozen SNN") if a != "Frozen SNN" else (np.nan, (np.nan, np.nan), 0)
            base = "Frozen dev L16 nl2 s2 d5 SNN" if "L16 nl2" in a else (
                "Frozen dev L8 nl3 s5 d5 SNN" if "L8 nl3" in a else "Frozen SNN")
            d_b = paired(per, a, base) if base != a and base in per else (np.nan, (np.nan, np.nan), 0)
            table.append((a, len(m), m.mean(), d_f, base, d_b))
    fig.tight_layout()
    out = OUTD / "fig_da_pilot.png"
    fig.savefig(out, dpi=130)
    print("->", out)
    if table:
        ideal = next((t[3][0] for t in table if t[0] == "e-prop SNN"), np.nan)
        lines = ["| arm | units | success | Δ vs Frozen [95% CI] | matched baseline | Δ vs matched [95% CI] | gain retained |",
                 "|---|---|---|---|---|---|---|"]
        for a, n, m, (df, cif, _), base, (db, cib, _) in table:
            ret = f"{100 * db / ideal:.0f}%" if " dev " in a and not a.startswith("Frozen") and ideal == ideal else "—"
            fs = "—" if df != df else f"{df:+.1f} [{cif[0]:+.1f}, {cif[1]:+.1f}]"
            bs = "—" if db != db else f"{db:+.1f} [{cib[0]:+.1f}, {cib[1]:+.1f}]"
            lines.append(f"| {a} | {n} | {m:.1f}% | {fs} | {SHORT.get(base, base) if bs != '—' else '—'} | {bs} | {ret} |")
        (OUTD / "pilot_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("->", OUTD / "pilot_table.md")


if __name__ == "__main__":
    main()
