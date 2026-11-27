"""Analyse the S4' steer_bias diagnosis traces (scripts/s4_diagnose.py output).

  python scripts/s4_diag_analysis.py --dir archive/S4_homeostatic_gate/diagnosis
Writes <dir>/diagnosis.md and figures fig_diag_*.png.
"""
from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ONSET_K = 75                    # 3 s x 25 Hz
ACT = ["fwd", "left", "right", "brake"]
DT = 0.04


def md(df, index=True):
    """DataFrame -> markdown table (no tabulate dependency)."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    fmt = lambda v: (f"{v:.4g}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in r.values) + " |")
    return "\n".join(lines)


def load(d):
    out = []
    for f in sorted(glob.glob(str(Path(d) / "trace_*.npz"))):
        m = re.match(r"trace_(\w+?)_(none|steer_bias|cmd_latency|trap)_net(\d)_seed(\d+)\.npz",
                     Path(f).name)
        arm, shift, net, seed = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        z = np.load(f)
        out.append((arm, shift, net, seed, z))
    return out


def looming(z):
    """closing speed of the nearest front obstacle (m/s), per decision; 0 at episode starts."""
    r = z["minr_front"]
    v = np.zeros_like(r)
    same = np.r_[False, z["ep"][1:] == z["ep"][:-1]]
    v[1:] = (r[:-1] - r[1:]) / DT
    v[~same] = 0.0
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    d = Path(args.dir)
    tr = load(d)
    summ = pd.read_csv(d / "summary.csv")
    L = ["# S4' diagnosis: why does ThreshAdapt hurt under steer_bias? (screening units only)\n"]
    # ---------------- A outcomes
    summ["arm"] = summ.arm.str.split().str[0]
    summ["fail"] = np.where(summ.reached == 1, "success",
                            np.where(summ.collision == 1, summ.collision_kind.fillna("") + "_coll",
                                     np.where(summ.steps >= 1499, "timeout", "other")))
    L.append("## A. Outcomes (10 episodes per unit, state carried across episodes)\n")
    tab = summ.groupby(["shift", "arm"]).agg(units=("seed", lambda s: s.size // 10),
                                             success=("reached", "mean")).reset_index()
    fk = summ.groupby(["shift", "arm"]).fail.value_counts(normalize=True).unstack().fillna(0)
    tab = tab.merge(fk.reset_index(), on=["shift", "arm"])
    L.append(md(tab.round(3), index=False) + "\n")
    # ---------------- B per-decision statistics after onset
    rows = []
    for arm, shift, net, seed, z in tr:
        post = z["k"] >= (ONSET_K if shift in ("steer_bias", "cmd_latency") else 0)
        lo = looming(z)
        a = z["a"][post]
        rec = {"arm": arm, "shift": shift, "net": net, "seed": seed, "n": int(post.sum()),
               "rate0": z["rate0"][post].mean(), "rate1": z["rate1"][post].mean(),
               "events": z["events"][post].mean(), "omega": z["omega"][post].mean(),
               "dth0": z["dth0"][post].mean(), "dth1": z["dth1"][post].mean(),
               "adth0": z["adth0"][post].mean(), "adth1": z["adth1"][post].mean(),
               "minr_front": z["minr_front"][post].mean(),
               "loom_gt0.25": np.mean(lo[post] > 0.25), "loom_gt0.4": np.mean(lo[post] > 0.4)}
        for i, nm in enumerate(ACT):
            rec["p_" + nm] = np.mean(a == i)
        if arm == "ThreshAdapt":
            cf = z["a_cf"][post]
            near = z["minr_front"][post]
            rec["disagree"] = np.mean(a != cf)
            for lab, m in (("near<0.8", near < 0.8), ("0.8-1.6", (near >= 0.8) & (near < 1.6)),
                           ("far>1.6", near >= 1.6)):
                rec[f"dis_{lab}"] = np.mean(a[m] != cf[m]) if m.any() else np.nan
                rec[f"n_{lab}"] = int(m.sum())
            # "less avoidance": the unadapted net turns/brakes, the adapted one goes forward
            m = near < 1.0
            rec["cf_turn_a_fwd_near"] = np.mean((cf[m] != 0) & (a[m] == 0)) if m.any() else np.nan
            rec["cf_fwd_a_turn_near"] = np.mean((cf[m] == 0) & (a[m] != 0)) if m.any() else np.nan
            rec["left_when_cf_right"] = np.mean((cf == 2) & (a == 1))
            rec["fwd_when_cf_right"] = np.mean((cf == 2) & (a == 0))
            rec["right_when_cf_other"] = np.mean((cf != 2) & (a == 2))
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(d / "diag_unit_stats.csv", index=False)
    g = df.groupby(["shift", "arm"]).mean(numeric_only=True).drop(columns=["net", "seed"])
    L.append("## B. Per-decision statistics after onset (mean over units)\n")
    cols1 = ["rate0", "rate1", "events", "omega", "minr_front", "p_fwd", "p_left", "p_right",
             "dth0", "dth1", "adth0", "adth1", "loom_gt0.25", "loom_gt0.4"]
    L.append(g[cols1].round(4).pipe(md) + "\n")
    ta = g.xs("ThreshAdapt", level="arm")
    cols2 = [c for c in ["disagree", "dis_near<0.8", "dis_0.8-1.6", "dis_far>1.6",
                         "cf_turn_a_fwd_near", "cf_fwd_a_turn_near", "left_when_cf_right",
                         "fwd_when_cf_right", "right_when_cf_other"] if c in ta]
    L.append("### ThreshAdapt: adapted vs counterfactual (dth = 0) action on the identical input\n")
    L.append(ta[cols2].round(4).pipe(md) + "\n")
    # ---------------- C per-neuron: which neurons drift, and what drives them
    import torch
    from nmc.controllers.snn_v2 import load_snn_v2, snn_v2_path
    W0 = {n: load_snn_v2(snn_v2_path(n))[0].fc[0].weight.detach().double().numpy() for n in (0, 1, 2)}
    chans = {"w_on(39)": [39], "w_off(40)": [40], "h_on(36)": [36], "h_off(37)": [37],
             "near_left(16-31 rays)": list(range(17, 32)), "near_right(1-15)": list(range(1, 16)),
             "near_front(12-20)": list(range(12, 21)),
             "ev_on(41-72)": list(range(41, 73)), "ev_off(73-104)": list(range(73, 105))}
    crow = []
    for arm, shift, net, seed, z in tr:
        if arm != "ThreshAdapt":
            continue
        dth = z["dth_final_L0"]
        rec = {"shift": shift, "net": net, "seed": seed, "mean": dth.mean(),
               "frac_up": np.mean(dth > 0.005), "frac_down": np.mean(dth < -0.005),
               "abs": np.abs(dth).mean()}
        for nm, ch in chans.items():
            w = W0[net][:, ch].sum(1)
            rec["corr " + nm] = np.corrcoef(w, dth)[0, 1]
        crow.append(rec)
    cdf = pd.DataFrame(crow)
    L.append("## C. Final layer-0 threshold shifts per neuron vs the neuron's input weights\n"
             "Pearson r over the 512 layer-0 neurons between final dth_j and the summed input "
             "weight from a channel group (mean over units).\n")
    L.append(cdf.groupby("shift").mean(numeric_only=True).drop(columns=["net", "seed"]).round(3)
             .T.pipe(md) + "\n")
    # ---------------- D looming before terminal events
    lrow = []
    for arm, shift, net, seed, z in tr:
        lo = looming(z)
        sub = summ[(summ.arm == arm) & (summ["shift"] == shift) & (summ.net == net) & (summ.seed == seed)]
        for _, r in sub.iterrows():
            m = z["ep"] == r.ep
            idx = np.where(m)[0]
            last = idx[-25:]
            lrow.append({"arm": arm, "shift": shift, "fail": r.fail,
                         "loom_last1s_mean": lo[last].mean(), "loom_last1s_max": lo[last].max(),
                         "minr_last": z["minr_front"][idx[-1]],
                         "loom_ep_frac>0.25": np.mean(lo[idx] > 0.25)})
    ldf = pd.DataFrame(lrow)
    L.append("## D. Closing speed of the nearest front obstacle in the last second, by outcome\n")
    L.append(ldf.groupby(["shift", "arm", "fail"]).agg(n=("fail", "size"),
                                                       loom_mean=("loom_last1s_mean", "mean"),
                                                       loom_max=("loom_last1s_max", "mean"),
                                                       loom_frac_ep=("loom_ep_frac>0.25", "mean"))
             .round(3).pipe(md) + "\n")
    # ---------------- E time course figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), dpi=90)
    colors = {"none": "#4c72b0", "steer_bias": "#c44e52", "cmd_latency": "#55a868", "trap": "#8172b2"}
    for shift in colors:
        A = [z for arm, sh, n, s, z in tr if arm == "ThreshAdapt" and sh == shift]
        if not A:
            continue
        for key, axi in (("adth0", 0), ("dth0", 1)):
            M = np.full((len(A), 600), np.nan)
            for i, z in enumerate(A):
                m = z["ep"] == 0
                v = z[key][m][:600]
                M[i, :len(v)] = v
            ax[axi].plot(np.arange(600) * DT, np.nanmean(M, 0), color=colors[shift], label=shift)
        D = [df[(df.arm == "ThreshAdapt") & (df["shift"] == shift)]["disagree"].values]
    ax[0].set_title("mean |dth| layer 0, episode 0")
    ax[1].set_title("mean signed dth layer 0, episode 0")
    for a_ in ax[:2]:
        a_.axvline(3.0, color="k", ls=":", lw=0.8)
        a_.set_xlabel("time in episode (s)")
    ax[0].legend(fontsize=8)
    sh = ["none", "steer_bias", "cmd_latency", "trap"]
    bars = [ta.loc[s, ["dis_near<0.8", "dis_0.8-1.6", "dis_far>1.6"]].values if s in ta.index else [0, 0, 0]
            for s in sh]
    x = np.arange(3)
    for i, s in enumerate(sh):
        ax[2].bar(x + i * 0.2 - 0.3, bars[i], 0.2, color=colors[s], label=s)
    ax[2].set_xticks(x, ["front < 0.8 m", "0.8-1.6 m", "> 1.6 m"])
    ax[2].set_title("P(adapted action != dth=0 action)")
    fig.tight_layout()
    fig.savefig(d / "fig_diag_dth_disagreement.png")
    (d / "diagnosis.md").write_text("\n".join(L))
    fig_mechanism(d)
    print("\n".join(L))




def fig_mechanism(d):
    """Scatter: final layer-0 dth_j vs the neuron's heading-error-OFF input weight, steer_bias vs none."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from nmc.controllers.snn_v2 import load_snn_v2, snn_v2_path
    W = {n: load_snn_v2(snn_v2_path(n))[0].fc[0].weight.detach().double().numpy() for n in (0, 1, 2)}
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4), dpi=90, sharey=True)
    for a_, sh, col in ((ax[0], "none", "#4c72b0"), (ax[1], "steer_bias", "#c44e52")):
        xs, ys = [], []
        for f in sorted(Path(d).glob(f"trace_ThreshAdapt_{sh}_net*_seed*.npz")):
            n = int(f.name.split("_net")[1][0])
            z = np.load(f)
            xs.append(W[n][:, 37]); ys.append(z["dth_final_L0"])
        x, y = np.concatenate(xs), np.concatenate(ys)
        a_.scatter(x, y, s=3, alpha=0.35, color=col)
        a_.set_title(f"{sh}: r = {np.corrcoef(x, y)[0, 1]:+.2f} (6 units x 512 neurons)", fontsize=9)
        a_.set_xlabel("input weight from heading-error OFF channel")
        a_.axhline(0, color="k", lw=0.6)
    ax[0].set_ylabel("final layer-0 dth_j")
    fig.tight_layout()
    fig.savefig(Path(d) / "fig_diag_mechanism.png")


if __name__ == "__main__":
    main()
