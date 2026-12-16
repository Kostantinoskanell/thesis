"""I9 Step 1 (CPU, no GPU): where does S_star's yaw-rate error come from in the T1C C1 data (c1_raw.csv)?

Per-episode decomposition of the mean |yaw-rate error| e = mean_t |wz_t - c|:
  bias        b = |mean_t wz_t - c|          (a steady turn / under-turn over the episode)
  fluctuation f = e - b  (>= 0)               (lower bound on the within-episode oscillation part; the oscillation
                                              cannot be recovered exactly from episode aggregates)
Tables by terrain x command x arm (mean over 32 episodes; S_star - teacher difference with an episode-bootstrap 95 % CI),
turn gain (achieved / commanded yaw rate) and one figure.

  python scripts/i9_step1.py --csv archive/T1C_walker_checks/data/c1_raw.csv --out archive/I9_yaw_wobble/step1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TERR = ["flat", "rough_04", "slope_up_20", "stairs_up_10", "stairs_down_10"]
NOTURN = ["fwd03", "fwd06", "fwd10", "bwd03", "bwd06", "latp03", "latm03"]
TURN = ["yawp05", "yawm05", "yawp10", "yawm10", "fwdyawp", "fwdyawm"]
CMDS = NOTURN + TURN
ARMS = ["S_star", "teacher", "p_mlp_ref"]
COL = {"S_star": "#257de0", "teacher": "#f47230", "p_mlp_ref": "#00b894"}
RNG = np.random.default_rng(0)


def boot_diff(a, b, B=4000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a[RNG.integers(0, len(a), (B, len(a)))].mean(1) - b[RNG.integers(0, len(b), (B, len(b)))].mean(1)
    return np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.csv)
    df = df[df.n_meas > 0].copy()
    df["bias"] = (df.wz - df.cmd_wz).abs()
    df["fluct"] = (df.err_wz - df.bias).clip(lower=0)
    rows = []
    for (cell, cmd, arm), g in df.groupby(["cell", "cmd", "arm"]):
        c = g.cmd_wz.iloc[0]
        rows.append(dict(cell=cell, cmd=cmd, arm=arm, n=len(g), cmd_wz=c, err_wz=g.err_wz.mean(), bias=g.bias.mean(),
                         fluct=g.fluct.mean(), wz=g.wz.mean(), wz_sd_eps=g.wz.std(),
                         gain=(g.wz.mean() / c) if c != 0 else np.nan, err_vxy=g.err_vxy.mean()))
    R = pd.DataFrame(rows)
    falls = pd.read_csv(a.csv).groupby(["cell", "cmd", "arm"]).fall.sum().rename("falls").reset_index()
    R = R.merge(falls, on=["cell", "cmd", "arm"], how="left")
    R.to_csv(str(out) + "_cells.csv", index=False)

    L = ["# I9 Step 1: S_star's yaw-rate error in the T1C C1 data", "",
         "Source: `archive/T1C_walker_checks/data/c1_raw.csv` (seeds 7101 / 7201, 32 episodes per cell, heading command off). "
         "Errors in rad/s, averaged over the scoring window (t >= 2 s, before leaving the 3.25 m window). "
         "Per episode: err = mean |wz - c|; bias = |mean wz - c|; fluct = err - bias (a lower bound on the oscillating part). "
         "Diff = S_star - teacher with an episode-bootstrap 95 % CI.", ""]
    # 1. no-turn cells, flat + rough_04
    for cell in TERR:
        L += [f"## {cell}", "",
              "| cmd | S_star err | bias | fluct | teacher err | bias | fluct | p_mlp_ref err | bias | fluct | "
              "diff err S-T [95 % CI] | diff fluct S-T [95 % CI] | falls S/T/P |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for cmd in CMDS:
            g = {arm: df[(df.cell == cell) & (df.cmd == cmd) & (df.arm == arm)] for arm in ARMS}
            if any(len(v) == 0 for v in g.values()):
                continue
            r = {arm: R[(R.cell == cell) & (R.cmd == cmd) & (R.arm == arm)].iloc[0] for arm in ARMS}
            de = boot_diff(g["S_star"].err_wz, g["teacher"].err_wz)
            dfl = boot_diff(g["S_star"].fluct, g["teacher"].fluct)
            cells = " | ".join(f"{r[x].err_wz:.3f} | {r[x].bias:.3f} | {r[x].fluct:.3f}" for x in ARMS)
            L.append(f"| {cmd} | {cells} | {r['S_star'].err_wz - r['teacher'].err_wz:+.3f} [{de[0]:+.3f}, {de[1]:+.3f}] | "
                     f"{r['S_star'].fluct - r['teacher'].fluct:+.3f} [{dfl[0]:+.3f}, {dfl[1]:+.3f}] | "
                     f"{int(r['S_star'].falls)}/{int(r['teacher'].falls)}/{int(r['p_mlp_ref'].falls)} |")
        L.append("")
    # 2. pooled summary
    L += ["## Pooled summary (flat + rough_04)", "",
          "| group | arm | err | bias | fluct | fluct share of err |", "|---|---|---|---|---|---|"]
    for grp, cl in (("no-turn (7 cmds)", NOTURN), ("turn (6 cmds)", TURN)):
        for arm in ARMS:
            g = df[df.cell.isin(["flat", "rough_04"]) & df.cmd.isin(cl) & (df.arm == arm)]
            L.append(f"| {grp} | {arm} | {g.err_wz.mean():.3f} | {g.bias.mean():.3f} | {g.fluct.mean():.3f} | "
                     f"{g.fluct.mean() / g.err_wz.mean():.0%} |")
    L += ["", "## All 5 terrains, no-turn cells pooled", "", "| terrain | S_star err / fluct | teacher err / fluct | "
          "p_mlp_ref err / fluct | ratio err S/T |", "|---|---|---|---|---|"]
    for cell in TERR:
        g = {arm: df[(df.cell == cell) & df.cmd.isin(NOTURN) & (df.arm == arm)] for arm in ARMS}
        L.append(f"| {cell} | " + " | ".join(f"{g[x].err_wz.mean():.3f} / {g[x].fluct.mean():.3f}" for x in ARMS) +
                 f" | {g['S_star'].err_wz.mean() / g['teacher'].err_wz.mean():.2f} |")
    # 3. turn gain
    L += ["", "## Turn gain = mean achieved yaw rate / command (all terrains)", "",
          "| cmd | " + " | ".join(f"{t} S/T/P" for t in TERR) + " |", "|---|" + "---|" * len(TERR)]
    for cmd in TURN:
        s = []
        for cell in TERR:
            r = {arm: R[(R.cell == cell) & (R.cmd == cmd) & (R.arm == arm)] for arm in ARMS}
            s.append("/".join(f"{float(r[x].gain.iloc[0]):.2f}" if len(r[x]) else "-" for x in ARMS))
        L.append(f"| {cmd} | " + " | ".join(s) + " |")
    L += ["", "## Episode-level steady yaw bias in no-turn cells (flat + rough_04)",
          "Mean wz (rad/s) and SD across episodes: a consistent sign = a systematic turn, not noise.", "",
          "| cmd | S_star mean wz (sd) | teacher | p_mlp_ref |", "|---|---|---|---|"]
    for cmd in NOTURN:
        g = {arm: df[df.cell.isin(["flat", "rough_04"]) & (df.cmd == cmd) & (df.arm == arm)] for arm in ARMS}
        L.append(f"| {cmd} | " + " | ".join(f"{g[x].wz.mean():+.3f} ({g[x].wz.std():.3f})" for x in ARMS) + " |")
    Path(str(out) + "_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # figure: (1) no-turn err split into bias (solid) + fluct (hatched) per cmd, flat & rough; (2) turn gain
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1]))
    w = 0.26
    for ax, cell in zip(axs[:2], ["flat", "rough_04"]):
        x = np.arange(len(NOTURN))
        for k, arm in enumerate(ARMS):
            r = [R[(R.cell == cell) & (R.cmd == c) & (R.arm == arm)].iloc[0] for c in NOTURN]
            b = np.array([q.bias for q in r]); f = np.array([q.fluct for q in r])
            ax.bar(x + (k - 1) * w, b, w * 0.92, color=COL[arm], label=f"{arm} bias" if cell == "flat" else None)
            ax.bar(x + (k - 1) * w, f, w * 0.92, bottom=b, color=COL[arm], alpha=0.45, hatch="//",
                   edgecolor="white", linewidth=0, label=f"{arm} fluctuation" if cell == "flat" else None)
        ax.set_xticks(x, NOTURN)
        ax.set_title(f"{cell}: no-turn |yaw-rate error| = bias + fluctuation", fontsize=10)
        ax.set_ylabel("rad/s")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(fontsize=7, ncol=2, frameon=False, loc="upper right")
    ax = axs[2]
    TT = ["yawp05", "yawm05", "yawp10", "yawm10"]
    x = np.arange(len(TT))
    for k, arm in enumerate(ARMS):
        gflat = [float(R[(R.cell == "flat") & (R.cmd == c) & (R.arm == arm)].gain.iloc[0]) for c in TT]
        grough = [float(R[(R.cell == "rough_04") & (R.cmd == c) & (R.arm == arm)].gain.iloc[0]) for c in TT]
        ax.bar(x + (k - 1) * w, gflat, w * 0.92, color=COL[arm], label=arm)
        ax.scatter(x + (k - 1) * w, grough, marker="D", s=22, color="black", zorder=3,
                   label="rough_04" if k == 0 else None)
    ax.axhline(1.0, color="gray", lw=1, ls="--")
    ax.set_xticks(x, TT)
    ax.set_title("turn gain = achieved / commanded\n(bars flat, diamonds rough_04)", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(str(out) + "_yaw_split.png", dpi=130)
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
