"""T1C analysis: C1 command tracking (pre-set bar, PLAN.md) and C3 int8 check (pre-set bar), from the raw CSVs.

  python scripts/t1c_analyze.py c1 --csv assets/t1_terrain/t1c/c1/c1.csv --out archive/T1C_walker_checks/c1
  python scripts/t1c_analyze.py c3 --csv assets/t1_terrain/t1c/c3/c3.csv --out archive/T1C_walker_checks/c3
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

TERR = ["flat", "rough_04", "slope_up_20", "stairs_up_10", "stairs_down_10"]
CMDS = ["fwd03", "fwd06", "fwd10", "bwd03", "bwd06", "latp03", "latm03", "yawp05", "yawm05", "yawp10", "yawm10",
        "fwdyawp", "fwdyawm"]
ARMS = ["S_star", "teacher", "p_mlp_ref"]
COL = {"S_star": "#257de0", "teacher": "#f47230", "p_mlp_ref": "#00b894"}
RNG = np.random.default_rng(0)


def boot_ratio(a, b, B=4000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return (np.nan, np.nan)
    ra = a[RNG.integers(0, len(a), (B, len(a)))].mean(1)
    rb = b[RNG.integers(0, len(b), (B, len(b)))].mean(1)
    r = ra / rb
    return tuple(np.percentile(r, [2.5, 97.5]))


def c1(csv, out):
    df = pd.read_csv(csv)
    df = df[df.tag == "c1_7101"]
    rows = []
    for (arm, cell, cmd), g in df.groupby(["arm", "cell", "cmd"]):
        m = g[g.n_meas > 0]
        c = g.iloc[0]
        r = dict(arm=arm, cell=cell, cmd=cmd, cmd_vx=c.cmd_vx, cmd_vy=c.cmd_vy, cmd_wz=c.cmd_wz, n=len(g),
                 n_meas=len(m), falls=int(g.fall.sum()), fall_rate=g.fall.mean(),
                 survival=1 - g.fall.mean(), t_alive_s=(g.alive_steps * 0.02).mean(),
                 win_s=(g.win_steps * 0.02).mean(), left_window=g.left_window.mean(), fall_any20=g.fall_any20.mean(),
                 err_vx=m.err_vx.mean(), err_vy=m.err_vy.mean(), err_wz=m.err_wz.mean(), err_vxy=m.err_vxy.mean(),
                 vx=m.vx.mean(), vy=m.vy.mean(), wz=m.wz.mean(), height=m.height.mean())
        for ax, e in (("vx", "err_vx"), ("vy", "err_vy"), ("wz", "err_wz")):
            cv = abs(c[f"cmd_{ax}"])
            r[f"pct_{ax}"] = 100 * r[e] / cv if cv > 0 else np.nan
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(out + "_cells.csv", index=False)
    # pre-set bar: flat + rough_04, every command: S_star planar & yaw err <= 1.5 x teacher, falls <= 5 %
    bar = []
    for ref in ("teacher",):
        for arm in ("S_star", "p_mlp_ref"):
            for cell in ("flat", "rough_04"):
                for cmd in CMDS:
                    gs = df[(df.arm == arm) & (df.cell == cell) & (df.cmd == cmd) & (df.n_meas > 0)]
                    gt = df[(df.arm == ref) & (df.cell == cell) & (df.cmd == cmd) & (df.n_meas > 0)]
                    ga = df[(df.arm == arm) & (df.cell == cell) & (df.cmd == cmd)]
                    rxy = gs.err_vxy.mean() / gt.err_vxy.mean()
                    rw = gs.err_wz.mean() / gt.err_wz.mean()
                    fr = ga.fall.mean()
                    bar.append(dict(arm=arm, cell=cell, cmd=cmd, err_vxy=gs.err_vxy.mean(), teacher_err_vxy=gt.err_vxy.mean(),
                                    ratio_vxy=rxy, ratio_vxy_ci=boot_ratio(gs.err_vxy, gt.err_vxy),
                                    err_wz=gs.err_wz.mean(), teacher_err_wz=gt.err_wz.mean(), ratio_wz=rw,
                                    ratio_wz_ci=boot_ratio(gs.err_wz, gt.err_wz), fall_rate=fr,
                                    pass_vxy=bool(rxy <= 1.5), pass_wz=bool(rw <= 1.5), pass_fall=bool(fr <= 0.05),
                                    pass_cell=bool(rxy <= 1.5 and rw <= 1.5 and fr <= 0.05)))
    B = pd.DataFrame(bar)
    B.to_csv(out + "_bar.csv", index=False)
    verdict = {arm: dict(cells_passing=int(B[B.arm == arm].pass_cell.sum()), cells=int((B.arm == arm).sum()),
                         PASS=bool(B[B.arm == arm].pass_cell.all()),
                         failing=B[(B.arm == arm) & ~B.pass_cell][["cell", "cmd", "ratio_vxy", "ratio_wz", "fall_rate"]]
                         .round(3).to_dict("records")) for arm in ("S_star", "p_mlp_ref")}
    json.dump(verdict, open(out + "_verdict.json", "w"), indent=1, default=float)
    # markdown
    L = ["# C1 command tracking: results (terrain seed 7101, spawn seed 7201, 32 episodes per cell)", ""]
    L += ["## Pre-set bar (flat + rough_04): S_star vs teacher", "",
          "| cell | cmd | S_star planar err | teacher | ratio [95% CI] | S_star yaw err | teacher | ratio [95% CI] | S_star falls | pass |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, b in B[B.arm == "S_star"].iterrows():
        L.append(f"| {b.cell} | {b.cmd} | {b.err_vxy:.3f} | {b.teacher_err_vxy:.3f} | {b.ratio_vxy:.2f} "
                 f"[{b.ratio_vxy_ci[0]:.2f}, {b.ratio_vxy_ci[1]:.2f}] | {b.err_wz:.3f} | {b.teacher_err_wz:.3f} | "
                 f"{b.ratio_wz:.2f} [{b.ratio_wz_ci[0]:.2f}, {b.ratio_wz_ci[1]:.2f}] | {b.fall_rate:.2f} | "
                 f"{'yes' if b.pass_cell else '**NO**'} |")
    L += ["", f"**S_star: {verdict['S_star']['cells_passing']}/{verdict['S_star']['cells']} cells pass -> "
              f"{'PASS' if verdict['S_star']['PASS'] else 'FAIL'}.** p_mlp_ref (descriptive, same bar): "
              f"{verdict['p_mlp_ref']['cells_passing']}/{verdict['p_mlp_ref']['cells']}.", ""]
    for terr in TERR:
        L += [f"## {terr}", "",
              "| cmd | arm | falls | t alive (s) / window (s) | err vx | err vy | err wz | planar err | % vx | % vy | % wz | achieved (vx, vy, wz) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for cmd in CMDS:
            for arm in ARMS:
                q = R[(R.arm == arm) & (R.cell == terr) & (R.cmd == cmd)]
                if q.empty:
                    continue
                q = q.iloc[0]
                pc = lambda v: "" if np.isnan(v) else f"{v:.0f}%"  # noqa: E731
                L.append(f"| {cmd} | {arm} | {q.falls}/{q.n} | {q.t_alive_s:.1f} / {q.win_s:.1f} | {q.err_vx:.3f} | "
                         f"{q.err_vy:.3f} | {q.err_wz:.3f} | {q.err_vxy:.3f} | {pc(q.pct_vx)} | {pc(q.pct_vy)} | "
                         f"{pc(q.pct_wz)} | ({q.vx:+.2f}, {q.vy:+.2f}, {q.wz:+.2f}) |")
        L.append("")
    open(out + "_results.md", "w", encoding="utf-8").write("\n".join(L))
    figure(R, out + "_tracking.png")
    print(json.dumps(verdict, indent=1, default=float))


def figure(R, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axs = plt.subplots(3, len(TERR), figsize=(17, 8.2), sharey="row")
    x = np.arange(len(CMDS))
    w = 0.27
    for j, terr in enumerate(TERR):
        for i, (met, lab) in enumerate((("err_vxy", "planar velocity error (m/s)"), ("err_wz", "yaw-rate error (rad/s)"),
                                        ("fall_rate", "fall rate"))):
            ax = axs[i, j]
            for k, arm in enumerate(ARMS):
                v = [R[(R.arm == arm) & (R.cell == terr) & (R.cmd == c)][met].mean() for c in CMDS]
                ax.bar(x + (k - 1) * w, v, w * 0.92, color=COL[arm], label=arm, edgecolor="white", linewidth=0.5)
            ax.grid(axis="y", color="#e5e5e5", lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if i == 0:
                ax.set_title(terr, color="#191919")
            if j == 0:
                ax.set_ylabel(lab)
            ax.set_xticks(x, CMDS if i == 2 else [""] * len(CMDS), rotation=60)
    axs[0, 0].legend(frameon=False, loc="upper left")
    fig.suptitle("C1 command tracking (Isaac Lab, 32 episodes per cell, fresh seeds 7101/7201): S_star vs teacher vs p_mlp_ref",
                 color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def c3(csv, out, rates_json=None):
    df = pd.read_csv(csv)
    df = df[df.tag == "c3_7102"]
    cells = ["flat", "rough_04", "slope_up_20", "stairs_up_10", "stairs_up_15"]
    arms = [a for a in ["S_star", "ptq_int8", "qat_int8", "qat_float"] if a in set(df.arm)]
    rows = []
    for arm in arms:
        for c in cells:
            g = df[(df.arm == arm) & (df.cell == c)]
            ad = pd.to_numeric(g.act_dev, errors="coerce")
            rows.append(dict(arm=arm, cell=c, n=len(g), success=g.success.mean(), succ_n=int(g.success.sum()),
                             fall=g.fall.mean(), fall_n=int(g.fall.sum()), act_dev=ad.mean(), err_vxy=g.err_vxy.mean()))
    R = pd.DataFrame(rows)
    R.to_csv(out + "_cells.csv", index=False)
    ver = {}
    for arm in [a for a in ("qat_int8", "ptq_int8", "qat_float") if a in arms]:
        chk = []
        for c in cells:
            f = R[(R.arm == "S_star") & (R.cell == c)].iloc[0]
            q = R[(R.arm == arm) & (R.cell == c)].iloc[0]
            chk.append(dict(cell=c, d_success=q.success - f.success, d_fall=q.fall - f.fall,
                            pass_cell=bool(q.success >= f.success - 0.05 - 1e-9 and q.fall <= f.fall + 0.05 + 1e-9)))
        ver[arm] = dict(PASS=all(x["pass_cell"] for x in chk), cells=chk)
    json.dump(ver, open(out + "_verdict.json", "w"), indent=1, default=float)
    L = ["# C3 int8 check: results (T1 protocol, terrain seed 7102, spawn seed 7202, 32 episodes per cell)", "",
         "success / falls (episodes of 32); act dev = mean |action - float S_star action| on the arm's own states", "",
         "| arm | " + " | ".join(cells) + " | mean act dev |", "|---|" + "---|" * (len(cells) + 1)]
    for arm in arms:
        cs = [f"{int(r.succ_n)}/{r.n} succ, {int(r.fall_n)} falls" for _, r in R[R.arm == arm].iterrows()]
        L.append(f"| {arm} | " + " | ".join(cs) + f" | {R[R.arm == arm].act_dev.mean():.4f} |")
    L += ["", "Pre-set bar (each cell: success >= float - 0.05 and falls <= float + 0.05):", ""]
    for arm, v in ver.items():
        L.append(f"* **{arm}: {'PASS' if v['PASS'] else 'FAIL'}** - " + "; ".join(
            f"{c['cell']} dS {c['d_success']:+.3f} dF {c['d_fall']:+.3f}{'' if c['pass_cell'] else ' (fails)'}"
            for c in v["cells"]))
    open(out + "_results.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["c1", "c3"])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (c1 if a.what == "c1" else c3)(a.csv, a.out)
