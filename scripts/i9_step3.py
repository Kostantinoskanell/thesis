"""I9 Step 3 analysis (PLAN.md section 4): C1 bar per arm on the main seeds, no-turn classical-fix bar, TOST on falls,
regression bar, E1-v2 energy per arm, learned-fix (c) decision. Writes step3_results.md / .json and a figure.

  python scripts/i9_step3.py --main assets/t1_terrain/i9/main --reg assets/t1_terrain/i9/reg \
     --choice assets/t1_terrain/i9/choice.json --out archive/I9_yaw_wobble/step3
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # torch + other OpenMP runtimes (as i9_step2.py)
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from i9_select import NOTURN, c1_cells  # noqa: E402

ARM = "p_dsnn+scan64+nc"
FLOAT = ["S_star", "S_ema", "S_pi", "S_ema_pi", "S_carry", "S_refit"]
INT = ["S_int8", "S_ema_int8", "S_pi_int8", "S_ema_pi_int8", "S_carry_int8"]
EXTRA_OPS = {"ema": (12, 24), "pi": (3, 10), "carry": (12, 0)}   # (MUL, ADD) at state precision per control step
RNG = np.random.default_rng(0)


def extra_ops(arm):
    m, a = 0, 0
    if "ema" in arm:
        m += EXTRA_OPS["ema"][0]; a += EXTRA_OPS["ema"][1]
    if "_pi" in arm:
        m += EXTRA_OPS["pi"][0]; a += EXTRA_OPS["pi"][1]
    if "carry" in arm:
        m += EXTRA_OPS["carry"][0]; a += EXTRA_OPS["carry"][1]
    return m, a


def energy(rates, arm):
    from la_energy import SC_REGS
    from nmc.eval.energy_v2 import ARITH
    from t1s_energy import direct_snn_nj
    e = direct_snn_nj(ARM, rates, SC_REGS)["e_nj"]
    s_add, s_mul = ARITH[SC_REGS.state_prec]
    m, a = extra_ops(arm)
    return e + (m * s_mul + a * s_add) * 1e-3


def tost_falls(df, arm, ref="S_star", margin=0.02, B=10000):
    a = df[df.arm == arm].sort_values(["cell", "cmd", "env"]).fall.to_numpy(float)
    b = df[df.arm == ref].sort_values(["cell", "cmd", "env"]).fall.to_numpy(float)
    d = a - b
    bs = d[RNG.integers(0, len(d), (B, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [5, 95])
    return dict(diff=float(d.mean()), ci90=[float(lo), float(hi)], margin=margin,
                equivalent=bool(lo > -margin and hi < margin))


def boot_ratio(a, b, B=4000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra = a[RNG.integers(0, len(a), (B, len(a)))].mean(1)
    rb = b[RNG.integers(0, len(b), (B, len(b)))].mean(1)
    return list(np.percentile(ra / rb, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--reg", required=True)
    ap.add_argument("--choice", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(Path(a.main) / "main.csv")
    df = df[df.tag == "i9main_9103"]
    rates = json.load(open(Path(a.main) / "rates.json"))
    choice = json.load(open(a.choice))
    arms = [x for x in FLOAT + INT + ["p_mlp_ref"] if x in set(df.arm)]
    m = df[df.n_meas > 0]
    R, md = {}, []
    md += ["# I9 Step 3: fixes on the main seeds (terrain 9103, spawn 9203)", "",
           f"Selected on the tuning seed (`choice.json`): (a) = {choice['choice']['ema']}, (b) = {choice['choice']['pi']}.",
           "C1 protocol: flat + rough_04 x 13 commands x 32 episodes; ratios against the teacher on the same seeds.", "",
           "| arm | C1 cells pass (26) | no-turn yaw cells <= 1.5x (14) | pooled no-turn yaw err | ratio to teacher [95 % CI] | "
           "turn gain +0.5 / +1.0 / -0.5 / -1.0 | planar err | falls | TOST falls vs S_star (90 % CI, margin 0.02) | "
           "energy nJ/step |", "|---|---|---|---|---|---|---|---|---|---|"]
    t_nt = m[(m.arm == "teacher") & m.cmd.isin(NOTURN)].err_wz
    for arm in arms:
        cc = c1_cells(df, arm, fall_max=1 / 32 + 1e-9)
        nt = cc[cc.cmd.isin(NOTURN)]
        g = m[m.arm == arm]
        gnt = g[g.cmd.isin(NOTURN)].err_wz
        gains = [g[g.cmd == c].wz.mean() / w for c, w in (("yawp05", 0.5), ("yawp10", 1.0), ("yawm05", -0.5),
                                                          ("yawm10", -1.0))]
        tst = tost_falls(df, arm) if arm != "S_star" else None
        key = f"i9main_9103|{arm}"
        rr = rates.get(key, {}).get("rates")
        en = energy(rr[:4], arm) if rr else float("nan")
        R[arm] = dict(cells_pass=int(cc.pass_cell.sum()), noturn_yaw_pass=int(nt.pass_wz.sum()),
                      noturn_err=float(gnt.mean()), noturn_ratio=float(gnt.mean() / t_nt.mean()),
                      noturn_ratio_ci=boot_ratio(gnt, t_nt), gains=[float(x) for x in gains],
                      exy=float(g.err_vxy.mean()), falls=int(df[df.arm == arm].fall.sum()), n=int((df.arm == arm).sum()),
                      tost=tst, energy_nj=en, rates=rr, cells=cc.to_dict("records"))
        md.append(f"| {arm} | {R[arm]['cells_pass']} | {R[arm]['noturn_yaw_pass']} | {gnt.mean():.3f} | "
                  f"{R[arm]['noturn_ratio']:.2f} [{R[arm]['noturn_ratio_ci'][0]:.2f}, {R[arm]['noturn_ratio_ci'][1]:.2f}] | "
                  + " / ".join(f"{x:.2f}" for x in gains) + f" | {R[arm]['exy']:.3f} | {R[arm]['falls']}/{R[arm]['n']} | "
                  + (f"{tst['diff']:+.4f} [{tst['ci90'][0]:+.4f}, {tst['ci90'][1]:+.4f}] {'EQ' if tst['equivalent'] else 'not eq.'}"
                     if tst else "-") + f" | {en:.1f} |")
    md.append(f"| teacher | - | - | {t_nt.mean():.3f} | 1.00 | " + " / ".join(
        f"{m[(m.arm == 'teacher') & (m.cmd == c)].wz.mean() / w:.2f}" for c, w in (("yawp05", 0.5), ("yawp10", 1.0),
                                                                                     ("yawm05", -0.5), ("yawm10", -1.0)))
              + f" | {m[m.arm == 'teacher'].err_vxy.mean():.3f} | {int(df[df.arm == 'teacher'].fall.sum())}/"
                f"{int((df.arm == 'teacher').sum())} | - | - |")
    # per-cell yaw ratio table (no-turn), selected arms
    md += ["", "## No-turn yaw-rate ratio to the teacher per cell (bar 1.5)", "",
           "| cell | cmd | " + " | ".join(arms) + " |", "|---|---|" + "---|" * len(arms)]
    for cell in ("flat", "rough_04"):
        for cmd in NOTURN:
            row = []
            for arm in arms:
                c = [x for x in R[arm]["cells"] if x["cell"] == cell and x["cmd"] == cmd]
                row.append(f"{c[0]['ratio_wz']:.2f}" + ("" if c[0]["pass_wz"] else "*") if c else "-")
            md.append(f"| {cell} | {cmd} | " + " | ".join(row) + " |")
    md.append("(* = fails 1.5x)")

    # regression
    rg = pd.read_csv(Path(a.reg) / "reg.csv")
    rg = rg[rg.tag == "i9reg_9104"]
    base = rg[rg.arm == "S_star"].groupby("cell").agg(s=("success", "mean"), f=("fall", "mean"))
    md += ["", "## Regression (T1 protocol, seeds 9104 / 9204, 32 episodes per cell): success / falls", "",
           "| arm | " + " | ".join(base.index) + " | bar (>= S_star - 0.05, falls <= +0.05) |", "|---|" + "---|" * (len(base) + 1)]
    REG = {}
    for arm in [x for x in FLOAT + INT if x in set(rg.arm)]:
        g = rg[rg.arm == arm].groupby("cell").agg(s=("success", "mean"), f=("fall", "mean"), n=("success", "size"))
        ok = all(g.loc[c, "s"] >= base.loc[c, "s"] - 0.05 - 1e-9 and g.loc[c, "f"] <= base.loc[c, "f"] + 0.05 + 1e-9
                 for c in base.index)
        REG[arm] = dict(pass_=bool(ok), cells={c: dict(success=float(g.loc[c, "s"]), fall=float(g.loc[c, "f"]),
                                                       n=int(g.loc[c, "n"])) for c in g.index})
        md.append(f"| {arm} | " + " | ".join(f"{int(round(g.loc[c, 's'] * g.loc[c, 'n']))}/{int(g.loc[c, 'n'])} / "
                                             f"{int(round(g.loc[c, 'f'] * g.loc[c, 'n']))}" for c in base.index)
                  + f" | {'PASS' if ok else 'FAIL'} |")

    # decisions
    dec = {}
    for arm in ("S_ema", "S_pi", "S_ema_pi"):
        if arm not in R:
            continue
        c1 = R[arm]["noturn_yaw_pass"] == 14
        dec[arm] = dict(noturn_14=c1, tost=R[arm]["tost"]["equivalent"], no_regression=REG.get(arm, {}).get("pass_"),
                        classical_fix_numeric=bool(c1 and R[arm]["tost"]["equivalent"] and REG.get(arm, {}).get("pass_")))
    if "S_carry" in R:
        ce = R["S_carry"]["energy_nj"]
        eq_e = all(abs(ce - R[x]["energy_nj"]) / R[x]["energy_nj"] <= 0.02 for x in ("S_ema", "S_pi") if x in R)
        beats = all(R["S_carry"]["cells_pass"] > R[x]["cells_pass"] for x in ("S_ema", "S_pi") if x in R)
        dec["S_carry"] = dict(beats_a_and_b=beats, equal_energy=eq_e, tost=R["S_carry"]["tost"]["equivalent"],
                              no_regression=REG.get("S_carry", {}).get("pass_"),
                              claim_numeric=bool(beats and eq_e and R["S_carry"]["tost"]["equivalent"]
                                                 and REG.get("S_carry", {}).get("pass_")))
    md += ["", "## Decisions (numeric part; the gait / video check is in the README)", "", "```", json.dumps(dec, indent=1), "```"]
    Path(str(out) + "_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    json.dump(dict(arms=R, regression=REG, decisions=dec, choice=choice), open(str(out) + "_results.json", "w"),
              indent=1, default=float)

    # figure: pooled no-turn yaw ratio and C1 cells per arm
    fa = [x for x in arms if x != "p_mlp_ref"] + (["p_mlp_ref"] if "p_mlp_ref" in arms else [])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    y = np.arange(len(fa))
    v = [R[x]["noturn_ratio"] for x in fa]
    err = np.array([[R[x]["noturn_ratio"] - R[x]["noturn_ratio_ci"][0], R[x]["noturn_ratio_ci"][1] - R[x]["noturn_ratio"]]
                    for x in fa]).T
    ax[0].barh(y, v, color=["#7b61ff" if "int8" in x else ("#00b894" if x == "p_mlp_ref" else "#257de0") for x in fa])
    ax[0].errorbar(v, y, xerr=err, fmt="none", ecolor="black", lw=1)
    ax[0].axvline(1.5, color="#f47230", ls="--", lw=1.2, label="bar 1.5 x teacher")
    ax[0].axvline(1.0, color="gray", lw=0.8)
    ax[0].set_yticks(y, fa); ax[0].invert_yaxis(); ax[0].set_xlabel("pooled no-turn yaw-rate error / teacher's")
    ax[0].legend(fontsize=8, frameon=False)
    ax[1].barh(y, [R[x]["cells_pass"] for x in fa], color="#257de0")
    for yy, x in zip(y, fa):
        ax[1].text(R[x]["cells_pass"] + 0.3, yy, f"{R[x]['cells_pass']}/26", va="center", fontsize=8)
    ax[1].set_yticks(y, fa); ax[1].invert_yaxis(); ax[1].set_xlabel("C1 cells passing (of 26)"); ax[1].set_xlim(0, 28)
    for a_ in ax:
        a_.grid(axis="x", alpha=0.25); a_.spines[["top", "right"]].set_visible(False)
    ax[0].set_title("main seeds 9103: no-turn yaw wobble", fontsize=10)
    ax[1].set_title("T1C C1 bar (planar + yaw <= 1.5x teacher, falls <= 1/32)", fontsize=10)
    fig.tight_layout(); fig.savefig(str(out) + "_bars.png", dpi=130); plt.close(fig)
    print("\n".join(md))


if __name__ == "__main__":
    main()
