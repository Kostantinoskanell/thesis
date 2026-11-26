"""R3 S3 report: motion / event input arms for the spiking student (scripts/wsl_t2_s3.sh).

Reads archive/T2_student_v2/eval_r3.csv (closed loop, paired 150 faulted seeds 30000-30149),
the checkpoints (val acc, selected epoch) and the T2 rounds (input events per decision on
the student-driven training states, faults as recorded).
Writes archive/T2_student_v2/s3_events/results.md, fig_s3_events.png, events.json.

Run (repo root, Windows nmc env): PYTHONIOENCODING=utf-8 python scripts/s3_report.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = ROOT / "archive" / "T2_student_v2" / "s3_events"
CSV = ROOT / "archive" / "T2_student_v2" / "eval_r3.csv"
MLP = "mlp:assets/t2/mlp_r9_motion.pt"
SEEDS = (0, 1, 2)
SPEC = {"sd": "sd:theta=0.01",
        "ego": "ego:theta=0.005,edge_mode=interval,edge=0.05",
        "lgmd": "ego_lgmd:theta=0.005,edge_mode=interval,edge=0.05,theta_l=0.5"}
ARMS = {  # arm -> (label, checkpoint pattern; {sfx} = "" | "_seed1" | "_seed2")
    "control": ("a) no motion input (S1)", "assets/t2/carry/seq_T5_reset_dm{sfx}.pt"),
    "delta": ("b) dense ON/OFF Δ, direct analog", "assets/t2/s3/seq_T5_reset_dm_delta{sfx}.pt"),
    "sd": ("c) sigma-delta events (raw Δ)", "assets/t2/s3/seq_T5_reset_dm_sd{sfx}.pt"),
    "ego": ("d) ego-motion-cancelled events", "assets/t2/s3/seq_T5_reset_dm_ego{sfx}.pt"),
    "lgmd": ("e) d + 8 LGMD looming sectors", "assets/t2/s3/seq_T5_reset_dm_lgmd{sfx}.pt"),
}
S5 = "assets/t2/s5/seq_T5_reset_dm{sfx}_s5r3.pt"
FAMS = ["none", "dropout", "sensor_bias", "sensor_range", "goal_drift"]
COL = {"control": "#8a8a8a", "delta": "#2a78d6", "sd": "#eb6834", "ego": "#1baf7a", "lgmd": "#eda100"}
INK = "#333333"


def sfx(s):
    return "" if s == 0 else f"_seed{s}"


def load():
    by = {}
    for r in csv.DictReader(open(CSV)):
        if 30000 <= int(r["seed"]) < 30150:
            by.setdefault(r["student"], {})[int(r["seed"])] = r
    return by


BY = load()
EVAL = list(range(30000, 30150))


def have(path):
    return len(BY.get("snn:" + path, {})) == 150


def vec(spec, key="reached"):
    rows = BY[spec]
    if key == "dynamic":
        return np.array([rows[s]["kind"] == "dynamic" for s in EVAL], float)
    if key == "static":
        return np.array([rows[s]["kind"] == "static" for s in EVAL], float)
    return np.array([float(rows[s][key]) for s in EVAL])


def fams():
    return np.array([BY[MLP][s]["family"] for s in EVAL])


def paired_ci(a, b, n_boot=10000, seed=0):
    d = a - b
    bs = np.random.default_rng(seed).choice(d, (n_boot, len(d)), replace=True).mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def t_ci(d):
    from scipy import stats
    d = np.asarray(d, float)
    if len(d) < 2:
        return d.mean(), np.nan, np.nan
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - h, d.mean() + h


def fmt(t, scale=100):
    if np.isnan(t[1]):
        return f"{scale * t[0]:+.1f}"
    return f"{scale * t[0]:+.1f} [{scale * t[1]:+.1f}, {scale * t[2]:+.1f}]"


def ck_info(path):
    import torch
    c = torch.load(ROOT / path, weights_only=False, map_location="cpu")
    return float(c["val_acc"]), int(c["selected_epoch"])


def events_on_rounds(rounds=(3, 4, 5, 6, 7, 8, 9)):
    """input events / decision on the student-driven T2 rounds (recorded faults)."""
    f = OUT / "events.json"
    if f.exists():
        return json.loads(f.read_text())
    from nmc.encoding.lidar_events import encode_episode
    from nmc.envs.faults import apply_fault, motion_channels
    from t2_data import fault_from_row
    acc = {k: 0.0 for k in ("n", "delta_nonzero", "delta_sum", "sd", "ego", "lgmd_ev", "lgmd_spk")}
    for r in rounds:
        d = np.load(ROOT / "data" / "t2" / f"round{r}.npz", allow_pickle=True)
        for k in range(len(d["seeds"])):
            m = d["ep"] == k
            fa = fault_from_row(d["fault"][k])
            X = np.stack([apply_fault(o, fa, i) for i, o in enumerate(d["obs"][m])])
            n = len(X)
            acc["n"] += n - 1
            for i in range(1, n):
                mc = motion_channels(X[max(0, i - 7):i + 1, :32])
                acc["delta_nonzero"] += int((mc > 0).sum()); acc["delta_sum"] += float(mc.sum())
            acc["sd"] += int(encode_episode(X, SPEC["sd"], True)[1].sum())
            acc["ego"] += int(encode_episode(X, SPEC["ego"], True)[1].sum())
            E, c = encode_episode(X, SPEC["lgmd"], True)
            spk = int(np.rint(E[:, 64:] * 3).sum())
            acc["lgmd_spk"] += spk; acc["lgmd_ev"] += int(c.sum()) - spk
    n = acc["n"]
    res = {"decisions": int(n), "rounds": list(rounds),
           "dense_delta_nonzero": acc["delta_nonzero"] / n, "dense_delta_sum": acc["delta_sum"] / n,
           "rate_coded_delta_T5": acc["delta_sum"] / n * 0.2 * 5,
           "rate_coded_delta_T20": acc["delta_sum"] / n * 0.2 * 20,
           "sd": acc["sd"] / n, "ego": acc["ego"] / n, "lgmd_events": acc["lgmd_ev"] / n,
           "lgmd_spikes": acc["lgmd_spk"] / n}
    f.write_text(json.dumps(res, indent=1))
    return res


def main():
    md = []
    mlp = vec(MLP)
    fam = fams()
    md.append("# R3 S3 results (generated by scripts/s3_report.py)\n")
    md.append("Closed loop: 150 paired faulted seeds (30000-30149), rows in `../eval_r3.csv`. "
              "Δ = paired difference in pts, percentile bootstrap 95% CI over the 150 evaluation "
              "seeds (10k resamples). Control = the same-seed S1 student without motion input.\n")
    md.append(f"MLP r9 + motion: {100 * mlp.mean():.1f}%, dynamic collisions "
              f"{int(vec(MLP, 'dynamic').sum())}, static {int(vec(MLP, 'static').sum())}.\n")
    # ---- per seed
    md.append("## Per arm and training seed\n")
    md.append("| arm | seed | success | Δ vs same-seed control | Δ vs MLP r9 | dyn. coll. | static coll. | hidden rate | val acc (epoch) |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    per = {}
    for arm, (lab, pat) in ARMS.items():
        for s in SEEDS:
            p = pat.format(sfx=sfx(s))
            if not have(p):
                continue
            sp = "snn:" + p
            y = vec(sp)
            ctl = vec("snn:" + ARMS["control"][1].format(sfx=sfx(s)))
            per[(arm, s)] = sp
            va, ep = ck_info(p)
            md.append(f"| {lab} | {s} | {100 * y.mean():.1f}% | "
                      f"{'—' if arm == 'control' else fmt(paired_ci(y, ctl))} | {fmt(paired_ci(y, mlp))} | "
                      f"{int(vec(sp, 'dynamic').sum())} | {int(vec(sp, 'static').sum())} | "
                      f"{np.mean(vec(sp, 'rate')):.3f} | {va:.3f} ({ep}) |")
    # ---- pooled
    md.append("\n## Pooled over the available training seeds\n")
    md.append("(a) paired bootstrap over evaluation seeds of the seed-averaged success (episode "
              "noise); (b) t-interval over the per-seed differences (training-seed noise; df = n − 1). "
              "Δ dyn = relative change of dynamic collisions vs the control on the same seeds "
              "(bootstrap CI over evaluation seeds of the seed-averaged dynamic-collision indicator).\n")
    md.append("| arm | seeds | per seed | mean ± SD | Δ vs control (a) | Δ vs control (b) | Δ vs MLP r9 (a) | "
              "dyn. coll. / 150 (mean) | Δ dyn vs control (relative) | hidden rate |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    pooled = {}
    rng = np.random.default_rng(1)
    for arm, (lab, pat) in ARMS.items():
        ss = [s for s in SEEDS if (arm, s) in per]
        if not ss:
            continue
        Y = np.stack([vec(per[(arm, s)]) for s in ss])
        C = np.stack([vec(per[("control", s)]) for s in ss])
        Yd = np.stack([vec(per[(arm, s)], "dynamic") for s in ss]).mean(0)
        Cd = np.stack([vec(per[("control", s)], "dynamic") for s in ss]).mean(0)
        idx = rng.integers(0, 150, (10000, 150))
        rel = Yd[idx].sum(1) / np.maximum(Cd[idx].sum(1), 1e-9) - 1
        rel_s = f"{100 * (Yd.sum() / Cd.sum() - 1):+.0f}% [{100 * np.percentile(rel, 2.5):+.0f}, {100 * np.percentile(rel, 97.5):+.0f}]"
        ps = Y.mean(1)
        rate = np.mean([np.mean(vec(per[(arm, s)], "rate")) for s in ss])
        pooled[arm] = dict(seeds=ss, per=ps, Y=Y, dyn=Yd, rate=rate)
        md.append(f"| {lab} | {len(ss)} | {' / '.join(f'{100 * v:.1f}' for v in ps)} | "
                  f"{100 * ps.mean():.1f} ± {100 * ps.std(ddof=1) if len(ss) > 1 else 0:.1f}% | "
                  f"{'—' if arm == 'control' else fmt(paired_ci(Y.mean(0), C.mean(0)))} | "
                  f"{'—' if arm == 'control' else fmt(t_ci(ps - C.mean(1)))} | {fmt(paired_ci(Y.mean(0), mlp))} | "
                  f"{150 * Yd.mean():.1f} | {'—' if arm == 'control' else rel_s} | {rate:.3f} |")
    s5 = [S5.format(sfx=sfx(s)) for s in SEEDS]
    if all(have(p) for p in s5):
        Y5 = np.stack([vec("snn:" + p) for p in s5])
        md.append(f"| reference: S5 round 3 (DAgger, no motion input) | 3 | "
                  f"{' / '.join(f'{100 * v:.1f}' for v in Y5.mean(1))} | {100 * Y5.mean():.1f} ± "
                  f"{100 * Y5.mean(1).std(ddof=1):.1f}% | | | {fmt(paired_ci(Y5.mean(0), mlp))} | "
                  f"{150 * np.stack([vec('snn:' + p, 'dynamic') for p in s5]).mean():.1f} | | |")
    # ---- arm vs arm (seed-matched)
    md.append("\n## Arm vs arm (seed-matched, seed-averaged, bootstrap (a))\n")
    md.append("| contrast | seeds | Δ success |")
    md.append("|---|---|---|")
    for a, b in [("sd", "delta"), ("ego", "delta"), ("ego", "sd"), ("lgmd", "ego"), ("lgmd", "delta")]:
        if a in pooled and b in pooled:
            ss = [s for s in pooled[a]["seeds"] if s in pooled[b]["seeds"]]
            if ss:
                ya = np.stack([vec(per[(a, s)]) for s in ss]).mean(0)
                yb = np.stack([vec(per[(b, s)]) for s in ss]).mean(0)
                md.append(f"| {a} − {b} | {','.join(map(str, ss))} | {fmt(paired_ci(ya, yb))} |")
    # ---- families
    md.append("\n## Success by fault family (%, seed-averaged over the arm's seeds)\n")
    cnt = {f_: int((fam == f_).sum()) for f_ in FAMS}
    md.append("| controller | " + " | ".join(f"{f_} ({cnt[f_]})" for f_ in FAMS) + " | all |")
    md.append("|---|" + "---|" * (len(FAMS) + 1))
    md.append("| MLP r9 + motion | " + " | ".join(f"{100 * mlp[fam == f_].mean():.0f}" for f_ in FAMS)
              + f" | {100 * mlp.mean():.1f} |")
    for arm, P in pooled.items():
        y = P["Y"].mean(0)
        md.append(f"| {ARMS[arm][0]} ({len(P['seeds'])} seeds) | " + " | ".join(
            f"{100 * y[fam == f_].mean():.0f}" for f_ in FAMS) + f" | {100 * y.mean():.1f} |")
    md.append("\nΔ vs control by family (seed-matched, bootstrap):\n")
    md.append("| arm | " + " | ".join(FAMS) + " |")
    md.append("|---|" + "---|" * len(FAMS))
    for arm, P in pooled.items():
        if arm == "control":
            continue
        C = np.stack([vec(per[("control", s)]) for s in P["seeds"]]).mean(0)
        y = P["Y"].mean(0)
        md.append(f"| {arm} | " + " | ".join(fmt(paired_ci(y[fam == f_], C[fam == f_])) for f_ in FAMS) + " |")
    # ---- optional: S5 DAgger on the sigma-delta arm (scripts/t2_s5_chain.sh, S5_EXTRA)
    def c_ck(s, tag):
        return {"r0": f"assets/t2/s3/seq_T5_reset_dm_sd{sfx(s)}.pt"}.get(
            tag, f"assets/t2/s3/s5/seq_T5_reset_dm_sd{sfx(s)}_{tag}.pt")
    s5_ok = [s for s in SEEDS if all(have(c_ck(s, t)) for t in ("r0", "s5r1", "s5r2", "ctrl1", "ctrl2"))]
    if s5_ok:
        md.append("\n## Optional: 2 rounds of SNN-driven DAgger (S5) on arm c\n")
        md.append("Round ids 141-142 / 151-152 / 161-162 (episode seeds 161000-182099). ctrl = the same "
                  "fine-tuning on rounds 0-9 only. Reference: the no-motion S5 chain of the same seed "
                  "after the same number of rounds (`../s5_dagger/`).\n")
        md.append("| seed | round | success | Δ vs round 0 | Δ vs no-new-data ctrl | Δ vs no-motion S5 (same round) | "
                  "Δ vs MLP r9 | dyn. coll. | hidden rate |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        agg = {}
        for s in s5_ok:
            y0 = vec("snn:" + c_ck(s, "r0"))
            for k, tag in ((0, "r0"), (1, "s5r1"), (2, "s5r2")):
                sp = "snn:" + c_ck(s, tag)
                y = vec(sp)
                ref = "snn:" + (ARMS["control"][1].format(sfx=sfx(s)) if k == 0 else S5.format(sfx=sfx(s)).replace("s5r3", f"s5r{k}"))
                ctl = None if k == 0 else vec("snn:" + c_ck(s, f"ctrl{k}"))
                agg.setdefault(k, []).append((y, ctl, vec(ref), vec(sp, "dynamic")))
                md.append(f"| {s} | {k} | {100 * y.mean():.1f}% | {'—' if k == 0 else fmt(paired_ci(y, y0))} | "
                          f"{'—' if ctl is None else fmt(paired_ci(y, ctl))} | {fmt(paired_ci(y, vec(ref)))} | "
                          f"{fmt(paired_ci(y, mlp))} | {int(vec(sp, 'dynamic').sum())} | {np.mean(vec(sp, 'rate')):.3f} |")
        md.append(f"\nSeed-averaged ({len(s5_ok)} seeds; for round 0 the reference is the no-motion S1 control):\n")
        md.append("| round | per seed | mean | Δ vs round 0 | Δ vs ctrl | Δ vs no-motion S5 | Δ vs MLP r9 | dyn. coll. (mean) |")
        md.append("|---|---|---|---|---|---|---|---|")
        Y0 = np.stack([a[0] for a in agg[0]]).mean(0)
        for k in (0, 1, 2):
            Y = np.stack([a[0] for a in agg[k]])
            ym = Y.mean(0)
            C = None if k == 0 else np.stack([a[1] for a in agg[k]]).mean(0)
            Rf = np.stack([a[2] for a in agg[k]]).mean(0)
            md.append(f"| {k} | {' / '.join(f'{100 * v:.1f}' for v in Y.mean(1))} | {100 * ym.mean():.1f}% | "
                      f"{'—' if k == 0 else fmt(paired_ci(ym, Y0))} | {'—' if C is None else fmt(paired_ci(ym, C))} | "
                      f"{fmt(paired_ci(ym, Rf))} | {fmt(paired_ci(ym, mlp))} | "
                      f"{150 * np.stack([a[3] for a in agg[k]]).mean():.1f} |")
        y2 = np.stack([a[0] for a in agg[2]]).mean(0)
        md.append("\nBy family, round 2 (seed-averaged): " + ", ".join(
            f"{f_} {100 * y2[fam == f_].mean():.0f}" for f_ in FAMS) + "\n")
    # ---- events
    ev = events_on_rounds()
    md.append("\n## Input events per decision (T2 rounds 3–9, student-driven states, recorded faults; "
              f"{ev['decisions']} decisions)\n")
    md.append("| input | per decision | vs rate-coded Δ at T = 5 | vs rate-coded Δ at T = 20 |")
    md.append("|---|---|---|---|")
    r5, r20 = ev["rate_coded_delta_T5"], ev["rate_coded_delta_T20"]
    md.append(f"| b) dense Δ: nonzero analog channels (of 64) | {ev['dense_delta_nonzero']:.1f} | | |")
    md.append(f"| rate-coded Δ (p = 0.2·value per tick), expected spikes, T = 5 / T = 20 | {r5:.1f} / {r20:.1f} | 1 | |")
    for k, lab in (("sd", "c) sigma-delta events"), ("ego", "d) ego-cancelled events")):
        md.append(f"| {lab} | {ev[k]:.2f} | {ev[k] / r5:.2f}× | {ev[k] / r20:.2f}× |")
    tot = ev["lgmd_events"] + ev["lgmd_spikes"]
    md.append(f"| e) ego events + LGMD spikes | {ev['lgmd_events']:.2f} + {ev['lgmd_spikes']:.2f} = {tot:.2f} | "
              f"{tot / r5:.2f}× | {tot / r20:.2f}× |")
    (OUT / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    # ---- figure
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), dpi=110)
    names = [a for a in ARMS if a in pooled]
    for i, a in enumerate(names):
        P = pooled[a]
        ax[0].scatter(np.full(len(P["per"]), i) + np.linspace(-0.12, 0.12, len(P["per"])),
                      100 * P["per"], color=COL[a], s=22, zorder=3, edgecolor="white", linewidth=1)
        ax[0].hlines(100 * P["per"].mean(), i - 0.28, i + 0.28, color=INK, lw=2, zorder=4)
        ax[1].bar(i, 150 * P["dyn"].mean(), color=COL[a], width=0.6, alpha=0.85)
    ax[0].axhline(100 * mlp.mean(), color=INK, ls="--", lw=1)
    ax[0].text(len(names) - 0.5, 100 * mlp.mean() + 0.5, "MLP r9 + motion", fontsize=7, ha="right", color=INK)
    ax[1].axhline(vec(MLP, "dynamic").sum(), color=INK, ls="--", lw=1)
    ax[1].text(len(names) - 0.5, vec(MLP, "dynamic").sum() - 1.6, "MLP r9 + motion", fontsize=7, ha="right", color=INK)
    if "control" in pooled:
        ax[1].axhline(0.75 * 150 * pooled["control"]["dyn"].mean(), color=INK, ls=":", lw=1)
        ax[1].text(len(names) - 0.5, 0.75 * 150 * pooled["control"]["dyn"].mean() + 0.5,
                   "plan: −25% vs control", fontsize=7, ha="right", color=INK)
    for a_ in ax[:2]:
        a_.set_xticks(range(len(names))); a_.set_xticklabels([ARMS[a][0][:2] + " " + a for a in names], fontsize=8)
        a_.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylim(55, 90); ax[0].set_ylabel("success under faults (%)")
    ax[0].set_title("closed-loop success (dots = training seeds, bar = mean)", fontsize=9)
    ax[1].set_ylabel("dynamic collisions / 150"); ax[1].set_title("moving-obstacle collisions (seed mean)", fontsize=9)
    labs = ["b) dense Δ\nnonzero ch.", "rate Δ\nT = 5", "c) σΔ", "d) ego", "e) ego\n+ LGMD"]
    vals = [ev["dense_delta_nonzero"], r5, ev["sd"], ev["ego"], tot]
    cols = [COL["delta"], "#bdbdbd", COL["sd"], COL["ego"], COL["lgmd"]]
    ax[2].bar(range(5), vals, color=cols, width=0.6)
    ax[2].axhline(r5 / 2, color=INK, ls=":", lw=1)
    ax[2].text(4.4, 0.6 * max(vals), "dotted line: ½ of the\nrate-coded Δ at T = 5", fontsize=7,
               ha="right", color=INK)
    for i, v in enumerate(vals):
        ax[2].text(i, v + 0.4, f"{v:.1f}", ha="center", fontsize=7, color=INK)
    ax[2].set_xticks(range(5)); ax[2].set_xticklabels(labs, fontsize=7)
    ax[2].set_ylabel("motion input per decision"); ax[2].set_title("input events per decision (training states)", fontsize=9)
    ax[2].spines[["top", "right"]].set_visible(False)
    fig.suptitle("R3 S3: motion input for the spiking student (T = 5, direct + membrane, reset)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_s3_events.png")
    print("wrote", OUT / "results.md", OUT / "fig_s3_events.png")


if __name__ == "__main__":
    main()
