"""T2 carry study -- tables and figures for archive/T2_student_v2/carry/README.md.

Reads the paired closed-loop rows (archive/T2_student_v2/eval_<tag>.csv; default tags r3 and
carry) and the training histories stored in the checkpoints, and writes into
archive/T2_student_v2/carry/:
  * results.md                 closed-loop table (success, collision, fall, hidden rate) with
                               paired bootstrap 95% CIs vs snn_nomotion_seed0 and mlp_r9_motion
  * fig_training_curves.png    val accuracy (reset / carried state) per epoch, per checkpoint
  * success_vs_T.gif           success vs T with / without carry (~85 dpi, small)

Usage:  python scripts/t2_carry_report.py
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "T2_student_v2" / "carry"
REF_SNN = "snn:assets/t2/snn_nomotion_seed0.pt"
REF_MLP = "mlp:assets/t2/mlp_r9_motion.pt"


def load_rows(tags):
    rows = {}
    for t in tags:
        p = ROOT / "archive" / "T2_student_v2" / f"eval_{t}.csv"
        if not p.exists():
            continue
        with open(p) as fh:
            for r in csv.DictReader(fh):
                rows[(r["student"], int(r["seed"]))] = r
    return rows


def per_student(rows):
    out = {}
    for (s, seed), r in rows.items():
        out.setdefault(s, {})[seed] = r
    return out


def paired_ci(a, b, n_boot=10000, seed=0):
    """Mean of a - b (paired by seed) with a percentile bootstrap 95% CI."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    bs = rng.choice(d, (n_boot, len(d)), replace=True).mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def label(spec):
    names = {REF_SNN: "SNN T=20 reset (snn_nomotion_seed0, old trainer)",
             REF_MLP: "MLP r9 + motion (mlp_r9_motion)",
             "old SNN": "old SNN (A* teacher, M3)",
             "snn:assets/t2/snn_motion_seed0.pt": "SNN T=20 reset + motion (snn_motion_seed0)"}
    if spec in names:
        return names[spec]
    stem = spec.split("/")[-1].replace(".pt", "")
    if stem.startswith("seq_T"):
        T, mode = parse(stem)
        txt = {"carry": "carry (membrane + adaptation)", "carrymem": "carry membrane only",
               "reset": "reset", "reset_long": "reset, old sampling, 30 ep",
               "reset_dm": "reset, direct input + membrane readout",
               "carry_dm": "carry, direct input + membrane readout",
               "reset_dmtet": "reset, direct + membrane + TET"}[mode]
        return f"SNN T={T} {txt}{' (seed ' + stem.split('_seed')[1] + ')' if '_seed' in stem else ''}"
    return stem


def parse(stem):
    """seq_T20_carrymem -> (20, 'carrymem'); a trailing _seedN is dropped."""
    rest = stem.split("_T", 1)[1].split("_seed")[0]
    T, mode = rest.split("_", 1)
    return int(T), mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="r3,carry")
    ap.add_argument("--specs", default="", help="comma list; default = refs + every carry/ ckpt seen")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.tags.split(","))
    by = per_student(rows)
    specs = args.specs.split(",") if args.specs else (
        [REF_MLP, "old SNN", "snn:assets/t2/snn_motion_seed0.pt", REF_SNN]
        + sorted((s for s in by if "/carry/seq_" in s),
                 key=lambda s: (parse(s.split("/")[-1][:-3])[1], -parse(s.split("/")[-1][:-3])[0], s)))
    specs = [s for s in specs if s in by]
    lines = ["| controller | n | success | collision | fall | hidden rate | Δ success vs SNN T=20 "
             "(paired, 95% CI) | Δ vs MLP r9 |", "|---|---|---|---|---|---|---|---|"]
    summary = {}
    for s in specs:
        d = by[s]
        seeds = sorted(d)
        succ = np.array([int(d[k]["reached"]) for k in seeds])
        coll = np.array([int(d[k]["collision"]) for k in seeds])
        fell = np.array([int(d[k]["fell"]) for k in seeds])
        rate = [float(d[k]["rate"]) for k in seeds if d[k]["rate"] not in ("", None)]
        cells = []
        for ref in (REF_SNN, REF_MLP):
            common = [k for k in seeds if k in by.get(ref, {})]
            if s == ref or not common:
                cells.append("—")
                continue
            m, lo, hi = paired_ci([int(d[k]["reached"]) for k in common],
                                  [int(by[ref][k]["reached"]) for k in common])
            cells.append(f"{100 * m:+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}] (n={len(common)})")
        rate_s = f"{np.mean(rate):.4f}" if rate else "—"
        lines.append(f"| {label(s)} | {len(seeds)} | {100 * succ.mean():.1f}% | {100 * coll.mean():.1f}% | "
                     f"{100 * fell.mean():.1f}% | {rate_s} | {cells[0]} | {cells[1]} |")
        summary[s] = (succ.mean(), len(seeds), np.mean(rate) if rate else np.nan)
    # by fault family for the carry checkpoints + refs
    fams = sorted({r["family"] for r in rows.values()})
    lines += ["", "Success by fault family:", "",
              "| controller | " + " | ".join(fams) + " |", "|---|" + "---|" * len(fams)]
    for s in specs:
        d = by[s]
        cells = []
        for f in fams:
            v = [int(r["reached"]) for r in d.values() if r["family"] == f]
            cells.append(f"{100 * np.mean(v):.0f}% ({len(v)})" if v else "—")
        lines.append(f"| {label(s)} | " + " | ".join(cells) + " |")
    # offline training summary from the checkpoints
    import torch
    lines += ["", "Offline (held-out validation episodes; val majority-class accuracy = 0.577; "
              "the seed-1 run uses its own split):", "",
              "| checkpoint | T | encoding / readout | carry | kept epoch | val (run mode) | val reset | "
              "val carried | final-epoch loss |", "|---|---|---|---|---|---|---|---|---|"]
    for p in sorted((ROOT / "assets" / "t2" / "carry").glob("seq_*.pt"),
                    key=lambda q: (parse(q.stem)[1], -parse(q.stem)[0], q.stem)):
        ck = torch.load(p, weights_only=False, map_location="cpu")
        h, se = ck["hist"], ck.get("selected_epoch", len(ck["hist"]["epoch"]) - 1)
        carry = ("yes" if ck.get("carry_adapt", True) else "membrane only") if ck.get("carry") else "no"
        lines.append(f"| {p.stem} | {ck['tsteps']} | {ck.get('encoding', 'rate')} / {ck.get('readout', 'vote')}"
                     f"{' + TET' if ck.get('tet', 0) else ''} | {carry} | {se + 1}/{len(h['epoch'])} | "
                     f"{ck['val_acc']:.3f} | {h['val_reset'][se]:.3f} | {h['val_carry'][se]:.3f} | "
                     f"{h['loss'][-1]:.3f} |")
    ref = torch.load(ROOT / "assets/t2/snn_nomotion_seed0.pt", weights_only=False)
    lines.append(f"| snn_nomotion_seed0 (old trainer) | 20 | rate / vote | no | 12/12 | "
                 f"{ref['hist']['val_acc'][-1]:.3f} | {ref['hist']['val_acc'][-1]:.3f} | — | "
                 f"{ref['hist']['loss'][-1]:.3f} |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    # training curves
    cks = sorted((ROOT / "assets" / "t2" / "carry").glob("seq_*.pt"))
    if cks:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), dpi=110)
        cols = {"carry": "#1f6fb4", "carrymem": "#e67e22", "reset": "#7f7f7f", "reset_long": "#2ca02c",
                "reset_dm": "#8e44ad", "carry_dm": "#16a085", "reset_dmtet": "#c0392b"}
        lss = {20: "-", 10: "--", 5: ":", 2: "-.", 1: (0, (1, 3))}
        for p in cks:
            ck = torch.load(p, weights_only=False, map_location="cpu")
            h = ck["hist"]
            T, mode = parse(p.stem)
            v = h["val_carry"] if ck.get("carry") else h["val_reset"]
            x = np.array(h["epoch"]) + 1
            axes[0].plot(x, v, ls=lss[T], color=cols[mode], marker="o", ms=2.5, lw=1.2, label=p.stem)
            se = ck.get("selected_epoch", len(x) - 1)
            axes[0].plot(x[se], v[se], "*", color=cols[mode], ms=9)
            axes[1].plot(x, h["loss"], ls=lss[T], color=cols[mode], marker="o", ms=2.5, lw=1.2, label=p.stem)
        ref = torch.load(ROOT / "assets/t2/snn_nomotion_seed0.pt", weights_only=False)["hist"]
        axes[0].plot(np.array(ref["epoch"]) + 1, ref["val_acc"], ":", color="k", label="snn_nomotion_seed0 (old)")
        axes[1].plot(np.array(ref["epoch"]) + 1, ref["loss"], ":", color="k", label="snn_nomotion_seed0 (old)")
        axes[0].set_title("val accuracy, run mode (star = kept epoch)", fontsize=9)
        axes[1].set_title("training loss (KL + 0.1 CE; uniform output = 0.33)", fontsize=9)
        for a in axes:
            a.set_xlabel("epoch"); a.grid(alpha=0.3)
        h_, l_ = axes[0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0.2, 1, 1))
        fig.legend(h_, l_, loc="lower center", ncol=5, fontsize=6.5, frameon=False)
        fig.savefig(OUT / "fig_training_curves.png")
        plt.close(fig)

    # success vs T GIF (frame 1: reset only, frame 2: + carry)
    pts = {"reset": {}, "carry": {}, "carrymem": {}, "reset_dm": {}, "carry_dm": {}}
    for s, (m, n, r) in summary.items():
        stem = s.split("/")[-1][:-3]
        if "/carry/seq_" not in s or "_seed" in stem:
            continue
        T, mode = parse(stem)
        if mode in pts:
            pts[mode][T] = (m, n)
    names = {"reset": "rate+vote, reset", "carry": "rate+vote, carry",
             "carrymem": "rate+vote, carry membrane only",
             "reset_dm": "direct+membrane, reset", "carry_dm": "direct+membrane, carry"}
    if any(pts.values()):
        frames = []
        order = (("reset", "#7f7f7f", "s"), ("carry", "#1f6fb4", "o"), ("carrymem", "#e67e22", "^"),
                 ("reset_dm", "#8e44ad", "D"), ("carry_dm", "#16a085", "v"))
        for k in (0, 2, 4):
            fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=85)
            for j, (mode, col, mk) in enumerate(order):
                if j > k:
                    continue
                Ts = sorted(pts[mode])
                if not Ts:
                    continue
                ys = [100 * pts[mode][t][0] for t in Ts]
                ns = [pts[mode][t][1] for t in Ts]
                err = [196 * np.sqrt(max(p, 1e-9) * (1 - p) / n) for p, n in
                       ((pts[mode][t][0], pts[mode][t][1]) for t in Ts)]
                ax.errorbar([t * 1.07 ** (j - 2) for t in Ts], ys, yerr=err, marker=mk, color=col, capsize=3,
                            label=f"{names[mode]} (n={min(ns)}-{max(ns)})")
            if REF_SNN in summary:
                ax.axhline(100 * summary[REF_SNN][0], color="k", ls=":", lw=1,
                           label="snn_nomotion_seed0 (T=20, old trainer)")
            if REF_MLP in summary:
                ax.axhline(100 * summary[REF_MLP][0], color="#c0392b", ls="--", lw=1, label="MLP r9 + motion")
            ax.set_xlabel("ticks per decision T"); ax.set_ylabel("closed-loop success (%)")
            allT = sorted({t for v in pts.values() for t in v})
            ax.set_xscale("log"); ax.set_xticks(allT); ax.set_xticklabels([str(t) for t in allT])
            ax.minorticks_off(); ax.set_ylim(0, 105); ax.grid(alpha=0.3)
            ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
            ax.set_title("T2 students under faults (paired seeds, ±95% binomial)", fontsize=8)
            fig.tight_layout()
            buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
            buf.seek(0)
            from PIL import Image
            frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=64))
        frames[0].save(OUT / "success_vs_T.gif", save_all=True, append_images=frames[1:],
                       duration=[1500, 1500, 4000], loop=0, optimize=True)
        print("gif", (OUT / "success_vs_T.gif").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
