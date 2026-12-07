"""Publication-grade figure suite for L-RTMA Locomotion & Full-Stack Navigation (5 figures)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch  # Must precede matplotlib on Windows conda
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "xtick.labelsize": 8.4, "ytick.labelsize": 8.5, "legend.fontsize": 8.0,
    "figure.dpi": 180, "axes.spines.top": False, "axes.spines.right": False,
})

COLORS = {
    "Frozen": "#64748b",
    "L-RSTDP": "#d97706",
    "L-Raw-S-RMA": "#f97316",
    "L-ReS-RMA-Shuf": "#94a3b8",
    "L-Re-SMA": "#9333ea",
    "L-ReS-RMA": "#0284c7",
    "L-ReS-RMA-INT8": "#0d9488",
    "L-CNN-RMA": "#e11d48",
    "L-Oracle-TM": "#16a34a",
}

CLABELS = {
    "none": "Nominal\n(safety)",
    "weak_RL_0.6": "Weak RL\n×0.6 (L-B)",
    "weak_FR_0.5": "Weak FR\n×0.5 (L-B)",
    "weak_FL_0.5": "Weak FL\n×0.5",
    "weak_RL_0.35": "Severe RL*\n×0.35",
    "weak_FL_RL_0.6": "Dual FL+RL*\n(E2b asym)",
    "weak_FR_RL_0.55": "Diag FR+RL*\n×0.55",
    "mid_stride_injury": "Mid-Stride*\nInjury Swap",
    "ice_0.15": "Ice Floor\nμ=0.15",
    "payload_4kg": "Payload\n+4 kg",
}


def fig1_task_failure(st: dict, out_dir: Path):
    lo = st["loco"]
    arms = ["Frozen", "L-RSTDP", "L-Raw-S-RMA", "L-ReS-RMA-Shuf",
            "L-Re-SMA", "L-ReS-RMA", "L-ReS-RMA-INT8", "L-CNN-RMA", "L-Oracle-TM"]
    conds = list(CLABELS.keys())
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.6, 7.6), sharex=True)
    xs = np.arange(len(conds))
    w = 0.092
    for i, a in enumerate(arms):
        off = (i - (len(arms) - 1) / 2.0) * w
        tf = [lo["meta"][c][a]["task_fail_pct"] for c in conds]
        fl = [lo["meta"][c][a]["fell_pct"] for c in conds]
        hatch = "//" if a == "L-ReS-RMA-INT8" else None
        ax1.bar(xs + off, tf, width=w * 0.9, label=a, color=COLORS[a], hatch=hatch,
                edgecolor="white" if hatch else "none", lw=0.4, alpha=0.93)
        ax2.bar(xs + off, fl, width=w * 0.9, color=COLORS[a], hatch=hatch,
                edgecolor="white" if hatch else "none", lw=0.4, alpha=0.93)

    ax1.set_ylabel("Task failure rate % (lower = better)")
    ax1.set_title("A. L-B Primary Metric: Task Failure Rate (Fell OR xy_err > 0.35 m/s) Across 10 Conditions",
                  loc="left", fontweight="bold")
    ax1.set_ylim(0, 105); ax1.grid(axis="y", alpha=0.25, ls="--")

    ax2.set_ylabel("Fall rate % (lower = better)")
    ax2.set_title("B. Physical Fall Rate Across 10 Conditions (* = Zero-Shot OOD, Never Seen in Training)",
                  loc="left", fontweight="bold")
    ax2.set_xticks(xs); ax2.set_xticklabels([CLABELS[c] for c in conds])
    ax2.set_ylim(0, 105); ax2.grid(axis="y", alpha=0.25, ls="--")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=9, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("L-RTMA 50 Hz Spiking Quadruped Walker — Task Failure & Falls (96 Paired Episodes / Cell)",
                 fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_dir / "fig_lrtma_task_failure.png", bbox_inches="tight")
    plt.close(fig)


def fig2_forest_and_int8(st: dict, out_dir: Path):
    lo = st["loco"]
    conds = list(CLABELS.keys())
    focus = ["L-RSTDP", "L-Re-SMA", "L-ReS-RMA", "L-ReS-RMA-INT8", "L-CNN-RMA"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 6.2), gridspec_kw={"width_ratios": [2.3, 1.0]}, sharey=True)
    ys = np.arange(len(conds))[::-1]
    ax1.axvline(0, color="#334155", lw=1.0, ls="--")
    ax1.axvspan(-5, 5, color="#e2e8f0", alpha=0.35, label="±5 pt TOST zone")

    offs = np.linspace(-0.28, 0.28, len(focus))
    for off, a in zip(offs, focus):
        ds, lo_e, hi_e = [], [], []
        for c in conds:
            r = lo["task_fail_vs_frozen"][c][a]
            ds.append(r["delta"]); lo_e.append(r["delta"] - r["ci95"][0]); hi_e.append(r["ci95"][1] - r["delta"])
        mk = "D" if a == "L-ReS-RMA-INT8" else "o"
        ax1.errorbar(ds, ys + off, xerr=[lo_e, hi_e], fmt=mk, ms=4.8, elinewidth=1.5, capsize=2.2,
                     color=COLORS[a], label=a)
    ax1.set_yticks(ys); ax1.set_yticklabels([CLABELS[c].replace("\n", " ") for c in conds])
    ax1.set_xlabel("Paired Δ Task Failure vs. Frozen (pts, 95% CI — negative = improvement!)")
    ax1.set_title("A. Paired Task-Failure Reduction vs. Frozen Walker", loc="left", fontweight="bold", pad=24)
    ax1.grid(axis="x", alpha=0.25, ls=":")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, frameon=False, fontsize=8.3)

    # Panel B: INT8 vs Float Parity
    ax2.axvline(0, color="#334155", lw=1.0, ls="--")
    ax2.axvspan(-5, 5, color="#ccfbf1", alpha=0.55, label="±5 pt parity")
    p8 = lo["contrasts"]["INT8_vs_Float"]
    ds2, lo2, hi2 = [], [], []
    for c in conds:
        r = p8[c]
        ds2.append(r["delta"]); lo2.append(r["delta"] - r["ci95"][0]); hi2.append(r["ci95"][1] - r["delta"])
    ax2.errorbar(ds2, ys, xerr=[lo2, hi2], fmt="s", ms=5, elinewidth=1.6, capsize=2.5,
                 color="#0d9488", label="INT8 − Float")
    pi = lo["pooled_int8_vs_float"]
    ax2.set_xlabel("INT8 − Float Δ (pts, 95% CI)")
    ax2.set_title(f"B. FPGA INT8 Parity\nPooled: {pi['delta']:+.2f} [{pi['ci95'][0]:+.2f}, {pi['ci95'][1]:+.2f}]",
                  loc="left", fontweight="bold")
    ax2.set_xlim(-12, 12); ax2.grid(axis="x", alpha=0.25, ls=":")
    ax2.legend(loc="lower right", frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_lrtma_forest_int8.png", bbox_inches="tight")
    plt.close(fig)


def fig3_drift_and_fullstack(st: dict, out_dir: Path):
    """Panel A: Eliminating L-B's unsolved forward heading drift! Panel B: Full-stack Go2NavEnv recovery!"""
    lo = st["loco"]
    fs = st.get("fullstack")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))

    # Panel A: Forward heading drift on weak legs
    d_conds = ["none", "weak_RL_0.6", "weak_FR_0.5", "weak_FL_RL_0.6", "mid_stride_injury"]
    d_arms = ["Frozen", "L-RSTDP", "L-Re-SMA", "L-ReS-RMA", "L-ReS-RMA-INT8", "L-Oracle-TM"]
    xs = np.arange(len(d_conds))
    w = 0.13
    for i, a in enumerate(d_arms):
        vals = [lo["meta"][c][a]["fwd_drift"] for c in d_conds]
        ax1.bar(xs + (i - (len(d_arms) - 1) / 2.0) * w, vals, width=w * 0.9, label=a, color=COLORS[a], alpha=0.92)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["Nominal", "Weak RL\n×0.6", "Weak FR\n×0.5", "Dual FL+RL*\n(E2b)", "Mid-Stride*\nSwap"])
    ax1.set_ylabel("Forward heading drift |ω_z| (rad/s, lower = better)")
    ax1.set_title("A. Eliminating L-B's Unsolved Forward Heading Drift", loc="left", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, ls="--")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.8)

    # Panel B: Full-Stack Navigation (SNN v2 Navigator + L-RTMA Walker!)
    if fs is not None:
        fs_conds = fs["conds"]
        fs_arms = ["Frozen", "L-RSTDP", "L-Re-SMA", "L-ReS-RMA", "L-ReS-RMA-INT8", "L-CNN-RMA", "L-Oracle-TM"]
        xs2 = np.arange(len(fs_conds))
        w2 = 0.115
        for i, a in enumerate(fs_arms):
            vals = []
            for c in fs_conds:
                if a == "Frozen":
                    vals.append(next(iter(fs["reached_vs_frozen"][c].values()))["mean_b"])
                else:
                    vals.append(fs["reached_vs_frozen"][c][a]["mean_a"])
            hatch = "//" if a == "L-ReS-RMA-INT8" else None
            ax2.bar(xs2 + (i - (len(fs_arms) - 1) / 2.0) * w2, vals, width=w2 * 0.9, label=a,
                    color=COLORS[a], hatch=hatch, edgecolor="white" if hatch else "none", alpha=0.93)
        ax2.set_xticks(xs2)
        ax2.set_xticklabels([c.replace("nav_", "").replace("_", "\n") for c in fs_conds])
        ax2.set_ylabel("Full-Stack Goal-Reaching Success (%)")
        ax2.set_ylim(0, 95)
        ax2.set_title("B. Full-Stack Go2NavEnv (SNN v2 + L-RTMA Walker)\nSolving E2b actuator_asym at the Locomotion Layer!",
                      loc="left", fontweight="bold")
        ax2.grid(axis="y", alpha=0.25, ls="--")
        ax2.legend(loc="upper right", ncol=2, fontsize=7.6)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_lrtma_drift_and_fullstack.png", bbox_inches="tight")
    plt.close(fig)


def fig4_midstride_raster(gifs_json: Path, out_dir: Path):
    """High-res live telemetry & 96-ALIF spike raster on unseen 3-phase mid_stride_injury & dual FL+RL."""
    from lrtma_collect import PerEnvBodyShiftBatch
    from lrtma_eval import apply_cond_to_batch, build_loco_episodes, build_walker

    def trace(cond, wseed, tag, ep_seed, arm="L-ReS-RMA"):
        eps = build_loco_episodes(71000, 2)
        ep = next(e for e in eps if e.tag == tag and e.seed == ep_seed)
        env = PerEnvBodyShiftBatch(1)
        pol = build_walker(arm, wseed, 1, 71000 + 17 * wseed, record_traces=True)
        env.reset_env(0, np.random.default_rng(ep.seed), randomize=True)
        env.cmd[0] = ep.cmd
        pol.reset(1)
        ts, et, eh, sp = [], [], [], []
        for t in range(1000):
            e_t = apply_cond_to_batch(env, cond, t)
            obs = env.obs()
            a = pol.act(obs)
            ts.append(t * 0.02); et.append(e_t.copy()); eh.append(pol.last_e_hat[0].copy())
            sp.append(pol.spk_trace[-1][0].copy())
            env.step(a)
        return np.array(ts), np.array(et), np.array(eh), np.array(sp)

    ginfo = json.loads(gifs_json.read_text(encoding="utf-8"))
    by_n = {g["name"]: g for g in ginfo["gifs"]}
    g4 = by_n["gif_04_mid_stride_injury"]
    t1, et1, eh1, sp1 = trace("mid_stride_injury", g4["wseed"], g4["cmd_tag"], g4["ep_seed"])
    g3 = by_n["gif_03_ood_dual_FL_RL"]
    t2, et2, eh2, _ = trace("weak_FL_RL_0.6", g3["wseed"], g3["cmd_tag"], g3["ep_seed"])

    fig = plt.figure(figsize=(13.2, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0], sharex=ax_a)
    ax_c = fig.add_subplot(gs[:, 1])

    ax_a.axvspan(5, 12, color="#fef3c7", alpha=0.55, label="RL ×0.5")
    ax_a.axvspan(12, 20, color="#fee2e2", alpha=0.55, label="FR ×0.5 (swap!)")
    ax_a.plot(t1, et1[:, 3], "k--", lw=1.2, alpha=0.6)
    ax_a.plot(t1, et1[:, 0], "k:", lw=1.2, alpha=0.6)
    ax_a.plot(t1, eh1[:, 3], color="#d97706", lw=2.2, label="est RL")
    ax_a.plot(t1, eh1[:, 0], color="#e11d48", lw=2.2, label="est FR")
    ax_a.plot(t1, eh1[:, 1], color="#0284c7", lw=1.2, alpha=0.7, label="est FL (healthy)")
    ax_a.plot(t1, eh1[:, 2], color="#9333ea", lw=1.2, alpha=0.7, label="est RR (healthy)")
    ax_a.set_ylabel("Predicted leg weakness (1 − g)")
    ax_a.set_ylim(-0.05, 0.85)
    ax_a.set_title("A. Unseen 3-Phase Mid-Stride Leg Injury (Healthy → RL ×0.5 → FR ×0.5)", loc="left", fontweight="bold")
    ax_a.legend(loc="upper left", ncol=3, fontsize=7.6)
    ax_a.grid(alpha=0.25, ls=":")

    nz_t, nz_n = np.nonzero(sp1)
    pos = sp1[nz_t, nz_n] > 0
    ax_b.scatter(t1[nz_t[pos]], nz_n[pos], s=1.8, c="#0284c7", alpha=0.65, marker="|", label="+1 ON")
    ax_b.scatter(t1[nz_t[~pos]], nz_n[~pos], s=1.8, c="#e11d48", alpha=0.65, marker="|", label="-1 OFF")
    ax_b.axhline(32, color="#334155", lw=0.9, ls="--")
    for x in (5, 12):
        ax_b.axvline(x, color="#475569", lw=1.0, ls=":")
    r0 = 100 * np.mean(np.abs(sp1[t1 < 5]))
    r1 = 100 * np.mean(np.abs(sp1[(t1 >= 5) & (t1 < 12)]))
    r2 = 100 * np.mean(np.abs(sp1[t1 >= 12]))
    ax_b.set_title(f"B. Live 96-ALIF Raster (nom {r0:.1f}% → RL {r1:.1f}% → FR {r2:.1f}%)", loc="left", fontweight="bold")
    ax_b.set_xlabel("Episode time (s)"); ax_b.set_ylabel("Neuron idx (0–31 Fast, 32–95 Slow)")
    ax_b.set_ylim(-2, 98); ax_b.legend(loc="upper left", ncol=2, markerscale=2.5, fontsize=7.6)

    # Panel C: Unseen Dual-Leg OOD FL+RL x 0.6 (simultaneous identification of TWO weak legs!)
    for ch, col, nm in ((1, "#0284c7", "FL (weak 0.4)"), (3, "#d97706", "RL (weak 0.4)"),
                        (0, "#e11d48", "FR (healthy 0)"), (2, "#9333ea", "RR (healthy 0)")):
        ax_c.plot(t2, et2[:, ch], "--", color=col, lw=1.2, alpha=0.5)
        ax_c.plot(t2, eh2[:, ch], color=col, lw=2.0, label=nm)
    ax_c.set_title("C. Zero-Shot OOD Dual-Leg Identification (E2b FL+RL ×0.6)\n(Trained ONLY on Single-Leg Faults!)",
                   loc="left", fontweight="bold")
    ax_c.set_xlabel("Episode time (s)"); ax_c.set_ylabel("Predicted leg weakness (1 − g)")
    ax_c.set_ylim(-0.05, 0.75); ax_c.legend(loc="upper right", fontsize=8.5); ax_c.grid(alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(out_dir / "fig_lrtma_midstride_raster.png", bbox_inches="tight")
    plt.close(fig)


def fig5_energy_pareto(st: dict, en: dict, out_dir: Path):
    lo = st["loco"]
    sh = [c for c in CLABELS if c != "none"]
    # Positive = improvement (reduction in task failure!)
    imp = lambda a: -float(np.mean([lo["task_fail_vs_frozen"][c][a]["delta"] for c in sh]))

    pts = [
        ("L-ReS-RMA\n(0 writes, Float)", imp("L-ReS-RMA"), en["methods"]["L-ReS-RMA"]["adapter_nj_shift"], "#0284c7", "o", 150),
        ("L-ReS-RMA-INT8\n(FPGA-Exact)", imp("L-ReS-RMA-INT8"), en["methods"]["L-ReS-RMA"]["adapter_nj_shift"], "#0d9488", "D", 130),
        ("L-Re-SMA\n(896 plast. syn.)", imp("L-Re-SMA"), en["methods"]["L-Re-SMA"]["adapter_nj_shift"], "#9333ea", "s", 130),
        ("L-CNN-RMA\n(1D-CNN, win=25)", imp("L-CNN-RMA"), en["methods"]["L-CNN-RMA"]["adapter_nj_shift"], "#e11d48", "^", 140),
        ("L-RSTDP\n(L-B baseline)", imp("L-RSTDP"), 65.0, "#d97706", "v", 115),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))
    for nm, v, nj, col, mk, sz in pts:
        ax1.scatter(nj, v, s=sz, c=col, marker=mk, edgecolors="black", lw=0.8, zorder=5)
    offs = [(-112, 12), (16, 4), (-115, -26), (-52, 18), (-105, 12)]
    for (nm, v, nj, col, _, _), (dx, dy) in zip(pts, offs):
        ax1.annotate(f"{nm}\n({v:+.1f} pts, {nj:.1f} nJ)", (nj, v), xytext=(dx, dy),
                     textcoords="offset points", fontsize=8.0, color=col, fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.65))
    ax1.axhline(imp("L-Oracle-TM"), color="#16a34a", ls="--", lw=1.4,
                label=f"L-Oracle-TM ceiling ({imp('L-Oracle-TM'):+.1f} pts)")
    ax1.axhline(0, color="#475569", ls=":", lw=1.0)
    ax1.set_xscale("log"); ax1.set_xlim(2.0, 320)
    ax1.set_ylim(min(-6, imp("L-RSTDP") - 5), max(imp("L-Oracle-TM") + 6, 35))
    ax1.set_xlabel("Locomotion Adapter Energy (nJ / 50 Hz step, 45 nm int8, log scale)")
    ax1.set_ylabel("Mean Task-Failure Reduction vs. Frozen (pts, higher = better)")
    ax1.set_title("A. 50 Hz Locomotion Accuracy–Energy Pareto", loc="left", fontweight="bold")
    ax1.legend(loc="lower right", frameon=True); ax1.grid(alpha=0.25, which="both", ls=":")

    # Panel B: FPGA Resource Overhead (Extra BRAM36 & DSP48)
    names_b = ["+L-ReS-RMA\n(0 writes)", "+L-Re-SMA\n(896 plast.)", "+L-CNN-RMA\n(1D-CNN)", "+L-RSTDP\n(76.8k plast.)"]
    brams = [en["methods"]["L-ReS-RMA"]["extra_bram36"], en["methods"]["L-Re-SMA"]["extra_bram36"],
             en["methods"]["L-CNN-RMA"]["extra_bram36"], en["methods"]["L-RSTDP_reference"]["extra_bram36"]]
    dsps = [en["methods"]["L-ReS-RMA"]["extra_dsp48"], en["methods"]["L-Re-SMA"]["extra_dsp48"],
            en["methods"]["L-CNN-RMA"]["extra_dsp48"], en["methods"]["L-RSTDP_reference"]["extra_dsp48"]]
    xb = np.arange(len(names_b))
    ax2.bar(xb - 0.18, brams, width=0.35, color="#0284c7", label="Extra BRAM36")
    ax2.bar(xb + 0.18, dsps, width=0.35, color="#f59e0b", label="Extra DSP48")
    for i, (b, d) in enumerate(zip(brams, dsps)):
        ax2.text(i - 0.18, b + 1.2, f"{b}", ha="center", fontsize=8.5, fontweight="bold", color="#0369a1")
        ax2.text(i + 0.18, d + 1.2, f"{d}", ha="center", fontsize=8.5, fontweight="bold", color="#b45309")
    ax2.set_xticks(xb); ax2.set_xticklabels(names_b, fontsize=8.3)
    ax2.set_ylabel("Extra Zynq-7020 Resources (blocks)")
    ax2.set_ylim(0, max(dsps) + 12)
    ax2.set_title("B. Extra FPGA Resources for 50 Hz Locomotion Adaptation", loc="left", fontweight="bold")
    ax2.legend(loc="upper left"); ax2.grid(axis="y", alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(out_dir / "fig_lrtma_energy_pareto.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--energy", required=True)
    ap.add_argument("--gifs-json", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    st = json.loads((ROOT / args.stats).read_text(encoding="utf-8"))
    en = json.loads((ROOT / args.energy).read_text(encoding="utf-8"))
    fig1_task_failure(st, out_dir)
    fig2_forest_and_int8(st, out_dir)
    fig3_drift_and_fullstack(st, out_dir)
    fig4_midstride_raster(ROOT / args.gifs_json, out_dir)
    fig5_energy_pareto(st, en, out_dir)
    print(f"Generated 5 L-RTMA publication figures in {out_dir}")


if __name__ == "__main__":
    main()
