"""E1 -- energy model v2 for the navigation layer: memory access + precision.

Re-measures the frozen SNN's per-layer firing rates on closed-loop rollouts (same
condition as M6: sensor dropout 0.20, start beam 8), then evaluates the frozen MLP and
frozen SNN under every scenario in `nmc.eval.energy_v2.DEFAULT_SCENARIOS`, plus the
NeuroBench-style algorithm metrics and the break-even thresholds from Dampfhoffer 2023
(spikes per synapse per inference) and Yan 2024 (per-tick spike rate).

Outputs -> archive/E1_energy_v2/: results.md, fig_energy_v2.png, energy_v2.gif

Run (repo root): python scripts/energy_v2.py [--seeds 3 --eps 8]
"""
from __future__ import annotations

import argparse
import concurrent.futures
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

from nmc.eval.energy_v2 import DEFAULT_SCENARIOS, mlp_energy, snn_energy, BITS
from m6_energy import measure, SNN_FC, SNN_LAYERS, MLP_FC, T

OUT = ROOT / "archive" / "E1_energy_v2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--eps", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--rates-json", default=str(OUT / "rates.json"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rates_path = Path(args.rates_json)
    if rates_path.exists():
        rates = json.loads(rates_path.read_text())
    else:
        seeds = list(range(6000, 6000 + args.seeds))
        eps = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for _, _, _, e in ex.map(measure, ["Frozen SNN"] * len(seeds), seeds,
                                     [True] * len(seeds), [args.eps] * len(seeds)):
                eps.extend(e)
        rates = {"enc": float(np.mean([e["enc_rate"] for e in eps])),
                 "layers": [float(np.mean([e["layer_rates"][i] for e in eps])) for i in range(3)],
                 "mean": float(np.mean([e["mean_rate"] for e in eps])),
                 "n_episodes": len(eps)}
        rates_path.write_text(json.dumps(rates, indent=2))
    pre = [rates["enc"], rates["layers"][0], rates["layers"][1]]

    n_syn_snn = sum(i * o for i, o in SNN_FC)
    synops = sum(i * o * r * T for (i, o), r in zip(SNN_FC, pre))
    macs = sum(i * o for i, o in MLP_FC)

    lines = ["# E1 -- navigation-layer energy, model v2 (memory access + precision)\n",
             f"Frozen SNN firing rates re-measured on {rates['n_episodes']} closed-loop episodes "
             "(sensor dropout 0.20, as M6): encoder "
             f"{rates['enc']:.2%}, hidden-1 {rates['layers'][0]:.2%}, hidden-2 "
             f"{rates['layers'][1]:.2%}, readout {rates['layers'][2]:.2%}; T={T}.\n",
             "## NeuroBench-style algorithm metrics (per decision)\n",
             "| metric | Frozen MLP | Frozen SNN |", "|---|---|---|",
             f"| parameters (weights) | {macs:,} | {n_syn_snn:,} |",
             f"| footprint fp32 / int8 | {macs * 4 / 1024:.0f} KB / {macs / 1024:.0f} KB | "
             f"{n_syn_snn * 4 / 1024:.0f} KB / {n_syn_snn / 1024:.0f} KB |",
             f"| dense ops | {macs:,} MACs | {n_syn_snn * T:,} (T x synapses) |",
             f"| effective ops | {macs:,} MACs | {synops:,.0f} ACs (SynOps) |",
             f"| activation sparsity | ReLU (not measured) | {1 - rates['mean']:.2%} |",
             f"| neuron-state updates | 0 | {sum(SNN_LAYERS) * T:,} |",
             "\n## Break-even checks from the literature\n",
             f"* **Spikes per synapse per inference** (Dampfhoffer 2023 break-even ~0.15-1.38 vs "
             f"a data-reusing ANN): SynOps / synapses = **{synops / n_syn_snn:.3f}**.",
             f"* **SynOps / MACs** = {synops / macs:.3f} (the SNN performs about half as many "
             "synaptic operations as the MLP, not 10x fewer; the 10.4x in M6 comes from AC vs MAC "
             "pricing at fp32).",
             f"* **Per-tick spike rate** (Yan 2024: SNN needs ~5-7% or less vs a quantised ANN at "
             f"T>=5): hidden layers fire {rates['layers'][0]:.2%} / {rates['layers'][1]:.2%} "
             "per tick -- well inside the favourable region; the cost is in T=20 and in "
             "per-tick neuron-state updates, not in spikes.",
             "\n## Per-decision energy under each accounting scenario\n",
             "| scenario | MLP compute | MLP memory | **MLP total** | SNN compute | SNN memory | "
             "**SNN total** | **MLP / SNN** |",
             "|---|---|---|---|---|---|---|---|"]
    rows = []
    for sc in DEFAULT_SCENARIOS:
        m = mlp_energy(MLP_FC, sc)
        s = snn_energy(SNN_FC, pre, SNN_LAYERS, T, sc)
        ratio = m.total_nj / s.total_nj
        rows.append((sc.name, m, s, ratio))
        lines.append(f"| {sc.name} | {m.compute_pj / 1e3:.1f} | {m.memory_pj / 1e3:.1f} | "
                     f"**{m.total_nj:.1f}** | {s.compute_pj / 1e3:.1f} | {s.memory_pj / 1e3:.1f} | "
                     f"**{s.total_nj:.1f}** | **{ratio:.2f}x** "
                     f"{'(SNN cheaper)' if ratio > 1 else '(MLP cheaper)'} |")

    # T sensitivity in the most realistic digital scenario (int8, SRAM)
    sc_int8 = DEFAULT_SCENARIOS[3]
    sc_regs = DEFAULT_SCENARIOS[4]
    lines += ["\n## Sensitivity to the number of timesteps T (int8 scenarios, rates held fixed)\n",
              "Holding per-tick rates fixed while shrinking T is optimistic (fewer ticks usually "
              "need higher rates); this shows where the break-even lies, not a measured result.\n",
              "| T | SNN total, state in SRAM (nJ) | MLP / SNN | SNN total, state in registers (nJ) | MLP / SNN |",
              "|---|---|---|---|---|"]
    m8 = mlp_energy(MLP_FC, sc_int8).total_nj
    t_rows = []
    for t in (1, 2, 4, 5, 8, 10, 20):
        s1 = snn_energy(SNN_FC, pre, SNN_LAYERS, t, sc_int8).total_nj
        s2 = snn_energy(SNN_FC, pre, SNN_LAYERS, t, sc_regs).total_nj
        t_rows.append((t, s1, s2))
        lines.append(f"| {t} | {s1:.1f} | {m8 / s1:.2f}x | {s2:.1f} | {m8 / s2:.2f}x |")

    lines += ["\n## Reading\n",
              "* The published M6 figure (2.4x, fp32 arithmetic only) is the first row. Every "
              "row below it is a more complete accounting.",
              "* Precision matters more than spiking: an int8 MAC (0.23 pJ) is cheaper than the "
              "fp32 accumulate (0.9 pJ) the SNN was charged in M6, so the fair comparison is "
              "int8 MLP vs int8 SNN, not fp32 MLP vs fp32-priced SNN.",
              "* The SNN's dominant cost is the per-tick neuron-state traffic "
              f"({sum(SNN_LAYERS) * T:,} ALIF updates per decision, two state variables each). "
              "Keeping the state in registers (FPGA flip-flops, ASIC latches) is the single "
              "biggest lever, followed by T.",
              "* These are analytical 45 nm estimates. They are not hardware measurements; the "
              "FPGA chapter is where a measured number should replace them.",
              ]
    (OUT / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    # ---- figure: grouped bars per scenario ----
    names = [r[0] for r in rows]
    short = ["v1 fp32\nops only", "fp32\n+SRAM", "fp32 +SRAM\nstate regs", "int8\n+SRAM",
             "int8\nstate regs", "int8 +acc\nRMW", "int8\nDRAM"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r[1].total_nj for r in rows], 0.4, label="Frozen MLP", color="#4C72B0")
    ax.bar(x + 0.2, [r[2].total_nj for r in rows], 0.4, label="Frozen SNN (T=20)", color="#DD8452")
    for i, r in enumerate(rows):
        ax.text(i, max(r[1].total_nj, r[2].total_nj) * 1.15, f"{r[3]:.2f}x", ha="center",
                fontsize=10, fontweight="bold")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=9)
    ax.set_ylabel("energy per decision (nJ, log)")
    ax.set_title("Navigation-layer energy: the SNN advantage under progressively fuller accounting\n"
                 "(label = MLP / SNN; >1 means the SNN is cheaper)", fontsize=11)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_energy_v2.png", dpi=150)
    plt.close(fig)

    # ---- small GIF: one scenario per frame ----
    try:
        import imageio.v2 as imageio
        frames = []
        ymax = max(max(r[1].total_nj, r[2].total_nj) for r in rows) * 3
        ymin = min(min(r[1].total_nj, r[2].total_nj) for r in rows) / 2
        for k in range(1, len(rows) + 1):
            fig, ax = plt.subplots(figsize=(6, 3.2), dpi=90)
            for i, r in enumerate(rows[:k]):
                ax.bar(i - 0.2, r[1].total_nj, 0.4, color="#4C72B0")
                ax.bar(i + 0.2, r[2].total_nj, 0.4, color="#DD8452")
                ax.text(i, max(r[1].total_nj, r[2].total_nj) * 1.2, f"{r[3]:.2f}x",
                        ha="center", fontsize=8)
            ax.set_yscale("log")
            ax.set_ylim(ymin, ymax)
            ax.set_xlim(-0.6, len(rows) - 0.4)
            ax.set_xticks(range(len(rows)))
            ax.set_xticklabels(short, fontsize=6)
            ax.set_title(f"MLP (blue) vs SNN (orange): {short[k - 1].replace(chr(10), ' ')}",
                         fontsize=9)
            ax.set_ylabel("nJ / decision", fontsize=8)
            fig.tight_layout()
            fig.canvas.draw()
            img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
            frames += [img] * 4
            plt.close(fig)
        frames += [frames[-1]] * 8
        imageio.mimsave(OUT / "energy_v2.gif", frames, duration=0.35, loop=0)
    except Exception as e:  # pragma: no cover
        print("gif skipped:", e)


if __name__ == "__main__":
    main()
