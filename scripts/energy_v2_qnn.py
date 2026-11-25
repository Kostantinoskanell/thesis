"""E1c -- the SNN navigator against its "QNN twin" (Yan et al., arXiv:2409.08290 v6, TCAD).

Pure arithmetic on top of `nmc.eval.energy_v2`; does NOT run the simulator. Uses the
closed-loop firing rates of the frozen T=20 SNN in archive/E1_energy_v2/rates.json.

Yan, Bai, Tang & Wong argue the fair ANN baseline for a rate-coded SNN with T timesteps
is a quantised ANN whose activations have B = ceil(log2(T+1)) bits and the same weight
precision. This script:
  1. prices SNN (int8, state in SRAM / in registers) vs QNN twin vs int8 MLP for
     T in {1, 2, 5, 10, 20};
  2. solves the break-even uniform spike rate (SNN == twin) per T, for both state
     placements and for twin activation sparsity gamma in {0, 0.5, 0.8};
  3. re-implements Yan's per-neuron model, calibrates its one unprinted constant to
     their 5.7% (T=5) and shows why our break-even differs.

Measured rates of the M13 T=5 / T=10 networks are not available yet; if a file
archive/E1_energy_v2/rates_T{T}.json (same format as rates.json) appears, it is used.

Outputs -> archive/E1_energy_v2/: qnn_twin.md, fig_qnn_twin.png, qnn_twin.gif
Run (repo root): python scripts/energy_v2_qnn.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nmc.eval.energy_v2 import (DEFAULT_SCENARIOS, mlp_energy, snn_energy, qnn_twin_energy,
                                snn_breakeven_rate, twin_bits, mul_pj_bx8, mem_pj_per_value,
                                yan_neuron_energy, yan_breakeven, ARITH)

# Layer shapes -- identical to scripts/m6_energy.py (not imported: that module pulls in
# MuJoCo + torch, and this script must stay pure arithmetic).
T_MEAS = 20
SNN_FC = [(73, 512), (512, 512), (512, 64)]
SNN_LAYERS = [512, 512, 64]
MLP_FC = [(37, 512), (512, 512), (512, 4), (512, 1)]   # incl. the 512-weight value head

OUT = ROOT / "archive" / "E1_energy_v2"
TS = (1, 2, 5, 10, 20)
GAMMAS = (0.0, 0.5, 0.8)
YAN_HEADLINE = 0.057
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6b6b6b"

SC_SRAM = DEFAULT_SCENARIOS[3]   # int8 w/acts, int32 acc, int16 state, state in SRAM
SC_REGS = DEFAULT_SCENARIOS[4]   # same, neuron state in registers


def nj(r):
    return r.total_nj


def tot_pj(r):
    return r.compute_pj + r.memory_pj


def twin(T, gamma=0.0, shape="mlp", **kw):
    if shape == "mlp":
        return qnn_twin_energy(MLP_FC, T, SC_SRAM, gamma=gamma, **kw)
    # strict structural twin of the SNN: 73 encoded inputs at b bits, 64 readout, no LN
    return qnn_twin_energy(SNN_FC, T, SC_SRAM, gamma=gamma, in_bits=twin_bits(T),
                           layernorm_dims=(), **kw)


def calibrate_yan_eweight(target=YAN_HEADLINE, T=5):
    lo, hi = 1e-4, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        # break-even rises with E_weight in Yan's model
        lo, hi = (mid, hi) if yan_breakeven(T, e_weight=mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def main():
    rates = json.loads((OUT / "rates.json").read_text())
    pre = [rates["enc"], rates["layers"][0], rates["layers"][1]]
    n_syn = sum(i * o for i, o in SNN_FC)
    synops20 = sum(i * o * r * T_MEAS for (i, o), r in zip(SNN_FC, pre))
    s_meas = synops20 / (T_MEAS * n_syn)          # synapse-weighted presynaptic rate
    spk_per_syn = synops20 / n_syn                 # spikes per synapse per decision
    measured_T = {}
    for T in TS:
        p = OUT / f"rates_T{T}.json"
        if T != T_MEAS and p.exists():
            r = json.loads(p.read_text())
            pr = [r["enc"], r["layers"][0], r["layers"][1]]
            measured_T[T] = sum(i * o * x for (i, o), x in zip(SNN_FC, pr)) / n_syn
    measured_T[T_MEAS] = s_meas

    m8 = mlp_energy(MLP_FC, SC_SRAM)
    chk = qnn_twin_energy(MLP_FC, 20, SC_SRAM, a_bits=8, mul_scaling="int8")

    def snn_at(T, s=None, sc=SC_SRAM):
        rr = pre if s is None else [s] * 3
        return snn_energy(SNN_FC, rr, SNN_LAYERS, T, sc)

    L = ["# E1c -- SNN vs its QNN twin (Yan et al., TCAD 2026)\n",
         "Source: Z. Yan, Z. Bai, K. Tang, W.-F. Wong, *Reconsidering the Energy Efficiency of "
         "Spiking Neural Networks Inference from Analytical Perspectives*, arXiv:2409.08290 v6 "
         "(4 Aug 2026), accepted IEEE TCAD. Used: Theorem 1 (twin activation bits "
         "B = ceil(log2(T+1)), same weight precision), Eqs. 2-3 and 5-8 (per-output-neuron "
         "compute and data movement, cheaper of sparse/dense transfer), Sec. IV-A / Fig. 3 "
         "constants (22 nm: E_ACC = E_CMP = E_SUB = 0.05448 pJ; sparse move 3.0 pJ/bit/hop, "
         "dense move 0.25 pJ/bit/hop, k_hop = 1), headline: T = 5, 4-bit weights, "
         "N_src = 4096, QNN sparsity gamma = 0.8 -> SNN must stay below ~5.7% spike rate; "
         "Sec. V-E sensitivity (3.4-10.8% for +/-50% move energy, 5.4-6.1% for weight energy).\n",
         "Pure arithmetic (`scripts/energy_v2_qnn.py`, model in `src/nmc/eval/energy_v2.py`); "
         f"rates from `rates.json` (frozen T={T_MEAS} SNN, {rates['n_episodes']} closed-loop "
         "episodes). No simulation was run.\n",
         "## Model of the twin (our assumptions)\n",
         "* Twin = same layer shapes as our int8 MLP (37-512-512-4, + 512-weight value head; "
         f"{sum(i * o for i, o in MLP_FC):,} weights), int8 weights, B-bit hidden "
         "activations; input layer fed int8 sensor values (the SNN's encoder also sees raw "
         "values); heads output int8. A strict *structural* twin of the SNN "
         f"(73-512-512-64, {n_syn:,} weights, B-bit encoded input, no LayerNorm) is also "
         "shown.",
         "* B-bit x 8-bit multiply: an array multiplier has (B-1) rows of 8-bit adders; "
         "E_MUL = 0.2 pJ x (B-1)/7 (Horowitz int8 MUL = 0.2 pJ). B = 1 -> the multiply is an "
         "AND that selects the weight, so the MAC is just the accumulate. Accumulate at int32 "
         "(0.1 pJ), as every int8 row of E1 (an int24 register would do; conservative for "
         "the twin). Alternatives (E ~ B/8, or no saving at all) are in the sensitivity table.",
         "* Requantisation to B bits: 1 int16 MUL + 2 int16 ADD per hidden neuron; LayerNorm "
         "at int16, as `mlp_energy`.",
         "* Memory: int8 weights (+ biases) from one SRAM sized to the model, one fetch per "
         "used MAC (same as the int8 MLP row); activations written + read once at 8 KB SRAM "
         "cost **at their own bit-width** (B bits packed).",
         "* gamma = activation sparsity the twin exploits by zero-skipping (MACs and weight "
         "fetches x (1 - gamma) in layers >= 1). gamma = 0 = dense, as our int8 MLP row. "
         "Yan fix gamma = 0.8. **Our MLP's ReLU sparsity has not been measured** "
         "(the MLP is Linear -> LayerNorm -> ReLU, `src/nmc/controllers/mlp.py`; a centred "
         "LayerNorm output gives roughly 50% zeros as a prior), so gamma is a sweep, not a fact.",
         f"* Consistency check: twin with B = 8 and no multiplier saving = {nj(chk):.1f} nJ vs "
         f"int8 MLP row {nj(m8):.1f} nJ (difference = requantisation ops only).",
         "* SNN: unchanged `snn_energy` int8 scenarios (int32 accumulate, ALIF int16 state in "
         "SRAM or in registers, weight fetched per SynOp; spike traffic itself is not "
         "charged, which favours the SNN slightly).\n",
         "## 1. Energy per decision (nJ)\n",
         f"SNN rates are held at the measured T={T_MEAS} **per-tick** rates (synapse-weighted "
         f"presynaptic rate {s_meas:.2%}) for every T. This is **optimistic for small T**: a "
         "network with fewer ticks usually needs higher rates. The *spike-count-conserving* "
         f"column instead keeps the measured {spk_per_syn:.3f} spikes per synapse per decision "
         f"(rate = {spk_per_syn:.3f}/T, a pessimistic-ish bound). Ratio = twin / SNN, > 1 means "
         "the SNN is cheaper.\n",
         "| T | B | int8 MLP | QNN twin (MLP shape) | QNN twin (SNN shape) | SNN, state SRAM "
         "(rates held, optimistic) | ratio | SNN, state regs (rates held, optimistic) | ratio "
         "| SNN, state SRAM, spike count conserved | ratio |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = {}
    for T in TS:
        q = twin(T)
        qs = twin(T, shape="snn")
        s1, s2 = snn_at(T), snn_at(T, sc=SC_REGS)
        s3 = snn_at(T, s=min(1.0, spk_per_syn / T))
        rows[T] = (q, qs, s1, s2, s3)
        L.append(f"| {T} | {twin_bits(T)} | {nj(m8):.0f} | {nj(q):.0f} | {nj(qs):.0f} | "
                 f"{nj(s1):.0f} | {nj(q) / nj(s1):.2f}x | {nj(s2):.0f} | {nj(q) / nj(s2):.2f}x | "
                 f"{nj(s3):.0f} | {nj(q) / nj(s3):.2f}x |")
    q20 = rows[20][0]
    L += ["",
          f"Twin memory share at T=20: {q20.memory_pj / tot_pj(q20):.1%} (weight fetches from a "
          f"{sum(i * o + o for i, o in MLP_FC) / 1024:.0f} KB SRAM at "
          f"{mem_pj_per_value(sum(i * o + o for i, o in MLP_FC), 8):.2f} pJ per int8 weight). "
          "Cutting activations to B bits therefore saves almost nothing in this memory model: "
          f"the twin is only {1 - nj(rows[1][0]) / nj(m8):.1%} (T=1) to "
          f"{1 - nj(q20) / nj(m8):.1%} (T=20) cheaper than the int8 MLP.\n",
          "## 2. Break-even spike rate (SNN == QNN twin, MLP shape)\n",
          "Uniform presynaptic rate s (encoder and hidden layers alike), solved exactly "
          "(SNN energy is affine in s). Compare with the measured synapse-weighted rate "
          f"{s_meas:.2%} (neuron-averaged rate over all layers: {rates['mean']:.2%}). "
          "'n/a' = state updates alone already exceed the twin.\n",
          "| T | B | s* SRAM, gamma 0 | s* regs, gamma 0 | s* SRAM, gamma 0.5 | s* regs, gamma 0.5 "
          "| s* SRAM, gamma 0.8 | s* regs, gamma 0.8 | measured T=20 rate held | spike-count-"
          "conserving rate | measured rate of a net trained at this T |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    be = {}
    fmt = lambda x: "n/a" if np.isnan(x) else f"{x:.2%}"
    for T in TS:
        cells = []
        for g in GAMMAS:
            tgt = tot_pj(twin(T, gamma=g))
            for sc, tag in ((SC_SRAM, "sram"), (SC_REGS, "regs")):
                be[(T, g, tag)] = snn_breakeven_rate(tgt, SNN_FC, SNN_LAYERS, T, sc)
                cells.append(fmt(be[(T, g, tag)]))
        if T == T_MEAS:
            meas = f"**{s_meas:.2%}** (measured)"
        elif T in measured_T:
            meas = f"**{measured_T[T]:.2%}** (measured)"
        else:
            meas = ("_PLACEHOLDER -- not measured_ (M13 `assets/snn_tsweep/snn_T"
                    f"{T}_seed*.pt` exist; needs closed-loop rollouts)" if T in (5, 10)
                    else "-- (no net trained)")
        L.append(f"| {T} | {twin_bits(T)} | " + " | ".join(cells) +
                 f" | {s_meas:.2%} | {min(1, spk_per_syn / T):.2%} | {meas} |")

    # gamma at which the measured T=20 SNN ties with its twin (twin energy is affine in gamma)
    g_tie = {}
    for sc, tag in ((SC_SRAM, "sram"), (SC_REGS, "regs")):
        e_s = tot_pj(snn_at(T_MEAS, sc=sc))
        a0, a1 = tot_pj(twin(T_MEAS, gamma=0.0)), tot_pj(twin(T_MEAS, gamma=1.0))
        g_tie[tag] = (a0 - e_s) / (a0 - a1)
    # reading of section 2
    win20_dense = s_meas < be[(20, 0.0, "sram")]
    L += ["",
          f"* **T = 20 (the measured network):** {s_meas:.2%} vs s* = "
          f"{fmt(be[(20, 0.0, 'sram')])} (SRAM) / {fmt(be[(20, 0.0, 'regs')])} (registers) "
          f"against a dense twin -> the SNN {'wins' if win20_dense else 'loses'} "
          f"({nj(rows[20][0]) / nj(rows[20][2]):.2f}x / {nj(rows[20][0]) / nj(rows[20][3]):.2f}x). "
          f"Against a zero-skipping twin it flips: s* = "
          f"{fmt(be[(20, 0.5, 'sram')])} / {fmt(be[(20, 0.5, 'regs')])} at gamma 0.5 and "
          f"{fmt(be[(20, 0.8, 'sram')])} / {fmt(be[(20, 0.8, 'regs')])} at gamma 0.8 (SRAM / "
          f"registers). The measured T=20 SNN ties with its twin at gamma = "
          f"{g_tie['sram']:.2f} (state SRAM) / {g_tie['regs']:.2f} (registers): if the int8 "
          "MLP's ReLU outputs are sparser than that AND the hardware skips zeros, the twin wins.",
          f"* **Small T:** with rates held, the SNN beats the dense twin by a wide margin "
          f"(s* = {fmt(be[(5, 0.0, 'sram')])} at T=5, {fmt(be[(1, 0.0, 'sram')])} at T=1). "
          f"Under spike-count conservation the SNN still wins vs the dense twin at every T "
          f"(T x s* ~ {5 * be[(5, 0.0, 'sram')]:.2f}-{20 * be[(20, 0.0, 'sram')]:.2f} spikes/"
          f"synapse vs {spk_per_syn:.3f} used), but loses to a gamma = 0.8 twin at every T "
          f"(T x s* ~ {5 * be[(5, 0.8, 'sram')]:.2f} at T=5).",
          "* In this memory model the break-even is set by weight fetches: the SNN fetches a "
          "weight per SynOp (T x s per synapse), the twin per non-zero activation "
          "(1 - gamma per synapse). So s* ~ (1 - gamma)/T minus the neuron-state overhead.\n",
          "### Multiplier-pricing sensitivity (T = 5, gamma = 0, state in SRAM)\n",
          "| B x 8 MUL model | E_MUL (pJ) | twin (nJ) | s* |", "|---|---|---|---|"]
    for ms in ("adder_rows", "partial_products", "int8"):
        q = twin(5, mul_scaling=ms)
        s = snn_breakeven_rate(tot_pj(q), SNN_FC, SNN_LAYERS, 5, SC_SRAM)
        L.append(f"| {ms} | {mul_pj_bx8(3, ms):.3f} | {nj(q):.1f} | {s:.2%} |")
    L.append(f"\nThe multiplier model is irrelevant at this scale (compute is "
             f"{rows[5][0].compute_pj / tot_pj(rows[5][0]):.1%} of the twin at T=5).\n")

    # ---- section 3: Yan-style model ----
    ew = calibrate_yan_eweight()
    y5 = yan_breakeven(5, e_weight=ew)
    lo_m = yan_breakeven(5, e_weight=ew, e_move_sparse=1.5, e_move_dense=0.125)
    hi_m = yan_breakeven(5, e_weight=ew, e_move_sparse=4.5, e_move_dense=0.375)
    lo_ms = yan_breakeven(5, e_weight=ew, e_move_sparse=1.5)
    hi_ms = yan_breakeven(5, e_weight=ew, e_move_sparse=4.5)
    lo_w = yan_breakeven(5, e_weight=0.5 * ew)
    hi_w = yan_breakeven(5, e_weight=1.5 * ew)
    ew_ours = mem_pj_per_value(n_syn, 8)      # int8 weight from our 324 KB SNN SRAM
    y_ours0 = yan_breakeven(5, e_weight=ew_ours, gamma=0.0, n_src=512)
    y_ours8 = yan_breakeven(5, e_weight=ew_ours, gamma=0.8, n_src=512)
    y_cal0 = yan_breakeven(5, e_weight=ew, gamma=0.0)
    y_nomove = yan_breakeven(5, e_weight=ew_ours, gamma=0.0, n_src=512, e_move_sparse=10 / 64,
                             e_move_dense=10 / 64)
    L += ["## 3. Yan-style break-even at T = 5 and why ours differs\n",
          "We re-implemented Yan's per-output-neuron model (`yan_neuron_energy`, Eqs. 2-3, 5-8; "
          "IF neuron, membrane read+write per tick, weight per spike per tick, no temporal "
          "reuse, cheaper of sparse/dense transfer). E_MAC(B x 4) and E_weight are not printed "
          "in the text (Fig. 4 / memory compiler), so E_MAC is set to 2 E_ACC (their study: "
          "<= 0.05 pp effect) and **E_weight is calibrated** to reproduce 5.7%.\n",
          "| setting | break-even s* at T = 5 |", "|---|---|",
          f"| Yan headline (paper) | 5.7% |",
          f"| our re-implementation, N_src 4096, 4-bit w, gamma 0.8, E_weight calibrated = "
          f"{ew:.3f} pJ | {y5:.2%} |",
          f"| ... sparse move 1.5 / 4.5 pJ/bit (+/-50%, paper: 3.4-10.8%) | "
          f"{hi_ms:.2%} - {lo_ms:.2%} (dense move scaled too: {hi_m:.2%} - {lo_m:.2%}) |",
          f"| ... E_weight +/-50% (paper: 5.4-6.1%) | {lo_w:.2%} - {hi_w:.2%} |",
          f"| ... gamma 0 (dense twin) | {y_cal0:.2%} |",
          f"| Yan model, our weight fetch ({ew_ours:.2f} pJ per int8 weight from a 324 KB SRAM), "
          f"N_src 512, gamma 0 | {y_ours0:.2%} |",
          f"| ... same, gamma 0.8 | {y_ours8:.2%} |",
          f"| ... same, gamma 0, no NoC (spikes/activations at our 8 KB SRAM cost, "
          f"{10 / 64:.3f} pJ/bit) | {y_nomove:.2%} |",
          f"| **our model** (ALIF, state SRAM, gamma 0 / 0.5 / 0.8) | "
          f"**{be[(5, 0.0, 'sram')]:.2%} / {be[(5, 0.5, 'sram')]:.2%} / "
          f"{be[(5, 0.8, 'sram')]:.2%}** |",
          "",
          "**Why the numbers differ.** In Yan's 'typical neuromorphic' setting the dominant "
          "cost is inter-core movement *per bit*: a sparse spike event costs 3.0 pJ/bit/hop "
          "(Loihi-normalised address-event routing) while the twin's B-bit activations go over "
          "a dense circuit-switched NoC at 0.25 pJ/bit; weights sit in small local SRAMs "
          f"(calibrated ~{ew:.2f} pJ per 4-bit weight). The SNN pays T x s x 3.0 pJ per input, "
          "the twin B x 0.25 pJ, so s* ~ (B x 0.25 + E_w) / (T x (3.0 + E_w)) = ~5.7% at T = 5, "
          "nearly independent of gamma because the twin's dense transfer mode is already "
          "cheap. Our model is a single-chip accelerator with no NoC: spikes and activations "
          "are cheap, and every weight fetch from a ~300 KB SRAM costs ~7 pJ, for both "
          "networks. Then the comparison is weight fetches per synapse, T x s (SNN) vs "
          "1 - gamma (twin), which gives s* ~ (1 - gamma)/T. Feeding our weight-fetch energy "
          f"into Yan's own equations moves their T = 5 break-even to {y_ours0:.1%} (gamma 0), "
          f"next to our {be[(5, 0.0, 'sram')]:.1%}. The close agreement is partly a "
          f"cancellation: removing Yan's NoC term as well raises it to {y_nomove:.1%}, and our "
          "ALIF state traffic (2 int16 variables read + written every tick, amortised over a "
          "fan-in of 73-512 instead of 4096) pulls it back down. With a gamma = 0.8 twin both "
          f"models put the break-even in the few-percent range ({y_ours8:.1%} Yan-style vs "
          f"our {be[(5, 0.8, 'sram')]:.1%}). Our re-implementation reproduces Yan's E_weight "
          "sensitivity and the upper end of their move-energy sensitivity; the lower end "
          f"({hi_ms:.1%} vs their 3.4%) differs, presumably through constants we could not "
          "read (Fig. 4 E_MAC, membrane access energy).\n",
          "## Placeholders (to fill after simulation)\n",
          "* Closed-loop firing rates of the M13 networks retrained at T = 5 and T = 10 "
          "(`assets/snn_tsweep/snn_T{5,10}_seed{0,1,2}.pt`) are **not measured yet**. Save them "
          "as `archive/E1_energy_v2/rates_T5.json` / `rates_T10.json` (same format as "
          "`rates.json`) and re-run this script; the last column of section 2 fills in.",
          "* The int8 MLP's ReLU activation sparsity (the twin's gamma) is not measured; it "
          "decides whether the SNN wins at T = 20.",
          ]
    (OUT / "qnn_twin.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

    # ---------------- figure ----------------
    Tc = np.arange(1, 21)
    curves = {
        "int8 MLP": [nj(m8)] * len(Tc),
        "QNN twin, dense": [nj(twin(t)) for t in Tc],
        "QNN twin, gamma 0.8": [nj(twin(t, gamma=0.8)) for t in Tc],
        "SNN, state SRAM (rates held)": [nj(snn_at(t)) for t in Tc],
        "SNN, state regs (rates held)": [nj(snn_at(t, sc=SC_REGS)) for t in Tc],
        "SNN, spike count conserved": [nj(snn_at(t, s=min(1, spk_per_syn / t))) for t in Tc],
    }
    sty = {
        "int8 MLP": dict(color=GRAY, ls=":", lw=2),
        "QNN twin, dense": dict(color=BLUE, ls="-", lw=2),
        "QNN twin, gamma 0.8": dict(color=BLUE, ls="--", lw=2),
        "SNN, state SRAM (rates held)": dict(color=ORANGE, ls="-", lw=2),
        "SNN, state regs (rates held)": dict(color=ORANGE, ls="--", lw=2),
        "SNN, spike count conserved": dict(color=AQUA, ls="-", lw=2),
    }
    be_c = {
        "s*, dense twin, state SRAM": [snn_breakeven_rate(tot_pj(twin(t)), SNN_FC, SNN_LAYERS, t,
                                                          SC_SRAM) for t in Tc],
        "s*, dense twin, state regs": [snn_breakeven_rate(tot_pj(twin(t)), SNN_FC, SNN_LAYERS, t,
                                                          SC_REGS) for t in Tc],
        "s*, gamma 0.8 twin, state SRAM": [snn_breakeven_rate(tot_pj(twin(t, gamma=0.8)), SNN_FC,
                                                              SNN_LAYERS, t, SC_SRAM) for t in Tc],
        "s*, Yan model (calibrated; N_src 4096, gamma 0.8)": [yan_breakeven(int(t), e_weight=ew) for t in Tc],
    }
    bsty = {
        "s*, dense twin, state SRAM": dict(color=BLUE, ls="-", lw=2),
        "s*, dense twin, state regs": dict(color=BLUE, ls="--", lw=2),
        "s*, gamma 0.8 twin, state SRAM": dict(color=YELLOW, ls="-", lw=2),
        "s*, Yan model (calibrated; N_src 4096, gamma 0.8)": dict(color=GRAY, ls="-.", lw=1.5),
    }
    spk_c = [min(1, spk_per_syn / t) for t in Tc]

    def draw(axs, upto, small=False):
        fs = 6.5 if small else 8.5
        a, b = axs
        n = upto
        for k, y in curves.items():
            a.plot(Tc[:n], y[:n], label=k, **sty[k])
        a.set_yscale("log")
        a.set_xlim(0.5, 20.5)
        a.set_ylim(30, 4000)
        a.set_xticks(TS)
        a.set_xlabel("timesteps T  (twin bits B = ceil(log2(T+1)))", fontsize=fs)
        a.set_ylabel("energy per decision (nJ, log)", fontsize=fs)
        a.set_title("Energy vs T (45 nm, int8, SRAM)", fontsize=fs + 1)
        a.legend(fontsize=fs - 1.5, loc="lower right", frameon=False)
        for k, y in be_c.items():
            yy = np.array(y[:n], float)
            b.plot(Tc[:n], yy, label=k, **bsty[k])
        b.plot(Tc[:n], spk_c[:n], color=AQUA, lw=2, ls=":", label="SNN rate if spike count conserved")
        b.axhline(s_meas, color=ORANGE, lw=2, label=f"measured rate, T=20 net ({s_meas:.2%})")
        if n >= 5:
            b.plot([5], [YAN_HEADLINE], marker="*", ms=11, color="black", ls="none",
                   label="Yan et al. headline (T=5, 5.7%)")
            b.annotate(f"ours, dense twin: {be[(5, 0.0, 'sram')]:.1%}", (5, be[(5, 0.0, 'sram')]),
                       xytext=(7, 0.45), fontsize=fs - 1,
                       arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
        if n >= 20:
            b.annotate(f"T=20: s* {be[(20, 0.0, 'sram')]:.1%} (SRAM)", (20, be[(20, 0.0, 'sram')]),
                       xytext=(13, 0.2), fontsize=fs - 1,
                       arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
        b.set_yscale("log")
        b.set_xlim(0.5, 20.5)
        b.set_ylim(0.002, 1.0)
        b.set_xticks(TS)
        b.set_xlabel("timesteps T", fontsize=fs)
        b.set_ylabel("average spike rate per tick (log)", fontsize=fs)
        b.set_title("Break-even rate: SNN wins below the line", fontsize=fs + 1)
        b.legend(fontsize=fs - 1.5, loc="lower left", frameon=False)
        for ax in axs:
            ax.grid(alpha=0.25, lw=0.6)
            ax.tick_params(labelsize=fs - 0.5)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    draw(axs, 20)
    fig.suptitle("E1c: frozen SNN navigator vs its QNN twin (Yan et al., arXiv:2409.08290). "
                 "SNN rates held at the measured T=20 per-tick rates = optimistic for small T",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_qnn_twin.png", dpi=150)
    plt.close(fig)

    try:
        import imageio.v2 as imageio
        from PIL import Image
        frames = []
        for n in list(range(1, 21)) + [20] * 10:
            fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.5), dpi=85)
            draw(axs, n, small=True)
            fig.tight_layout()
            fig.canvas.draw()
            img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
            frames.append(np.asarray(img.quantize(colors=64, method=Image.Quantize.MEDIANCUT)
                                     .convert("RGB")))
            plt.close(fig)
        imageio.mimsave(OUT / "qnn_twin.gif", frames, duration=0.25, loop=0)
        print("gif KB:", (OUT / "qnn_twin.gif").stat().st_size // 1024)
    except Exception as e:  # pragma: no cover
        print("gif skipped:", e)


if __name__ == "__main__":
    main()
