"""Energy model v2: compute + MEMORY ACCESS, at a chosen numeric precision.

Why v2 (thesis review R1, archive/R1_thesis_review/): the v1 model (`energy.py`)
charges only arithmetic at fp32 (Horowitz 2014). The SNN-energy literature since
2022 no longer accepts that on its own:

* Lemaire et al. 2022 (ICONIP, arXiv:2210.13107): E = E_mem + E_ops + E_addr;
  memory is ~99% of the total in their accounting.
* Dampfhoffer et al. 2023 (IEEE TETCI, DOI 10.1109/TETCI.2022.3214509): SNNs only
  match a data-reusing ANN below ~0.15-1.38 spikes per synapse per inference.
* Yan et al. 2024 (arXiv:2409.08290): against a QUANTISED ANN the SNN needs a
  per-tick spike rate of roughly 5-7% or less with T >= 5.
* NeuroBench (Yik et al. 2025, Nat. Commun. 16:1545) reports footprint, activation
  sparsity and synaptic-operation counts and avoids a single energy number.

v1 is kept unchanged so every published M6/L5 number stays reproducible; v2 is the
sensitivity analysis on top of it.

Constants (45 nm, Horowitz ISSCC 2014, as tabulated by Lemaire 2022 / Han 2015):
  fp32  ADD 0.9  MUL 3.7 pJ
  int32 ADD 0.1  MUL 3.1 pJ
  int8  ADD 0.03 MUL 0.2 pJ
  int16 MUL 0.8 pJ, ADD 0.05 pJ  -- NOT in Horowitz's table; interpolated
        (multiplier energy ~ bits^2 from int8, adder ~ linear). Flagged as such.
  SRAM, energy per 64-bit access: 8 KB 10 pJ, 32 KB 20 pJ, 1 MB 100 pJ;
        log-linear interpolation in size, extrapolated above 1 MB.
  DRAM: 640 pJ per 32-bit access (Han et al. 2015) -- worst-case bound only.
Per-value memory energy = E_64bit(size) * bits / 64 (rows are read contiguously
in both the MLP's dense pass and the SNN's event-driven pass, so words are full).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ARITH = {  # (add_pj, mul_pj)
    "fp32": (0.9, 3.7),
    "int32": (0.1, 3.1),
    "int16": (0.05, 0.8),   # interpolated, see module docstring
    "int8": (0.03, 0.2),
}
BITS = {"fp32": 32, "int32": 32, "int16": 16, "int8": 8}
SRAM_POINTS = [(8 * 1024, 10.0), (32 * 1024, 20.0), (1024 * 1024, 100.0)]
DRAM_PJ_PER_32B = 640.0


def sram_pj_per_64b(size_bytes: float) -> float:
    xs = np.log([p[0] for p in SRAM_POINTS])
    ys = np.log([p[1] for p in SRAM_POINTS])
    x = np.log(max(size_bytes, 1.0))
    if x <= xs[0]:
        return float(SRAM_POINTS[0][1])
    if x >= xs[-1]:  # extrapolate with the last segment's slope
        s = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        return float(np.exp(ys[-1] + s * (x - xs[-1])))
    return float(np.exp(np.interp(x, xs, ys)))


def mem_pj_per_value(size_bytes: float, bits: int, dram: bool = False) -> float:
    if dram:
        return DRAM_PJ_PER_32B * bits / 32
    return sram_pj_per_64b(size_bytes) * bits / 64


@dataclass
class Scenario:
    name: str
    w_prec: str = "fp32"        # weight / activation precision
    acc_prec: str = "fp32"      # accumulator precision (ADD for SynOps, ADD of the MAC)
    state_prec: str = "fp32"    # SNN membrane / adaptation state
    memory: bool = True         # charge memory accesses at all
    dram_weights: bool = False  # weights stream from DRAM (worst case)
    acc_in_sram: bool = False   # SNN: post-synaptic accumulators read+written per SynOp
    state_in_regs: bool = False # SNN: neuron state lives in registers (FPGA FFs / ASIC)


@dataclass
class Result:
    compute_pj: float
    memory_pj: float

    @property
    def total_nj(self) -> float:
        return (self.compute_pj + self.memory_pj) / 1e3


def mlp_energy(fc_dims, sc: Scenario, layernorm_dims=(512, 512)) -> Result:
    add_w, mul_w = ARITH[sc.w_prec]
    add_a, _ = ARITH[sc.acc_prec]
    macs = sum(i * o for i, o in fc_dims)
    biases = sum(o for _, o in fc_dims)
    compute = macs * (mul_w + add_a) + biases * add_a
    # LayerNorm + ReLU kept at fp32-equivalent op counts but at accumulator precision
    ln_add, ln_mul = ARITH["fp32" if sc.w_prec == "fp32" else "int16"]
    for d in layernorm_dims:
        compute += 5 * d * ln_add + 3 * d * ln_mul
    mem = 0.0
    if sc.memory:
        n_w = macs + biases
        bits = BITS[sc.w_prec]
        size = n_w * bits / 8
        mem += n_w * mem_pj_per_value(size, bits, sc.dram_weights)
        # activations: each layer's input read once per output-row pass is reused from a
        # small buffer; charge one write + one read per activation at 8 KB cost
        acts = sum(i for i, _ in fc_dims) + sum(o for _, o in fc_dims)
        mem += 2 * acts * mem_pj_per_value(8 * 1024, bits)
    return Result(compute, mem)


def snn_energy(fc_dims, pre_rates, layer_sizes, T, sc: Scenario, neuron="alif",
               n_enc_rate=41, n_enc_ttfs=32) -> Result:
    add_a, _ = ARITH[sc.acc_prec]
    s_add, s_mul = ARITH[sc.state_prec]
    synops = sum(i * o * r * T for (i, o), r in zip(fc_dims, pre_rates))
    compute = synops * add_a
    per_mul, per_add = (4, 5) if neuron == "alif" else (2, 3)
    n_upd = sum(layer_sizes) * T
    compute += n_upd * (per_mul * s_mul + per_add * s_add)
    # encoder (v1 op counts) at state precision; RNG charged as a MUL (assumption)
    compute += (T * n_enc_rate) * s_add + (n_enc_rate + T * n_enc_rate + 2 * n_enc_ttfs) * s_mul
    mem = 0.0
    if sc.memory:
        bits = BITS[sc.w_prec]
        n_w = sum(i * o for i, o in fc_dims)
        size = n_w * bits / 8
        # every SynOp reads one weight
        mem += synops * mem_pj_per_value(size, bits, sc.dram_weights)
        if sc.acc_in_sram:
            acc_bits = BITS[sc.acc_prec]
            mem += 2 * synops * mem_pj_per_value(8 * 1024, acc_bits)
        if not sc.state_in_regs:
            n_state = 2 if neuron == "alif" else 1           # v and a
            st_bits = BITS[sc.state_prec]
            st_size = sum(layer_sizes) * n_state * st_bits / 8
            mem += n_upd * n_state * 2 * mem_pj_per_value(st_size, st_bits)  # read + write
    return Result(compute, mem)


DEFAULT_SCENARIOS = [
    Scenario("v1: fp32 arithmetic only (published M6)", memory=False),
    Scenario("fp32 + SRAM weights + state in SRAM"),
    Scenario("fp32 + SRAM, SNN state in registers", state_in_regs=True),
    Scenario("int8 weights/acts, int32 acc, int16 state, SRAM", w_prec="int8",
             acc_prec="int32", state_prec="int16"),
    Scenario("int8, SNN state in registers", w_prec="int8", acc_prec="int32",
             state_prec="int16", state_in_regs=True),
    Scenario("int8 + SNN accumulators read/written per SynOp", w_prec="int8",
             acc_prec="int32", state_prec="int16", acc_in_sram=True),
    Scenario("int8, weights streamed from DRAM (worst case)", w_prec="int8",
             acc_prec="int32", state_prec="int16", dram_weights=True),
]
