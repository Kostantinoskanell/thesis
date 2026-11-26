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


# --------------------------------------------------------------------------------------
# E1c -- the "QNN twin" baseline (Yan, Bai, Tang & Wong, "Reconsidering the Energy
# Efficiency of Spiking Neural Networks Inference from Analytical Perspectives",
# arXiv:2409.08290 v6, accepted IEEE TCAD).  Their Theorem 1 maps a rate-coded SNN with T
# timesteps to a quantised ANN with B = ceil(log2(T+1))-bit activations and the SAME
# weight precision; that QNN, not a full-precision ANN, is the fair baseline.
# --------------------------------------------------------------------------------------

def twin_bits(T: int) -> int:
    """Activation bit-width of the QNN twin: ceil(log2(T+1)) (Yan et al., Theorem 1)."""
    return int(np.ceil(np.log2(T + 1)))


def mul_pj_bx8(b: int, scaling: str = "adder_rows") -> float:
    """Energy of a b-bit (activation) x 8-bit (weight) integer multiply, 45 nm.

    Horowitz gives only the 8x8 value (0.2 pJ). Assumption (ours, not Horowitz's):
      "adder_rows" (default): an array multiplier for b x 8 has b rows of 8 AND gates and
          (b - 1) rows of 8-bit adders; the adder rows dominate, so
          E = 0.2 * (b - 1) / 7.  b = 1 -> 0: the "multiply" is an AND that selects the
          weight, and the MAC degenerates into the accumulate (charged separately).
      "partial_products": E = 0.2 * b / 8 (energy ~ number of partial-product bits).
      "int8": no saving at all, E = 0.2 (upper bound; a QNN on an int8 MAC array).
    """
    b = int(b)
    mul8 = ARITH["int8"][1]
    if b >= 8:
        return mul8
    if scaling == "adder_rows":
        return mul8 * (b - 1) / 7
    if scaling == "partial_products":
        return mul8 * b / 8
    if scaling == "int8":
        return mul8
    raise ValueError(scaling)


def qnn_twin_energy(fc_dims, T: int, sc: Scenario | None = None, *, a_bits: int | None = None,
                    in_bits: int = 8, n_hidden: int = 2, gamma: float = 0.0,
                    layernorm_dims=(512, 512), mul_scaling: str = "adder_rows") -> Result:
    """Per-decision energy of the QNN twin of a T-step SNN (int8 weights, b-bit activations).

    fc_dims   layer list as in `mlp_energy`; layers [0, n_hidden) produce b-bit hidden
              activations, later layers are output heads (8-bit outputs).
    a_bits    activation bits; default twin_bits(T).
    in_bits   precision of the network input (layer 0 is an in_bits x 8 multiply; the SNN's
              encoder is likewise fed raw sensor values). Default int8.
    gamma     activation sparsity exploited by zero-skipping in layers >= 1 (Yan's Eq. 2/5
              use (1 - gamma) on MACs and weight fetches; they fix gamma = 0.8 in the
              sweep behind the 5.7% figure). gamma = 0 = dense, as our int8 MLP rows.
    Pricing (same scenario conventions as `mlp_energy` int8 rows):
      MAC = mul_pj_bx8(b) + accumulate at sc.acc_prec (int32 by default -- conservative:
            b + 8 + log2(512) <= 22 bits would fit in an int24/int32 register);
      bias add per output; LayerNorm at int16 (as mlp_energy); requantisation to b bits
            per hidden neuron = 1 int16 MUL + 2 int16 ADD (scale, round/clip);
      weights int8 from one SRAM sized to the whole model (charged once per used MAC);
      activations: one write + one read per value at 8 KB SRAM cost, at its bit-width
            (each layer input and output counted, exactly as mlp_energy does).
    With a_bits = in_bits = 8 and mul_scaling = "int8" this reduces to the int8
    mlp_energy row plus the (small) requantisation ops -- checked in energy_v2_qnn.py.
    """
    sc = sc or Scenario("qnn twin", w_prec="int8", acc_prec="int32", state_prec="int16")
    b = twin_bits(T) if a_bits is None else int(a_bits)
    add_a, _ = ARITH[sc.acc_prec]
    a16, m16 = ARITH["int16"]
    w_bits = BITS[sc.w_prec]
    n_w_total = sum(i * o + o for i, o in fc_dims)
    w_mem = mem_pj_per_value(n_w_total * w_bits / 8, w_bits, sc.dram_weights) if sc.memory else 0.0
    act_mem = (lambda bits: mem_pj_per_value(8 * 1024, bits)) if sc.memory else (lambda bits: 0.0)
    compute = mem = 0.0
    for k, (i, o) in enumerate(fc_dims):
        bin_ = in_bits if k == 0 else b
        bout = b if k < n_hidden else 8
        dens = 1.0 if k == 0 else (1.0 - gamma)
        macs = i * o * dens
        compute += macs * (mul_pj_bx8(bin_, mul_scaling) + add_a) + o * add_a
        mem += (macs + o) * w_mem                      # weights (+ bias) fetched per used MAC
        # one write + one read per activation value (same convention as mlp_energy)
        mem += 2 * (i * act_mem(bin_) + o * act_mem(bout))
        if k < n_hidden:
            compute += o * (m16 + 2 * a16)             # requantise to b bits
    for d in layernorm_dims:
        compute += 5 * d * a16 + 3 * d * m16
    return Result(compute, mem)


def snn_breakeven_rate(target_pj: float, fc_dims, layer_sizes, T, sc: Scenario,
                       neuron="alif") -> float:
    """Uniform presynaptic spike rate s (same for encoder and hidden layers) at which
    snn_energy == target. snn_energy is affine in s, so this is exact; returns nan if the
    rate-independent part (state updates + encoder) alone already exceeds the target."""
    e0 = snn_energy(fc_dims, [0.0] * len(fc_dims), layer_sizes, T, sc, neuron)
    e1 = snn_energy(fc_dims, [1.0] * len(fc_dims), layer_sizes, T, sc, neuron)
    a = e0.compute_pj + e0.memory_pj
    slope = (e1.compute_pj + e1.memory_pj) - a
    s = (target_pj - a) / slope
    return float(s) if s >= 0 else float("nan")


# --- Yan et al. per-output-neuron model, as we read it from arXiv:2409.08290 v6 ---------
# Sec. III, Eqs. 2-3 (compute) and 5-8 (data movement; the cheaper of the sparse / dense
# transfer modes is used); constants from Sec. IV-A / Fig. 3 (22 nm): E_ACC = E_CMP =
# E_SUB = 0.05448 pJ, sparse move 3.0 pJ/bit/hop (Loihi-normalised), dense move
# 0.25 pJ/bit/hop, k_hop = 1. E_MAC(B x w) (their Fig. 4) and E_weight (memory-compiler
# SRAM) are not printed in the text; their own sensitivity study says they move the
# T=5 crossover by <= 0.05 pp (MAC) and 5.4-6.1% (weight), so we use placeholders and
# calibrate E_weight to reproduce the headline 5.7%.
YAN = dict(e_acc=0.05448, e_move_sparse=3.0, e_move_dense=0.25, k_hop=1.0)


def yan_neuron_energy(T, s, *, n_src=4096, gamma=0.8, e_weight=0.15, e_mac=None, e_v=None,
                      e_acc=YAN["e_acc"], e_move_sparse=YAN["e_move_sparse"],
                      e_move_dense=YAN["e_move_dense"], k_hop=YAN["k_hop"]):
    """(E_snn, E_qnn) in pJ for one output neuron with n_src inputs (Yan Eqs. 2-3, 5-8)."""
    B = twin_bits(T)
    e_cmp = e_sub = e_acc
    e_mac = 2 * e_acc if e_mac is None else e_mac          # placeholder, negligible
    e_v = e_weight if e_v is None else e_v                # membrane read / write, negligible
    snn_c = n_src * T * s * e_acc + T * (e_cmp + s * e_sub + 2 * e_v)
    snn_d = min(n_src * T * s * (e_move_sparse * k_hop + e_weight),
                n_src * T * (e_move_dense * k_hop + e_weight))
    qnn_c = n_src * (1 - gamma) * e_mac + 2 * e_cmp
    qnn_d = min(n_src * (1 - gamma) * (B * e_move_sparse * k_hop + e_weight),
                n_src * (B * e_move_dense * k_hop + e_weight))
    return snn_c + snn_d, qnn_c + qnn_d


def yan_breakeven(T, **kw) -> float:
    """Spike rate at which the SNN neuron costs the same as its QNN twin (bisection)."""
    f = lambda s: yan_neuron_energy(T, s, **kw)[0] - yan_neuron_energy(T, s, **kw)[1]
    lo, hi = 0.0, 1.0
    if f(lo) > 0:
        return float("nan")
    if f(hi) < 0:
        return 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


def snn_direct_energy(in_dim, hidden, n_out, spikes, T, sc: Scenario, *,
                      hold_input: bool = False, n_state_hidden: int = 2) -> Result:
    """Per-decision energy of the T2 direct-input + membrane-readout spiking student
    (archive/T2_student_v2/seeds_energy; added 2026-11-25, existing functions untouched).

    Network: in_dim analog features -> hidden[0] ALIF -> hidden[1] ALIF -> n_out non-spiking
    leaky integrators (LIFNet readout='membrane', no biases).
    spikes   measured spikes per DECISION (summed over the T ticks) of hidden layers 0 and 1.
    Pricing, same conventions as snn_energy / mlp_energy:
      * layer 0 is a DENSE analog MAC (in_dim x hidden[0]) at w_prec x w_prec + acc_prec, one
        weight fetch per MAC. hold_input=False: recomputed every tick (T x). hold_input=True:
        the input is constant across the decision's ticks (encode_nav_obs_direct repeats one
        feature vector), so the current I = W x is computed ONCE and held; the hold costs one
        write + T reads of hidden[0] values at state precision unless state_in_regs.
      * feature normalisation (clip / scale of the raw observation): 1 MUL + 1 ADD per input
        at state precision; input values written + read once per MAC pass (8 KB buffer).
      * layers 1..2 are event-driven: SynOps = spikes[0] * hidden[1] + spikes[1] * n_out,
        each an accumulate at acc_prec + one weight fetch (+ accumulator RMW if acc_in_sram).
      * ALIF state update for every hidden neuron and tick: 4 MUL + 5 ADD (snn_energy), state
        (v, a) read + written per tick from SRAM unless state_in_regs.
      * readout: per output and tick m = beta m + I (1 MUL + 1 ADD) and the running sum for the
        time average (1 ADD), 2 values (m, sum) read + written per tick unless state_in_regs;
        argmax = n_out - 1 compares (ADDs). No encoder / RNG.
    Weights are fetched from one SRAM sized to the whole network (int8), as in snn_energy."""
    add_w, mul_w = ARITH[sc.w_prec]
    add_a, _ = ARITH[sc.acc_prec]
    s_add, s_mul = ARITH[sc.state_prec]
    h0, h1 = hidden
    bits = BITS[sc.w_prec]
    st_bits = BITS[sc.state_prec]
    n_w = in_dim * h0 + h0 * h1 + h1 * n_out
    w_mem = mem_pj_per_value(n_w * bits / 8, bits, sc.dram_weights) if sc.memory else 0.0
    passes = 1 if hold_input else T
    mac0 = in_dim * h0 * passes
    synops = spikes[0] * h1 + spikes[1] * n_out
    compute = mac0 * (mul_w + add_a)
    compute += in_dim * (s_mul + s_add)                                   # normalisation
    compute += synops * add_a
    compute += (h0 + h1) * T * (4 * s_mul + 5 * s_add)                    # ALIF updates
    compute += n_out * T * (s_mul + 2 * s_add) + (n_out - 1) * s_add      # readout + argmax
    mem = 0.0
    if sc.memory:
        mem += mac0 * w_mem + synops * w_mem
        mem += (1 + passes) * in_dim * mem_pj_per_value(8 * 1024, bits)   # input buffer
        if sc.acc_in_sram:
            mem += 2 * synops * mem_pj_per_value(8 * 1024, BITS[sc.acc_prec])
        if not sc.state_in_regs:
            st_size = ((h0 + h1) * n_state_hidden + 2 * n_out + (h0 if hold_input else 0)) * st_bits / 8
            pv = mem_pj_per_value(st_size, st_bits)
            mem += (h0 + h1) * T * n_state_hidden * 2 * pv                 # ALIF v, a
            mem += n_out * T * 2 * 2 * pv                                   # readout m, sum
            if hold_input:
                mem += (1 + T) * h0 * pv                                    # held current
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


def snn_events_energy(in_analog, n_event_ch, hidden, n_out, spikes, events, T, sc: Scenario, *,
                      hold_input: bool = True, n_state_hidden: int = 2, n_rays: int = 32,
                      nmax: int = 3, encoder: bool = True) -> Result:
    """Per-decision energy of SNN v2 (archive/P2_snn_v2; added 2026-11-26, existing functions
    untouched): snn_direct_energy's direct-input + membrane-readout ALIF net, plus the
    sigma-delta LiDAR event input (nmc.encoding.lidar_events, mode "sd").

    in_analog   analog direct features (41), dense MAC as in snn_direct_energy.
    n_event_ch  event input channels (64 = ON/OFF x 32 rays); only their WEIGHTS count toward
                the weight-SRAM size -- they are processed event-driven.
    events      measured input events per decision (integer counts summed over channels;
                a channel value n/nmax with n > 1 counts n events). Each event = h0 accumulates
                at acc_prec + h0 weight fetches (the 1/nmax scale is folded into the int8
                quantisation scale of the event columns offline). The events are constant
                over the decision's ticks, so with hold_input they are integrated once into the
                held layer-1 current (T times otherwise). Event addresses: 1 write + 1 read per
                pass at 8 KB cost.
    encoder     the sigma-delta front end, per ray and decision at state precision:
                nearness 1 - d (1 ADD), residual vs previous scan (1 ADD), accumulate (1 ADD),
                magnitude comparisons against theta .. nmax*theta (nmax ADDs), conditional
                re-anchor (1 ADD); state (previous nearness, accumulator) 2 values read +
                written per ray unless state_in_regs.
    spikes      measured hidden spikes per decision (layers 0, 1), as in snn_direct_energy.
    With n_event_ch = 0, events = 0, encoder = False this equals snn_direct_energy exactly."""
    add_w, mul_w = ARITH[sc.w_prec]
    add_a, _ = ARITH[sc.acc_prec]
    s_add, s_mul = ARITH[sc.state_prec]
    h0, h1 = hidden
    bits = BITS[sc.w_prec]
    st_bits = BITS[sc.state_prec]
    n_w = (in_analog + n_event_ch) * h0 + h0 * h1 + h1 * n_out
    w_mem = mem_pj_per_value(n_w * bits / 8, bits, sc.dram_weights) if sc.memory else 0.0
    passes = 1 if hold_input else T
    mac0 = in_analog * h0 * passes
    ev_ops = events * h0 * passes
    synops = spikes[0] * h1 + spikes[1] * n_out
    compute = mac0 * (mul_w + add_a)
    compute += in_analog * (s_mul + s_add)                                # normalisation
    compute += ev_ops * add_a
    compute += synops * add_a
    compute += (h0 + h1) * T * (4 * s_mul + 5 * s_add)                    # ALIF updates
    compute += n_out * T * (s_mul + 2 * s_add) + (n_out - 1) * s_add      # readout + argmax
    if encoder:
        compute += n_rays * (4 + nmax) * s_add
    mem = 0.0
    if sc.memory:
        mem += mac0 * w_mem + synops * w_mem + ev_ops * w_mem
        mem += (1 + passes) * in_analog * mem_pj_per_value(8 * 1024, bits)   # input buffer
        mem += (1 + passes) * events * mem_pj_per_value(8 * 1024, 16) if events else 0.0
        if sc.acc_in_sram:
            mem += 2 * (synops + ev_ops) * mem_pj_per_value(8 * 1024, BITS[sc.acc_prec])
        if not sc.state_in_regs:
            st_size = ((h0 + h1) * n_state_hidden + 2 * n_out + (h0 if hold_input else 0)) * st_bits / 8
            pv = mem_pj_per_value(st_size, st_bits)
            mem += (h0 + h1) * T * n_state_hidden * 2 * pv                 # ALIF v, a
            mem += n_out * T * 2 * 2 * pv                                   # readout m, sum
            if hold_input:
                mem += (1 + T) * h0 * pv                                    # held current
            if encoder:
                mem += n_rays * 2 * 2 * mem_pj_per_value(n_rays * 2 * st_bits / 8, st_bits)
    return Result(compute, mem)
