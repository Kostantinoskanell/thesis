# FPGA track (H3): the whole SNN v2 + plasticity engine in programmable logic

**Status (2026-11-27):** D1 done in simulation (bit-exact Python integer golden model,
quantisation study, memory budget) and a first HLS C++ core with a g++ C-simulation testbench
that is bit-exact with the golden model. No Xilinx toolchain is installed on the development PCs,
so nothing is synthesised yet. Evidence and numbers: [`archive/F1_fixed_point/`](../archive/F1_fixed_point/README.md).
Plan of record: `archive/R1_thesis_review/README.md` §5 + Phase D, decision D28 in
`docs/references/sota_decisions.md`. This file replaces the old "PL computes only the R-STDP
weight update" scope, which R1 §5 rejected.

## 1. What runs where

```
 MuJoCo host PC (x86, Go2NavEnv + RL walker)          FPGA board (Zynq PS + PL)
 ───────────────────────────────────────────          ─────────────────────────────────────────────
 obs (37 floats, 25 Hz) ── UDP ─────────────────────▶ PS (ARM, Linux/PYNQ):
                                                        * UDP server, timestamps, logging
                                                        * preprocessing: 41 direct features -> uint8,
                                                          32 nearness values -> uint16 (theta/256 units)
                                                        * TD critic (linear, 37-d), softmax of the 4 logits,
                                                          third factor Lout = delta (onehot - pi) for e-prop
                                                        * AXI-DMA + AXI-Lite driver (PYNQ overlay)
                                                      PL (Vitis HLS core, fpga/hls/):
                                                        * sigma-delta LiDAR encoder (64 event channels)
                                                        * ALIF 105 -> 512 -> 512 -> 4 leaky readout, T = 5,
                                                          time-multiplexed, event-driven layer 1 / readout
                                                        * ThreshAdapt engine (per-neuron thresholds)
                                                        * e-prop engine: rank-1 updates of the input layer
                                                          and readout (ABCD weight-update datapath)
 action (argmax) ◀── UDP ───────────────────────────── PS reads the 4 readout sums + spike statistics
```

* **Why the whole network in PL** (R1 §5): the plasticity update needs every tick's spikes and the
  current weights; splitting forward (ARM) and update (PL) forces a per-decision weight sync or
  stale weights, and no recent design does it (FireFly-P, Spiker-LL keep both in PL).
* **Why HIL over UDP, not on the robot:** `unitree_sdk2` ships aarch64/x86_64 binaries only; the
  Zynq-7000 PS is ARMv7. The deliverable is hardware-in-the-loop with MuJoCo; on-robot use would go
  through the Go2 EDU Jetson (future work). A Zynq UltraScale+ board (aarch64) removes this
  obstacle (D28).

## 2. Numerics (D1, from the golden model)

Integer-only datapath, threshold folding (each layer's membrane is an integer in units of its
weight LSB, so the threshold, the adaptation gain and the ThreshAdapt offsets are per-neuron
integer constants), round-half-up shifts (AP_RND), saturating registers (AP_SAT):

| quantity | format (int8 preset) |
|---|---|
| weights | int8 per-tensor symmetric (int6/int4 variants; per-channel option) |
| direct inputs / events | uint8, full scale 255; events n/3 are exact (85 n) |
| LiDAR nearness (encoder input) | uint16 in units of θ/256 (θ = 0.01) |
| membranes, readout membrane | int32 saturating (measured peak 21 bits) |
| layer-0 held current | int24 |
| leak β, ALIF ρ | 16-bit coefficients (one multiply + shift) |
| adaptation variable a | uint15, 12 fraction bits |
| readout sum S | int40 |
| ThreshAdapt state | rbar uint20 (16 fraction bits), dth int24 (24 fraction bits), 1/(Tσ*) uint17 — **≥ 16-bit plasticity state**: 8-bit state underflows (η = 2⁻¹⁰ never moves); 16-bit dth leaves a λ-decay deadband (error ≤ 2⁻⁸); 24-bit or 16-bit + stochastic rounding track the float rule (F1 §4, D28) |
| e-prop | learning signals Q.16, ψ LUT 1024 × 16 bit, shadow weights int8 + 16…24 guard bits, or stochastic rounding |

The full specification (rounding points, widths, overflow guards) is the docstring of
`src/nmc/fpga/fixed_point.py`.

## 3. The HLS core (`fpga/hls/`)

| file | content |
|---|---|
| `snn_core.h` | interface, protocol, constants, ap_int width table |
| `snn_core.cpp` | top function `snn_core(s_in, s_out, cmd, flags, status)`: AXI4-Stream in/out, AXI4-Lite `cmd` / `flags` / `status`; commands LOAD (weights + constants), STEP (one decision), TA_RESET |
| `hls_shim.h` | minimal `hls::stream` / AXI-Stream word so the core compiles with plain g++; uses the Vitis headers under `__SYNTHESIS__` |
| `tb_snn_core.cpp` | C-simulation testbench: streams exported parameters and frames, compares every output word |
| `Makefile` | `make tv` (export vectors, needs the git-ignored assets), `make csim` |
| `tv/` | test vectors (git-ignored: contain trained weights), written by `scripts/f1_export_vectors.py` |

Commands: LOAD, STEP, TA_RESET, EP_LOAD (e-prop constants + ψ LUT), LEARN (4 third-factor words
from the ARM → rank-1 e-prop update of the input layer and the readout, shadow weights, anchor, clip).

**C-sim result:** bit-exact with the Python golden model on every word, for nets 0/1/2 and the
int8 / int6 / int4 presets (6,840 decisions), in three modes:
* frozen and ThreshAdapt: events, 4 readout sums, action, spike totals, per-neuron spike-count
  checksums, ThreshAdapt offset checksums;
* e-prop: STEP + LEARN with shadow-weight checksums; 21–40 % of int8 input weights change, so the
  learned weights feed back into later forward passes;
* a saturation stress preset (18-bit membranes, > 10⁶ saturation events).

See `archive/F1_fixed_point/README.md` §5.

**Not yet done:** synthesis (Vitis HLS not installed), stochastic-rounding write-back in C++ (in
Python: `round_mode="stochastic"`), DMA/PYNQ driver, cocotb/RTL co-simulation.

**Latency estimate (unsynthesised, 100 MHz, 16 lanes):** layer-0 current 512 × 105 / 16 ≈ 3.4 k
cycles (the C++ requests a 16-way unroll with a cyclic partition of W0; unsynthesised, so the achieved II is unverified), neuron
updates 2 × 5 × 512 = 5.1 k cycles, event-driven layer-1 accumulation ≈ 160 spikes × 512 / 16 ≈
5.1 k cycles → ≈ 14 k cycles ≈ 0.14 ms per decision, i.e. < 1 % of the 40 ms decision period.
H3d (≤ 5 ms added loop latency) is therefore dominated by UDP/Linux, not the core.

## 4. Board (D28) and memory budget

Full table: `archive/F1_fixed_point/memory_budget.md` (`scripts/f1_memory_budget.py`).

| scenario (int8 weights) | BRAM36 (16 lanes) | Zynq-7020 (140) | ZU3EG (216) | KV260 / Pynq-ZU (144 BRAM + 64 URAM) |
|---|---|---|---|---|
| frozen inference | 81 | fits (58 %) | fits (38 %) | fits |
| + ThreshAdapt (16-bit state) | 84 | fits (60 %) | fits (39 %) | fits |
| + e-prop rank-1, stochastic rounding (no shadow) | 101 | fits (72 %) | fits (47 %) | fits |
| + e-prop rank-1, 16-guard-bit shadow weights | 143 | **NO (102 %)** | fits (66 %) | fits |
| + per-synapse eligibility (plastic layers, 16 bit) | 171 | NO | fits (79 %) | fits |
| all 318k synapses plastic + eligibility | 519 | NO | NO | fits (55 BRAM + 64 URAM) |

**Preferred:** Zynq UltraScale+ (Kria KV260 or Pynq-ZU): URAM headroom for every plasticity
variant, DSP48E2 (FireFly family), aarch64 Linux (same ISA as the robot SDK), comparable with
FireFly-S (KV260). **Fallback:** Zynq-7020 (PYNQ-Z2 / Arty Z7-20) with int8 weights, 16-bit
ThreshAdapt state and e-prop by stochastic rounding (no shadow weights). int16 weights do not
fit a 7020 even for inference.

## 5. Hypotheses H3a–H3e (R1 §5)

| id | hypothesis | measurement | status |
|---|---|---|---|
| H3a | dynamic energy per decision on the PL ≥ 10× below event-driven code on the ARM | INA228 on the board DC input, ≥ 1 kHz, back-to-back decisions minus idle; cross-check with SAIF-annotated Vivado power | needs board |
| H3b | event-driven vs dense update/forward ≥ 5× (tests the 15.5 vs 0.75 µJ model estimate) | same rig, dense vs event-driven core variants | needs board |
| H3c | fixed-point PL keeps float success within X % in closed loop | simulation with the bit-exact integer model: `archive/F1_fixed_point` §3 (120 paired units, sensor dropout 0.20); HIL later | **supported in simulation for int8:** −0.4 pts [−1.5, +0.7], TOST ±5 equivalent (int6 too; int4 −10.3) |
| H3d | ≤ 5 ms added loop latency (HIL, UDP) | latency percentiles of the UDP round trip vs the software controller | needs board |
| H3e (expected negative) | board static power dominates system energy | idle vs active power | needs board |

## 6. Power rig (D4)

INA228 (20-bit, I²C, up to ~1 kHz conversion with short averaging) on the board's DC input via a
shunt; logged by a microcontroller or the PS; synchronised with decision start/stop via a GPIO
pulse from the PL. Report: idle power, active power, energy per decision (back-to-back decisions),
with/without the PL core clocked. Arty Z7 / PYNQ-Z2 have no on-board rail sensing, hence the
external rig.

## 7. Roadmap (Phase D)

| step | content | status |
|---|---|---|
| D1 | fixed-point golden model + quantisation study + memory budget | **done in simulation** (F1) |
| D2 | HLS core: forward + ThreshAdapt + e-prop rank-1 / ABCD engine (done, C-sim bit-exact); synthesis + co-sim | C-sim done, synthesis open |
| D3 | UDP HIL with MuJoCo (PYNQ overlay, latency percentiles) | not started |
| D4 | INA228 power rig, H3a–H3e | not started |
| D5 | memristor-style synapse unit (bounded, LFSR stochastic rounding, device-fitted curve; D-A link) | not started |

## 8. Related designs (see `docs/references/fpga_acceleration.md`)

* **FireFly** (Li et al., IEEE TVLSI 2023) — DSP48E2-mapped synaptic ops; UltraScale+ only.
* **FireFly-S** (Li et al., arXiv 2408.15578) — dual-side sparsity, 4-bit weights, Kria KV260.
* **FireFly-P** (arXiv 2601.21222) — forward + plasticity engine for adaptive control, 8 µs,
  0.713 W, ~10k LUT: the direct H3 comparator.
* **hls4ml SNN** (Dillon, arXiv 2606.10008) — clock-driven HLS SNN inference with ap_fixed, ~34 µs:
  a flow to cross-check this core against.
* **Spiker+ / Spiker-LL** (Carpegna et al.) — open inference core + local learning on PYNQ-Z2.
* **FeNN** (Aizaz, Knight & Nowotny, NICE 2025) — stochastic rounding + saturation for
  low-precision SNN state: the reason the golden model tests 8-bit vs 16-bit vs SR state.

## Directory layout

```
hls/    Vitis-HLS-style C++ core + g++ C-sim testbench (this file §3)
hdl/    (empty) hand-written SystemVerilog for the LFSR / stochastic synapse unit (D5)
pynq/   (empty) PS-side driver, UDP server, HIL client (D3)
```
