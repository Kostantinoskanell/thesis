# FPGA track (H3): the whole SNN v2 + plasticity engine in programmable logic

**Status (2026-12-03):** D1 done in simulation (bit-exact Python integer golden model,
quantisation study, memory budget) and a first HLS C++ core with a g++ C-simulation testbench
that is bit-exact with the golden model (F1). **F2 (2026-12-03):** a separate plasticity-engine IP
(`hls/plast_engine.*`: ThreshAdapt with 24-bit offsets + rank-1 e-prop with per-lane xorshift32
stochastic rounding, no shadow weights = D29 for a Zynq-7020) next to the forward core, sharing
its BRAM; forward + plasticity C-simulated bit-exact over closed-loop MuJoCo episodes; static
latency/resource estimate; the SR lane unit as hand-written SystemVerilog, checked with Verilator
(pip wheel). Evidence and numbers: [`archive/F1_fixed_point/`](../archive/F1_fixed_point/README.md),
[`archive/F2_plasticity_engine/`](../archive/F2_plasticity_engine/README.md).
**F3 (2026-12-13): first real Vitis HLS 2026.1 synthesis** (Windows PC, free licence) of three tops on
Zynq-7020 @ 100 MHz, ZU3EG and K26 @ 200 MHz, timing met in HLS everywhere after bit-exact
restructuring, C/RTL co-simulation bit-exact on subsets. **Inference (+ ThreshAdapt) fits a 7020:** new
top `snn_infer` = 93 BRAM36 (66 %), 60 DSP (27 %), 36k LUT (68 %); 17.3k cycles = 173 µs per frozen
decision (cosim median). **The F2 system (forward + engine) does not fit a 7020 or a ZU3EG** (371 DSP,
118k LUT, int64 C datapath); on a KV260 it fits post-route (72.8k LUT = 62 %, 399 DSP, W1T in URAM)
but closes at 186 MHz, not 200. The F1/F2 BRAM estimates were within
+11…+19 %, DSP/LUT were 3–10× too low. Evidence: [`archive/F3_hls_synthesis/`](../archive/F3_hls_synthesis/README.md).
**F4 (2026-12-13): narrow `ap_int` types, bit-exact.** The F1/F2 width tables are now applied in the C++
(`fpga/hls/snn_types.h`). Every narrowed signal is range-proven, with 0 overflows on all vectors. The
diagnostic PE_LEARN checksums are behind `-DSNN_DIAG`. All output words are unchanged (g++ + Vitis
C-sim on all vectors, cosim on subsets).
* PE_LEARN: 164k → 94k cycles. A learning decision takes ≈ 1.1 ms @ 100 MHz.
* **F2 (`snn_system`) now fits a Zynq-7020 post-route at 100 MHz:** 25.5k LUT (48 %), 132 DSP (60 %),
  129 BRAM36 (92 %).
* **It meets 200 MHz on a KV260** with W1T in URAM + `-DSNN_BRAM_OREG` (WNS +0.049 ns).
* `snn_infer` on the 7020: 7.1k LUT, 25 DSP, 94 BRAM36 post-route.

Evidence: [`archive/F4_narrow_types/`](../archive/F4_narrow_types/README.md).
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
                                                      PL (Vitis HLS, fpga/hls/; two IPs sharing BRAM):
                                                        * sigma-delta LiDAR encoder (64 event channels)
                                                        * ALIF 105 -> 512 -> 512 -> 4 leaky readout, T = 5,
                                                          time-multiplexed, event-driven layer 1 / readout
                                                        -- plasticity engine plast_engine (F2) --
                                                        * ThreshAdapt (per-neuron thresholds, int24 offsets)
                                                        * e-prop: rank-1 updates of the input layer and
                                                          readout, SR write-back with lane LFSRs (ABCD unit)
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

**F2 additions** (see `archive/F2_plasticity_engine/README.md`):

| file | content |
|---|---|
| `plast_engine.h/.cpp` | plasticity-engine IP `plast_engine(s_in, s_out, cmd, flags, status, W0, W1T, W2T, REC_V, REC_Z1, REC_X, DTH)`: AXI4-Stream + AXI4-Lite like `snn_core`, shared memories as `INTERFACE bram` ports (port B of the forward core's true-dual-port BRAMs). Commands PE_LOAD, PE_TA_RESET, PE_LEARN (flags bit 0 ThreshAdapt, bit 1 e-prop) |
| `snn_system.h/.cpp` | C-sim glue: forward core + engine on the same memories (`#include "snn_core.cpp"` models the shared BRAM; `snn_core.cpp` unchanged) |
| `tb_plast_engine.cpp` | testbench: per decision STEP (forward, TA off in the core) + PE_LEARN with the recorded third factor, 31 + 7 words compared |
| `tv_f2/<set>/` | vectors (git-ignored) from `scripts/f2_export_vectors.py`; `make tv_f2`, `make csim_f2` |
| `../hdl/sr_lane.sv`, `../hdl/tb_sr_lane.cpp` | one SR write-back lane in SystemVerilog + Verilator testbench (`scripts/f2_rtl_check.py`) |

**F2 C-sim result:** 0 mismatching words over 12,781 decisions in 9 vector sets: 5 closed-loop sets
(30 MuJoCo episodes, 9,740 decisions, nets 0/1/2, int8 and int6, the golden model driving the
robot; flags TA + e-prop and TA only) and 4 open-loop stress sets (matched η: up to 966 int8
weight changes per decision; int8/int6/int4; flags TA + e-prop and e-prop only).
Verilator: `sr_lane.sv` bit-exact on 80,896 per-synapse vectors (3 lanes).

**Not yet done:** DMA/PYNQ driver, block design, narrowing the C types to the `ap_int<N>` width tables
(the DSP/LUT lever found by F3). Synthesis, timing closure and C/RTL co-simulation (subsets) are done
in F3 (`archive/F3_hls_synthesis/`; new top `snn_infer.{h,cpp}`, `make csim_infer`). The F1 `snn_core` e-prop path (CMD_EP_LOAD / CMD_LEARN, shadow weights) is kept as the
UltraScale+ variant; the F2 engine is the Zynq-7020 variant.

**F3 measured (C/RTL cosim, 7020 @ 100 MHz):** frozen STEP 17.3k cycles median / 18.6k max (173 / 186 µs),
STEP + ThreshAdapt 19.3k median, PE_LEARN (TA + e-prop) 164.3k cycles = 1.64 ms (53.8k of it a diagnostic
checksum), so one learning decision ≈ 1.83 ms = 4.6 % of the period. The original estimate follows.
**Latency estimate (unsynthesised, 100 MHz, 16 lanes; F2 refines it in
`archive/F2_plasticity_engine/resource_estimate.md`: forward 14.3k cycles median / 17.1k max,
PE_LEARN TA + e-prop 101k cycles = 1.0 ms, 0.39 ms with a 64-lane W1T.q backprop, TA only 2.1k
cycles; total ≤ 1.2 ms = 3 % of the 40 ms period):** layer-0 current 512 × 105 / 16 ≈ 3.4 k
cycles (the C++ requests a 16-way unroll with a cyclic partition of W0; unsynthesised, so the achieved II is unverified), neuron
updates 2 × 5 × 512 = 5.1 k cycles, event-driven layer-1 accumulation ≈ 160 spikes × 512 / 16 ≈
5.1 k cycles → ≈ 14 k cycles ≈ 0.14 ms per decision, i.e. < 1 % of the 40 ms decision period.
H3d (≤ 5 ms added loop latency) is therefore dominated by UDP/Linux, not the core.

## 4. Board (D28) and memory budget

Full table: `archive/F1_fixed_point/memory_budget.md` (`scripts/f1_memory_budget.py`); F2 adds the
recording memories and the engine (`archive/F2_plasticity_engine/resource_estimate.md`; DSP estimate
126 DSP48 = 57 % of a 7020, 35 % of a ZU3EG; one SR lane 307 LUT / 41 FF / 2 DSP48E1 by yosys).

| scenario (int8 weights) | BRAM36 (16 lanes) | Zynq-7020 (140) | ZU3EG (216) | KV260 / Pynq-ZU (144 BRAM + 64 URAM) |
|---|---|---|---|---|
| frozen inference | 81 | fits (58 %) | fits (38 %) | fits |
| + ThreshAdapt (16-bit state) | 84 | fits (60 %) | fits (39 %) | fits |
| + e-prop rank-1, stochastic rounding (no shadow) | 101 | fits (72 %) | fits (47 %) | fits |
| F2 full system incl. recordings + engine traces, SR | 117 | fits (84 %) | fits (54 %) | fits |
| F2 full system, 16-guard-bit shadow | 161 | **NO (115 %)** | fits (75 %) | fits |
| + e-prop rank-1, 16-guard-bit shadow weights | 143 | **NO (102 %)** | fits (66 %) | fits |
| + per-synapse eligibility (plastic layers, 16 bit) | 171 | NO | fits (79 %) | fits |
| all 318k synapses plastic + eligibility | 519 | NO | NO | fits (55 BRAM + 64 URAM) |

**Preferred:** Zynq UltraScale+ (Kria KV260 or Pynq-ZU): URAM headroom for every plasticity
variant, DSP48E2 (FireFly family), aarch64 Linux (same ISA as the robot SDK), comparable with
FireFly-S (KV260). **Fallback:** Zynq-7020 (PYNQ-Z2 / Arty Z7-20) with int8 weights, 16-bit
ThreshAdapt state and e-prop by stochastic rounding (no shadow weights). int16 weights do not
fit a 7020 even for inference. **F3 synthesis status:** the table above is the hand model; measured
(HLS): inference + TA 93 BRAM36 on every part; F2 system 139.5 BRAM36 (7020: BRAM 99.6 %, but DSP 169 %,
LUT 222 %), KV260 with W1T in URAM post-route 76.5 BRAM36 + 8 URAM, 72.8k LUT (62 %), 186 MHz — see
`archive/F3_hls_synthesis/`.

## 5. Hypotheses H3a–H3e (R1 §5)

| id | hypothesis | measurement | status |
|---|---|---|---|
| H3a | dynamic energy per decision on the PL ≥ 10× below event-driven code on the ARM | INA228 on the board DC input, ≥ 1 kHz, back-to-back decisions minus idle; cross-check with SAIF-annotated Vivado power | needs board |
| H3b | event-driven vs dense update/forward ≥ 5× (tests the 15.5 vs 0.75 µJ model estimate) | same rig, dense vs event-driven core variants | needs board |
| H3c | fixed-point PL keeps float success within X % in closed loop | simulation with the bit-exact integer model: `archive/F1_fixed_point` §3 (120 paired units, sensor dropout 0.20); HIL later | **supported in simulation for int8:** −0.4 pts [−1.5, +0.7], TOST ±5 equivalent (int6 too; int4 −10.3) |
| H3d | ≤ 5 ms added loop latency (HIL, UDP) | latency percentiles of the UDP round trip vs the software controller | needs board |
| H3e (expected negative) | board static power dominates system energy | idle vs active power | needs board |

## 5b. Next hardware step: HIL plan (for whoever gets a board)

Goal: H3c/H3d on hardware, then H3a/H3b/H3e with the power rig. Everything up to the bitstream is
reproducible without a board; the steps below assume Vivado/Vitis (free WebPACK/Standard licence,
installed by the student, not by an agent) and a PYNQ-Z2 (Zynq-7020) or Kria KV260 / Pynq-ZU.

1. **Synthesis + co-sim (no board).** `vitis_hls`: top `snn_core` and top `plast_engine` as two IPs
   (`INTERFACE bram` ports of the engine -> BRAM ports in the block design; the forward core's big
   arrays move to external `bram` ports too so both IPs see the same true-dual-port BRAMs).
   C/RTL co-simulation with the existing testbenches (`tb_snn_core.cpp`, `tb_plast_engine.cpp` drive
   the same vectors). Compare II/latency/resources with `archive/F2_plasticity_engine/resource_estimate.md`.
2. **Block design.** Zynq PS + AXI-DMA (MM2S/S2MM to the two AXI-Stream pairs through an AXIS switch)
   + AXI-Lite (cmd/flags/status of both IPs) + an AXI GPIO pin toggled at STEP start / LEARN end
   (latency + power synchronisation). 100 MHz on the 7020.
3. **PS driver (`fpga/pynq/`, PYNQ Python first, C later).** `load(params.bin, pe.bin)`;
   per decision `step(frame) -> (S[4], action, stats)`, then `learn(Lout[4]) -> 7 words`. First test:
   replay `tv_f2/cl` on the board and require 0 mismatching words (the same check as the C-sim).
4. **UDP HIL with MuJoCo.** Host PC runs `Go2NavEnv` + walker; per 40 ms decision it sends the
   37-float observation + reward + done (UDP, one datagram, sequence number + host timestamp); the
   PS quantises (`quantise_direct`, `quantise_nearness`, the exact golden code), runs STEP, returns
   the action, then computes the TD error (float critic on the ARM), Lout, and runs LEARN while the
   host simulates the next 40 ms. Log both sides. A host-side "golden shadow" re-runs
   `FxpPlasticController` on the received frames and flags any divergence (bit-exactness in the loop).
5. **Measurements.** H3d: round-trip latency percentiles (p50/p95/p99) of UDP + STEP vs the software
   controller on the host; target ≤ 5 ms added. H3c: the F1 paired protocol (P1 statistics, TOST ±5)
   with the board in the loop on a reduced unit set (MuJoCo time is the bottleneck, not the board).
6. **Power (D4, section 6).** INA228 on the board's DC input, GPIO-synchronised windows: idle (PL not
   configured), idle (PL configured, clocks running), back-to-back STEP, back-to-back STEP + LEARN,
   dense-update variant (H3b), and the same network as event-driven code on the ARM (H3a).
   Energy/decision = ∫(P − P_idle) dt over the GPIO window, ≥ 1,000 decisions per condition.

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
| D2 | HLS core: forward + ThreshAdapt + e-prop rank-1 / ABCD engine (done, C-sim bit-exact); synthesis + co-sim | **synthesised + co-simulated (F3)**: inference fits a 7020; F2 needs type narrowing (DSP/LUT) |
| D2′ | F2: separate plasticity-engine IP (TA + e-prop SR, D29 Zynq-7020 variant), closed-loop C-sim bit-exact, static resource/latency estimate, SR lane RTL + Verilator | **done in simulation** (F2) |
| D3 | UDP HIL with MuJoCo (PYNQ overlay, latency percentiles) | not started |
| D4 | INA228 power rig, H3a–H3e | not started |
| D5 | memristor-style synapse unit (bounded, LFSR stochastic rounding, device-fitted curve; D-A link) | SR lane (`hdl/sr_lane.sv`, bounded, xorshift32 SR) done in F2; device-fitted curve open |

## 8. Related designs (see `docs/references/fpga_acceleration.md`)

* **FireFly** (Li et al., IEEE TVLSI 2023) — DSP48E2-mapped synaptic ops; UltraScale+ only.
* **FireFly-S** (Li et al., arXiv 2408.15578) — dual-side sparsity, 4-bit weights, Kria KV260.
* **FireFly-P** (arXiv 2601.21222) — forward + plasticity engine for adaptive control, 8 µs,
  0.713 W, ~10k LUT: the direct H3 comparator.
* **hls4ml SNN** (Dillon, arXiv 2606.10008) — clock-driven HLS SNN inference with ap_fixed, ~34 µs:
  a flow to cross-check this core against.
* **Spiker+ / Spiker-LL** (Carpegna et al.) — open inference core + local learning on PYNQ-Z2.
* **ReckOn** (Frenkel & Indiveri, ISSCC 2022, arXiv 2208.09759) and its Zynq UltraScale+ port for
  robot-arm control (Linares-Barranco et al., arXiv 2405.12849) — e-prop hardware whose memory
  scales with neurons; the closest published "on-chip e-prop in a control loop on a Zynq".
* **FeNN** (Aizaz, Knight & Nowotny, NICE 2025) — stochastic rounding + saturation for
  low-precision SNN state: the reason the golden model tests 8-bit vs 16-bit vs SR state.

## Directory layout

```
hls/    Vitis-HLS-style C++ core + g++ C-sim testbench (this file §3)
hdl/    hand-written SystemVerilog: sr_lane.sv (SR write-back lane, F2) + Verilator testbench
pynq/   (empty) PS-side driver, UDP server, HIL client (D3)
```
