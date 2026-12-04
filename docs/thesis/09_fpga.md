# Chapter 9 — FPGA implementation of the SNN and its plasticity engine

> Status: **§9.5–9.6 drafted from F1 (`archive/F1_fixed_point/`, verified by the lead 2026-11-27)**;
> §9.1–9.4 and §9.7 are plan. No hardware result exists: the golden model and the HLS core are
> C-simulated only. Vivado/Vitis are not installed on the weekend PC and will not be installed
> (licence acceptance), so nothing is synthesised [src: WEEKEND_PROMPT_2026-11-28.md §4 rule 4].
> `fpga/README.md` was rewritten by F1 and now matches the R1 §5 plan (whole SNN + plasticity in PL).
> §9.6.1 (filled 2026-12-04) reports F2, the plasticity engine in HLS (W2): bit-exact in C-simulation,
> resource estimate only.

## 9.1 Why the question changed

The original H3 was "the FPGA accelerates on-chip learning". At 10–50 Hz decision rates nothing
in this controller is speed-limited (~0.1–0.3 ms per decision on the Zynq's ARM A9), so a speed-up
claim is meaningless. The honest target is **measured dynamic energy per decision**, with
latency as a constraint [src: archive/R1_thesis_review/README.md §5]. The original split — ARM
runs the forward pass, PL runs the R-STDP update — also fails structurally: the update needs every
tick's spikes and weights, so splitting forces per-decision weight synchronisation or stale
weights, and no recent design does it. Every recent on-chip-learning FPGA design keeps forward
pass and learning together in PL (FireFly-P 2026; Spiker-LL 2026 on the same Zynq-7020; ReckOn on
Zynq-7020) [src: archive/R1_thesis_review/README.md §4–§5; docs/references/sota_review_2026-11.md §5].

## 9.2 Architecture (planned)

[src: archive/R1_thesis_review/README.md §5, Phase D]

* **PL:** the whole SNN v2 forward pass (sigma-delta encoder, held layer-1 current, two ALIF
  layers, non-spiking readout) as a **time-multiplexed, event-driven core**, int8 weights,
  `ap_fixed` state, plus a **plasticity engine** whose datapath covers the three-factor family
  (Δw = η·m·(A·e_pre·e_post + B·e_pre + C·e_post + D); R-STDP and e-prop are special cases;
  FireFly-P precedent) and the per-neuron threshold adaptation (ThreshAdapt, whose defaults are
  powers of two so the update is shifts only) [src: archive/M14_new_arms/README.md §A "Defaults"].
* **ARM (PS):** UDP I/O to the simulator, reward / third-factor computation, logging.
* **Interfaces:** AXI-Stream for observations/actions, AXI-Lite for control (free PYNQ drivers).
* **Toolflow:** Vitis HLS for the first working core; hand-written SystemVerilog only for an
  LFSR / stochastic-rounding synapse unit; a bit-exact Python fixed-point golden model with
  C-simulation (and cocotb where available) tests.
* **HIL:** MuJoCo on a PC ↔ FPGA over UDP. On-robot deployment is future work: `unitree_sdk2`
  ships aarch64/x86_64 binaries only, and the Zynq-7000's ARM is ARMv7.

Two results from the earlier chapters fix design choices here:

* **State placement decides the energy verdict.** With neuron state in registers the old
  navigator is 1.84× cheaper than an int8 MLP; with accumulators read-modify-written in SRAM it
  is 0.75× (Chapter 8, Table 8.1). State belongs in PL registers / LUTRAM.
* **Hold the layer-1 current** (computed once per decision from the constant direct input);
  recomputing it every tick doubles SNN v2's energy (Chapter 8, Table 8.2).

## 9.3 Memory budget

Zynq-7020: 140 BRAM36 ≈ 630 KB [src: archive/R1_thesis_review/README.md §5].

| item | count | int8 size | source |
|---|---|---|---|
| old ALIF navigator weights (73→512→512→64) | 332,288 | 332 KB | archive/R1_thesis_review/README.md §5 |
| old net, eligibility traces of plastic layers (input + readout) | ≈ 70k | 70 KB | same |
| **SNN v2 weights (105→512→512→4)** | **317,952** | ≈ 318 KB *(derived: 1 byte per weight)* | archive/P2_snn_v2/README.md §1 |
| SNN v2, e-prop eligibility traces | none needed: for SNN v2 the e-prop update is exactly rank-1 per decision (§9.5) | 0 | archive/F1_fixed_point/README.md TL;DR 4 |
| SNN v2, ThreshAdapt state | 1,024 offsets (+ rate estimates) | ≈ 1–3 KB *(derived)* | archive/M14_new_arms/README.md |

*Table 9.1 — Rows marked "derived" are arithmetic on archived counts, not archived numbers. The
full per-item BRAM36 budget (lanes, banking, URAM boards) is in
archive/F1_fixed_point/memory_budget.md and summarised in §9.5.*

The R1 review concluded that the old network fits at int8 with ~35 % BRAM spare and does not fit
at 16-bit weights, so **int8 is mandatory** [src: archive/R1_thesis_review/README.md §5]. SNN v2
is slightly smaller. A 256-neuron e-prop core already fills ~80 % of a Zynq-7020 in the literature,
so the 1,024-neuron network must be time-multiplexed [src: archive/R1_thesis_review/README.md §4].
int8 post-training quantisation did not hurt the old navigators in closed loop (E1b, |Δ| ≤ 3.7
pts, n.s.) [src: archive/E1_energy_v2/README.md "Method"]; for SNN v2 the closed-loop check is in
§9.5 (int8 TOST-equivalent to float).

## 9.4 Hypotheses (H3a–H3e)

[src: archive/R1_thesis_review/README.md §5]

| id | hypothesis | measurement |
|---|---|---|
| H3a | measured *dynamic* energy per decision ≥ 10× below event-driven ARM A9 code | INA226/INA228 at the DC input, ≥ 1 kHz, back-to-back decisions, idle subtracted |
| H3b | event-driven vs dense plasticity update ≥ 5× (tests the 15.5 vs 0.75 µJ estimate of Chapter 8 §8.5) | same rig, plasticity on/off |
| H3c | fixed-point PL matches float success within X % in HIL | paired closed-loop units, P1 protocol |
| H3d | ≤ 5 ms added loop latency | UDP round-trip percentiles |
| H3e | (expected negative) board static power dominates system energy | idle vs active power |

The PYNQ-Z1/Z2 and Arty Z7 boards have no on-board rail sensing (PS and PL share the 1 V rail),
hence the external INA228 rig [src: docs/references/sota_review_2026-11.md §5]. Comparison points
from the literature: FireFly-P (Cmod A7-35T, 8 µs, 0.713 W — not stated as measured), Spiker-LL
(PYNQ-Z2, 509 mW Vivado estimate, 0.121 ms) [src: docs/references/sota_review_2026-11.md §5 table].

## 9.5 Fixed-point golden model and quantisation study

**Golden model.** `src/nmc/fpga/fixed_point.py` is an integer-only model of SNN v2: integer
sigma-delta encoder, ALIF layers with int32 saturating membranes and the weight scale folded into
the threshold, leaky readout, ThreshAdapt and a rank-1 e-prop engine. Every rounding and
saturation point is specified, with static overflow guards [src: archive/F1_fixed_point/README.md §1].

**Open-loop agreement** (8,901 recorded decisions, 3 nets, sensor dropout 0.20): per-decision action
agreement with float is int8 95.6 %, int6 93.2 %, int4 76.7 % (per-tensor scales); disagreements
sit where the float top-2 margin is small. An int16 preset agrees on 99.84 %, so the datapath is
right and the int8 loss is weight quantisation [src: archive/F1_fixed_point/README.md TL;DR 2].

**Closed loop** (pre-registered; 120 paired units = 3 nets × 40 seeds × 30 episodes, sensor
dropout 0.20, PC 2; MDE80 2.3 pts) [src: archive/F1_fixed_point/README.md §3.2]:

| precision | success [95 % CI] | Δ vs float [95 % CI] | Holm p | TOST ±5 p | action agreement |
|---|---|---|---|---|---|
| float32 | 74.0 % [72.3, 75.6] | — | — | — | 100 % |
| int8 | 73.6 % [72.0, 75.2] | −0.4 [−1.5, +0.7] | 0.62 | < 1e-4 (equivalent) | 95.6 % |
| int6 | 73.4 % [71.8, 74.9] | −0.6 [−1.8, +0.6] | 0.62 | < 1e-4 (equivalent) | 93.2 % |
| int4 | 63.7 % [61.9, 65.6] | −10.3 [−12.2, −8.4] | < 1e-4 | 1.00 | 76.7 % |

(The 74.0 % float figure is this protocol's single-fault dropout set, not the 80.9 % mixed-fault
headline of Chapter 4; it matches the PC-1 pilot frozen arm, 73.7 %.)

**Plasticity numerics.** At the P3-chosen learning rates, 8-bit round-to-nearest state silently
stops both rules: ThreshAdapt offsets never move at η = 2⁻¹⁰, and every e-prop input/readout update
is below one int8 LSB. Plasticity state needs 24 fraction bits (tracks float to 7.6e-6) or 16 bits
with stochastic rounding (4.5e-4). For SNN v2 the e-prop update is exactly rank-1 per decision, so
no per-synapse eligibility memory is needed [src: archive/F1_fixed_point/README.md TL;DR 4;
docs/references/sota_decisions.md D29, which corrects D28's "≥ 16-bit"].

**BRAM budget.** int8 inference + ThreshAdapt: 84 BRAM36 = 60 % of a Zynq-7020; + e-prop with
stochastic rounding 72 %; with a 16-guard-bit shadow 102 % (does not fit). Zynq UltraScale+ boards
with URAM (KV260, Pynq-ZU) fit every variant [src: archive/F1_fixed_point/memory_budget.md]. Board
memory figures should be re-checked against the datasheets before procurement.

## 9.6 HLS core and C-simulation testbench

`fpga/hls/` holds a time-multiplexed HLS C++ core (forward pass, ThreshAdapt, rank-1 e-prop; event-
driven layer 1; AXI-Stream data, AXI-Lite control). Its g++ C-simulation is **bit-exact** with the
golden model: 0 mismatching words over 6,840 decisions (3 nets × int8/int6/int4) in frozen,
ThreshAdapt and e-prop STEP + LEARN modes, the last with shadow-weight checksums while 21–40 % of
int8 input weights change, plus a saturation stress test with > 10⁶ saturation events
[src: archive/F1_fixed_point/README.md TL;DR 6, §5]. **Nothing is synthesised** (no Vitis on the
weekend PC). The latency figures are estimates: ≈ 14k cycles ≈ 0.14 ms per inference at 100 MHz with
16 lanes; the e-prop LEARN pass ≈ 82k cycles ≈ 0.8 ms; both well inside the 40 ms control period.

### 9.6.1 Plasticity engine in HLS (F2)

> W2, PC 2, 3 Dec 2026 (g++ only); verified by the lead, who re-ran `make -C fpga/hls csim` (F1, still
> PASS), `make csim_f2` (PASS, 0 mismatching words) and the 28 unit tests [src:
> archive/F2_plasticity_engine/README.md; archive/W2_session_2026-12-03/README.md entry 3 Dec 10:38;
> docs/references/sota_decisions.md D38]. **C-simulation only — nothing synthesised with Vivado/Vitis, no
> co-simulation, no board.** All resource and latency numbers are estimates.

**Design.** The D29 choice for a Zynq-7020 — ThreshAdapt with 24-bit offsets plus rank-1 e-prop with
stochastic rounding and no shadow weights — as a separate time-multiplexed IP (`plast_engine`) next to
the unchanged F1 forward core, sharing its weight, recording and threshold-offset memories through the
second port of true-dual-port BRAMs; it never runs concurrently with the forward STEP. The ARM computes
the TD third factor. The SR write-back uses 16 lanes with one xorshift32 register each (no DSP; F1's
counter-hash RNG would cost ≈ 4 DSP48 per lane) and rounds the elastic anchor together with the update
below one LSB [src: archive/F2_plasticity_engine/README.md §1].

**Bit-exactness.** **0 mismatching words over 12,781 decisions** (31 forward + 7 engine words per
decision): 5 closed-loop sets (30 MuJoCo episodes, 9,740 decisions, nets 0/1/2, int8 and int6), in which
the golden model with plasticity on drove the Go2 and the C++ system replayed the frames and the ARM's
third factor and made every decision identically, plus 4 open-loop stress sets (up to 966 int8 weight
changes per decision; int8/int6/int4). The flag paths TA + e-prop, TA only and e-prop only are covered,
and a mutation test catches a 1-bit RNG-seed flip, a +1 in the anchor coefficient and a +256 (Q.16)
change of one third-factor word. "Closed loop" here means replay: the C++ was not itself linked into the
simulator loop [src: same TL;DR 3, §3, §7].

**Optional RTL check.** One SR lane hand-written in SystemVerilog is bit-exact on 80,896 per-synapse
vectors in Verilator; open-source yosys (`synth_xilinx -family xc7`, not Vivado) maps it to 307 LUT,
41 FF and 2 DSP48E1. The RTL run found a port-width bug (the weight bound wrapped as an int8 port) that
the C++ could not show [src: same TL;DR 4, §6].

| quantity (estimate, II = 1, 16 lanes) | Zynq-7020 @ 100 MHz | ZU3EG @ 200 MHz |
|---|---|---|
| forward STEP, median / max decision | 0.14 / 0.17 ms | 0.07 / 0.09 ms |
| PE_LEARN, ThreshAdapt + e-prop | 1.01 ms (87k of 101k cycles are the W1ᵀ·q backprop) | 0.50 ms |
| PE_LEARN, ThreshAdapt only | 0.02 ms | 0.01 ms |
| worst case per decision | 1.18 ms = **3.0 % of 40 ms** | 0.59 ms |
| BRAM36, SR write-back (incl. recordings, traces, anchor copy) | 117 / 140 (**84 %**) | 117 / 216 (54 %) |
| BRAM36, 16-guard-bit shadow write-back | 161 / 140 (**115 %, does not fit**) | 161 / 216 (75 %) |
| DSP48 | 126 / 220 (57 %) | 126 / 360 (35 %) |

*Table 9.2 — F2 static estimate, not synthesis [src: archive/F2_plasticity_engine/README.md §5]. Board
figures are from vendor product tables and must be checked against the datasheets.*

The F2 BRAM figures are **not directly comparable** with F1's memory budget in §9.5 (60 % inference +
ThreshAdapt, 72 % with SR e-prop): F2 counts the engine's recordings, traces and int8 anchor copy as well.
Both agree that the SR variant fits a 7020 and the shadow variant does not.

**Numerics findings (exploratory datapath checks, not learning studies).** Every plasticity signal fits
the assumed widths, and the SR write-back is unbiased with the predicted noise (realised − expected change
has mean ≈ 0, variance ratio 0.91–1.05). **At the P3 learning rate the accumulated e-prop signal is far
below one int8 LSB**: 46 LSB summed over 53,760 input weights in 2,052 decisions, so a shadow-register
variant changes no int8 weight and the SR variant flips 41 weights by ±1 around a near-zero expectation.
This is consistent with e-prop being null on SNN v2 (Chapter 5). **ThreshAdapt costs 2.1k cycles, 2 DSP
and about 5 BRAM36** and can ship first; plastic synaptic weights are justified only for rules with a
stronger signal [src: same TL;DR 6, §4–§5; D38]. F2 also found that F1's SR mode had a dead anchor (at
anchor 0.005 the term rounds to 0 unless |W0 − W| ≥ 100 LSB); no archived F1 result is affected (F1 code
unchanged) [src: same §1.3].

<!-- PROPOSED FRAMING (W2), student to confirm -->
*Proposed reading (W2), student to confirm:* given the W2 plasticity results (Chapter 5 §5.6), the
silicon worth building first is the ThreshAdapt path with the D30 gate as a protective safety layer, not
the e-prop engine. Synthesis needs a licensed Xilinx toolchain — a decision for the student.

## 9.7 Later phases (not this weekend)

D3 UDP HIL with MuJoCo (latency percentiles) → D4 INA228 power rig and H3a–H3e → D5 memristor-style
synapse unit (bounded, LFSR stochastic rounding, device-fitted update curve, informed by Chapter 6)
[src: archive/R1_thesis_review/README.md §6 Phase D]. A natural local collaborator is the
Antonakopoulos group at Patras, which has published FPGA emulators of PCM devices validated on
chip measurements (arXiv 2004.03073, 2510.08257) [src: docs/references/sota_review_2026-11.md §5].
Estimated effort for the whole FPGA phase: 10–14 weeks [src: archive/R1_thesis_review/README.md §5].
