# Chapter 9 — FPGA implementation of the SNN and its plasticity engine

> Status: **plan + `TODO(W1)` placeholders.** No hardware result exists yet. The fixed-point
> golden model and the HLS C-simulation core are being built on 28–29 Nov 2026 (weekend Track D,
> archive `archive/F1_fixed_point/`, not yet created). Vivado/Vitis are not installed on the
> weekend PC and will not be installed (licence acceptance), so this weekend covers only the
> toolchain-free parts [src: WEEKEND_PROMPT_2026-11-28.md §4 rule 4, §6 Track D].
> `fpga/README.md` still describes the superseded "PL does only the R-STDP update" plan; the
> current plan is R1 §5.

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
| SNN v2, e-prop traces of plastic layers (105×512 + 512×4) | 55,808 *(derived)* | ≈ 56 KB *(derived)* | derived from archive/P2_snn_v2/README.md §3 |
| SNN v2, ThreshAdapt state | 1,024 offsets (+ rate estimates) | ≈ 1–3 KB *(derived)* | archive/M14_new_arms/README.md |

*Table 9.1 — Rows marked "derived" are arithmetic on archived counts, not archived numbers.*

The R1 review concluded that the old network fits at int8 with ~35 % BRAM spare and does not fit
at 16-bit weights, so **int8 is mandatory** [src: archive/R1_thesis_review/README.md §5]. SNN v2
is slightly smaller. A 256-neuron e-prop core already fills ~80 % of a Zynq-7020 in the literature,
so the 1,024-neuron network must be time-multiplexed [src: archive/R1_thesis_review/README.md §4].
int8 post-training quantisation did not hurt the old navigators in closed loop (E1b, |Δ| ≤ 3.7
pts, n.s.) [src: archive/E1_energy_v2/README.md "Method"]; it has **not** yet been checked for
SNN v2 (§9.5).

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

## 9.5 Fixed-point golden model and quantisation study — `TODO(W1)`

> **`TODO(W1)` — weekend Track D, `archive/F1_fixed_point/`. Copy from the archive once verified.**

What will go here:

1. **Bit-exact Python int8/`ap_fixed` model** of the SNN v2 forward pass (sigma-delta events,
   held layer-1 current, ALIF dynamics, membrane readout) and of the plasticity engine
   (ThreshAdapt; e-prop/ABCD datapath). Number formats per signal (weights, currents, membrane,
   adaptation, thresholds, traces) in a table.
2. **Quantisation study:** closed-loop success of int8 (and int4/int6) SNN v2 vs float on a
   powered paired unit set (extension of `scripts/quant_check.py`), with paired Δ, CI and TOST
   ±5. Table skeleton:

   | precision | success | Δ vs float [95 % CI] | TOST ±5 | action agreement |
   |---|---|---|---|---|
   | float32 | 80.9 % (reference, 150 faulted seeds) | — | — | 100 % |
   | int8 | `TODO(W1)` | `TODO(W1)` | `TODO(W1)` | `TODO(W1)` |
   | int6 | `TODO(W1)` | `TODO(W1)` | `TODO(W1)` | `TODO(W1)` |
   | int4 | `TODO(W1)` | `TODO(W1)` | `TODO(W1)` | `TODO(W1)` |

3. **BRAM budget** of the chosen formats vs the Zynq-7020 (replaces the derived rows of
   Table 9.1).

## 9.6 HLS core and C-simulation testbench — `TODO(W1)`

> **`TODO(W1)`** — HLS C++ forward core (time-multiplexed, AXI-Stream/AXI-Lite) with a
> C-simulation testbench that matches the golden model bit-exactly (g++ only). Report: interface
> spec, loop structure / multiplexing factor, bit-exactness over N recorded closed-loop
> decisions, and (only if a licensed toolchain is available later) synthesis resources and
> timing.

## 9.7 Later phases (not this weekend)

D3 UDP HIL with MuJoCo (latency percentiles) → D4 INA228 power rig and H3a–H3e → D5 memristor-style
synapse unit (bounded, LFSR stochastic rounding, device-fitted update curve, informed by Chapter 6)
[src: archive/R1_thesis_review/README.md §6 Phase D]. A natural local collaborator is the
Antonakopoulos group at Patras, which has published FPGA emulators of PCM devices validated on
chip measurements (arXiv 2004.03073, 2510.08257) [src: docs/references/sota_review_2026-11.md §5].
Estimated effort for the whole FPGA phase: 10–14 weeks [src: archive/R1_thesis_review/README.md §5].
