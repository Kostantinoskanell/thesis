# Chapter 8 — Energy per decision: what the spiking controllers actually save

> Status: **draft (results prose)**. All energies are **analytical estimates** (45 nm
> Horowitz arithmetic + an SRAM/DRAM access model), not measurements; the measured FPGA number
> is Chapter 9's job. Numbers copied from the cited archives and rechecked on 2026-11-27; L9/L9b
> walker rows and the CIM pointer added 2026-12-03; W2 rows (full-stack energy per metre from L-C/L-C2,
> the L9c device walker, the D-A2 buffer cost) added 2026-12-04.

## 8.1 Why the accounting matters more than the network

The project's own energy number for the navigator changed from **10.4×** to **2.4×** to
**1.53×** cheaper, and for one hardware assumption to **0.75×** (more expensive), without the
network changing — only the accounting [src: archive/E1_energy_v2/README.md "Result";
archive/M6_energy/README.md "Result 1"]. This chapter therefore states, for every number, which
accounting and which hardware assumption it uses. The rule the thesis follows, after the energy
literature (Lemaire et al. 2022; Dampfhoffer et al. 2023; Yan et al. 2024/2026; NeuroBench, Yik
et al. 2025): count memory traffic, compare against a quantised ANN at the same precision,
include neuron-state updates and encoders, and present results as analytical estimates [src:
docs/references/sota_review_2026-11.md §6].

## 8.2 Energy model v2

[src: archive/E1_energy_v2/README.md "Method"]

* Horowitz 45 nm arithmetic: int8 ADD 0.03 / MUL 0.2 pJ; int16 0.05 / 0.8; int32 0.1 / 3.1;
  fp32 0.9 / 3.7 pJ.
* SRAM priced per 64-bit access, log-linearly interpolated over 8 KB → 10 pJ, 32 KB → 20 pJ,
  1 MB → 100 pJ; DRAM 640 pJ per 32 bits.
* Neuron-state updates paid every tick for every neuron; encoder costs included.
* Firing rates measured in closed loop.
* Fairness check (E1b): int8 post-training quantisation does not break either controller in
  closed loop (all |Δ| ≤ 3.7 pts, n.s.; 4 seeds × 20 episodes per cell).
* **QNN twin** (E1c, after Yan et al.): the fair ANN baseline for an SNN with T ticks has
  ⌈log₂(T+1)⌉-bit activations and may skip zero activations [src: archive/E1_energy_v2/README.md
  "E1c"].

## 8.3 The old navigator (T = 20, rate-coded): from 10.4× to "it depends"

**M6, fp32 arithmetic only.** SynOps vs MACs: frozen SNN 125.5 nJ vs MLP 1304.8 nJ (10.4×);
with neuron-state updates and encoder: 549.7 vs 1321.7 nJ (2.4×). At 1.5 % firing the
neuron-state updates (420 nJ) cost 3.4× the synapses (126 nJ) [src: archive/M6_energy/README.md
"Result 1", "Result 2"].

**Per task, not per decision.** With M5's success rates and path lengths, the frozen SNN cost
2276 µJ per successful navigation vs 2280 µJ for the frozen MLP — a dead heat [src:
archive/M6_energy/README.md "Result 4"].

**E1, memory-aware** (ratio = MLP / SNN, > 1 means the SNN is cheaper):

| scenario | MLP (nJ) | SNN (nJ) | ratio |
|---|---|---|---|
| v1: fp32 arithmetic only (M6) | 1322 | 549 | 2.41× |
| fp32 + SRAM | 16137 | 8765 | 1.84× |
| **int8, SRAM** (fair, deployable) | **2037** | **1327** | **1.53×** |
| **int8, SNN state in registers** (FPGA-like) | **2037** | **1110** | **1.84×** |
| int8, accumulators read-modify-write in SRAM per SynOp | 2037 | 2719 | **0.75×** |
| int8, weights streamed from DRAM | 45643 | 22570 | 2.02× |

*Table 8.1 — [src: archive/E1_energy_v2/README.md "Result"].*

Measured activity: 0.42 spikes per synapse per inference, inside Dampfhoffer's break-even band
(0.15–1.38), so sparsity alone does not guarantee an advantage; per decision the SNN performs
139,140 SynOps vs 283,648 MLP MACs (0.49×) [src: archive/E1_energy_v2/README.md "Measured
activity"].

**Against a sparse QNN twin** (MLP ReLU zero fraction measured at γ = 0.56): at T = 20 the SNN
**loses**, 0.73× (state in SRAM) / 0.87× (registers); it still beats a dense int8 MLP accelerator
(γ = 0) by 1.52× / 1.81× [src: archive/E1_energy_v2/README.md "E1c addendum"]. The break-even
spike rate is a property of the memory system: our weight-fetch-dominated single-chip model gives
15.6 % at T = 5 where Yan et al.'s NoC model gives 5.7 %, and plugging our weight-fetch energy
into their equations gives 15.5 % [src: archive/E1_energy_v2/README.md "E1c Findings"].

![energy v2](../../archive/E1_energy_v2/fig_energy_v2.png)
*Figure 8.1 — Seven accounting scenarios, MLP vs SNN. [src: archive/E1_energy_v2/]*

## 8.4 SNN v2: 881 nJ per decision

SNN v2 (Chapter 4) was priced from its measured closed-loop activity on the 150 faulted
evaluation episodes per net (47k decisions per net), including the sigma-delta event input and
encoder; the layer-1 current is computed once per decision and held (the direct input is constant
across ticks, verified bitwise) [src: archive/P2_snn_v2/README.md §2].

| variant (nJ/decision, mean ± SD over 3 nets) | state in SRAM | state in registers |
|---|---|---|
| **SNN v2, layer-1 current held, events + encoder counted** | **881 ± 30** | **821 ± 30** |
| SNN v2, layer-1 recomputed every tick | 1683 ± 31 | 1632 ± 31 |
| same net without the event input | 835 ± 30 | 776 ± 30 |
| sigma-delta encoder front end alone | 0.33 | 0.01 |

| reference | nJ/decision | SNN v2 advantage |
|---|---|---|
| dense int8 MLP r9 (101-512-512-4) + motion front end | 2376 | **2.70×** |
| sparse int8 MLP r9 (measured ReLU-zero fraction 0.594) + front end | 1204 | **1.37×** |
| own structural QNN twin, 3-bit activations, zero-skipping at the SNN's silent fraction | 709–762 | **0.83×** (the twin is cheaper) |

*Table 8.2 — [src: archive/P2_snn_v2/README.md §2].*

Note that the dense int8 MLP reference here (2376 nJ) is the T2 MLP r9 with its motion front end
(101 inputs), not the 37-input M2 MLP of Table 8.1 (2037 nJ); the two rows must not be mixed.

**The claim this supports.** SNN v2 is 2.70× cheaper than the dense int8 MLP and 1.37× cheaper
than a sparse one, at equal task success (Chapter 4). But an equally sparse 3-bit quantised twin
of the same network is ~17 % cheaper still. **The saving comes from activation sparsity and
event-driven computation (≈ 70 % of layer-1 neurons silent per decision), not from spiking per
se.** The thesis claim is "sparse event-driven computation", not "spikes beat QNNs" [src:
archive/P2_snn_v2/README.md TL;DR item 2, §2; WEEKEND_PROMPT_2026-11-28.md §3].

Two design facts follow, both relevant to the FPGA (Chapter 9):

* The **hold** of the layer-1 current is essential: recomputing it every tick doubles the cost.
* The event input adds only 46 nJ (+5.5 %): 12.3 events × 512 accumulates and weight fetches.

`TODO`: per-*task* energy for SNN v2 (µJ per successful episode, as in M6 Result 4) is not in the
archive; it can be computed from `measure.csv` and `eval_r3.csv`.

## 8.5 The cost of learning on the chip

From M6 (fp32 arithmetic accounting, old navigator) [src: archive/M6_energy/README.md "Result 3"]:

| controller | inference | learning | total | vs frozen MLP |
|---|---|---|---|---|
| Frozen SNN | 126 nJ | — | 550 nJ | 2.40× cheaper |
| R-STDP (dense, as implemented) | 125 nJ | 15 538 nJ | 16 088 nJ | 12× costlier |
| R-STDP (event-driven bound) | 125 nJ | 747 nJ | 1 297 nJ | 1.02× cheaper |
| Online MLP (TD(λ) backprop) | 1322 nJ | 7 587 nJ | 8 908 nJ | 6.7× costlier |

The dense eligibility update dominates everything; the event-driven formulation is a 20.8×
reduction and is the quantified target for the plasticity engine (H3b, Chapter 9). These rows use
v1 accounting and the old network; re-pricing e-prop and ThreshAdapt on SNN v2 under v2
accounting is open (`TODO`). ThreshAdapt's state is only 1,024 threshold offsets per net (two
512-neuron hidden layers), so its update cost is per neuron, not per synapse [src:
archive/M14_new_arms/README.md table; archive/P2_snn_v2/README.md §3]. *W2 hardware-side numbers
(not energies):* the F2 engine estimate puts ThreshAdapt at 2.1k cycles and 2 DSP per decision against
101k cycles for ThreshAdapt + e-prop on a Zynq-7020 (Chapter 9 §9.6.1), and an accumulate-then-write
buffer for on-device e-prop costs 12 bits per plastic synapse (0.84 Mbit for the old net) plus, with a
½-step threshold, 3× the write pulses of per-update writes (Chapter 6 §6.5.5).

## 8.6 Locomotion: dense firing loses once memory is counted

[src: archive/L5_energy/README.md; archive/L8_temporal_shrink/README.md §3, §5;
archive/LA_cpg_residual/README.md §4.1]

| walker | accounting | energy | vs MLP | walks? | seeds |
|---|---|---|---|---|---|
| L5 sparse T = 5 (v3 teacher) | v1 fp32 arithmetic | 181.0 nJ | 1.03× cheaper (MLP 186.1) | forward test 3/3 | 1 |
| L8 dense T = 2 + carry | v2 int8 + SRAM | 445 nJ | 0.29× | 5/5 commands | 1 |
| L8 sparse T = 1 + carry, λ 0.1 | v2 int8 + SRAM | 79.2 nJ | **1.61×** (int8 MLP 127.4) | forward 3/3; commands 4/5 (seed 0), 5/5 (seed 1) | 2 |
| L-A no-CPG T = 2, λ 0.3 | v2 int8 + SRAM | 80.0 nJ | **1.59×** | 17/17 batched | 1, test-set selection |
| L-A CPG + SNN T = 3, λ 0.3 | v2 + CPG cost | 152.9 nJ | 0.83× | 17/17 batched | 1, test-set selection |
| **L9 `t2c_sp` (MuJoCo), no-CPG T = 2, λ 0.3** | v2 int8, state in registers (36.1 nJ with state in SRAM) | **26.3 nJ** | **4.8×** (int8 MLP 127.4) | 0/420 held-out falls | 3, pre-registered selection, held-out |
| L9 CPG + SNN T = 2, λ 0.3 (MuJoCo) | v2 + CPG cost | 60.5 nJ | 2.1× | 24/420 falls (fails "walks") | 3 |
| L9b `t2c_sp` after pre-registered PPO (MuJoCo) | v2 int8 | 32.9 nJ | 3.9× | 3/420 falls | 3 |
| L9c dPPO16 on noisy 16-level chips (MuJoCo, W2) | v2 int8, closed-loop rates on the chip | 41.8 nJ | 3.0× (*derived*: 127.4 / 41.8) | 3.0 % falls on `heldout_c` chips | 3 |

*Table 8.3 — Spiking walkers vs the MLP teacher [L9 rows: src: archive/L9_mujoco_spiking_walker/README.md
§4; archive/L9b_walker_followups/README.md §2; L9c row: archive/L9c_device_walker/README.md §4 (the archive
states "still 3× below the int8 MLP")]. Isaac and MuJoCo walkers have different teachers and
different CoT scales and are not compared with each other; within MuJoCo the int8 MLP reference
(48-128³-12, 127.4 nJ) is the same network size as L8's. The L9 energy margin is at worse velocity
tracking than the teacher (+0.046 m/s, not equivalent), while the non-spiking MLP student of the
same size tracks like the teacher. "vs MLP" for the CPG row is derived (127.4 / 60.5).*

* The PopSAN population encoder triples the first layer (480 × 128) and every SynOp is a weight
  fetch with no reuse, so a dense-firing walker at any T ≥ 2 costs 3–12× an int8 MLP under v2 —
  even though v1 accounting made T-shrinking look like a 4× win [src:
  archive/L8_temporal_shrink/README.md §5 item 3].
* Break-even needs both small T and an explicit sparsity penalty. The L-A result shows the penalty
  and broader data matter more than the CPG prior (Chapter 7).
* The L8 sparse T = 1 walker is 79.2 nJ under L8's forward-test spike rates and 90.8 nJ (1.40×)
  under the harsher batched L-A test rates [src: archive/LA_cpg_residual/README.md §4.1,
  row "L8 t1_carry_sp0.1"]; quote the protocol with the number.

![L-A energy vs CoT](../../archive/LA_cpg_residual/fig_energy_cot.png)
*Figure 8.2 — Compute energy vs mechanical CoT, spiking walkers vs MLP. [src:
archive/LA_cpg_residual/]*

## 8.7 Navigation vs locomotion

| layer | best spiking result | accounting | vs fair ANN |
|---|---|---|---|
| navigation (SNN v2) | 881 nJ/decision at 80.9 % success | v2, measured closed-loop activity | 2.70× vs dense int8 MLP; 1.37× vs sparse; 0.83× vs own sparse 3-bit twin |
| locomotion (L8 / L-A) | 79–80 nJ/step | v2 | ≈ 1.6× vs int8 MLP, at higher CoT (0.236 vs 0.154 single-env for L-A no-CPG T2) |
| locomotion (L9, MuJoCo) | 26.3 nJ/step, 0/420 held-out falls | v2 | 4.8× vs int8 MLP, at worse tracking (+0.046 m/s) and CoT +4 % (≡ within ±10 %) |
| full stack (L-C, W2) | SNN v2 + spiking walker: 59.2 µJ/m at 75.1 % success | v2, navigator weights in SRAM, walker state in registers | 0.35× of SNN v2 + MLP teacher walker (170.2 µJ/m, 80.9 %), **at 5.9 pts lower success** |

**Full stack per metre (W2, L-C; analytical).** With both layers spiking, the compute energy per metre
travelled is 59.2 [58.8, 59.6] µJ/m against 170.2 [169.5, 170.9] µJ/m for SNN v2 driving the MLP teacher
walker (−111.0 µJ/m, −65 %); int8 walker weights give 58.6 µJ/m. Once the walker is spiking the navigator
dominates (55.0 of 59.2 µJ/m), and because the spiking walker is slower the navigator spends more
decisions per metre (55.0 vs 47.0 µJ/m). The teacher walker runs in float but is priced as int8, which
favours it [src: archive/LC_full_stack/README.md "Energy", "Caveats" 4]. After closed-loop DAgger the
walker fires slightly less (30.4 vs 32.9 nJ/step) and the stack costs 55.5 vs 170.0 µJ/m on fresh seeds
[src: archive/LC2_closed_loop_dagger/README.md "Full stack"]. As everywhere in this chapter, the energy
margin comes with a quality cost: here −5.9 pts of task success (Chapter 7 §7.10.2).

The earlier layer-specific message ("sparse coding suits discrete navigation, not continuous
motor control") holds in a weaker form: both layers *can* beat a dense int8 MLP once sparsity is
trained in, but navigation does so at equal task quality while every spiking walker pays in
mechanical cost of transport, which on a robot outweighs any compute saving by ~10⁵ (Chapter 7
§7.7).

## 8.8 Compute-in-memory: framing only

E1 shows that the SNN's energy is dominated by weight fetches from SRAM. In-memory computing
(memristive crossbars) targets exactly that cost. This thesis has no measured per-MAC RRAM
figures, so the point is made qualitatively and no quantitative CIM scenario is reported [src:
archive/R4_experiment_design/README.md §3 "CIM framing"; archive/R5_prodromakis_link/README.md].
Chapter 6 asks the complementary question: whether on-chip learning survives such devices.
Chapter 10 §10.4 develops the discussion: why removing weight movement attacks the term on which the
SNN's advantage in this model is built, the device-resolution target for on-chip e-prop, and the
inference/learning precision asymmetry seen both on memristive devices and in fixed point.

## 8.9 What goes in the thesis, and how to phrase it

1. "Under int8 accounting with SRAM weight traffic and measured closed-loop activity, the SNN v2
   navigator is estimated at 881 ± 30 nJ per decision, 2.7× below a dense and 1.37× below a
   sparse int8 MLP of equal task success; an equally sparse 3-bit quantised twin is ~17 %
   cheaper. The saving comes from sparse, event-driven computation."
2. Never quote M6's 10.4× as a system claim [src: archive/E1_energy_v2/README.md
   "Interpretation"].
3. Always state where neuron state lives (registers vs SRAM) and whether the comparison ANN skips
   zeros.
4. Locomotion: pair every nJ number with its CoT, falls, and seed count; full stack: pair every µJ/m
   number with its success rate (59 vs 170 µJ/m at 75.1 vs 80.9 %).
5. All numbers are analytical; the FPGA measurement (Chapter 9, H3a) replaces them.
