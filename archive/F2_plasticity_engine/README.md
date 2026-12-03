# F2 — plasticity engine next to the forward core: HLS C++, closed-loop bit-exact C-sim, resource estimate

**Date:** 2026-12-03 (PC 2, Linux, MuJoCo 3.17.0, g++ only) · **Track:** F2 (continuation of
[F1](../F1_fixed_point/README.md), Phase D / D2 of R1 §5) · **Decision basis:** D28, D29
(`docs/references/sota_decisions.md`) · **Status:** designed and C-simulated bit-exact. One RTL
unit is simulated with Verilator. **Nothing is synthesised with Vivado/Vitis** (not installed, and
licence-gated). All resource and latency numbers are **estimates**.

## TL;DR

1. **Question.** Can the D29 plasticity choice for a Zynq-7020 run as its own time-multiplexed IP
   next to the F1 forward core, bit-exact with the Python golden model, inside a closed control
   loop? The choice is ThreshAdapt with 24-bit offsets plus rank-1 e-prop with stochastic rounding
   (SR) and no shadow weights. And what would that IP cost?
2. **Built.**
   * `fpga/hls/plast_engine.{h,cpp}`: AXI4-Stream + AXI4-Lite interface like `snn_core`. The
     forward core's weights, recordings and threshold offsets are shared as `INTERFACE bram` ports.
   * The engine has three commands: PE_LOAD, PE_TA_RESET and PE_LEARN (flag bits: ThreshAdapt,
     e-prop).
   * e-prop write-back: a 16-lane SR unit with one xorshift32 register per lane and the elastic
     anchor folded in below one LSB.
   * Golden model: `src/nmc/fpga/plasticity_engine.py` (new module; F1's `fixed_point.py` is
     untouched).
   * Vectors: `scripts/f2_export_vectors.py`. Testbench: `fpga/hls/tb_plast_engine.cpp`.
3. **Bit-exactness.** **0 mismatching words in 12,781 decisions**, compared word by word: 31
   forward words + 7 engine words per decision. The decisions come from 9 vector sets:
   * **5 genuinely closed-loop sets:** 30 MuJoCo episodes, 9,740 decisions, nets 0/1/2, int8 and
     int6. The golden model with its plasticity on drives the Go2. The C++ system replays the
     frames and the ARM's third factor, makes **every one of the 9,740 decisions identically**,
     and so would have produced the same trajectories.
   * **4 open-loop stress sets:** up to 966 int8 weight changes per decision; int8/int6/int4.
   * The flag paths TA + e-prop, TA only and e-prop only are all covered.
   * A mutation test catches a 1-bit RNG-seed flip, a +1 in the anchor coefficient, and a +256
     (Q.16) change of one third-factor word.
4. **RTL (optional item).**
   * The SR lane in hand-written SystemVerilog (`fpga/hdl/sr_lane.sv`) is **bit-exact on 80,896
     per-synapse vectors** (3 lanes, 1,922 weight changes).
   * Simulator: Verilator 5.48 from the pip wheel `verilator` (Apache-2.0 wrapper; no licence or
     sign-in).
   * yosys 0.71 (`yowasp-yosys`, pip, ISC), `synth_xilinx -family xc7`: one lane = **307 LUT, 41 FF,
     2 DSP48E1**.
   * The RTL run found a port-width bug that the C++ could not show (debug log).
5. **Estimate** (analytic, II = 1, 16 lanes):
   * **Cycles:** forward 14.3k cycles (median), 17.1k max. PE_LEARN 101k cycles: 1.0 ms at
     100 MHz, of which 87k are the transposed W1·q backprop.
     * With 64 lanes for that backprop: 39k cycles = 0.39 ms.
     * ThreshAdapt alone: 2.1k cycles.
     * Worst case total 1.18 ms = 3 % of the 40 ms decision period.
   * **BRAM36:** 117 for the SR variant (84 % of a 7020, 54 % of a ZU3EG). The shadow variant needs
     161 (**115 % of a 7020**, 75 % of a ZU3EG).
   * **DSP:** 126 DSP48 (57 % / 35 %).
6. **Numerics findings** (exploratory datapath checks, not learning studies):
   * Every plasticity signal fits the assumed widths (measured peaks, §4.1).
   * **The SR write-back is unbiased with exactly the predicted noise.** Over all weights and
     decisions, realised − expected change has mean ≈ 0 and variance / Σ f(1−f) = 0.91–1.05.
   * **At the P3 η the accumulated e-prop signal per weight is far below one LSB.** It sums to
     46 LSB over 53,760 input weights in 2,052 decisions, so:
     * the shadow-register variant changes **no** int8 weight;
     * the SR variant flips 41 weights by ±1, which is noise around a near-zero expectation.
   * This is consistent with e-prop being null on SNN v2 (P2/P3). The hardware cost of plastic
     weights is justified only for rules with a stronger signal (meta-learned / device-aware).

![datapath](fig_datapath.png)

## 1. Design

### 1.1 Partitioning: why a separate IP sharing BRAM

R1 §5 rejected the split "ARM forward, PL update": the update needs every tick's state and the
current weights. F2 keeps the whole network in PL but separates the units:

* **Forward core `snn_core` (F1, unchanged).** Runs STEP with ThreshAdapt **off**: the engine owns
  ThreshAdapt in the F2 system. Each STEP writes the recordings into BRAM:
  * per-tick membrane distance `REC_V = M − THR`,
  * layer-1 spikes `REC_Z1`,
  * the decision's input `REC_X`.
* **Plasticity engine `plast_engine` (F2).** Reads the recordings, W1T and W2T through port B of the
  same true-dual-port BRAMs and writes back W0, W2T and DTH (threshold offsets). It never runs
  concurrently with STEP, so there are no port conflicts.
  * In C-simulation this sharing is modelled by `fpga/hls/snn_system.cpp`, which compiles
    `snn_core.cpp` into the same translation unit and passes its arrays to the engine.
  * For synthesis, `snn_core`'s large arrays would become `bram` ports too (HIL plan, `fpga/README.md` §5b).
* **The ARM (PS)** computes the third factor Lout = δ(onehot − π) in Q.16 from a float linear TD
  critic (the EPropSNNv2 critic) and the 4 returned readout sums.

### 1.2 PE_LEARN (one decision, after STEP; `plast_engine.h` has the full protocol)

1. **Spike counts** `c_lj = #{t : REC_V[l][t][j] > 0}`. This equals the forward spike count because
   z = M > THR ⇔ v > 0. The engine therefore needs no extra spike memory.
2. **ThreshAdapt** (flags bit 0). This is F1's `ThreshAdaptInt` rule with deterministic rounding:
   * state: rbar uint20 (16 fraction bits) and D int24 (24 fraction bits, D29);
   * write-back `DTH = rsr(D·TH0, 24)` fused into the same 1-neuron-per-cycle pass.
3. **e-prop** (flags bit 1). F1's rank-1 signals, unchanged: L1 = s₂ W2ᵀLout; then per tick
   q = ψ₁·L1·s₁, the transposed product L0 = W1T·q with 16 MAC lanes, and the traces P, h, z̄, ē.
   No per-synapse eligibility is stored.
4. **SR write-back** of the input layer (512 × 105) and the readout (4 × 512), 16 synapses per
   cycle. Column c uses lane c mod 16; a lane's RNG advances only when the lane is active:

   ```
   t  = (w << G) + dW_sh                         G = 16 dither bits; dW_sh = rsr(post·pre, ·)
   t' = t + rsr(((a << G) − t)·ANC, 16)          elastic anchor toward the int8 anchor copy a
   s  = xorshift32(s_lane);  u = s >> (32 − G)
   w' = clip(clip(w + floor((t' − (w << G) + u) / 2^G), ±wb), ±qmax)
   ```

   This is the shadow-mode arithmetic of F1 applied to a shadow equal to w << G, with the
   shadow's fraction bits replaced by fresh dither every step. E[w'] = w + (t' − (w<<G))/2^G, so
   both the sub-LSB e-prop step and the sub-LSB anchor pull survive. There is no shadow memory;
   the only extra large memory is the int8 anchor copy (55,808 B).
5. **Outputs** (7 words, TLAST on the last): ThreshAdapt offset checksums Σ(j+1)D_j per layer,
   weight checksums Σ(n+1)w_n of W0 and W2, the number of W0 and W2 weights changed by this LEARN,
   and the XOR of the 16 RNG states.

### 1.3 What changed relative to F1 and why

* **RNG.** F1's Python SR used a counter hash (murmur fmix32): two 32 × 32 multiplies per draw,
  about 4 DSP48 per lane in PL. F2 uses one xorshift32 register per lane (Marsaglia 2003): three
  shift-XORs and no DSP, about 100 LUT/FF per lane.
* **Anchor.** F1's `round_mode="stochastic"` rounds the anchor term to nearest at int8 resolution.
  At anchor 0.005 that term is 0 unless |W0 − W| ≥ 100 LSB, so its anchor is **dead**. F2 rounds
  anchor + update together (test `test_sr_writeback_unbiased_and_anchor_survives`; debug log
  `docs/debug-log/2026-12-03_f2-weight-bound-width-and-dead-anchor.md`). F1's code is unchanged.
* **The F1 e-prop path inside `snn_core`** (CMD_EP_LOAD / CMD_LEARN, 16-guard-bit shadow) stays as
  the UltraScale+ variant of D29. The F2 engine is the Zynq-7020 variant.

## 2. Vector sets and the closed-loop protocol (`scripts/f2_export_vectors.py`)

* **Closed loop (`cl*`).**
  * `nmc.fpga.plasticity_engine.FxpPlasticController`: integer forward + engine, ThreshAdapt
    η = 2⁻¹⁰ (P3 choice), e-prop η = (0.07719, 0.002694) (P3 `eta_choice.json`), anchor 0.005,
    TD critic lr 0.05, γ 0.97.
  * It drives `Go2NavEnv` with sensor dropout 0.20 (P1/P2 fault) on **screening seed 9952**
    (env seeds 995200–995205), which is never used in any evaluation.
  * Every frame (new-episode flag, 41 uint8 direct features, 32 uint16 nearness values) and every
    Lout word is recorded.
  * The export script re-runs the golden system on the recorded frames and Lout and requires
    identity with the live run (it aborts otherwise). That makes the C++ replay equivalent to the
    C++ system being in the loop.
* **Open loop (`ol*`).** F1's `recorded_obs.npz` frames, matched η (18.4 / 7.8e-4) so that many
  updates cross the int8 LSB, ThreshAdapt η = 2⁻⁸, and the deterministic stand-in third factor
  δₙ = 0.5 sin(0.7n) (π from the run's own integer logits).
* Episode outcomes in the closed-loop sets (descriptive only; the sets are datapath tests, not an
  evaluation): 4 of 6 episodes reached the goal in each set.

## 3. Bit-exactness results (`csim_f2.log`, `golden_verify.log`, `mutation_test.log`)

| set | kind | net / preset | flags | decisions | mismatching words | int8 W0 changes (total) | W2 changes | W0 fraction changed at end | mean \|Δθ\| at end |
|---|---|---|---|---|---|---|---|---|---|
| `cl` | closed loop, 6 eps | 0 / int8 | TA + e-prop | 2,052 | **0** | 1,313 | 1,873 | 0.08 % | 0.022 |
| `cl_net1_int8` | closed loop, 6 eps | 1 / int8 | TA + e-prop | 1,918 | **0** | 766 | 1,274 | 0.06 % | 0.022 |
| `cl_net2_int8` | closed loop, 6 eps | 2 / int8 | TA + e-prop | 1,661 | **0** | 1,060 | 1,475 | 0.05 % | 0.023 |
| `cl_net0_int6` | closed loop, 6 eps | 0 / int6 | TA + e-prop | 1,941 | **0** | 225 | 419 | 0.01 % | 0.023 |
| `cl_ta` | closed loop, 6 eps | 0 / int8 | TA only | 2,168 | **0** | 0 | 0 | 0 | 0.022 |
| `ol` | open-loop stress | 0 / int8 | TA + e-prop | 749 | **0** | 723,317 | 3,199 | 43.3 % | 0.077 |
| `ol_ep` | open-loop stress | 0 / int8 | e-prop only | 749 | **0** | 647,370 | 2,611 | 42.9 % | 0 |
| `ol_net0_int6` | open-loop stress | 0 / int6 | TA + e-prop | 749 | **0** | 210,758 | 851 | 26.6 % | 0.082 |
| `ol_net1_int4` | open-loop stress | 1 / int4 | TA + e-prop | 794 | **0** | 56,731 | 210 | 11.8 % | 0.083 |
| **total** | | | | **12,781** | **0** | | | | |

* The golden model reproduces all exported files: `python scripts/f2_export_vectors.py --verify`,
  0 mismatching words (`golden_verify.log`).
* F1's forward-core C-sim (`make csim`) still passes unchanged.
* **Mutation test** (`mutation_test.log`, on `ol`). Each perturbed vector set must fail the C-sim:
  * 1 bit of one lane seed flipped: 11,418 words wrong from decision 0.
  * Anchor coefficient + 1: 10,503 words wrong.
  * One Lout word + 256 (2⁻⁸): 7,680 words wrong from that decision on.
  * One Lout word + 1 or + 16 (≤ 2.4·10⁻⁴) changes **no** output: below the datapath resolution,
    because L1 and post₂ round it away. Q.16 is therefore over-resolved for Lout; about Q.12 would
    carry the same information (exploratory remark).

![closed loop](fig_closed_loop_trace.png)

*Fig.: the `cl` set.*
* Top: cumulative int8 weight changes by the SR write-back. The steps at episode boundaries come
  from the terminal TD error.
* Bottom: mean |threshold offset|. ThreshAdapt converges within the first two episodes (η = 2⁻¹⁰).

## 4. Numerics

### 4.1 Measured datapath widths (`widths.csv`; `cl` + `ol`, 400 decisions each)

Every plasticity signal fits the width assumed in `plast_engine.h`. Bits needed (signed unless noted):

| signal | bits needed |
|---|---|
| Lout | 17 |
| L1 | 15 |
| q | 20 |
| L0 accumulator | 28 |
| P | 10 |
| h, e | 20 |
| z̄ | 18 |
| ē accumulator | 20 |
| post₀ | **30** |
| ΔW0 (sub-LSB units) | 22 |
| ΔW2 (sub-LSB units) | 17 |
| REC_V | 22 |
| D | 24 (it reaches DMAX = 2²² in the η = 2⁻⁸ stress set) |
| rbar | 18 (unsigned) |
| INV, K0m, S1m | 17 / 18 / 18 (unsigned) |

So REC_V can be stored in 24 bits instead of int64/33 bits. The 30-bit post₀ is why the SR lanes'
post × pre product costs 2 DSP48E1. Pre-rounding post₀ to 24 bits would halve that, but it changes
the arithmetic, so it is not done here (it would need a new golden-model variant).

### 4.2 Does the SR write-back behave like ideal SR, and like the shadow register? (`scripts/f2_sr_vs_shadow.py`, `sr_vs_shadow.csv`)

Two golden systems are fed the same frames and Lout, each forward running on its own learned
weights. One uses the F2 SR engine; the other uses F1's shadow register (G = 16), with the same
ThreshAdapt.

| set | layer | mean(realised − expected) LSB | residual var / Σ f(1−f) | Σ\|exact shadow ΔW\| (LSB) | weights changed: SR / shadow int8 | action agreement SR vs shadow system |
|---|---|---|---|---|---|---|
| `cl` (P3 η) | W0 | −0.0005 | 1.02 | 46 | 0.08 % / **0 %** | 98.5 % |
| `cl` | W2 | +0.009 | 0.91 | 28 | 4.4 % / 0 % | |
| `ol` (matched η) | W0 | +0.006 | 1.00 | 40,065 | 43 % / 37 % | 86.4 % |
| `ol` | W2 | +0.0002 | 1.05 | 43 | 11 % / 0 % | |

* **The hardware SR is ideal SR.** Per weight, "realised" is the weight change produced by the SR
  write-back and "expected" is its conditional expectation Σₙ dₙ/2^G. The residual is a
  martingale with mean ≈ 0 and exactly the predicted variance Σ f(1−f) (ratio 0.91–1.05). The
  per-lane xorshift32 dither is therefore statistically indistinguishable from uniform for this
  purpose.
  * The correlation between realised and expected changes in the csv is negative. That is an
    artefact of the anchor feedback, which pulls noise-driven deviations back, and not a bias.
* **At the evaluated P3 η the e-prop signal is below the int8 resolution of either write-back.**
  The exact accumulated shadow change over 2,052 closed-loop decisions sums to 46 LSB across
  53,760 input weights (mean 0.0009 LSB per weight).
  * The shadow system's int8 weights never change.
  * The SR system's 41 changed weights are noise around a near-zero expectation.
  * Neither carries a usable learning signal at this η. This matches the P2/P3 nulls (e-prop ≡
    frozen on SNN v2) and F1 §4.2 (all updates < 1 LSB).
* Under the stress η the two systems diverge: different weights, then different forward passes
  (86 % action agreement). With the zero-mean δₙ stand-in, accumulated changes are mostly
  residual random walk. This set tests arithmetic, not learning quality.
* **Consequence.** SR is the right Zynq-7020 write-back because it is unbiased and has no shadow
  memory. A learning effect at P3 η would need a stronger third factor, larger η, or a rule with
  more signal (M10 meta-learned / D-A device-aware). The engine's ABCD-style post × pre structure
  supports those without new memories.

## 5. Static resource / latency estimate (`resource_estimate.md`, `cycle_budget.csv`, `dsp_estimate.csv`; NOT synthesis)

**Model.**
* II = 1 for every pipelined loop, 16 lanes for the synapse loops, a 12-cycle fill per loop.
* Event-driven layer-1 work comes from the measured spike counts of the `cl` episodes: layer-0
  spikes per decision median 149, max 236.
* Memory: F1's BRAM36 aspect-ratio model.
* DSP: ⌈a/25⌉·⌈b/18⌉ (DSP48E1) or ⌈a/27⌉·⌈b/18⌉ (DSP48E2) per multiplier, at the measured widths.

| quantity | Zynq-7020 (PYNQ-Z2), 100 MHz | ZU3EG (Ultra96-V2), 200 MHz |
|---|---|---|
| forward STEP (median / max decision) | 14.3k / 17.1k cycles = 0.14 / 0.17 ms | 0.07 / 0.09 ms |
| PE_LEARN, TA + e-prop, 16-lane backprop | 101k cycles = 1.01 ms | 0.50 ms |
| … without diagnostic checksums / with a 64-lane W1T·q backprop | 0.96 ms / 0.39 ms | 0.48 / 0.20 ms |
| PE_LEARN, ThreshAdapt only | 2.1k cycles = 0.02 ms | 0.01 ms |
| worst case per decision (forward max + learn) | 1.18 ms = **3.0 % of 40 ms** | 0.59 ms |
| BRAM36, SR write-back (incl. recordings, traces, anchor copy) | 117 / 140 (**84 %**) | 117 / 216 (54 %) |
| BRAM36, 16-guard-bit shadow write-back | 161 / 140 (**115 %, does not fit**) | 161 / 216 (75 %) |
| DSP48 | 126 / 220 (57 %) | 126 / 360 (35 %) |
| LUT of the 16 SR lanes (yosys, one lane × 16) | 4,912 / 53,200 (9 %) | 4,912 / 70,560 (7 %) |

* **The backprop dominates** (87k of 101k cycles): L0 = W1T·q is a dense 512 × 512 product per tick.
  * W1T sits in about 60 BRAM36, which could deliver up to about 4k bits per cycle, so 64 lanes
    (512 bits per cycle) are memory-feasible. They cost +48 DSP48 (8 × 20-bit MACs).
  * Alternatively, ψ₁ could be truncated so that q becomes sparse, making the product
    event-driven. That changes the numerics (new golden variant).
  * Latency is not the constraint anyway: 1.2 ms against a 40 ms period, and H3d's 5 ms budget is
    dominated by UDP and Linux.
* **ThreshAdapt** (the plasticity that helped in P3) costs 2.1k cycles, 2 DSPs and about 5 BRAM36.
  It can ship first; e-prop can be added later.
* **DSP savings not taken:**
  * The anchor coefficient ANC = 328 = 2⁸ + 2⁶ + 2³ is a constant shift-add (−32 DSP).
  * Two int8 × uint8 MACs can be packed per DSP48E2 on the ZU3EG (−8).
* **LUT/FF for the rest of the design is not estimated** beyond the synthesised SR lane. For
  scale, FireFly-P's complete forward + plasticity engine uses about 10k LUT (smaller net). Treat
  any LUT claim as open until Vivado runs.

![cycles](fig_cycle_budget.png)

## 6. Optional RTL check (`scripts/f2_rtl_check.py`, `rtl/`)

* **Tools.** Both installed into a throw-away venv with `uv pip install verilator yowasp-yosys`, no
  licence or sign-in:
  * `verilator` 5.48.0: PyPI wheel by dau-dev/verilator-python, Apache-2.0, bundles upstream
    Verilator + SystemC;
  * `yowasp-yosys` 0.71: ISC, WebAssembly build of yosys.
  * Icarus Verilog has no PyPI package (checked). cocotb is pip-installable but was not needed:
    the testbench is a Verilator C++ harness.
* **What is checked.** `fpga/hdl/sr_lane.sv` implements one lane of §1.2 step 4. Its testbench
  (`fpga/hdl/tb_sr_lane.cpp`) replays per-synapse vectors (w, anchor, ΔW, bound → w') dumped from
  the golden engine: lanes 0, 9 and 15 (lane 9 has 6 draws per W0 row, lane 0 has 7), 8 stress
  decisions, input layer + readout. Result: **80,896 vectors, 0 mismatches**, including 1,922
  weight changes. This also verifies the xorshift32 sequence against Python.
* **Synthesis estimate of one lane** (yosys `synth_xilinx -family xc7`, anchor coefficient as a
  run-time input): 307 LUT (LUT2–6), 54 CARRY4, 41 FF, 2 DSP48E1, unpipelined. This is
  open-source synthesis, not Vivado; Vivado's mapping and timing will differ.
* **Bug found only by RTL.** The weight bound wb = 2·max|W| = 254 LSB had been declared as an int8
  port, so it wrapped to −2. Fixed with a 10-bit port. It also shows that at int8 the bound is
  inactive: the ±127 storage clip binds first.

## 7. Caveats

* **No synthesis, no co-simulation, no board.** The HLS pragmas (pipelining, unroll 16, partitions,
  `bram` interfaces) are unverified. Achieved II, Fmax and resource use may differ from §5.
  The C-sim proves arithmetic equivalence only. One small RTL block is simulated; the HLS-generated
  RTL is not.
* **Shared-BRAM modelling.** Including `snn_core.cpp` into `snn_system.cpp` is a C-sim device. In
  Vitis, `snn_core`'s arrays must become `bram` ports for two IPs to share them, which changes
  `snn_core`'s top signature (not done; F1 code untouched).
* **"Closed loop"** means the golden model drove MuJoCo and the C++ system replayed the recorded
  inputs bit-exactly. The C++ was not itself linked into the simulator loop; by bit-exactness the
  trajectories would be identical.
* **Coverage.** 30 closed-loop episodes on one fault setting (sensor dropout 0.20) and one screening
  seed block. Stress sets cover int8/int6/int4. The widths in §4.1 are peaks on about 800 decisions
  of net 0; keep a margin of 1–2 bits.
* **§4.2 is exploratory:** one set per regime and no seeds × units design. It characterises the
  rounding, not learning.
* **Board figures** (BRAM/DSP/LUT counts) are from the vendor product tables as used in F1. Check
  them against DS190 / DS891 before buying.
* `export_vectors.log` contains a superseded first `cl` export (2 episodes), later replaced by the
  6-episode export in `export_vectors_cl.log`. Its `ol` part is current.

## 8. Literature added (`docs/references/fpga_acceleration.md`, "F2 sweep")

Every entry was checked on its arXiv abstract page (2026-12-03):
* FireFly-P (ISCAS 2026, arXiv 2601.21222);
* ReckOn (ISSCC 2022, arXiv 2208.09759);
* the ReckOn port to a Zynq UltraScale+ for robot-arm control (Linares-Barranco et al., arXiv
  2405.12849);
* ReckOn + X-HEEP heterogeneous SoC on Zynq UltraScale (Barocci et al., arXiv 2605.12217);
* Spiker-LL's reason for choosing STSF over e-prop (arXiv 2605.18003);
* multiplication-free on-chip SNN learning on Artix-7 (arXiv 2604.23218);
* an open low-end-FPGA SNN framework (arXiv 2507.07284);
* SR for reduced-precision neural ODEs (Hopkins et al., arXiv 1904.11263);
* SR for limited-precision training on an FPGA (Gupta et al., ICML 2015, arXiv 1502.02551);
* Marsaglia's xorshift generators (JSS 2003).

## 9. Reproduce (repo root, `.venv`, MuJoCo 3.17.0; ≤ 1 core each)

```bash
OMP_NUM_THREADS=1 python scripts/f2_export_vectors.py                  # cl (6 closed-loop eps, ~1.5 min) + ol (~40 s) -> fpga/hls/tv_f2/
python scripts/f2_export_vectors.py --sets cl_ta,ol_ep                  # flag-path coverage
python scripts/f2_export_vectors.py --sets cl --net 1                   # and --net 2
python scripts/f2_export_vectors.py --sets cl,ol --preset int6
python scripts/f2_export_vectors.py --sets ol --net 1 --preset int4
make -C fpga/hls csim_f2                                                # all sets in tv_f2/, exit 0 = bit-exact
make -C fpga/hls csim                                                   # F1 forward core, unchanged
python scripts/f2_export_vectors.py --verify                            # golden model vs files
python scripts/f2_resource_estimate.py                                  # widths + cycles + BRAM/DSP (~20 s)
python scripts/f2_sr_vs_shadow.py                                       # section 4.2 (~1 min)
uv venv --python 3.11 /tmp/rtlvenv && uv pip install --python /tmp/rtlvenv/bin/python verilator yowasp-yosys
python scripts/f2_rtl_check.py --verilator /tmp/rtlvenv/bin/verilator-cli --yosys /tmp/rtlvenv/bin/yowasp-yosys
python scripts/f2_figures.py
python -m pytest tests/test_plasticity_engine.py tests/test_fixed_point.py   # 8 + 20 tests
```

## 10. Files

| what | where |
|---|---|
| golden model (new module) | `src/nmc/fpga/plasticity_engine.py` (`xorshift32`, `LaneRNG`, `EPropSRInt`, `PlasticEngineInt`, `FxpPlasticController`) |
| HLS engine | `fpga/hls/plast_engine.h`, `fpga/hls/plast_engine.cpp` |
| C-sim system + testbench | `fpga/hls/snn_system.h`, `fpga/hls/snn_system.cpp`, `fpga/hls/tb_plast_engine.cpp`, `fpga/hls/Makefile` (targets `tv_f2`, `csim_f2`), `fpga/hls/.gitignore` (+ `tv_f2/`) |
| RTL lane | `fpga/hdl/sr_lane.sv`, `fpga/hdl/tb_sr_lane.cpp` |
| scripts | `scripts/f2_export_vectors.py`, `scripts/f2_resource_estimate.py`, `scripts/f2_sr_vs_shadow.py`, `scripts/f2_rtl_check.py`, `scripts/f2_figures.py` |
| tests (8) | `tests/test_plasticity_engine.py` |
| logs | `csim_f2.log`, `golden_verify.log`, `mutation_test.log`, `export_vectors*.log`, `rtl/rtl_check.log`, `rtl/yosys_sr_lane_xc7*.{log,txt}` |
| tables | `widths.csv`, `cycle_budget.csv`, `dsp_estimate.csv`, `resource_estimate.{md,csv,json}`, `sr_vs_shadow.csv` |
| figures | `fig_datapath.png`, `fig_cycle_budget.png`, `fig_closed_loop_trace.png` |
| docs | `fpga/README.md` (F2 status, HIL plan §5b), `docs/references/fpga_acceleration.md` (F2 sweep), `docs/debug-log/2026-12-03_f2-weight-bound-width-and-dead-anchor.md` |
| vectors (git-ignored, contain trained weights) | `fpga/hls/tv_f2/*`, `rtl/*_vectors.txt` |
