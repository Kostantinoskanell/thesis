# F5 — the spiking locomotion walker (and its L-ReS-RMA adapter) on the FPGA

**Status (2026-12-13):** the integer walker walks. Integer golden model, closed-loop MuJoCo validation, test vectors, HLS IP
`walker_infer` (bit-exact, g++ + Vitis C-sim + C/RTL cosim), csynth on three parts, post-route on the Zynq-7020. The stretch
goal was also done: the L-ReS-RMA adapter as its own HLS block `loco_adapter`, with the same flow. This replaces the "loco
base ~52 / +3 BRAM36 / +6 DSP48" guesses and the ≈148 BRAM36 full-stack estimate with synthesis numbers.

Every hardware number is labelled **HLS** (Vitis HLS 2026.1 csynth estimate), **post-route** (Vivado 2026.1,
out-of-context, from `C:\f5`) or **vectorless** (Vivado report_power, default activity, i.e. an estimate, not a
measurement). Not committed (as instructed).

## 1. Goal and what was built

| piece | file(s) | what |
|---|---|---|
| integer walker golden model | `src/nmc/fpga/walker_int.py` | integer-only `t2c_sp` (PopSAN T = 2, carried state); docstring = the full numerics spec |
| closed-loop validation | `scripts/f5_validate.py`, `scripts/f5_analysis.py`, `scripts/f5_onestep.py` | 216 MuJoCo episodes per arm; paired TOST; agreement |
| walker vectors | `scripts/f5_export_vectors.py` → `fpga/hls/tv_walker/{s0,s1,s2,stress}` (git-ignored) | 15,400 STEP frames |
| walker IP | `fpga/hls/walker_infer.{h,cpp}`, `walker_types.h`, `tb_walker.cpp`; `make csim_walker`, `make range_walker` | LOAD / STEP, AXIS + s_axilite like `snn_infer` |
| adapter golden model | `src/nmc/fpga/loco_adapter_int.py` | integer extractor (32 features) + 96-neuron bipolar ALIF + e readout |
| adapter validation + vectors | `scripts/f5_adapter.py` → `results/adapter_*.json`, `fpga/hls/tv_adapter/{ws0,ws1,ws2,wstress,s0,s1,s2}` (git-ignored) | 29,759 STEP frames |
| adapter IP | `fpga/hls/loco_adapter.{h,cpp}`, `tb_adapter.cpp`; `make csim_adapter`, `make range_adapter` | same interface style |
| tables, figure, GIFs | `scripts/f5_tables.py`, `scripts/f5_render.py` | `hls_results.csv`, `fullstack.{csv,md}`, `fig_utilisation.png`, 3 GIFs |
| build glue (edited) | `fpga/hls/Makefile` (+ `csim_walker`, `range_walker`, `csim_adapter`, `range_adapter`), `run_hls.tcl` (+ `walker_infer`, `loco_adapter` tops), `.gitignore` (+ `tv_walker/`, `tv_adapter/`) | navigator sources untouched |

## 2. Integer walker model

`t2c_sp`: 48 observations × 10 Gaussian receptive fields = 480 IF encoder neurons → 4 LIF layers 480-128-128-128-120
(d_c = 0.5, d_v = 0.75, v_th = 0.5, hard reset) → population decoder 12 × 10. T = 2 ticks per 50 Hz control step,
state carried across steps.

L9's "q8+s16" transform (int8 weights + int16 state grid) still computes in float: dequantised weights, float biases, a
float normalisation, a float `exp(-z²/2)` encoder and a float decoder. The F5 model is integer-only:

* the observation normalisation and the field centre / width are folded into per-neuron constants C (int17) and K (uint24),
  then `zq = rsr(|obs_q − C|·K, SK)`, `ae = LUT[min(zq, 1279)]` (exp table in Q.14, 1,280 entries, step 1/256);
* each layer has a unit u_k = s_k / 2^3 (s_k = the int8 per-tensor weight scale); biases and thresholds are integers in that
  unit, so a layer is event-driven int8 additions + `rsr(CUR,1)` + `rsr(3·VOLT,2)` + compares;
* decoder: Σ spike count × int8 weight, then one multiply-shift `ACT = sat16(rsr(DACC·MD + BD, 20))` (Q.12);
* `rsr` = round-half-up arithmetic shift (the F1 / F4 rule).

**One finding, fixed:** the float encoder's IF state drifts without bound while an input sits exactly at a field centre
(ae = 1.0 > threshold 0.99 adds 0.01 per tick). The integer V is therefore saturated at 20 bits (64 thresholds). That never
happened in the 216-episode validation (peak 344,220 < 2^20 = 1,048,576); the stress vectors exercise it (1,466
saturations, bit-exact).

**Walkers used:** L9's own checkpoints (`data/l9_final/t2c_sp_s*.pt`) are not on this PC. F5 uses
`assets/lrtma/t2c_sp_s{0,1,2}.pt`, the same L9 recipe (PopSAN T2, carry, λ = 0.3) trained for LRTMA (D43). MuJoCo here is
3.10.0 (L9 used 3.17.0).

### 2.1 Closed-loop validation (MuJoCo)

F5 episode set, disjoint from every L9 (100–199, 9000–9199, ≥ 1e7), LRTMA (71000–72014) and X2 (75000–) seed: the 10
canonical commands × seeds 95000–95004, the 6 novel commands × 95100–95102, and the switch schedule × 95150–95153. That is
72 episodes × 3 walkers = **216 per arm**, 1000 steps (20 s) each. Same harness and fall rule as L9
(`nmc.locomotion.mujoco_walker.run_episodes`). Full tables: `results/validation_table.md`, `validation_summary.json`.

| arm | falls | falls per walker | planar err (m/s) | yaw err (rad/s) | height (m) | min-foot steps (Hz) |
|---|---|---|---|---|---|---|
| float `t2c_sp` | 4/216 | 2/0/2 | 0.152 | 0.168 | 0.302 | 1.75 |
| q8 (L9 int8 weights, float state) | 5/216 | 1/1/3 | 0.150 | 0.165 | 0.302 | 1.75 |
| q8+s16 (L9 phase 2a transform) | 6/216 | 3/2/1 | 0.149 | 0.165 | 0.302 | 1.76 |
| **int (F5, = the IP)** | **3/216** | 0/1/2 | **0.152** | **0.166** | 0.302 | 1.77 |

Paired differences, hierarchical bootstrap over walkers then episodes (`l9_stats.paired`, 95 % CI). ≡ = TOST-equivalent at
the L9 margins: falls ±5 pts, planar ±0.03 m/s, plus yaw ±0.03 rad/s.

| comparison | Δ falls (pts) | Δ planar err | Δ yaw err |
|---|---|---|---|
| int − float | −0.5 [−4.2, +3.7] ≡ | −0.002 [−0.007, +0.002] ≡ | −0.002 [−0.006, +0.003] ≡ |
| int − q8+s16 | −1.4 [−5.6, +2.8] ≡ | −0.000 [−0.004, +0.003] ≡ | +0.000 [−0.003, +0.004] ≡ |
| q8+s16 − float | +0.9 [−2.8, +4.2] ≡ | −0.001 [−0.004, +0.002] ≡ | −0.002 [−0.008, +0.003] ≡ |

**Falls:** the integer walker does not fall more than the float one (3 vs 4/216). Every fall in every arm is `fwd1.0`
(1 m/s) except one `fwd0.8` episode each for q8 and int; the int arm has 2/15 at fwd1.0 against float 4/15.

**Tracking per command** (survivors, pooled; achieved vx, vy, wz):

| command (vx, vy, wz) | float | int |
|---|---|---|
| fwd0.6 (0.6, 0, 0) | 0/15; +0.48, +0.01, +0.04 | 0/15; +0.47, +0.02, +0.02 |
| fwd1.0 (1, 0, 0) | 4/15; +0.68, +0.01, −0.02 | 2/15; +0.71, +0.02, −0.04 |
| back0.5 (−0.5, 0, 0) | 0/15; −0.39, −0.01, −0.01 | 0/15; −0.39, −0.01, −0.01 |
| yawL0.8 (0, 0, 0.8) | 0/15; −0.00, +0.03, +0.68 | 0/15; −0.00, +0.03, +0.70 |
| yawR0.8 (0, 0, −0.8) | 0/15; +0.01, +0.02, −0.63 | 0/15; +0.01, +0.02, −0.63 |
| latL0.4 (0, 0.4, 0) | 0/15; −0.01, +0.32, −0.04 | 0/15; −0.01, +0.32, −0.05 |
| stop (0, 0, 0) | 0/15; −0.00, +0.00, −0.00 | 0/15; −0.00, +0.00, −0.00 |
| switch schedule (planar / yaw err) | 0/12; 0.136 / 0.151 | 0/12; 0.132 / 0.153 |

All 17 commands are in `results/validation_table.md`. The integer walker under-tracks exactly as the float one does
(fwd 0.6 → 0.47 m/s), i.e. it inherits the walker's behaviour; it does not add a bias.

**Decision agreement.** Two views, because closed-loop divergence of the carried state dominates any single-step
difference:

* *Closed loop, same observation stream* (the int arm acts; a float shadow is fed the same observations and keeps its own
  carried state). Mean |Δa| 0.059 per joint; max-joint |Δa| < 0.05 in only 3.5 % of steps; per-neuron spike-count agreement
  L0/L1/L2/L3 97.98 / 97.65 / 97.15 / 95.65 %. L9's own q8+s16 transform gives the same picture against float: 0.058, 3.9 %,
  98.24 / 97.77 / 97.22 / 95.72 %. So the integer model's further step (integer encoder, decoder, biases) adds essentially
  nothing beyond L9's int8 + int16 transform; the two networks drift apart because they are chaotic, not because one is wrong.
* *Teacher-forced one step* (`scripts/f5_onestep.py`, `results/onestep_agreement.json`; 8,400 recorded frames; before every
  step the float networks are put into the integer model's own state, so only one step of arithmetic differs):

  | vs | per-neuron spike agreement L0..L3 | steps with every neuron of a layer equal L0..L3 | mean \|Δa\| | max-joint \|Δa\| < 0.05 |
  |---|---|---|---|---|
  | float | 99.85–99.89 / 99.75–99.79 / 99.66–99.71 / 99.39–99.50 % | 83–88 / 81–83 / 78–80 / 65–70 % | 0.008–0.009 | 65–70 % |
  | q8+s16 | 99.92–99.95 / 99.91–99.93 / 99.88–99.93 / 99.80–99.88 % | 93–95 / 93–96 / 93–95 / 90–93 % | 0.002–0.003 | 90–93 % |

  (ranges over the 3 walkers). The remaining float difference is mostly the int8 decoder and the int8 weights; against
  q8+s16 (same weights) the integer encoder / biases / decoder change one step's action by 0.002–0.003 on average.

**Saturations in closed loop:** 0 state, 0 observation (all 216 episodes, every arm).

### 2.2 GIFs (episode rule fixed before rendering)

Walker s0; the first episode of the F5 validation set for each schedule; float (left) vs integer = `walker_infer` (right), same
reset seed and command, each in its own simulator:

* `f5_walk_switch_s0_seed95150.gif` (+ `_strip.png`): held-out switch schedule, seed 95150, 20 s, a frame every 8 steps.
  Neither falls; planar error 0.143 (float) vs 0.127 (int).
* `f5_walk_fwd06_s0_seed95000.gif`: forward 0.6 m/s, seed 95000, steps 200–350. Neither falls (0.129 / 0.138).
* `f5_adapter_weakRL_fwd06_s0_seed95400.gif`: integer walker alone vs integer walker + integer L-ReS-RMA, rear-left leg at 0.6
  gain, fwd 0.6, seed 95400 (the first adapter-validation seed). Neither falls in this episode; the walker without the
  adapter visibly yaws off its heading, the adapted one keeps it (§6).

## 3. Test vectors

`scripts/f5_export_vectors.py` (deterministic; regenerates identical files). Closed-loop walking of the integer walker:
fwd0.6, fwd1.0, back0.5, yawL0.8, yawR0.8, stop × 300 steps (seeds 95200–95205) plus the switch schedule × 1000 steps
(seed 95250). That is **2,800 frames per walker (s0, s1, s2)**. A stress set (walker s0, 7,000 frames, seed 95300) adds 6,000
held observations (drives the encoder V into saturation) and 1,000 uniformly random int16 frames.

F1 format: `params.bin` (header 32 words, C, K, LUT, B0–B3, BD, packed int8 WD, W0–W3), `frames.bin` (n, then flags + 24 obs
words per frame), `expected.bin` (26 words per frame: 12 actions, 5 spike totals, 9 Fletcher state checksums), `meta.txt`.
The checksums cover the full carried state (V, CUR, VOLT of all layers) after every step, so a single differing state word
fails the frame.

## 4. Walker IP `walker_infer`

**Interface** (as `snn_infer`): AXI4-Stream in/out, s_axilite `cmd` / `flags` / `status`. `CMD_LOAD` streams `params.bin`;
`CMD_STEP` streams flags + 48 int16 observations and returns 26 words (12 int32 actions in Q.12 first). `status` = saturation
count since LOAD.

**Area-first architecture** (50 Hz, 20 ms budget):

* one DSP for the encoder `|d|·K` (480 per tick) and one for the decoder `DACC·MD` (12 per step); everything else is add /
  compare / shift;
* synaptic layers event-driven: per presynaptic spike one weight row is added, 4 int8 weights per 32-bit BRAM word per cycle
  (II = 1);
* weights in BRAM as 32-bit words (27,392 words = 109.6 kB); small per-neuron arrays in LUTRAM; the encoder current is
  recomputed each tick from obs (no 480-entry current buffer);
* `-DWALKER_URAM` moves the four weight memories to URAM (K26).

### 4.1 Widths and range proof

Narrow `ap_int` types from the start (`walker_types.h`, F4 `snn_types.h` style, the same `SNN_SSIG/SNN_USIG` macros,
`snn_types.h` unchanged). `make range_walker` builds the testbench with `-DSNN_RANGE`: every assignment to every narrow type is
checked over all 15,400 vector frames. **Result: 31 signals, 0 overflowing assignments** (`range/walker.txt`,
`range/widths_walker.csv`). Main state widths: V uint20 (saturated), CUR / VOLT int18 (saturated, measured peak −33,599 =
16 bits), ACC int17, decoder sum int14, ACT int16 (saturated). Each width is structural (from the header domain, checked at
LOAD in C-sim) or saturated (see the per-type evidence comments in `walker_types.h`).

### 4.2 Bit-exactness

| check | vectors | result |
|---|---|---|
| g++ `make csim_walker` | s0, s1, s2 (2,800 each) + stress (7,000) = 15,400 frames × 26 words | **0 mismatching words**, action words equal 15,400/15,400; stress saturations 1,466 matched |
| g++ `make range_walker` | same | PASS, 0 overflows |
| Vitis C-sim (`_f5`, 7020) | same 15,400 frames | **PASS, 0 mismatching words** |
| C/RTL cosim (xsim, 7020 @ 10 ns, `_f5cos`) | LOAD + first 60 STEP frames of s0 | **PASS, 0 mismatching words** |
| existing targets (`make clean csim csim_f2 csim_infer`) | navigator tv/, tv_f2/ | PASS (unchanged), log `csim_gpp.log` |

### 4.3 Synthesis per part (HLS estimates)

| part @ clock | BRAM36 | URAM | DSP | FF | LUT | est. clock | STEP latency (cycles, min / max) |
|---|---|---|---|---|---|---|---|
| xc7z020-1 @ 10 ns | 31 (22 %) | – | **2** (0.9 %) | 6,701 | 12,916 (24 %) | 7.297 ns (budget 7.30) | 2,487 / 123,478 |
| xczu3eg-1 @ 5 ns | 30 (14 %) | – | 2 | 5,644 | 12,829 (18 %) | 3.596 ns | 2,487 / 123,432 |
| xck26-2LV @ 5 ns | 30 (21 %) | – | 2 | 5,540 | 12,724 (11 %) | 3.564 ns | – / 123,423 |
| xck26-2LV @ 5 ns, `-DWALKER_URAM` | **3** | 7 (11 %) | 2 | 5,540 | 12,724 | 3.564 ns | same |

The max latency is the dense worst case (every neuron spiking every tick). The weights are 28 of the 31 BRAM36 (W0 = 16
BRAM36, W1 / W2 / W3 = 4 each).

### 4.4 Post-route (7020 @ 10 ns, out of context)

| resource | HLS | **post-route** | of a 7020 |
|---|---|---|---|
| LUT | 12,916 | **4,965** (4,275 logic + 690 memory) | 9.3 % |
| FF | 6,701 | **4,690** | 4.4 % |
| DSP48E1 | 2 | **2** | 0.9 % |
| BRAM36 tiles | 31 | **34.5** (31 RAMB36 + 7 RAMB18) | 24.6 % |
| slices | – | 1,939 | 14.6 % |
| timing @ 10 ns | est. 7.30 ns | **met, WNS +1.552 ns** (8.448 ns ⇒ Fmax ≈ 118 MHz) | |
| power (**vectorless estimate**) | | **0.096 W dynamic** (BRAM 0.021, signals 0.028, clocks 0.020, …) + 0.106 W static | |

The critical path is a BRAM address route (FSM → W0 address, 89 % routing, 1 logic level). HLS over-estimated LUT by 2.6×,
as in F4.

### 4.5 Cosim latency

C/RTL cosim, 7020 RTL @ 10 ns, 60 consecutive closed-loop STEP frames (s0, fwd0.6 from reset):
**STEP = 2,886 – 4,846 cycles, mean 4,211, median 4,255** (LOAD 30,241). At 100 MHz a control step takes ≈ 42 µs, i.e.
0.2 % of the 20 ms budget. It is data-dependent (event-driven); the dense bound is 123,478 cycles = 1.23 ms.
Vectorless energy bound per STEP: 0.096 W × 42 µs ≈ **4 µJ** (dynamic, whole IP incl. clocks / BRAM; not comparable with L9's
26.3 nJ synaptic-operation count).

## 5. Adapter IP `loco_adapter` (L-ReS-RMA, stretch goal)

**Scope.** This is exactly what the locked D43 configuration computes (`use_manifold=False`, `scripts/lrtma_eval.py`):

* the 32-feature reafference extractor (`LocoReafferenceExtractor`): PD residuals, per-leg EMAs, stiffness / under-reach
  ratios with median-of-4 contrasts, slip and heading features;
* the 96-neuron dual-bank bipolar ALIF (`LocoReSRMA`): fc_in 32→96, fc_rec 96×96 on ternary spikes, adaptive threshold;
* the e readout (fc_e 6×96, EMA, ReLU).

The z readout (fc_z, tanh) is not built, because nothing consumes it when `use_manifold=False`. Pathway A
(`physics_compensate_action`: a per-leg 1/g gain on the PD error, clip) stays on the host / PS in float. It is 12 joints ×
a few flops per step, and the adapter's output e_hat (6 × Q.16) is what the PL hands over.

**Integer model** (`src/nmc/fpga/loco_adapter_int.py`): input is the walker's own int16 observation frame (the same STEP
words as `walker_infer`). Features are Q.12, EMA / adapter state Q.16 (int24-saturated, = D43's `_q24`), weights int8
per-tensor (D43's INT8 mode), and the requantisation multipliers are 17-bit with auto-chosen shifts. The divisions are exact
floor quotients saturated at 2^15 − 1. The saturation provably never changes a result, because every quotient is
immediately clipped to ≤ 2.7·2^12. Square roots are exact floor roots. No float anywhere.

### 5.1 Validation (MuJoCo, closed loop with the integer walker)

`scripts/f5_adapter.py --mode validate`: 4 arms × 4 conditions × 3 walkers. Episodes are the 16 L9 commands × seeds
95400–95401 (32 per walker, 96 per arm × condition), 1000 steps. The conditions come from `lrtma_eval.LOCO_CONDS`. Arms:

* Frozen — float walker;
* ReS-float — D43 L-ReS-RMA;
* int-Frozen — F5 integer walker;
* int-ReS — F5 integer walker + F5 integer adapter + host Pathway A, i.e. the FPGA pair.

| condition | Frozen | ReS-float | int-Frozen | **int-ReS (FPGA pair)** | int-ReS − ReS-float falls (pts) [95 % CI] | int-ReS − int-Frozen falls |
|---|---|---|---|---|---|---|
| none | 3/96, xy 0.154 | 1/96, xy 0.158 | 0/96, xy 0.160 | 2/96, xy 0.159 | +1.0 [−2.1, +6.2] | +2.1 [+0.0, +8.4] |
| weak_RL_0.6 | 25/96, xy 0.274 | 13/96, xy 0.225 | 25/96, xy 0.282 | **14/96**, xy 0.219 | +1.0 [−7.3, +9.4] | −11.5 [−24.0, +0.0] |
| weak_FR_0.5 | 65/96, xy 0.175 | 12/96, xy 0.184 | 62/96, xy 0.181 | **15/96**, xy 0.187 | +3.1 [−9.4, +16.7] | **−49.0 [−65.7, −31.2]** |
| weak_FL_0.5 | 73/96, xy 0.193 | 22/96, xy 0.203 | 73/96, xy 0.207 | **22/96**, xy 0.202 | +0.0 [−12.5, +12.5] | **−53.1 [−69.8, −35.4]** |

(falls / 96; xy = planar error of survivors, m/s. Bootstrap over walkers then episodes, 2,000 reps. `results/adapter_table.md`,
`adapter_closed_loop.csv`, task-fail counts and e_hat error there.)

The nominal-condition row is the no-harm check. The integer adapter has 2 falls against 0 for the integer walker alone; the
CI touches 0 ([+0.0, +8.4]). Float D43 has the same pattern the other way round (1 vs 3), and V3 already reported a failed
no-harm test for the navigator adapter. Read this as "no evidence of harm, and no evidence of none" at n = 96.

**The integer stack keeps the adapter's benefit.** Under weak_FR_0.5 the integer adapter cuts falls from 62/96 to 15/96
(float: 65 → 12). No paired difference int-ReS − ReS-float has a CI excluding 0. The e_hat error against the true body shift
is the same (0.035–0.038 vs 0.034–0.040).

**Open-loop agreement** (`results/adapter_agreement.json`; the D43 float extractor + adapter run on the exact observation
stream of the integer closed loop, 14,359 frames, weak_RL_0.6 / none / weak_FL_0.5):

* mean |e_hat_int − e_hat_float| = 0.007–0.008;
* per-channel correlation 0.98–1.00 on the FL and RL gain channels (the shifts present in these vectors) and 0.96–0.97 on
  the friction channel; it is lower (0.3–0.97) on the channels that stay near zero (FR, RR, payload);
* channel means agree to ≤ 0.005.

### 5.2 Bit-exactness and range

| check | vectors | result |
|---|---|---|
| g++ `make csim_adapter` | `tv_adapter/w{s0,s1,s2,stress}` (adapter over the walker vector streams, 15,400 frames incl. random int16) + `tv_adapter/s{0,1,2}` (integer closed loop under weak_RL_0.6 / none / weak_FL_0.5, 14,359 frames) = **29,759 frames × 12 words** | **0 mismatching words** |
| g++ `make range_adapter` | same | **62 signals, 0 overflowing assignments** (`range/widths_adapter.csv`) |
| Vitis C-sim | same | **PASS, 0 mismatching words** (`_f5`, 7020, all 29,759 frames) |
| C/RTL cosim | LOAD + first 40 frames of `tv_adapter/s0` (closed loop, weak_RL_0.6) | **PASS, 0 mismatching words**; STEP 14,117 – 14,213 cycles (mean 14,119), LOAD 3,731 |

### 5.3 Synthesis

| part @ clock | BRAM36 | DSP | FF | LUT | est. clock | STEP latency (cycles, HLS max) |
|---|---|---|---|---|---|---|
| xc7z020-1 @ 10 ns | 8 (5.7 %) | **3** (1.4 %) | 8,019 | 14,427 (27 %) | 8.436 ns | 15,306 (0.15 ms) |
| xczu3eg-1 @ 5 ns | 8 | 3 | 7,653 | 14,442 | 4.113 ns | 15,142 |
| xck26-2LV @ 5 ns | 8 | 3 | 7,177 | 14,254 | 3.955 ns | 14,904 |
| xc7z020-1 @ 10 ns, `-DLAD_FABRIC` (all multipliers in LUTs) | 8 | **0** | 8,539 | 16,028 | **12.806 ns** (misses 10 ns in HLS) | 15,424 |

The est. clock of 8.44 ns exceeds the HLS budget of 7.3 ns (10 ns − 27 % uncertainty), but every scheduled state is ≤ 7.3 ns
and HLS raises no timing warning; Vivado is what counts here.

**Post-route, 7020 @ 10 ns (out of context):**

| resource | v1 (shared multiplier, latency 2) | **final (latency 4, registered operands)** | of a 7020 |
|---|---|---|---|
| LUT | 6,173 | **6,449** (6,151 logic + 298 memory) | 12.1 % |
| FF | 7,145 | **6,633** | 6.2 % |
| DSP48E1 | 3 | **3** | 1.4 % |
| BRAM36 tiles | 10.5 | **10.5** (4 RAMB36 + 13 RAMB18) | 7.5 % |
| timing @ 10 ns | **failed, WNS −0.617 ns** (FSM → operand mux → cascaded DSP) | **met, WNS +0.635 ns** (9.365 ns ⇒ ≈ 107 MHz) | |
| power (**vectorless estimate**) | 0.067 W dyn | **0.071 W dynamic** + 0.104 W static | |

v1 reports are kept as `reports/v1_*`. Cosim STEP ≈ 14.1k cycles = 141 µs at 100 MHz (0.7 % of the 20 ms step).
Vectorless energy bound ≈ 0.071 W × 141 µs ≈ 10 µJ per step.

**Where the area goes** (HLS, 7020): the extractor 6.2k LUT / 0 DSP (+ divider 0.4k, square root 0.4k), the neuron / readout
loops 2.9k / 1 DSP (the fc_in MAC), the shared 36 × 18 multiplier 0.1k / 2 DSP; the rest is control and muxes.

**Against the LRTMA README's "+3 BRAM36 / +6 DSP48":** DSP is lower (3 post-route, of which 2 are one shared multiplier). BRAM
is 3.5× higher (10.5). Three avoidable reasons, not fixed here: HLS splits the int8 weight arrays into 4 banks
(the 4-lane byte loader); BETA / RHO / BA / VTH (96 × 17 bit each) landed in BRAM18 instead of LUTRAM; and 8-bit-wide
arrays waste the 9th / 36th bits. 12,864 weight bytes need 2.8 BRAM36 at full packing, so ≈ 4–5 BRAM36 is reachable. The guess
also left out the extractor, which is the largest logic block (≈ 60 % of the adapter's LUTs).

### 5.4 Is it 0-DSP? (idea I2)

**No, not in the default build, and honestly not "multiplier-free" either.**

* **Multiplier-free already:** what the bipolar spikes promise. fc_rec (96 × 96) and fc_e (6 × 96) are driven by ternary
  spikes, so they are add / subtract / skip; the spike, threshold and reset logic too. So are the extractor's divisions
  (restoring shift-subtract, 15 steps) and square roots (digit by digit).
* **Needs genuine multiplications** (`loco_adapter.cpp` header):
  * **fc_in** — the 32 input features are real-valued (Q.12), not spikes: 3,072 MACs per step;
  * **the leaks and the adaptive threshold** — `beta = exp(−0.02/τ)` with geometrically spaced τ, ρ = 0.85 / 0.96 and
    β_adapt = 0.05 / 0.15 are not powers of two: 3 × 96 multiplies;
  * **the requantisation scales** and the e readout's learned decays;
  * **in the extractor** — r·a, a², qd², ex², ey², c², pe·qd_mean and the EMA constants.
* **Result:** 3 DSP48 (one 16 × 8 MAC + one shared 36 × 18 multiplier = 2 cascaded DSP48E1). `-DLAD_FABRIC` gives **0 DSP**
  for +1.6k LUT (HLS, +11 %). But HLS then estimates 12.8 ns, because the 36 × 18 LUT multiplier is one combinational
  operation and the latency directive was not honoured. That still means ≈ 15.4k cycles at ≈ 78 MHz ≈ 0.2 ms per 20 ms step,
  so a 0-DSP adapter is feasible at a lower clock. It was not implemented.
* **A truly multiplier-free adapter** would need a different model, which is a training change, not a hardware one:
  * power-of-two leaks (τ quantised to 2^−k decays);
  * spike-coded or ternary input features instead of real-valued fc_in inputs;
  * shift-only EMAs in the extractor.

## 6. Full-stack fit (replaces the ≈148 BRAM36 guess)

There are two stacks:

* **inference**: navigator `snn_infer` (F4) + walker + adapter;
* **inference + F2 learning**: `snn_system` (F4, contains the inference core) + walker + adapter.

Numbers per block: post-route where implemented, otherwise HLS, as labelled in the source column of `fullstack.csv`. HLS LUT
is ≈ 2.4–2.6× pessimistic (F4 and here), so an HLS-only LUT total is an upper bound.

| part | stack | navigator BRAM36 / DSP / LUT | walker | adapter | **total BRAM36** (%) | URAM | **DSP** (%) | **LUT** (%) | fits? |
|---|---|---|---|---|---|---|---|---|---|
| 7020 | inference | 94 / 25 / 7,148 | 34.5 / 2 / 4,965 | 10.5 / 3 / 6,449 | **139** (99.3 %) | 0 | **30** (13.6 %) | **18,562** (34.9 %) | yes |
| 7020 | inference + F2 learning | 129 / 132 / 25,466 | 34.5 / 2 / 4,965 | 10.5 / 3 / 6,449 | **174** (124.3 %) | 0 | **137** (62.3 %) | **36,880** (69.3 %) | NO |
| ZU3EG | inference | 91.5 / 22 / 20,271 | 30 / 2 / 12,829 | 8 / 3 / 14,442 | **129.5** (60.0 %) | 0 | **27** (7.5 %) | **47,542** (67.4 %) | yes |
| ZU3EG | inference + F2 learning | 126 / 126 / 60,514 | 30 / 2 / 12,829 | 8 / 3 / 14,442 | **164** (75.9 %) | 0 | **131** (36.4 %) | **87,785** (124.4 %) | NO |
| K26 | inference | 27.5 / 26 / 19,774 + 8 URAM | 3 / 2 / 12,724 + 7 URAM | 8 / 3 / 14,254 | **38.5** (26.7 %) | 15 (23.4 %) | **31** (2.5 %) | **46,752** (39.9 %) | yes |
| K26 | inference + F2 learning | 63 / 138 / 24,975 + 8 URAM | 3 / 2 / 12,724 + 7 URAM | 8 / 3 / 14,254 | **74** (51.4 %) | 15 (23.4 %) | **143** (11.5 %) | **51,953** (44.4 %) | yes |

*fits?* = every resource ≤ 100 % with the numbers shown. The 7020 rows are all post-route. The ZU3EG "NO" for inference + F2
is the HLS LUT total only (BRAM 76 %, DSP 36 %; projected post-route LUT ≈ 52 %, see below).

![utilisation](fig_utilisation.png)

**Against the LRTMA guess.** The guess was nav ≈ 91 + loco base ~52 + loco adapter +3 = ≈ 146 BRAM36 (≈ 148–152 with the VSR
adapter, which is not part of F5), "+6 DSP48" for the adapter. Synthesised:

* nav 94 (post-route);
* walker 34.5 (post-route), against ~52 guessed. `t2c_sp` has 109,688 int8 weights (27,392 32-bit words → 28 BRAM36); the LRTMA estimate counted 217,344 weights;
* adapter 10.5 (post-route), against +3 guessed;
* total **139 of 140 BRAM36** on the 7020 for the inference stack. The 7020 fits the inference stack; it fits on paper with one BRAM36 to spare. That margin is not usable with an AXI-DMA / interconnect, so in
practice the 7020 holds the navigator inference plus the walker (128.5 BRAM36) and the adapter only after the BRAM
savings listed in §5.3. With F2 learning the 7020 is out (174 BRAM36, 124 %). The ZU3EG fits both stacks on BRAM (60 % /
76 %) and DSP. The inference + F2 stack exceeds the ZU3EG on the HLS LUT total (124 %), but HLS LUT is pessimistic: scaling each
block by its measured 7020 post-route/HLS ratio (snn_system 0.42, walker 0.38, adapter 0.45) projects ≈ 36.6k LUT (52 %).
That is a projection, not an implementation. The KV260 fits both stacks with the walker weights in URAM: 74 BRAM36 (51 %) +
15 URAM (23 %), 143 DSP, 52k LUT (HLS-dominated) for inference + F2 learning. So the old conclusion ("does not fit a single
7020; fits an Ultra96-V2 or a KV260 with URAM") holds for the learning stack. The inference-only stack squeezes into a 7020's
BRAM.

## 7. Caveats

* **Not L9's checkpoints.** The walkers are the LRTMA-trained `t2c_sp` (same recipe). L9's 0/420 falls is not re-measured
  here. The F5 float baseline falls 4/216, all at 1.0 / 0.8 m/s forward. MuJoCo 3.10.0 vs L9's 3.17.0.
* **Bit-exact means equal to the integer golden model**, not to the float walker. The float relation is statistical (§2.1):
  TOST-equivalent closed-loop behaviour, 99.4–99.9 % one-step spike agreement.
* **Cosim covers short slices** (60 walker frames, 40 adapter frames), as in F3/F4. The full sets are C-sim.
* **Power is vectorless** (default toggle rates), out-of-context, PL only (no PS, no AXI-DMA). The per-step energy is that power
  × the cosim step time, a bound, not a measurement.
* **Full-stack totals add separately synthesised blocks.** There is no combined block design with AXI interconnect / DMA
  (F4: the 7020 BRAM margin is thin with F2), and the blocks' clocks differ (navigator 200 MHz on the K26, walker / adapter
  at the same 5 ns constraint). The ZU3EG and K26 rows of the walker / adapter are HLS-only.
* **Adapter scope:** the z readout is not built and Pathway A stays on the host. Both are as in the locked D43 configuration,
  but a `use_manifold=True` variant would need fc_z (8×96, ternary → adds) and tanh.
* **The adapter validation is F5's own** (seeds 95400–95401, 4 of D43's 10 conditions). It is not a re-run of the D43
  pre-registered suite.
* **Scratch directory:** `C:\f5` (Vivado OOC projects) is left in place, 241 MB (two Vivado projects). It was not deleted; see the report.

## 8. Reproduce

Python: `C:/Users/hapos/miniconda3/envs/nmc/python.exe` with `OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src`.

```
python scripts/f5_validate.py --workers 2                     # results/validate_*.json (≈ 10 min on 2 workers)
python scripts/f5_analysis.py                                 # results/validation_table.md, validation_summary.json
python scripts/f5_onestep.py                                  # results/onestep_agreement.json
python scripts/f5_export_vectors.py --stress                  # fpga/hls/tv_walker/*
python scripts/f5_adapter.py --mode validate --workers 2      # results/adapter_*.json
python scripts/f5_adapter.py --mode tv_walker                 # fpga/hls/tv_adapter/w*
python scripts/f5_adapter.py --mode export --walkers 0,1,2 --steps 400   # tv_adapter/s*, results/adapter_agreement.json
python scripts/f5_render.py ; python scripts/f5_render.py --adapter      # GIFs
wsl.exe -e bash -c "cd /mnt/c/Users/hapos/Desktop/thesis/fpga/hls && make -s clean && make -s csim && make -s csim_f2 \
    && make -s csim_infer && make -s csim_walker && make -s csim_adapter && make -s range_walker && make -s range_adapter"
# Vitis (Git Bash, fpga/hls; at most 2 at once)
./run_f4.sh walker_infer xc7z020clg400-1 10 csim,csynth _f5
./run_f4.sh walker_infer xczu3eg-sbva484-1-i 5 csynth _f5
./run_f4.sh walker_infer xck26-sfvc784-2LV-c 5 csynth _f5
./run_f4.sh walker_infer xck26-sfvc784-2LV-c 5 csynth _f5uram -DWALKER_URAM
mkdir -p /c/f5 && F4_WORKDIR='C:\f5' ./run_f4.sh walker_infer xc7z020clg400-1 10 csynth,export _f5impl
./run_f4.sh walker_infer xc7z020clg400-1 10 csynth,cosim _f5cos "" tv_walker/s0 60
./run_f4.sh loco_adapter xc7z020clg400-1 10 csim,csynth _f5      # and ZU3EG / K26 @ 5 ns csynth _f5
./run_f4.sh loco_adapter xc7z020clg400-1 10 csynth _f5fab -DLAD_FABRIC
F4_WORKDIR='C:\f5' ./run_f4.sh loco_adapter xc7z020clg400-1 10 csynth,export _f5impl
./run_f4.sh loco_adapter xc7z020clg400-1 10 csynth,cosim _f5cos "" tv_adapter/s0 40
python scripts/f5_tables.py                                   # hls_results.csv, fullstack.*, fig_utilisation.png, range/
```

Logs: `fpga/hls/logs/run_{walker_infer,loco_adapter}_*_f5*.log` (copied into `logs/`), reports in `reports/`.
