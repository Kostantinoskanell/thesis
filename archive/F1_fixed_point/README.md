# F1 — fixed-point golden model, quantisation study, FPGA groundwork (D1 / M7′)

> *Note 2026-12-03 (W2, F2): `EPropInt(round_mode="stochastic")` rounds the elastic anchor away (it acts only when |W0 − W| ≥ 100 LSB). No archived F1 result is affected (the e-prop vectors use the shadow mode). Use F2's `EPropSRInt` for the SR variant — `../F2_plasticity_engine/`, `docs/debug-log/2026-12-03_f2-weight-bound-width-and-dead-anchor.md`.*

**Date:** 2026-11-27 (PC 2, Linux, MuJoCo 3.17.0) · **Track:** D of the W1 weekend plan ·
**Builds on:** `../P2_snn_v2/` (SNN v2), `../P3_adaptation/` (ThreshAdapt / e-prop parameters),
`../R1_thesis_review/README.md` §5 + Phase D, D28 (`docs/references/sota_decisions.md`) ·
**Status:** D1 done in simulation; HLS core C-simulated bit-exact; nothing synthesised (no Xilinx tools).

## TL;DR

1. **Golden model.** `src/nmc/fpga/fixed_point.py` is an integer-only model of SNN v2. It covers
   the sigma-delta encoder, the ALIF layers, the leaky readout, ThreshAdapt, and an e-prop/ABCD
   engine.
   * Weights int8 (int6/int4 variants); membranes int32 with the scale folded into the threshold.
   * Every rounding and saturation point is specified, with static overflow guards.
2. **Open-loop agreement with float** (8,901 recorded decisions, 3 nets, sensor dropout 0.20):
   * Per-decision action agreement: **int8 95.6 %**, int6 93.2 %, int4 76.7 % (per-channel scales
     97.1 / 95.4 / 90.9 %).
   * Median logit error: int8 0.073 (float logit range median 0.97).
   * Disagreements happen where the float top-2 margin is small (median 0.058 vs 0.46 overall).
   * The int16 sanity preset agrees on 99.84 %, so the datapath reproduces the float model; the int8
     loss comes from weight quantisation.
3. **Closed loop** (pre-registered; 120 paired units, 14,400 episodes, sensor dropout 0.20,
   MDE 2.3 pts; float 74.0 %):
   * **int8 −0.4 pts [−1.5, +0.7], TOST ±5 equivalent** (p < 1e-4);
   * int6 −0.6 [−1.8, +0.6], equivalent;
   * **int4 −10.3 [−12.2, −8.4]**, Holm p < 1e-4.

   The FPGA arithmetic at int8 (and int6) keeps success; int4 per-tensor does not.
4. **Plasticity numerics:**
   * **ThreshAdapt.** 8-bit state with round-to-nearest underflows. At P3's η = 2⁻¹⁰ the thresholds
     **never move** (all offsets 0); at η = 2⁻⁸ the state drifts to the wrong values (correlation
     with float 0.08). 16-bit offsets leave a λ-decay deadband (error ≤ 2⁻⁸). The new default of
     **24-bit offsets** tracks float to 7.6e-6; 16-bit + stochastic rounding reaches 4.5e-4.
   * **e-prop.** For SNN v2 the update is **rank-1 per decision**: exact to 3e-16 in float64, so it
     needs no per-synapse eligibility memory. At the P3-chosen η every input-layer and readout update
     is below one int8 LSB, so round-to-nearest silently freezes learning. A shadow register
     (≥ 16, better 24 guard bits) or stochastic rounding is required.
5. **Memory.** int8 inference + ThreshAdapt uses 84 BRAM36 (**60 % of a Zynq-7020**). Adding e-prop
   with stochastic rounding still fits (72 %); with a 16-guard-bit shadow it does not (102 %).
   Zynq UltraScale+ boards with URAM (KV260, Pynq-ZU) fit every variant up to all 318k synapses
   plastic. int16 weights do not fit a 7020 even for inference.
6. **HLS core.** `fpga/hls/` holds the forward pass, ThreshAdapt and the rank-1 e-prop engine:
   time-multiplexed, event-driven layer 1, AXI-Stream + AXI-Lite. Its g++ C-simulation is
   **bit-exact with the golden model** (0 mismatching words).
   * Coverage: 6,840 decisions over 3 nets and int8/int6/int4, in three modes: frozen, ThreshAdapt,
     and e-prop STEP + LEARN with shadow-weight checksums (21–40 % of int8 input weights change
     during the sequence, so learned weights feed back into the forward pass).
   * Plus a saturation stress test with > 10⁶ saturation events.

## 1. Design

### 1.1 Integer forward pass (`FxpSNNv2`, `FxpConfig`, presets `int8/int6/int4/int16`)

The float reference is `nmc.controllers.snn_v2.SNNv2Controller` (identical to `LIFNet._run_membrane`).

| element | integer form | notes |
|---|---|---|
| weights | int*b* symmetric, per tensor (option: per output row for the hidden layers) | rint half-even offline |
| direct inputs (41) | uint8, 1.0 = 255 (ARM-side preprocessing of `encode_nav_obs_direct`) | |
| events (64) | n · 85 (= n/3 · 255, **exact**) | needs even x_bits |
| LiDAR nearness → encoder | uint16 in units of θ/256 | integer sigma-delta: `acc += Δ`, `n = min(|acc| >> 8, 3)`, re-anchor on event |
| layer-0 current | `I0 = W0q · xq`, computed **once per decision** and held | the input is constant over the T ticks |
| membrane | int32 saturating, unit u_l = s_l · s_in · 2^-F_l, F = 0/8/8 | **threshold folding**: TH0 = rint(1/u), KA = rint(1.5/u) |
| leak | `M ← rsr(BQ·M, 16) + I`, BQ = rint(0.95·2^16) | rsr = round-half-up shift |
| adaptation | `A ← rsr(RQ·A, 16) + z·2^12`, `THR = TH0 + dTH + rsr(KA·A, 12)` | |
| spike / reset | `z = M > THR`; `M −= z·THR` | strict >, as the float Heaviside |
| readout | `O ← sat(rsr(BQ·O,16) + (W2q·z) << 8)`; `S ← sat40(S + O)`; action = first argmax | logits = S·u₂/T |

`build_params` rejects configurations that would overflow int64 or whose threshold does not fit the
membrane register (see the debug-log entry `2026-11-27_fxp-int64-overflow-and-ta-deadband`).

### 1.2 ThreshAdapt (`ThreshAdaptInt`)

This is the M14/P3 rule in spike-count units. α, η and λ are powers of two (shifts), and 1/(Tσ*) is a
per-neuron constant. Rates rbar and r* are held with 16 fraction bits; z has 12 fraction bits.
The threshold offset D has 24 fraction bits (int24) and is written back as
`dTH = rsr(D·TH0, 24)` (v_th = 1). Variants: `TA_STATE8` (8-bit state, round-to-nearest),
`TA_STATE8_SR` (8-bit + stochastic rounding), `TA_DTH8_SR` (8-bit offset + SR, 11-bit rate),
`dth_frac_bits=16` with or without SR.

### 1.3 e-prop as an ABCD datapath (`EPropInt`, `abcd_update`)

The SNN v2 input is constant within a decision and the state is reset per decision. Every per-synapse
trace of the P2 derivation (P2 README §3.1) therefore factorises: `zbar_t,i = g_t x_i` with
`g_t = Σ_{k≤t} β^k`. The update of the two plastic layers is rank-1:

* `ΔW0_ji = η · P_j · x_i`, with
  * `P_j = Σ_t L0_tj c_t ψ_tj (g_t − β_a h_{t−1,j})`
  * `h_tj = ψ_tj g_t + (ρ − ψ_tj β_a) h_{t−1,j}`
* `ΔWo_kj = η · Lout_k · ē_j`, with `ē_j = (1/T) Σ_t zbar_tj`.

**Check:** the rank-1 form equals `EPropSNNv2._update` with a maximum relative error of **3.4e-16**
over 540 real decisions (3 nets × 3 η settings). The hardware therefore needs per-neuron traces
(P, h, ē, L: 4 × 512 words), a ψ LUT (1024 × 16 bit), and one weight-update pass over the plastic
rows. No per-synapse eligibility memory is needed, unlike R1's estimate of 70k eligibility words.

**ABCD datapath.** The generic unit computes `ΔW_ji = rsr(A·post_j·pre_i + B·pre_i + C·post_j + D, shift)`.
η, the third factor and the per-row weight scale are folded into the per-row `post_j` (computed
once per row). e-prop is the case A = 1, B = C = D = 0. The meta-learned ABCD rule (R1 M10) and
R-STDP (with pre/post traces) use the same unit.

**Inputs from the ARM:** `Lout = δ(onehot − π)` in Q.16, from the TD critic and a softmax over the 4
returned logits.

**Weight write-back:** a shadow register int8 + G guard bits (`round_mode="shadow"`, default G = 16),
stochastic rounding (`"stochastic"`, counter-based hash = LFSR stand-in), or `"nearest"` (shows the
loss). The anchor `W += 0.005 (W0 − W)` needs a W0 copy.

## 2. Open-loop agreement (`scripts/f1_golden_check.py`)

**Data.** The float frozen SNN v2 drives Go2NavEnv (sensor dropout 0.20) on screening seeds
9950–9951. These seeds are never used in any evaluation. 5 episodes × 2 seeds × 3 nets = 30 episodes,
**8,901 decisions** (`recorded_obs.npz`, MuJoCo 3.17.0). Each integer config replays the same
observation sequences with its own integer encoder.

**Reference scale.** The float logit range (max − min) has median **0.97**; the top-2 margin has
median **0.46**.

| config | action agree % | logit err median | p95 | rel. err median % | event agree % | spike-count agree % | float top-2 margin at disagreements (median) | saturations | peak membrane bits | peak S bits |
|---|---|---|---|---|---|---|---|---|---|---|
| int16 (sanity) | 99.84 | 0.000 | 0.011 | 0.0 | 99.97 | 100.0 | 0.029 | 0 | 36 | 29 |
| **int8** | **95.63** | **0.073** | 0.194 | 7.7 | 99.67 | 98.8 | 0.058 | 0 | 21 | 21 |
| int6 | 93.24 | 0.124 | 0.288 | 13.0 | 99.67 | 97.1 | 0.085 | 0 | 19 | 19 |
| int4 | 76.70 | 0.298 | 0.615 | 31.3 | 99.67 | 89.3 | 0.235 | 0 | 17 | 17 |
| int3 | 65.27 | 0.520 | 0.870 | 55.2 | 99.67 | 80.8 | 0.365 | 0 | 15 | 14 |
| int2 | 68.73 | 0.570 | 0.940 | 58.6 | 99.67 | 80.3 | 0.421 | 0 | 11 | 1 |
| int8 per-channel | 97.05 | 0.045 | 0.160 | 4.8 | 99.67 | 99.3 | 0.041 | 0 | 23 | 21 |
| int6 per-channel | 95.41 | 0.085 | 0.208 | 8.8 | 99.67 | 98.7 | 0.059 | 0 | 21 | 19 |
| int4 per-channel | 90.87 | 0.181 | 0.384 | 18.9 | 99.67 | 96.3 | 0.111 | 0 | 18 | 17 |
| int8, x 6 bit | 95.52 | 0.075 | 0.193 | 7.8 | 99.67 | 98.7 | 0.058 | 0 | 21 | 21 |
| int8, x 4 bit | 94.44 | 0.092 | 0.237 | 9.6 | 99.67 | 98.4 | 0.065 | 0 | 21 | 21 |
| int8, leak 8 bit | 95.65 | 0.072 | 0.192 | 7.6 | 99.67 | 98.8 | 0.058 | 0 | 21 | 21 |
| int8, leak 12 bit | 95.60 | 0.073 | 0.194 | 7.7 | 99.67 | 98.8 | 0.057 | 0 | 21 | 21 |
| int8, F = 0/0/0 | 95.67 | 0.073 | 0.193 | 7.6 | 99.67 | 98.8 | 0.058 | 0 | 20 | 13 |
| int8, F = 0/4/4 | 95.65 | 0.073 | 0.193 | 7.6 | 99.67 | 98.8 | 0.058 | 0 | 20 | 17 |
| int8, Fa 6 | 95.72 | 0.073 | 0.194 | 7.7 | 99.67 | 98.8 | 0.058 | 0 | 21 | 21 |
| int8, mem 24 bit | 95.63 | 0.073 | 0.194 | 7.7 | 99.67 | 98.8 | 0.058 | 0 | 21 | 21 |
| int8, mem 20 bit | 95.63 | 0.073 | 0.194 | 7.7 | 99.67 | 98.8 | 0.058 | 44,951 | 21 | 21 |
| int8, mem 16 bit (F 0/8/8 or 0/0/0) | invalid: the layer-0 threshold (≈ 39k LSB) needs ≥ 17 bits | | | | | | | | | |
| int8, sigma-delta k = 4 | 93.81 | 0.108 | 0.268 | 11.3 | 96.15 | 97.2 | 0.077 | 0 | 21 | 21 |
| int8, sigma-delta k = 0 (θ units) | 92.11 | 0.141 | 0.333 | 14.6 | 88.50 | 95.5 | 0.097 | 0 | 21 | 21 |

**Reading.**
* The int8 error is almost entirely **weight quantisation**. Every state-precision knob tested
  (input 6 bits, leak 8 bits, F = 0, Fa = 6, 24-bit membrane) changes agreement by ≤ 0.1 pt.
* Hardware can therefore shrink the state: 24-bit membranes, 8–12-bit leak coefficients, 8-bit
  adaptation fraction. A 20-bit membrane saturates (44,951 events) without changing agreement;
  24 bits is the safe choice.
* **Per-channel scales** recover about half of the int8 loss (97.1 %) and make int4 usable offline
  (90.9 %). They cost one threshold and one KA constant per neuron, which the core stores anyway.
  They were **not** a closed-loop arm (exploratory, chosen after seeing the sweep).
* The sigma-delta nearness needs sub-θ resolution: k = 8 gives 99.7 % event agreement; k = 0 gives 88.5 %.
* Disagreements occur at small float margins: median 0.058 for int8, against 0.46 over all decisions.

Figures: `fig_agreement_vs_bits.png`, `fig_logit_error_hist.png`.

![agreement](fig_agreement_vs_bits.png) ![logit error](fig_logit_error_hist.png)

## 3. Closed-loop quantisation study (H3c in simulation)

### 3.1 Pre-registration (written 2026-11-27, before any closed-loop quantised episode; verbatim)

* **Question.** Does the bit-exact integer SNN v2 (the arithmetic the FPGA core will run) keep
  the float network's closed-loop success? (H3c in simulation.)
* **Arms (fixed now):** `Frozen SNNv2` (float reference, re-run on this PC, MuJoCo 3.17.0),
  `FxP int8 SNNv2`, `FxP int6 SNNv2`, `FxP int4 SNNv2` = `nmc.fpga.fixed_point.PRESETS`
  `int8/int6/int4`: per-tensor symmetric weights at 8/6/4 bit, 8-bit direct inputs (events exact),
  32-bit saturating membranes with F = 0/8/8 extra fraction bits, 16-bit leak coefficients,
  12-bit adaptation fraction, sigma-delta nearness in θ/256 units. These presets were fixed
  from the open-loop design before the open-loop sweep finished; per-channel variants are
  **not** closed-loop arms (exploratory offline only).
* **Units / setting.** P2 units: nets 0, 1, 2 × evaluation seeds 7000…, 30 episodes per unit,
  env seed = seed·100 + ep, sensor dropout 0.20 (beams 8–13 dead from 0.5 s). Start with
  10 seeds (30 units), extend the same resumable CSV to 40 seeds (120 units) if CPU allows.
* **Statistics.** P1 protocol via `scripts/p2_analysis.py`: paired t on unit means, Holm over
  the three quantised-vs-float comparisons, Wilcoxon, bootstrap 95 % CI, TOST ±5 pts, MDE at
  80 % power.
* **Criteria.** int*b* "keeps success" iff TOST ±5 pts vs float p < 0.05. int*b* "loses
  success" iff Holm p < 0.05 with Δ < 0. Otherwise inconclusive at this n. The prediction
  (from the open-loop agreement) is int8 ≡ float, int4 worse.

*Deviations.*
* The extension (seeds 7010–7039) went to a second CSV (`…_quant_ext.csv`), so that it could run
  alongside the first 10 seeds. The two files are merged into `…_quant_all.csv`: 0 duplicate
  rows, 480 tasks × 30 episodes, both runs MuJoCo 3.17.0 (checked by the script, recorded in
  `run_*.json`).
* The ThreshAdapt default (Fd 16 → 24) changed during the run. It does not affect any frozen arm.

### 3.2 Result (120 units = 3 nets × seeds 7000–7039, 30 episodes each, 14,400 episodes; `analysis_sensor_0.2_quant_all.md`)

| arm | success (unit mean) [95 % bootstrap CI] | Δ vs float [95 % CI] | paired-t p | Holm p | Wilcoxon p | TOST ±5 p | verdict |
|---|---|---|---|---|---|---|---|
| float32 (`Frozen SNNv2`) | **74.0 %** [72.3, 75.6] | — | — | — | — | — | reference |
| **int8** | **73.6 %** [72.0, 75.2] | **−0.4 [−1.5, +0.7]** | 0.46 | 0.62 | 0.39 | **< 1e-4** | **keeps success (equivalent)** |
| int6 | 73.4 % [71.8, 74.9] | −0.6 [−1.8, +0.6] | 0.31 | 0.62 | 0.32 | **< 1e-4** | **keeps success (equivalent)** |
| int4 | 63.7 % [61.9, 65.6] | **−10.3 [−12.2, −8.4]** | < 1e-4 | **< 1e-4** | < 1e-4 | 1.00 | **loses success** |

* **MDE at 80 % power:** 2.3 pts (α = 0.0167, SD of paired differences 7.8 pts, n = 120).
* **Per net, float / int8 / int6 / int4:**
  * net 0: 74.1 / 74.9 / 73.7 / 56.6
  * net 1: 74.5 / 73.2 / 74.9 / 69.1
  * net 2: 73.4 / 72.7 / 71.6 / 65.5
* **Failure composition, float vs int8:** static collisions 8.4 vs 8.5 %, dynamic 16.8 vs 17.2 %.
  int4 almost doubles static collisions (14.5 %) and adds dynamic ones (20.8 %).
* The float reference (74.0 %) matches the PC-1 P2 pilot frozen arm (73.7 %, seeds 7000–7009).
  Those rows were not used: cross-platform runs are not bit-reproducible
  (`docs/debug-log/2026-11-27_cross-platform-nonreproducibility.md`).
* **Interim at 30 units (seeds 7000–7009, `analysis_sensor_0.2_quant.md`, MDE 4.8):** int8 −1.6
  [−3.7, +0.6], int6 −0.1, int4 −11.1. At that n, int4's "learning" DiD vs float looked like
  +7.7 (p = 0.02). This is meaningless for a frozen controller, and at 120 units it is −0.5
  [−4.4, +3.3], p = 0.80: a reminder that uncorrected secondary tests at small n mislead.

**Verdict against the pre-registered criteria.**
* **int8 and int6 keep closed-loop success** (TOST ±5: equivalent; the effect is bounded within
  about ±1.8 pts).
* **int4 loses about 10 pts** (Holm-significant), as predicted from its 77 % open-loop agreement.
* H3c holds in simulation for int8 at this fault setting. The 4.4 % of decisions where int8 and
  float choose differently in open loop (all at small float margins) do not translate into lower
  success.

![success](fig_success_vs_bits.png)

Forest plot and learning curves from `p2_analysis.py`: `fig_forest_sensor_0.2_quant_all.png`,
`fig_learning_curves_sensor_0.2_quant_all.png`, `learning_curves_sensor_0.2_quant_all.gif`.

![learning curves](learning_curves_sensor_0.2_quant_all.gif)

## 4. Plasticity datapath numerics

### 4.1 ThreshAdapt (`thresh_adapt_datapath_check.csv`, `thresh_adapt_check.csv`)

**Datapath check.** The integer rule is fed the float model's own spike counts, so forward
differences are excluded. Inputs: the 8,901 recorded decisions per η, mean over 3 nets. Error =
max over neurons of |dth_int − dth_float|.

| η | state | dth error median | max | final mean \|Δθ\| int / float | corr. with float | offsets exactly 0 |
|---|---|---|---|---|---|---|
| 2⁻¹⁰ (P3 choice) | **24-bit dth (default)** | 0.0000 | 0.0000 | 0.0247 / 0.0247 | 1.000 | 22 % |
| 2⁻¹⁰ | 16-bit dth, round-to-nearest | 0.0038 | 0.0039 | 0.0245 / 0.0247 | 1.000 | 23 % |
| 2⁻¹⁰ | 16-bit dth, stochastic rounding | 0.0003 | 0.0005 | 0.0247 / 0.0247 | 1.000 | 22 % |
| 2⁻¹⁰ | 8-bit state, round-to-nearest | 0.157 | 0.197 | **0.0000** / 0.0247 | 0 | **100 %** |
| 2⁻¹⁰ | 8-bit state, stochastic rounding | 0.052 | 0.082 | 0.0245 / 0.0247 | 0.964 | 36 % |
| 2⁻¹⁰ | 8-bit dth + SR, 11-bit rate | 0.051 | 0.082 | 0.0252 / 0.0247 | 0.965 | 35 % |
| 2⁻⁸ (M14 default) | 24-bit dth (default) | 0.0000 | 0.0000 | 0.0682 / 0.0682 | 1.000 | 22 % |
| 2⁻⁸ | 16-bit dth, round-to-nearest | 0.0039 | 0.0039 | 0.0679 / 0.0682 | 1.000 | 22 % |
| 2⁻⁸ | 16-bit dth, stochastic rounding | 0.0003 | 0.0005 | 0.0682 / 0.0682 | 1.000 | 22 % |
| 2⁻⁸ | 8-bit state, round-to-nearest | 0.491 | 0.500 | 0.1194 / 0.0682 | 0.08 | 38 % |
| 2⁻⁸ | 8-bit state, stochastic rounding | 0.084 | 0.117 | 0.0654 / 0.0682 | 0.981 | 32 % |
| 2⁻⁸ | 8-bit dth + SR, 11-bit rate | 0.072 | 0.098 | 0.0671 / 0.0682 | 0.985 | 31 % |

* **8-bit state with round-to-nearest is broken, in two different ways.**
  * At P3's η = 2⁻¹⁰ the η·z step is below one LSB, so **no threshold ever moves**. A "plastic"
    FPGA arm would silently be frozen; this is the `learn="Frozen"` failure in hardware form.
  * At η = 2⁻⁸ the λ-decay also underflows (`rsr(D, 8)` = 0 for |D| < 128 LSB). Together with
    round-half-up bias, the offsets drift toward the bound: mean |Δθ| 0.12 vs 0.07, correlation 0.08.
* **16-bit offsets** are almost right, but the same decay deadband leaves a bounded error ≤ 2⁻⁸
  (0.4 % of v_th). **24-bit offsets** (the new default, int24 register, 1024 × 24 bit = 3 KB) or
  **16-bit + stochastic rounding** remove it.
* **Stochastic rounding of an 8-bit state** restores the mean drift (correlation 0.96–0.98). The
  per-neuron error stays at 0.05–0.08 because of SR noise.
* The unit test `test_thresh_adapt_8bit_state_underflows_16bit_tracks_sr_restores` (synthetic
  counts) covers the underflow of 8-bit state with round-to-nearest, 16-bit tracking, and the SR
  recovery. On those counts, SR on 5-fraction-bit rates leaves a +27 % bias from quantising r*;
  8 rate fraction bits fix it.
* **Closed-forward check** (each model adapts on its own spikes, η = 2⁻⁸, 3 nets). The int16 forward
  with integer ThreshAdapt agrees with float ThreshAdapt on 99.3–99.5 % of actions. The int8 forward
  agrees on 94.4–96.4 %, about the same as frozen int8. Threshold-offset error median 0.026–0.033 at
  int8, against mean |Δθ| 0.06: the spike counts that drive the rule differ.

![ThreshAdapt](fig_threshadapt_state_width.png)

### 4.2 e-prop (`eprop_check.csv`, 60 decisions × 3 nets × 3 η, δ = 1)

Medians over the decisions. Cosine and norm ratio compare the integer ΔW with float `EPropSNNv2`
(input layer L0, readout L2). "max LSB" is the largest |ΔW| per decision in int*b* LSB units.
"nearest ≠ 0" is the fraction of weights a round-to-nearest write-back would change.

| quantity | P1 η (0.005/0.005) | **P3 t1 η (0.0772/0.00269, chosen)** | matched η (18.4/7.8e-4) |
|---|---|---|---|
| rank-1 float64 vs `EPropSNNv2` rel. error (max over all 540) | 3.4e-16 | | |
| int16 engine: cos L0 / L2, norm ratio L0 | 0.999 / 1.000, 0.96 | 0.999 / 1.000, 0.96 | 0.999 / 1.000, 0.96 |
| int8 engine (int8 forward): cos L0 / L2 | 0.775 / 0.976 | 0.775 / 0.976 | 0.775 / 0.976 |
| int6: cos L0 / L2 | 0.504 / 0.943 | 0.506 / 0.943 | 0.506 / 0.943 |
| int4: cos L0 / L2 | 0.237 / 0.838 | 0.249 / 0.838 | 0.249 / 0.838 |
| int8 max \|ΔW\| in LSB, L0 / L2 | 0.004 / 0.84 | **0.066 / 0.45** | 15.8 / 0.13 |
| int8 nearest-rounding ≠ 0, L0 / L2 | 0 / 1.9 % | **0 / 0** | 3.4 % / 0 |
| int8 shadow G = 16: nonzero shadow updates L0 | 14.0 % | 18.9 % | 19.1 % |
| int8 shadow G = 24: nonzero shadow updates L0 | 19.1 % | 19.1 % | 19.1 % |
| int8 stochastic rounding: weights changed L0 / ΣΔ ratio | 0.002 % / — | 0.034 % / 1.20 | 4.4 % / 1.00 |

* The integer e-prop engine is correct: cosine 0.999 at int16. The residual −4 % in norm comes from
  the ψ LUT (bin centres, 1024 bins over |v| < 4).
* With an **int8 forward** the input-layer update direction is only cos 0.78 aligned with the float
  gradient (readout 0.98). The surrogate ψ depends on membrane distances, which int8 weights
  perturb. At int4 the direction is essentially lost (0.24).
* **Sub-LSB updates.** At the evaluated P3 η and δ = 1, every input-layer and readout update is
  below one int8 LSB (max 0.07 / 0.45 LSB); real TD errors are smaller still. **Round-to-nearest
  write-back changes no weight: e-prop on int8 weights silently freezes.**
  * Fix: a shadow register. G = 16 loses the smallest P1-η updates (14 % vs 19 % nonzero), so use
    G = 24 for P1-sized η.
  * Or stochastic rounding: about 0.03 % of input weights change per decision at the P3 η, and the
    sum is unbiased in expectation (ratio 1.20 on single decisions, noisy; 1.00 at large η).
* e-prop was null on SNN v2 in P2 and P3, so the hardware cost of plastic weights is only justified
  for the device-aware or meta-learned rules. ThreshAdapt is the plasticity worth putting in PL first.

## 5. HLS core and C-simulation (`fpga/hls/`, `scripts/f1_export_vectors.py`)

* `snn_core(s_in, s_out, cmd, flags, status)`: AXI4-Stream in/out (32-bit words), AXI4-Lite control.
  * LOAD: header + per-neuron constants + packed int8 weights.
  * STEP: one decision — sigma-delta, held layer-0 current, T ticks with event-driven
    layer-1/readout accumulation, argmax, optional ThreshAdapt. It records the per-tick membrane
    distances and layer-1 spikes for learning.
  * TA_RESET.
  * EP_LOAD: e-prop constants, ψ LUT; shadow and anchor copies are initialised from the current
    weights.
  * LEARN: 4 Lout words from the ARM; rank-1 e-prop update of W0 and the readout with shadow
    weights (G = 16), anchor and clip; int8 write-back; returns 2 shadow checksums.
  * Fixed-width C++ integers with explicit saturate/round helpers, so the g++ C-sim does not depend
    on ap_int semantics. The width table for an `ap_int<N>` port is in `snn_core.h`.
  * `hls_shim.h` supplies `hls::stream` when the Vitis headers are absent.
* **Test vectors.** Integer frames from `recorded_obs.npz` and the golden model's expected output
  words: events packed, 4 readout sums (lo/hi), action, per-layer spike totals, per-neuron
  spike-count checksums Σ(j+1)·count_j, ThreshAdapt offset checksums.
* **Result:**

e-prop vectors: matched η (18.4 / 7.8e-4) so that updates cross the int8 LSB; anchor 0.005;
δ_n = 0.5 sin(0.7 n) as a deterministic stand-in for the ARM's TD error; π from the integer logits.

| vectors | decisions | frozen: mismatching words | ThreshAdapt | e-prop (STEP + LEARN) | int8 W0 entries changed by e-prop | saturations (frozen / TA) |
|---|---|---|---|---|---|---|
| net 0, int8 (`fpga/hls/tv`, `make csim`) | 749 | 0 | 0 | 0 | 31.5 % | 0 |
| net 0, int8 (3 episodes) | 924 | 0 | 0 | 0 | 30.4 % | 0 |
| net 0, int6 | 924 | 0 | 0 | 0 | 6.1 % | 0 |
| net 0, int4 | 924 | 0 | 0 | 0 | 0.5 % | 0 |
| net 1, int8 | 1,269 | 0 | 0 | 0 | 21.3 % | 0 |
| net 2, int8 | 781 | 0 | 0 | 0 | 40.1 % | 0 |
| net 1, int4 | 1,269 | 0 | 0 | 0 | 0.5 % | 0 |
| net 0, `int8_sat` (18-bit membrane, 20-bit S) | 924 | 0 | 0 | 0 | — | 571,672 / 1,158,599 |

  Logs: `csim_extra.log`. The golden model also reproduces its own exported vectors
  (`python scripts/f1_export_vectors.py --verify`, a pytest).
* **Not done:** synthesis/co-simulation (no Vitis), PYNQ driver, LFSR stochastic-rounding variant of
  the e-prop write-back in C++ (Python has it). The inference latency estimate (≈ 14k cycles ≈
  0.14 ms at 100 MHz with 16 lanes) is unsynthesised. The LEARN pass is dominated by the transposed
  W1 product: 5 × 512 × 512 MACs ≈ 82k cycles with 16 lanes ≈ 0.8 ms. That still fits the 40 ms
  period.

## 6. Memory budget (`memory_budget.md`, `scripts/f1_memory_budget.py`)

The count uses real BRAM36 aspect ratios, 16 parallel lanes for the large arrays, and per-neuron
state counted (conservatively) as BRAM. URAM boards put the large arrays in UltraRAM.

| scenario (int8 weights) | Mbit | BRAM36 | Zynq-7010 (60) | Zynq-7020 (140) | ZU3EG (216) | KV260 / Pynq-ZU (144 BRAM + 64 URAM) |
|---|---|---|---|---|---|---|
| frozen inference | 2.69 | 81 | NO | **fits (58 %)** | fits (38 %) | fits (7 BRAM + 10 URAM) |
| + ThreshAdapt (16–24-bit state) | 2.77 | 84 | NO | **fits (60 %)** | fits (39 %) | fits |
| + e-prop rank-1, stochastic rounding | 3.32 | 101 | NO | fits (72 %) | fits (47 %) | fits |
| + e-prop rank-1, 16-guard-bit shadow | 4.66 | 143 | NO | **NO (102 %)** | fits (66 %) | fits |
| + per-synapse eligibility (plastic layers, 16 bit) | 5.55 | 171 | NO | NO | fits (79 %) | fits |
| all 318k synapses plastic + eligibility + shadow | 18.13 | 519 | NO | NO | NO | fits (55 BRAM + 64 URAM) |

At int4: frozen 46 BRAM36 (the only variant that fits a Zynq-7010). At int6: 62. At int16 weights:
frozen 151, which does not fit a 7020. The per-neuron state (thresholds, ThreshAdapt) is a few BRAM
or LUTRAM. **The memory driver is the plastic-weight copies, not the plasticity state.**

**Verdict.**
* Zynq-7020: int8 inference + ThreshAdapt fits with 40 % spare. e-prop also fits if it uses
  stochastic rounding instead of shadow weights.
* Zynq UltraScale+ (KV260 / Pynq-ZU): everything fits, including all-plastic variants, as D28
  recommends.
* R1 §5's "int8 mandatory on a 7020" holds: int16 does not fit even for inference.

## 7. Caveats

* **Open-loop agreement** is measured on float-driven trajectories (the integer model does not
  steer). Closed-loop effects are in §3 only.
* **Single fault setting** (sensor dropout 0.20, P2 units). No shift-specific quantisation effects
  were tested (traps, latency).
* **Per-channel and state-width choices** were made after seeing the open-loop sweep (exploratory).
  The closed-loop arms were fixed before (§3 pre-registration).
* **Nothing is synthesised.** II / latency / resources are estimates. The C-sim proves arithmetic
  equivalence, not timing.
* **e-prop numbers** use δ = 1 on standalone decisions (encoder reset per decision), which shows the
  scale, not a learning run. A closed-loop integer e-prop run was not done (e-prop is null on
  SNN v2 anyway).
* **Board figures** (BRAM/URAM/DSP/LUT) are from the vendor product tables as recalled for this
  write-up. Check them against the current Xilinx/AMD datasheets (DS190, DS891, K26 DS987) before
  buying.

## 8. Proposed decision entry (sota_decisions format; not merged — the lead owns `sota_decisions.md`)

**D-F1. FPGA numerics for SNN v2: int8 per-tensor weights with threshold folding, ≥ 24-bit
(or SR) plasticity state, rank-1 e-prop without eligibility memory.** *(PROPOSED 2026-11-27, F1)*
* **Context.**
  * The FPGA core must reproduce the float SNN v2 closely enough to keep closed-loop success (H3c),
    must fit on-chip memory, and must not silently kill plasticity through underflow (D28).
* **Options.**
  * (a) int8 everything, round-to-nearest.
  * (b) int8 per-tensor weights + int32 membranes (threshold folding) + 24-bit ThreshAdapt offsets
    + e-prop by shadow weights.
  * (c) as (b) but e-prop by stochastic rounding.
  * (d) per-channel int8 / int4 weights.
  * (e) int16 weights.
* **Choice.** (b) for the inference + ThreshAdapt core. (c) for e-prop on a Zynq-7020; (b)'s shadow
  register on an UltraScale+ board. Per-channel scales only if a later setting shows an int8 loss.
* **Why.**
  * int8 keeps closed-loop success (−0.4 pts [−1.5, +0.7], TOST-equivalent over 120 units); int4
    loses 10 pts. The state precision is not the bottleneck (§2).
  * (a) freezes ThreshAdapt at P3's η = 2⁻¹⁰ (0 % of offsets move) and e-prop (0 % of weights change).
  * (e) does not fit a 7020.
  * The rank-1 e-prop removes all eligibility memory. (c) fits a 7020 at 72 % BRAM; the shadow
    variant needs 102 %.
* **Fallback.** int6 is also equivalent, which saves 25 % of weight memory: 62 vs 81 BRAM36. For
  int4 (the only variant that fits a Zynq-7010) use per-channel scales (90.9 % open loop, untested
  in closed loop) or quantisation-aware fine-tuning.

## 9. Reproduce (repo root, `. .venv/bin/activate`, MuJoCo 3.17.0)

```bash
OMP_NUM_THREADS=1 python scripts/f1_golden_check.py --eps 5          # record + sweep + TA + e-prop (~10 min, 1 core)
OMP_NUM_THREADS=1 python scripts/f1_quant_closed_loop.py --seeds 10 --workers 2                 # seeds 7000-7009
OMP_NUM_THREADS=1 python scripts/f1_quant_closed_loop.py --seed0 7010 --seeds 30 --workers 2 --tag _quant_ext
python -c "import pandas as pd; d='archive/F1_fixed_point/episodes_sensor_0.2_'; pd.concat([pd.read_csv(d+'quant.csv'), pd.read_csv(d+'quant_ext.csv')]).to_csv(d+'quant_all.csv', index=False)"
python scripts/p2_analysis.py --csv archive/F1_fixed_point/episodes_sensor_0.2_quant_all.csv
python scripts/f1_memory_budget.py
python scripts/f1_export_vectors.py && make -C fpga/hls csim
python scripts/f1_figures.py
python -m pytest tests/test_fixed_point.py
```

## 10. Files

| what | where |
|---|---|
| golden model | `src/nmc/fpga/fixed_point.py` (new; no existing module touched) |
| tests (20) | `tests/test_fixed_point.py` |
| open-loop check | `scripts/f1_golden_check.py` → `recorded_obs.npz`, `golden_sweep.csv`, `golden_raw.npz`, `thresh_adapt_check.csv`, `thresh_adapt_datapath_check.csv`, `eprop_check.csv`, `golden_check*.log`, `golden_check_run.json` |
| closed loop | `scripts/f1_quant_closed_loop.py` → `episodes_sensor_0.2_quant*.csv`, `run_*.json`, `run_quant_*.log`, `analysis_*.md` |
| memory | `scripts/f1_memory_budget.py` → `memory_budget.md/.csv` |
| HLS (forward + ThreshAdapt + e-prop) | `fpga/hls/{snn_core.h,snn_core.cpp,hls_shim.h,tb_snn_core.cpp,Makefile,.gitignore}`, `scripts/f1_export_vectors.py`, `csim_extra.log` |
| figures | `fig_success_vs_bits.png`, `fig_agreement_vs_bits.png`, `fig_logit_error_hist.png`, `fig_threshadapt_state_width.png` |
| debug log | `docs/debug-log/2026-11-27_fxp-int64-overflow-and-ta-deadband.md` |
| plan | `fpga/README.md` (rewritten) |
