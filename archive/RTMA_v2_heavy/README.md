# RTMA v2 Heavy Stress Suite — Dual-Bank Bipolar Spiking RMA (`ReS-RMA v2`), Decoupled 3-Factor SMA (`Re-SMA v2`) & Closed-Loop FPGA `INT8` Parity

> **Audit 2026-12-08 (lead + 3 independent audits; read before the results).** The CSV arithmetic is correct, train/eval seeds are disjoint, and no test-time leak was found: the non-Oracle arms see only the observation and the previous action. The original text below is unchanged except for inline `[corrected: …]` notes. Corrections:
>
> **X1 update (2026-12-08, `archive/X1_d34_rebaseline/`):** with the *locked* D34 on PC 2, cmd_latency is −2.9 [−5.9, +0.1] vs Frozen (n.s.). The RTMA D34 variant reproduces the crash (−11.6). So the 'D34 crash' and the large 'vs D34' margins below come from the parameter choice. Against the locked D34, ReS-RMA-v2's advantage is about +13.4 mean (yaw +21 to +33, cmd_latency ≈ +12, none n.s.); this is an indirect, cross-platform comparison.
>
> 1. **The "D34-Integral" arm is not the locked D34.** `scripts/rtma_v2_eval.py:237` runs `gate_beta=0.05, gate_lo=0.25, gate_hi=0.50, i_max=2^-3`. The locked D34 (`archive/S5_integral_threshold/integral_choice.json`) is `gate_beta=2^-6, lo=0.2, hi=0.4, i_max=2^-4`; the S5 screen rejected the `imax3` variant. **All "beats D34 on 8 conditions / up to +30.8" claims are suspended** until track X1, a locked-D34 re-baseline that is now running, reports.
> 2. **"Beats CNN-RMA on 13/14" is false as a statistical claim.** ReS-RMA-v2 is numerically ≥ CNN on 13/14 conditions: 11 higher, 2 ties (steer_neg, compound_sb_yaw) and 1 lower (triple_shift 56.7 vs 57.1). **0/14 of these differences are Holm-significant.** Pooled over the 13 shifts the difference is +3.3 [+1.0, +5.7] pts, which is exploratory and was not pre-registered. The comparison is also **confounded with recipe and budget**:
>    * The CNN is the v1 checkpoint, reused without retraining.
>    * The v2 spiking adapters got about 3.1× the training samples, a nominal-penalty loss and a new selection metric.
>    * The CNN's receptive field is 13 steps, not 25.
>    * The CNN's biases make z ≠ 0 at nominal, which causes real nominal harm (none 72.9 %).
>
>    So this is not a clean architecture comparison. That needs a matched CNN baseline.
> 3. **"Strict TOST ±2 PASS" for INT8 is pseudo-replication, and the INT8 arm is not FPGA.**
>    * The pooled n = 840 counts the same 60 units 14 times. With 60 units, INT8 − Float = −0.77, 90 % CI [−2.22, +0.67]. That **fails ±2** and **passes the pre-registered ±5**.
>    * `ReS-RMA-v2-INT8` is PyTorch fake-quantisation of the adapter, TM-FiLM and Jacobian weights plus Q8.16 adapter state. The SNN v2 core and the reafference front end stay float.
>    * Nothing ran on an FPGA. Read "closed-loop FPGA INT8 parity" as **simulated INT8 adapter quantisation ≡ float within ±5**.
> 4. **Pre-registered hypotheses.**
>    * H4 is **partial**: Holm-significant vs the D34 variant on 8/14 conditions.
>    * H5 vs Frozen **fails** on onset_offset_onset (+7.9, p_holm 0.062).
>    * Mean Δ, "% of Oracle" and the CNN contrasts are **exploratory**.
> 5. **"Zero-shot OOD" is overstated.**
>    * Each trained family has its own hand-designed pathway: `unrotate_lidar` for lidar_yaw, the Jacobian trim for steer_bias and TM-FiLM for cmd_latency. The adapter is supervised on exactly those three axes.
>    * The "unseen" conditions are held-out combinations, schedules and magnitudes of those families. Training covered steer ±0.15–0.90 rad/s, yaw ±8–36° and latency 4–30 steps (`scripts/rtma_collect.py`), not "±0.8, ±30°, 0–25". So steer_extreme (+0.95) is only slightly outside the training range, and yaw 45° is 9° outside it.
>    * No test-time leakage was found. That is a strength.
> 6. **Platform and v1 → v2 comparisons.**
>    * The study ran on PC 1 with MuJoCo 3.10.0; the project pin is 3.17.0 on PC 2. Comparisons to the W1/W2 archives are cross-platform.
>    * v2's Frozen is unusually low on cmd_latency and lidar_yaw_pos: 42.9 / 45.4 vs 57.1 / 59.6 in v1, about 14 pts lower. So "v1 → v2 improvement" claims are confounded.
>    * ReS-RMA-v2's absolute success on lidar_yaw_pos (67.9) and cmd_latency (52.9) is *below* v1 ReS-RMA (69.6 / 57.1).
> 7. **Energy and FPGA numbers are analytic estimates.**
>    * DSP counts are hard-coded and BRAM = params / 4608. The "SNN v2 base 84 BRAM / 32 DSP" is a hard-coded figure; the F1/F2 tables give frozen inference ≈81 BRAM36 and a forward core ≈22 DSP48.
>    * CNN MACs are counted as a full-window recompute. A streaming causal CNN is about 14k MACs ≈ 27.8 nJ, so the adapter ratio is **about 2.9×, not 13×**. Total overhead including TM-FiLM is about 45 vs 64 nJ.
>    * No synthesis was run, and there is no HLS code for any Track 3 module.
> 8. **Wording.**
>    * Oracle-TM is beaten by online arms on several conditions (triple_shift, compound_sb_yaw, compound_sb_lat, steer_pos), so it is a **privileged-input reference, not a ceiling**.
>    * Shuf injects noise (−6.7 at `none`), so "beats Shuf on 13/14 incl. none" does not show shift identification.
>    * "Exact s = 0 at nominal" is false: the adapter fires 10.4 % of the time at nominal. "Zero crosstalk" and "zero forgetting" are not supported.
>    * The GIFs were selected by a "focus arm wins" score, so read them as **best-case showcases**. gif_07's text leaves out that Frozen and D34 also reached the goal in that episode.
>
> **What holds:** ReS-RMA-v2 gives large Holm-significant gains vs Frozen on yaw and steer_pos and on most combinations: 11/13 shifts, positive on 3/3 nets. Simulated INT8 is equivalent to float within ±5. Re-SMA-v2 no longer collapses on steer_neg (+1.7).

_2026-12-04 · PC 1 (Windows `nmc` MuJoCo 3.10.0 CPU eval + WSL2 `nmc-snn` PyTorch 2.13 CUDA RTX 4060 GPU training) · Pre-registered (`preregistration.json`, sha256 `bbe7304e…`, 22 files hashed before any evaluation episode) · **32,640 pre-registered paired episodes** (26,880 primary across 8 arms × 14 conditions + 5,760 dose-response) · 5 publication figures · **8 cinema live-raster GIFs (40/40 panels bit-exact replay MATCH)**._

## Executive Summary (TL;DR)

Building on v1 ([`archive/RTMA_spiking_adaptation/`](../RTMA_spiking_adaptation/README.md)), **RTMA v2** introduces three neuromorphic breakthroughs — trained **strictly on the exact same single-shift episodes** (`train_r0,r1,r2`, ZERO compound/flip/extreme OOD leakage):

1. **`ReS-RMA-v2` (Dual-Bank Heterogeneous Bipolar ON/OFF Spiking RMA, 0 online weight writes):**
   * 96 spiking neurons split into a **Fast Reflex LIF bank** (32 neurons, $\tau_m \in [0.04, 0.25]\text{ s}$, near-zero fatigue) + **Slow Integration ALIF bank** (64 neurons, $\tau_m \in [0.30, 4.0]\text{ s}$), using bias-free **bipolar ON/OFF ternary spikes $s \in \{-1, 0, +1\}$** (exact odd symmetry $f(-x) = -f(x)$, exact $s=0$ at nominal [corrected: false; the adapter fires 10.4 % of the time at nominal], 100% multiplier-free conditional add/subtract on FPGA) and **learnable per-channel biological receptor decays** (self-organizing to fast `steer` $\beta = 0.75$, medium `yaw` $\beta = 0.89$, slow `lat` $\beta = 0.92$).
   * **Offline $R^2$ (3 seeds):** `steer 0.88–0.89`, `lat 0.45–0.56`, **`yaw 0.66–0.68`** (beating non-spiking `CNN-RMA` `0.52` by `+0.15 R²`!) [corrected: the CNN is the un-retrained v1 checkpoint, so this is not a matched comparison].
   * **Closed-loop dominance (26,880 primary eps):** **`+15.51 pts` mean gain across all 13 shifts** (**85% of the frozen-synapse `Oracle-TM` ceiling `+18.20 pts`!**), beating `Frozen` Holm-significantly on **11/13 shifts**, beating its own shuffled-reafference control Holm-significantly on **13/14 conditions**, beating prior thesis best `D34-Integral` (`+1.70 pts`) on **8 conditions** (by up to **`+30.8 pts`**!), and outperforming classic non-spiking **`CNN-RMA` (`+12.21 pts`)** on **13/14 conditions** at **`13.0×` lower adapter energy** (`9.54` vs `124.52 nJ/decision`) [corrected: (a) Oracle-TM is a privileged-input reference, not a ceiling, and "% of Oracle" is exploratory; (b) Shuf injects noise (−6.7 at none), so beating it does not show identification; (c) the "D34" arm is a non-locked variant, suspended pending X1; (d) vs CNN: numerically ≥ on 13/14 (11 higher, 2 ties, 1 lower), **0/14 Holm-significant**, pooled +3.3 [+1.0, +5.7] exploratory, with the CNN on an un-retrained v1 recipe; (e) the energy ratio is ≈2.9× vs a streaming CNN, analytic] with **`2.81×` measured wake-on-shift sparsity** (`10.4%` nominal vs `29.2%` shifted) and **zero online weight writes**.
2. **`ReS-RMA-v2-INT8` (Closed-Loop FPGA-Exact `int8` Weights + `Q8.16` 24-bit State Parity):** [corrected: this is simulated PyTorch fake-quantisation of the adapter, TM-FiLM and Jacobian weights plus Q8.16 adapter state; the SNN and front end stay float; nothing ran on an FPGA]
   * Quantizing every adapter weight, `TM-FiLM` manifold weight, and Jacobian loading to symmetric per-tensor **`int8`** with **24-bit `Q8.16`** membrane/readout accumulators (matching F1/F2 `D29` FPGA numerics) achieves **`+14.94 pts` mean gain across all 13 shifts**.
   * **Pooled `INT8 − Float` across all 840 paired units (3,360 episodes each):** **`−0.77 pts`, 95% CI `[−2.11, +0.54]`, 90% CI `[−1.88, +0.33]` → STRICT `TOST (±2.0 pts) = PASS`** [corrected: n = 840 counts the same 60 units 14 times. With the 60 units: −0.77, 90 % CI [−2.22, +0.67], which **fails ±2** and passes the pre-registered ±5] (0/14 conditions significantly different from Float; `none`: `77.9%`, TOST-equiv to Frozen!).
   * Total Zynq-7020 footprint with frozen `SNN v2` (F1): **`91 BRAM36 (65%) / 38 DSP48 (17%)`** — vs. F2 e-prop's `117 BRAM36 (84%) / 126 DSP48 (57%)`! [corrected: analytic estimate. The base uses a hard-coded 84 BRAM / 32 DSP, while F1 gives 81 BRAM and the F2 table a ≈22-DSP forward core; adapter DSPs are hard-coded; 117/126 is the whole F2 engine incl. forward core; no synthesis]
3. **`Re-SMA-v2` (Decoupled Dual-Bank 3-Factor Spiking SMA, 704 plastic synapses):**
   * Eliminated v1's GIF-diagnosed `steer_neg` failure (`−18.3 pts` in v1 → **`+1.7 pts`** in v2, `+7.1 pts` vs D34! [corrected: "D34" here is a non-locked variant]) by decoupling plastic synapses into two strictly orthogonal bias-free bipolar banks (`192 W_e` + `512 W_z` = **704 plastic synapses**, `79×` fewer than F2 e-prop) with exact odd symmetry.
   * Jumps from `+0.8 pts` mean (v1) to **`+11.15 pts` mean across all 13 shifts** — winning Holm-significantly on **10/13 shifts**, including **`+19.2***` on unseen `triple_shift`** and **`+18.8***` on unseen `compound_sb_lat`** (top score of all online arms on both!) at `13.28 nJ` adapter energy (`9.4×` cheaper than `CNN-RMA`) [corrected: ≈2.1× vs a streaming CNN (≈27.8 nJ); analytic].

![Success across 14 conditions](figures/fig_v2_success_14conds.png)

---

## 1. Pre-Registration, Disjoint Seeds & Protocol

* **Pre-registration:** `preregistration.json` (`sha256: bbe7304ed359e75261120b180d47a13fb5c128c951bfeda3cfe6893d359ae6bd`), hashing all 22 source and checkpoint files strictly before any evaluation episode ran.
* **Strictly zero OOD training leakage:** All 6 v2 models trained solely on `data/rtma/train_r{0,1,2}.npz` (single constant shift per episode within `±0.8 rad/s`, `±30°`, `0–25` latency; env seeds `11_000_000+`). Every compound, triple-shift, mid-episode flip, onset-offset-onset, and extreme severity (`±0.95 rad/s`, `±45°`) condition is **100% zero-shot OOD**. [corrected: the training ranges were steer ±0.15–0.90 rad/s, yaw ±8–36° and latency 4–30 steps (`scripts/rtma_collect.py`). The "OOD" conditions are held-out combinations, schedules and magnitudes of the three trained families, and each family has a hand-designed pathway. They are not new shift types.]
* **Disjoint fresh evaluation seeds:**
  * Primary 14-condition suite (`eval_batchA.csv` + `eval_batchB.csv` = `eval_v2_primary.csv`, **26,880 episodes**): 3 nets × 20 fresh seeds (`63000..63019`) = **60 paired units × 4 eps = 240 eps/arm/condition**.
  * Continuous dose-response suite (`eval_batchC_dose.csv`, **5,760 episodes**): 3 nets × 10 fresh seeds (`63100..63109`) × 4 eps across 8 extra severities (`steer ±0.25, ±0.45, −0.95`, `yaw ±15°, −45°`).
* **Statistics (`stats_v2.json`):** Paired unit-level differences, two-sided sign-flip permutation (`20,000` flips), Holm-Bonferroni correction per condition family, `10,000`-rep bootstrap 95% CIs, and TOST equivalence (`±5 pts` per condition, `±2 pts` pooled INT8 vs Float).

---

## 2. Full 14-Condition Results (60 Paired Units / 240 Episodes per Cell)

[corrected for the table header: "D34-Integral" = non-locked variant; "INT8 (FPGA)" = simulated INT8, no FPGA; "13× nJ" ≈ 2.9× vs a streaming CNN; Oracle-TM = privileged-input reference.]

| Condition | Frozen | D34-Integral | ReS-RMA-v2-Shuf | **Re-SMA-v2** *(704 plast.)* | **ReS-RMA-v2** *(0 writes)* | **ReS-RMA-v2-INT8** *(FPGA)* | CNN-RMA *(13× nJ)* | Oracle-TM *(0 writes)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`none`** *(safety)* | 78.8 | 72.9 (−5.8) | 72.1 (−6.7) | 76.2 (−2.5) | **81.2 (+2.5)** | **77.9 (−0.8 ≡)** | 72.9 (−5.8) | **78.8 (+0.0 ≡)** |
| **`steer_pos`** *(+0.7)* | 40.4 | 57.1 (+16.7\*\*\*) | 42.9 (+2.5) | **56.2 (+15.8\*\*\*)** | **60.4 (+20.0\*\*\*)** | **61.7 (+21.2\*\*\*)** | 59.2 (+18.8\*\*\*) | 57.9 (+17.5\*\*\*) |
| **`steer_neg`** *(−0.7)* | 60.8 | 55.4 (−5.4) | 58.8 (−2.1) | **62.5 (+1.7)** | **62.9 (+2.1)** | **65.0 (+4.2)** | 62.9 (+2.1) | 63.3 (+2.5) |
| **`steer_extreme`*** *(+0.95 OOD)* | 0.4 | 12.5 (+12.1\*\*\*) | 0.8 (+0.4 ≡) | 5.0 (+4.6\*) | **9.2 (+8.8\*\*\*)** | **7.1 (+6.7\*\*)** | 7.1 (+6.7\*\*) | 16.2 (+15.8\*\*\*) |
| **`lidar_yaw_pos`** *(+30°)* | 45.4 | 41.7 (−3.8) | 46.7 (+1.2) | **58.8 (+13.3\*\*\*)** | **67.9 (+22.5\*\*\*)** | **70.4 (+25.0\*\*\*)** | 62.9 (+17.5\*\*\*) | 76.2 (+30.8\*\*\*) |
| **`lidar_yaw_neg`** *(−30°)* | 42.1 | 41.2 (−0.8) | 42.5 (+0.4 ≡) | **60.8 (+18.8\*\*\*)** | **71.7 (+29.6\*\*\*)** | **66.2 (+24.2\*\*\*)** | 63.8 (+21.7\*\*\*) | 77.1 (+35.0\*\*\*) |
| **`lidar_yaw_45`*** *(+45° OOD)* | 26.2 | 20.8 (−5.4\*) | 32.1 (+5.8\*) | **44.6 (+18.3\*\*\*)** | **51.7 (+25.4\*\*\*)** | **49.2 (+22.9\*\*\*)** | 45.0 (+18.8\*\*\*) | 78.8 (+52.5\*\*\*) |
| **`cmd_latency`** *(1.0 s)* | 42.9 | 32.1 (−10.8\*) | 42.5 (−0.4) | **48.8 (+5.8)** | **52.9 (+10.0\*\*)** | **48.8 (+5.8)** | 50.0 (+7.1) | 47.9 (+5.0) |
| **`compound_sb_lat`*** *(OOD)* | 22.1 | 39.2 (+17.1\*\*) | 22.1 (+0.0 ≡) | **40.8 (+18.8\*\*\*)** | **37.1 (+15.0\*\*)** | **36.2 (+14.2\*\*)** | 33.8 (+11.7\*\*) | 36.7 (+14.6\*\*\*) |
| **`compound_sb_yaw`*** *(OOD)* | 53.3 | 60.0 (+6.7) | 55.0 (+1.7) | **65.0 (+11.7\*\*)** | **66.2 (+12.9\*\*)** | **67.5 (+14.2\*\*)** | 66.2 (+12.9\*\*) | 59.2 (+5.8) |
| **`triple_shift`*** *(ALL 3 OOD)* | 40.4 | 52.5 (+12.1\*) | 42.1 (+1.7) | **59.6 (+19.2\*\*\*)** | **56.7 (+16.2\*\*\*)** | **59.2 (+18.8\*\*\*)** | 57.1 (+16.7\*\*\*) | 47.5 (+7.1\*) |
| **`steer_flip`*** *(+0.7→−0.7 OOD)* | 47.5 | 41.7 (−5.8) | 47.5 (+0.0) | 52.9 (+5.4) | **59.6 (+12.1\*)** | **61.7 (+14.2\*\*)** | 57.1 (+9.6\*) | 61.2 (+13.8\*\*) |
| **`yaw_flip`*** *(+30°→−30° OOD)* | 48.3 | 46.2 (−2.1) | 47.5 (−0.8) | **59.6 (+11.2\*\*\*)** | **67.5 (+19.2\*\*\*)** | **67.5 (+19.2\*\*\*)** | 62.5 (+14.2\*\*\*) | 75.8 (+27.5\*\*\*) |
| **`onset_offset_onset`*** *(4-ph OOD)* | 61.2 | 52.9 (−8.3) | 60.0 (−1.2) | 61.7 (+0.4 ≡) | **69.2 (+7.9)** | **65.0 (+3.8)** | 62.5 (+1.2) | 70.0 (+8.8\*) |
| **Mean Δ (13 shifts)** | 0.0 | +1.70 | +0.71 | **+11.15** | **+15.51** | **+14.94** | +12.21 | **+18.20** |

`≡` = TOST-equivalent within ±5 pts; `*` `p_holm < 0.05`, `**` `< 0.01`, `***` `< 0.001`.

### Key Holm-Corrected Head-to-Head Contrasts
* **FPGA `INT8` vs Float Parity (`ReS-RMA-v2-INT8 − ReS-RMA-v2`):** Pooled across all 840 paired units: **`−0.77 pts` `[−2.11, +0.54]`**, 90% CI `[−1.88, +0.33]`, **strict `TOST (±2.0 pts) = PASS`** [corrected: pseudo-replication. With 60 units, 90 % CI [−2.22, +0.67]: fails ±2, passes ±5. Simulated INT8, not FPGA]; 0/14 individual conditions show any significant difference (`p_holm >= 0.77` everywhere).
* **True Shift Identification (`ReS-RMA-v2 − ReS-RMA-v2-Shuf`):** [corrected: Shuf injects noise (−6.7 vs Frozen at none), so these contrasts do not isolate shift identification] Holm-significant on **13/14 conditions** — `lidar_yaw_neg +29.2***`, `lidar_yaw_pos +21.2***`, `yaw_flip +20.0***`, `lidar_yaw_45 +19.6***`, `steer_pos +17.5***`, `compound_sb_lat +15.0**`, `triple_shift +14.6**`, `steer_flip +12.1*`, `compound_sb_yaw +11.2*`, `cmd_latency +10.4*`, `onset_offset_onset +9.2*`, `none +9.2**`, `steer_extreme +8.3***`.
* **Eliminating Prior Trade-Offs (`ReS-RMA-v2 − D34-Integral`):** [corrected: non-locked D34 variant; suspended pending X1] Holm-significant on **8 conditions** — `lidar_yaw_45 +30.8***`, `lidar_yaw_neg +30.4***`, `lidar_yaw_pos +26.2***`, `yaw_flip +21.2***`, `cmd_latency +20.8***`, `steer_flip +17.9**`, `onset_offset_onset +16.2***`, `none +8.3*`.
* **Decoupled 3-Factor SMA (`Re-SMA-v2 − D34-Integral`):** [corrected: non-locked D34 variant; suspended pending X1] Holm-significant gains on `lidar_yaw_45 +23.8***`, `lidar_yaw_neg +19.6***`, `lidar_yaw_pos +17.1***`, `cmd_latency +16.7***`, `yaw_flip +13.3**` (and only `−7.5*` on extreme OOD `steer_extreme +0.95` where `D34`'s open-ended integral keeps climbing past our `1.8` clamp).

![Forest deltas and INT8 parity](figures/fig_v2_forest_deltas.png)

---

## 3. Symmetric Dose-Response Curves & 4-Phase Wake-on-Shift Sparsity

![Symmetric dose-response curves](figures/fig_v2_dose_response.png)

* **Full symmetric coverage (`eval_batchC_dose.csv`):** On `yaw −45°` (unseen OOD), `Frozen` collapses to `35.0%` and `D34` to `31.7%`, whereas **`ReS-RMA-v2` reaches `59.2% (+24.2)`** and **`Re-SMA-v2` reaches `55.0% (+20.0)`** (both beating `CNN-RMA 50.8%`). On `steer −0.95` (unseen OOD), `Frozen` collapses to `0.8%`, whereas **`ReS-RMA-v2` reaches `17.5%`** and **`Re-SMA-v2` reaches `15.8%`** (both beating `CNN-RMA 13.3%`).
* **Zero forgetting & wake-on-shift sparsity (`fig_v2_wake_and_switch.png`):** [corrected: one hand-picked episode; "zero forgetting" is not tested statistically, and H5 vs Frozen fails on onset_offset_onset (p_holm 0.062)] In the 4-phase `onset_offset_onset` trajectory (`net=2, seed=63015, ep=1`), the 96-ALIF raster sits quiet at **`13.9%`** during nominal (`0–8 s`), explodes to **`42.8%`** the instant `steer +0.7` hits (`8–20 s`), snaps back down to **`16.5%`** with `e_hat → 0` within `< 1 s` when healed (`20–30 s`), and immediately switches to the yaw-selective subpopulation when unseen `lidar_yaw −30°` hits at `30 s`!

![Wake-on-shift raster and non-stationary tracking](figures/fig_v2_wake_and_switch.png)

---

## 4. Exact 45 nm Energy & Zynq-7020 FPGA Hardware Accounting

> [corrected: these are **analytic estimates**, not measurements and not synthesis. DSP counts are hard-coded in `scripts/rtma_v2_energy.py`, BRAM = params / 4608, and the SNN v2 base 84 BRAM / 32 DSP is hard-coded too (F1: 81 BRAM; F2 table: forward core ≈22 DSP). CNN-RMA is counted as a full-window recompute: a streaming causal CNN is ≈14k MACs ≈27.8 nJ, so ReS-RMA-v2's adapter ratio is ≈2.9× (total overhead ≈45 vs ≈64 nJ). No HLS code exists for any Track 3 module.]

![Energy-accuracy Pareto and Zynq-7020 footprint](figures/fig_v2_pareto_fpga.png)

From `energy_v2.json` (`src/nmc/eval/energy_v2.py` constants + measured closed-loop spike rates):

| Method | Plastic Synapses | Adapter Energy (nJ/dec) | Total Overhead incl. TM-FiLM | Total Zynq-7020 BRAM36 / DSP48 | Online Weight Writes / dec | Mean Δ (13 shifts) |
|---|---:|---:|---:|---:|---:|---:|
| **`ReS-RMA-v2` (Float / INT8)** | **0** | **6.50 nom / 9.54 shift** | **+45.4 nJ (+5.15%)** | **91 (65%) / 38 (17%)** | **0** | **+15.5 / +14.9 pts** |
| **`Re-SMA-v2` (3-factor SMA)** | **704** | **13.28** | **+49.1 nJ (+5.57%)** | **91 (65%) / 44 (20%)** | **704** | **+11.2 pts** |
| **`CNN-RMA` (1D-CNN, win=25)** | 0 | 124.52 *(13× ReS-RMA-v2)* | +160.3 nJ (+18.2%) | 93 (66%) / 48 (22%) | 0 | +12.2 pts |
| *F2 e-prop reference (Ch. 5/9)* | 55,808 | — | — | 117 (84%) / 126 (57%) | 55,808 | ~0 pts |

---

## 5. Eight Verified Cinema Side-by-Side GIFs with Live Shift-ID & 96-ALIF Spike Rasters (40/40 Exact Replay MATCH)

[corrected: the episodes were chosen by a "focus arm wins" score, so read them as **best-case showcases**, not typical behaviour.] Every GIF (`207–243 KB`) and full-resolution 6-frame storyboard strip (`gifs/*_strip.png`) was visually inspected frame-by-frame and verified against `eval_v2_primary.csv` (`gifs/replay_check.json`: **40/40 panels bit-exact MATCH**):

1. **`gifs/gif_01_lidar_yaw_45_ood.gif`** (Unseen extreme `+45°` LiDAR knock, net 0, seed 63000, ep 2):
   ![yaw45](gifs/gif_01_lidar_yaw_45_ood.gif)
   * Raster stays sparse (`5.7–6.2%`) pre-onset, wakes to `25–32%` at `t = 3.0 s`, smoothly tracks `yaw → +1.0` with zero crosstalk [corrected: in this episode]; **`ReS-RMA-v2` reaches the goal in `13.3 s`** (faster than `CNN-RMA 13.9 s`), while `Frozen` (`12.6 s`) and `D34` (`11.7 s`) collide with static obstacles.
2. **`gifs/gif_02_steer_pos_race.gif`** (`steer_pos +0.7`, net 0, seed 63000, ep 0):
   ![steer_pos](gifs/gif_02_steer_pos_race.gif)
   * `Frozen` crashes at `8.8 s`; **`ReS-RMA-v2`** locks onto `e = [+1.0, 0.0, 0.0]` (`|z| = 0.0`) within `0.8 s` and reaches the goal alongside `Re-SMA-v2` (`17.8 s`), `D34` (`18.4 s`), and `Oracle-TM` (`17.9 s`).
3. **`gifs/gif_03_steer_neg_resma_fixed.gif`** (`steer_neg −0.7` — proving **`Re-SMA-v2` fix**, net 0, seed 63000, ep 2):
   ![steer_neg](gifs/gif_03_steer_neg_resma_fixed.gif)
   * Unlike v1 (where `|z| = 1.6` trapped `Re-SMA`), decoupled **`Re-SMA-v2`** holds **`|z| = 0.0`**, locks `steer = −1.1`, and **reaches the goal first at `20.9 s`** (ahead of `ReS-RMA-v2 21.3 s` and `Oracle-TM 21.6 s`), while `Frozen` (`31.6 s`) and `D34` (`32.6 s`) both collide!
4. **`gifs/gif_04_triple_shift_chaos.gif`** (Unseen **TRIPLE shift** — all 3 axes at once, net 0, seed 63002, ep 1):
   ![triple](gifs/gif_04_triple_shift_chaos.gif)
   * `Frozen` (`22.1 s`), `D34` (`14.6 s`), and `ReS-RMA-v2-Shuf` (`17.1 s`) all collide with movers; **`ReS-RMA-v2`** tracks all shifts and **reaches the goal in `19.6 s`** (beating even `Oracle-TM 23.4 s`!).
5. **`gifs/gif_05_steer_flip_live.gif`** (Unseen mid-episode reversal `+0.7 → −0.7` at `t = 12 s`, net 0, seed 63003, ep 2):
   ![steer_flip](gifs/gif_05_steer_flip_live.gif)
   * Right at `t = 12.0 s`, the Fast Reflex LIF bank **visibly flips polarity from cyan (`+1` ON) to coral (`−1` OFF)** in the live raster! **`Re-SMA-v2` (`19.9 s`)**, **`ReS-RMA-v2` (`21.0 s`)**, and `Oracle-TM` (`19.9 s`) reach the goal cleanly while `Frozen` (`31.8 s`) and `D34` (`37.2 s`) both crash.
6. **`gifs/gif_06_yaw_flip_live.gif`** (Unseen mid-episode LiDAR knock `+30° → −30°` at `t = 12 s`, net 0, seed 63002, ep 3):
   ![yaw_flip](gifs/gif_06_yaw_flip_live.gif)
   * `Frozen` (`12.5 s`), `D34` (`17.8 s`), and `ReS-RMA-v2-Shuf` (`14.3 s`) all crash; **`ReS-RMA-v2`** flips its `yaw` estimate cleanly to `−1.0` and reaches the goal (`28.5 s`).
7. **`gifs/gif_07_onset_offset_onset.gif`** (Unseen 4-phase `nom → steer → HEAL → yaw −30°`, net 2, seed 63015, ep 1):
   ![onset_offset](gifs/gif_07_onset_offset_onset.gif)
   * Live raster proves **wake-on-shift & zero forgetting** [corrected: one selected episode, which shows but does not prove this; in this episode Frozen and D34 also reached the goal, which the original text leaves out]: `12.3%` nominal → **`46.7%`** under `steer +0.7` → drops cleanly back to **`7.9–10.5%`** when healed at `20 s` → wakes up to **`31.3%`** on the yaw neurons at `30 s` and reaches the goal at `33.7 s` (while `ReS-RMA-v2-Shuf` and even `Oracle-TM` crash on this episode!).
8. **`gifs/gif_08_int8_fpga_parity.gif`** (Unseen `compound_sb_yaw` — **Float vs FPGA-Exact INT8** [corrected: simulated INT8 adapter, not FPGA], net 0, seed 63002, ep 0):
   ![int8_parity](gifs/gif_08_int8_fpga_parity.gif)
   * **`ReS-RMA-v2` (`16.7 s`)** and **`ReS-RMA-v2-INT8` (`16.8 s`)** follow nearly **pixel-identical trajectories** cleanly into the green goal while `Frozen` (`10.0 s`) and `D34` (`11.3 s`) both collide!

---

## 6. Honest Caveats

* [corrected: because online arms beat Oracle-TM on several conditions, Oracle-TM is a privileged-input reference and not a ceiling. The ramp-in explanation below is a hypothesis that was not tested.] **`Oracle-TM` under simultaneous `triple_shift` (`47.5%`) & `compound_sb_yaw` (`59.2%`) scored slightly below online `ReS-RMA-v2` (`56.7% / 66.2%`) and `Re-SMA-v2` (`59.6% / 65.0%`):** Why? Because `Oracle-TM` applies the exact full instantaneous step (`e = [0.86, 0.60, 0.83]`) simultaneously on the single tick `t = 3.0 s` without gradual ramp-in, causing occasional abrupt action-switch collisions with nearby movers, whereas the online spiking adapters ramp smoothly over ~0.5–1.0 s!
* **`steer_extreme` (`+0.95 rad/s` OOD):** At `+0.95 rad/s` (exceeding the robot's max commanded turn rate `0.90 rad/s`), `Frozen` collapses to `0.4%`; `ReS-RMA-v2` recovers `+8.8***` (`9.2%`), while `D34-Integral` hits `12.5%` because its open-ended integral is not bounded by `e_clip = 1.8`.
* **Platform:** Ran on PC 1 (Windows CPU MuJoCo 3.10.0 + WSL2 RTX 4060 GPU); every comparator (`Frozen`, `D34-Integral`, `CNN-RMA`, `Oracle-TM`) was freshly paired on PC 1 on identical seeds (`63000..63109`). [corrected: PC 1 runs MuJoCo 3.10.0 (project pin 3.17.0), so comparisons with W1/W2 archives are cross-platform. v2's Frozen is about 14 pts below v1 on cmd_latency and lidar_yaw_pos, so v1 → v2 "improvements" are confounded; v2's absolute success there (52.9 / 67.9) is below v1 ReS-RMA (57.1 / 69.6).]
