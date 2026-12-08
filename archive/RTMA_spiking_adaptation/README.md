# RTMA — Jacobian-Anchored Dual-Pathway Reafferent Threshold-Manifold Adaptation (Track 3: Spiking RMA vs Three-Factor SMA)

> **Audit 2026-12-08 (lead + 3 independent audits; read before the results).** The CSV arithmetic is correct, train/eval seeds are disjoint, and no test-time leak of privileged information was found: the non-Oracle arms see only the observation and the previous action. That is a real strength. The points below change how the results may be read. The original text is kept unchanged below, with inline `[corrected: …]` notes.
>
> **X1 update (2026-12-08, `archive/X1_d34_rebaseline/`):** with the *locked* D34 on PC 2, cmd_latency is −2.9 [−5.9, +0.1] vs Frozen (n.s.). The RTMA D34 variant reproduces the crash (−11.6). So the 'D34 crash' and the large 'vs D34' margins below come from the parameter choice. Against the locked D34, ReS-RMA-v2's advantage is about +13.4 mean (yaw +21 to +33, cmd_latency ≈ +12, none n.s.); this is an indirect, cross-platform comparison.
>
> 1. **The "D34-Integral" arm is not the locked D34.** `scripts/rtma_eval.py:168` runs `gate_beta=0.05, gate_lo=0.25, gate_hi=0.50, i_max=2^-3`. The locked D34 (`archive/S5_integral_threshold/integral_choice.json`) is `gate_beta=2^-6, gate_lo=0.2, gate_hi=0.4, i_max=2^-4`. The arm used here is close to `imax3`, a variant that S5 screening **rejected** (latency −8.3, none −3.3). **Every "beats / eliminates D34" claim is therefore against a non-locked variant and is suspended** until track X1, a re-baseline with the locked D34 that is now running, reports. This covers the cmd_latency +12.5, lidar_yaw +12.1, steer_neg +10.8, "D34 crashes −12.5" and §2b "Eliminating D34's Trade-Off".
> 2. **One pre-registered condition was silently dropped.** `preregistration.json` lists `lidar_yaw_neg` as in-family, but it was never run.
> 3. **The pre-registered hypotheses were never scored.** Scored now:
>    * `H_in_family` **fails**. ReS-RMA is Holm-significant vs Frozen on only 1 of the 4 in-family shifts that were run (lidar_yaw_pos). Re-SMA is significant on 0/4 and harmful on steer_neg (−18.3).
>    * `H_ood_composition` **fails**. On compound_sb_lat, ReS-RMA (42.5 %) is below the D34 variant (45.4 %), and steer_flip is not significant vs Frozen.
>    * `H_safety` for ReS-RMA holds (none ≡ Frozen).
>    * Mean Δ, "% of Oracle" and every CNN-RMA contrast were not pre-registered, so they are **exploratory**.
> 4. **"Unseen / zero-shot OOD" is overstated.** Each trained shift family has one hand-designed pathway: `unrotate_lidar` for lidar_yaw, the Jacobian trim for steer_bias and TM-FiLM for cmd_latency. The adapter is supervised on exactly these three axes. The "unseen" conditions (compound_sb_lat, compound_sb_yaw, steer_flip) are held-out combinations and schedules of the trained families. Training ranges were steer ±0.15–0.90 rad/s, latency 4–30 steps and yaw ±8–36° (`scripts/rtma_collect.py`).
> 5. **Platform.** This study ran on PC 1 with MuJoCo 3.10.0. The project pin is 3.17.0, on PC 2. Comparisons within this study are valid. Comparisons to the W1/W2 archives are cross-platform: S5/D34's +12.9, P4's "+13.6 full-retraining ceiling", E2b and L-B.
> 6. **Energy and hardware numbers are analytic estimates.** No synthesis was run, and there is no HLS code for any Track 3 module. DSP counts are hard-coded in `scripts/rtma_energy.py`, and BRAM = params / 4608. CNN-RMA's 124.5 nJ counts a full 25-step window recompute (65,632 MACs). A streaming causal CNN needs about 14k MACs, roughly 27.8 nJ, so the adapter ratio is **about 8.7×, not 39×**. The "117 BRAM36 / 126 DSP48" quoted for F2 is the whole F2 engine including the forward core, not plasticity alone.
> 7. **Wording.**
>    * Oracle-TM is a **privileged-input reference, not a ceiling**: online arms beat it on some conditions, e.g. compound_sb_yaw.
>    * The Shuf controls feed time-shuffled features, i.e. noise, so beating Shuf is not by itself proof of shift identification.
>    * "Zero crosstalk" is not supported.
>    * The GIFs are **best-case showcases** chosen for arm contrast, not random draws.
>
> **What holds:** ReS-RMA's lidar_yaw_pos gain vs Frozen (+10.0, Holm p 0.0075), its gains over Raw-S-RMA (reafference ablation) and over Shuf on lidar_yaw_pos, nominal safety, the honest `actuator_asym` null, and the GIF diagnosis of Re-SMA's `z_to_e` coupling.

_2026-12-04 · PC 1 (Windows `nmc` MuJoCo 3.10.0 CPU eval + WSL2 `nmc-snn` PyTorch 2.13 CUDA RTX 4060 GPU training) · Pre-registered (`preregistration.json`, sha256 `aec3f97d…`, 26 files hashed before any evaluation episode) · 19,440 pre-registered paired episodes (9 arms × 9 conditions × 3 SNN v2 seeds × 20 fresh seeds × 4 eps) · 5 verified side-by-side GIFs (25/25 bit-exact replay MATCH)._

**Why.** Chapters 5, 6, 7, and 9 revealed a unified bottleneck: online local synaptic plasticity (R-STDP, e-prop, E7/E7b meta-ES, L-B walker rules) fails on strong pretrained SNNs because scalar reward-to-318k-synapse credit assignment collapses algorithmically AND exceeds hardware update-resolution/BRAM limits (117 BRAM36 / 126 DSP on Zynq-7020, 12-bit per-synapse buffers on 16-level memristors). [corrected: 117/126 is the analytic estimate for the whole F2 engine, i.e. forward core + ThreshAdapt + e-prop, C-sim only; ThreshAdapt alone is ≈5 BRAM / 2 DSP.] Meanwhile, S5/D34 showed that a 1-D threshold trim (`k_j = ∂(vote_L − vote_R)/∂θ_j`) recovers `+12.9 pts` on `steer_bias` without modifying a single weight, but crashes under `cmd_latency` (`−12.5 pts` here [corrected: "here" is a non-locked D34 variant, see audit item 1]) and fails on `lidar_yaw` and sign reversals because it relies on blind steering asymmetry rather than online shift identification.

**Novel Method & Theory (J-RTMA).** We decouple online neuromorphic adaptation into three minimal, orthogonal, **zero-weight-write** subspaces on top of a **100% frozen `SNN v2`**, driven online by **Multi-Hypothesis Predictive-Coding Reafference** (zero privileged info, strictly causal, $O(1)$ registers):

1. **Multi-Hypothesis Predictive-Coding Reafference (`ReafferenceExtractor`, 24 dims, `0.51 nJ`):**
   * *Gain/bias axis:* proprioceptive residuals $e_v = v - \hat{v}(a_{t-1})$, $e_\omega = \omega - \hat{\omega}(a_{t-1})$ and running bias $(\hat{b}_v, \hat{b}_\omega)$.
   * *Temporal delay axis:* de-biased 5-tap efference-copy contrasts $|\omega_{\text{debias}} - \hat{\omega}_{t-\delta}| - |\omega_{\text{debias}} - \hat{\omega}_t|$ for $\delta \in \{5,10,15,20,25\}$ steps (zero crosstalk with `steer_bias`). [corrected: "zero crosstalk" is not supported by the evaluation.]
   * *Spatial rotation axis:* 5-angle ego-motion LiDAR warp predictive-coding contrasts $\text{err}(\psi) - \text{err}(0)$ for $\psi \in \{-30^\circ, -15^\circ, +15^\circ, +30^\circ\}$ (zero offset, $>5\sigma$ SNR, zero crosstalk with `steer_bias` or `cmd_latency`). [corrected: "zero crosstalk" is not supported.]
2. **Dual-Pathway Frozen-Synapse Conditioning (ZERO writes to all 317,952 weights of `SNN v2`; bit-identical to Frozen at $e=0, z=0$):**
   * *Pathway A (Sensory Coordinate Realignment):* circularly de-rotates the 32-ray LiDAR ring by $-\hat{\phi}_t$ (32 ops = `0.05 nJ`, `±2°` nominal deadzone).
   * *Pathway B (1st-Order Jacobian Threshold Subspace):* $\Delta\theta_{\text{jac}}^{(l)} = -\alpha \hat{e}_{\text{steer}} k^{(l)}$ ($\alpha = 0.24$, 1,024 static int8 loadings, preserves the obstacle-avoidance subspace orthogonal to $k$).
   * *Pathway C (Learned Low-Rank Dynamic Threshold-Gain Manifold `TM-FiLM`):* $\Delta\theta^{(l)} = \theta_{\max}\tanh(U_\theta^{(l)} \hat{z}_t)$, $g^{(l)} = 1 + g_{\max}\tanh(U_g^{(l)} \hat{z}_t)$ (`16,416` static params, rank $d=8$) for `cmd_latency`.
3. **Head-to-Head Online Neuromorphic Latent Engines (Stage 2, trained on 1,100 episodes / 402,716 frames, 3 seeds):**
   * **`ReS-RMA` (Novel State-Space Spiking RMA):** 64 recurrent multi-timescale ALIF neurons ($\tau \in [0.16, 4.0]\text{ s}$), **0 online weight writes**, `3.05–3.21 nJ` adapter (`36.0 nJ` total = **+4.1%** of SNN v2), `+6 BRAM36 / +6 DSP48`.
   * **`Re-SMA` (Upgraded Schmidgall & Hays 2023 SMA):** 64 ALIF + **512 plastic synapses** ($109\times$ fewer than F2 e-prop) updated online by a differentiable meta-learned 3-factor rule, `9.88 nJ` adapter (`42.7 nJ` total = **+4.85%** of SNN v2), `+7 BRAM36 / +10 DSP48`.
   * **`CNN-RMA` (Classic Kumar et al. 2021 1D-CNN):** 3-layer causal 1D-CNN over a 25-step window, `124.5 nJ` adapter (`157.3 nJ` total = **+17.9%** of SNN v2 — **39× costlier adapter** than `ReS-RMA`!). [corrected: 124.5 nJ assumes a full-window recompute; a streaming causal CNN is about 27.8 nJ, so the ratio is about 8.7×. All energy figures are analytic.]

![Success rates](figures/fig_rtma_success.png)

## TL;DR

1. **Frozen-synapse J-RTMA beats every prior plasticity mechanism across all three shift axes simultaneously — with zero synaptic writes to `SNN v2` (`Oracle-TM`):** [corrected: these are `Oracle-TM` numbers. Oracle-TM is fed the true shift, so it is a privileged-input reference and not a deployable result. The comparison to prior mechanisms is cross-platform and partly against a non-locked D34.]
   * `none` (safety): **`80.0%` (`+0.00 [0.00, 0.00]`, bit-identical to Frozen)**.
   * `lidar_yaw_pos` (+30°, where *every* prior rule failed): **`81.2%` (`+21.67 [+15.83, +27.50]`, `p_holm = 0.0004`)** — restoring success above nominal and beating P4's full-retraining ceiling (`+13.6 pts`). [corrected: P4 ran on PC 2 / MuJoCo 3.17.0 with different seeds, so this is a cross-platform comparison and not a paired one.]
   * `steer_pos` (+0.7 rad/s): **`65.4%` (`+20.00 [+13.33, +26.25]`, `p_holm = 0.0004`)**.
   * `cmd_latency` (1.0 s): **`63.8%` (`+6.67 [+1.25, +12.08]`)**, vs `D34-Integral` crashing **`−12.50` (`p_holm = 0.0028`)**. [corrected: non-locked D34 variant; suspended pending X1.]
   * Unseen `steer_flip` (+0.7 → −0.7 at $t = 12\text{ s}$): **`65.8%` (`+16.25 [+9.17, +23.33]`, `p_holm = 0.0008`)** vs `D34-Integral` **`−4.58`**.
2. **Online `ReS-RMA` (0 online weight writes, +4.1% energy, 2.1× wake-on-shift sparsity) delivers statistically significant gains without privileged info and with ZERO nominal harm:** [corrected: Holm-significant vs Frozen on lidar_yaw_pos and compound_sb_lat only. The pre-registered H_in_family fails (1/4 in-family shifts run). Nominal: TOST-equivalent within ±5, which is not the same as "zero harm".]
   * `none` (safety): **`80.0%` (`+0.00 [−4.17, +4.17]`, TOST-equivalent within ±5 pts)**; measured adapter firing rate **`2.42%` nominal vs `5.15%` shifted** (2.1× wake-on-shift sparsity).
   * `lidar_yaw_pos`: **`+10.00 [+4.58, +15.42]` (`p_holm = 0.0075`**, 3/3 nets positive); beats `ReS-RMA-Shuf` by **`+15.42` (`p_holm = 0.0005`)**, `Raw-S-RMA` by **`+17.08` (`p_holm = 0.0005`)**, and `D34-Integral` by **`+12.08` (`p_holm = 0.0054`)**.
   * **Unseen `compound_sb_lat`** (simultaneous `steer_bias +0.7` + `cmd_latency 15`, NEVER seen in training) [corrected: this combination was held out, but both component families were trained, each with its own hand-designed pathway; ReS-RMA 42.5 % is below the D34 variant's 45.4 %]: **`+9.17 [+3.33, +15.00]` (`p_holm = 0.0416`**, 3/3 nets positive), matching `Oracle-TM` (`+9.17`), beating `ReS-RMA-Shuf` by **`+10.42` (`p_holm = 0.038`)**, `Raw-S-RMA` by **`+8.75` (`p_holm = 0.027`)**, and edging past `CNN-RMA` (`+5.00`).
   * `steer_pos`: **`+8.33 [+2.08, +14.17]`** (3/3 nets positive); `steer_neg`: **`+2.92`** (`+12.08` vs shuffled `p_holm = 0.012`, `+10.83` vs D34 `p_holm = 0.043`); `cmd_latency`: **`+0.00` (`TOST-equiv`, `+12.50` vs D34 `p_holm = 0.0023`)**; unseen `compound_sb_yaw`: **`+6.25 [+0.42, +12.08]`** (3/3 nets positive).
3. **Online `CNN-RMA` driving our J-RTMA manifold achieves the highest overall adaptation (`+8.8 pts` mean across all 8 shifts vs `+5.0 pts` for `ReS-RMA`), at `39×` higher adapter energy (`124.5` vs `3.21 nJ`):** [corrected: about 8.7× with a streaming CNN (≈27.8 nJ); mean Δ and "% of Oracle" are exploratory.]
   * `steer_pos`: **`+18.75 [+12.50, +25.42]` (`p_holm = 0.0004`, 94% of Oracle!)**.
   * `lidar_yaw_pos`: **`+12.92 [+7.50, +18.33]` (`p_holm = 0.0011`)**.
   * Unseen `steer_flip`: **`+13.33 [+7.08, +19.58]` (`p_holm = 0.0021`, 3/3 nets positive)**.
   * Unseen `compound_sb_yaw`: **`+10.00 [+2.92, +17.50]`**.
4. **Online `Re-SMA` (512 plastic synapses, 3-factor local plasticity) works on positive shifts & unseen compound shifts — AND visual GIF inspection caught an exact architectural bug on `steer_neg`:**
   * Beats its own shuffled control by **`+11.25 [+5.42, +17.08]` (`p_holm = 0.0045`)** on unseen `compound_sb_lat`, beats `D34-Integral` by **`+15.42` (`p_holm = 0.0005`)** on `cmd_latency`, and gains **`+7.92 [+1.25, +14.58]`** on `steer_pos` and **`+4.58`** on `lidar_yaw_pos`.
   * **Honest failure & GIF diagnosis:** On `steer_neg`, `Re-SMA` dropped **`−18.33`** (`net 0: −42.5, net 1: −6.25, net 2: −6.25`). Inspecting `gif_steer_neg_resma_fail_strip.png` revealed the exact root cause: `Re-SMA` decoded `e_hat = z_to_e(z)` linearly from `z`, forcing `|z| = 1.1–1.6` whenever `e_steer = −1.0`, which accidentally activated the latency `TM-FiLM` manifold and trapped the robot in loops near the goal (whereas `ReS-RMA` and `CNN-RMA` use separate heads and keep `|z| = 0.0`).
5. **Reafference ablation (`Raw-S-RMA`):** Removing predictive-coding reafference collapses offline `lat` $R^2$ (`0.45/0.52 → −0.12`) and `yaw` $R^2$ (`0.52 → 0.03`), and loses **`−17.08 pts` (`p_holm = 0.0005`)** on `lidar_yaw_pos` and **`−8.75 pts` (`p_holm = 0.027`)** on `compound_sb_lat`.
6. **Honest OOD boundary (`actuator_asym`, weak FL+RL legs × 0.6):** No arm achieves a Holm-significant gain over Frozen (`45.4%`) or over its own shuffled control (`ReS-RMA 45.4%`, `CNN-RMA 50.4%`, `ReS-RMA-Shuf 50.4%`). Physical leg-weakness adaptation remains primarily a locomotion-layer problem (consistent with E2b and L-B).

![Paired deltas](figures/fig_rtma_deltas.png)

## 1. Pre-registration, Seeds & Protocol

* **Pre-registration:** `preregistration.json` (`sha256: aec3f97d84b6ef5dfe48b3a73bb2a0f654bee0db578b56c6f5ce9151e18e399b`), locking all 26 source, model, and checkpoint files strictly before any evaluation episode ran.
* **Disjoint seeds:**
  * Training (`data/rtma/train_r{0,1,2}.npz`, 1,100 episodes / 402,716 frames; 800 teacher-driven DART `eps=0.05` + 300 student-driven consistent DAgger): env seeds `11_000_000+`.
  * Stage-0 architecture screening (`scratch/probe_*`): unit seeds `61000..61014`.
  * Pre-registered Evaluation (`eval_all.csv`): unit seeds `62000..62019` (`env_seed = 100 * seed + ep`, 100% disjoint from all prior P1/P3/P4/S5/E2b/E4/E7/M12 studies and from screening/training).
* **Units:** 3 `SNN v2` nets × 20 fresh seeds = **60 paired units × 4 episodes = 240 paired episodes per arm × condition** (`19,440` total episodes across 9 arms × 9 conditions).
* **Statistics:** Paired unit-level differences, two-sided sign-flip permutation (`20,000` flips), Holm-Bonferroni correction per condition family, `10,000`-rep bootstrap 95% CIs, and TOST ±5 pts equivalence via 90% CI (`scripts/rtma_stats.py`).

## 2. Full Results (60 Paired Units / 240 Episodes per Arm × Condition)

### 2a. Success Rate (%) and Paired Δ vs Frozen [95% CI]

| Condition | Frozen | D34-Integral | Raw-S-RMA | ReS-RMA-Shuf | **Re-SMA** (512 plast.) | **ReS-RMA** (0 writes) | **CNN-RMA** (1D-CNN) | **Oracle-TM** (0 writes) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`none`** *(safety)* | 80.0 | 80.8 (+0.8 ≡) | 80.8 (+0.8 ≡) | 79.2 (−0.8 ≡) | 77.9 (−2.1) | **80.0 (+0.0 ≡)** | 77.5 (−2.5) | **80.0 (+0.0 ≡)** |
| **`steer_pos`** *(+0.7)* | 45.4 | 58.3 (+12.9\*\*) | 51.2 (+5.8) | 49.6 (+4.2) | **53.3 (+7.9)** | **53.8 (+8.3)** | **64.2 (+18.8\*\*\*)** | **65.4 (+20.0\*\*\*)** |
| **`steer_neg`** *(−0.7)* | 67.5 | 59.6 (−7.9) | 64.2 (−3.3) | 58.3 (−9.2\*\*) | 49.2 (−18.3\*\*†) | **70.4 (+2.9)** | **70.0 (+2.5)** | **72.9 (+5.4)** |
| **`cmd_latency`** *(1.0 s)* | 57.1 | 44.6 (−12.5\*\*) | 57.5 (+0.4 ≡) | 60.4 (+3.3) | **60.0 (+2.9)** | **57.1 (+0.0 ≡)** | **60.4 (+3.3)** | **63.8 (+6.7)** |
| **`lidar_yaw_pos`** *(+30°)* | 59.6 | 57.5 (−2.1) | 52.5 (−7.1\*) | 54.2 (−5.4) | **64.2 (+4.6)** | **69.6 (+10.0\*\*)** | **72.5 (+12.9\*\*)** | **81.2 (+21.7\*\*\*)** |
| **`compound_sb_lat`*** *(OOD)* | 33.3 | 45.4 (+12.1) | 33.8 (+0.4) | 32.1 (−1.2) | **41.2 (+7.9)** | **42.5 (+9.2\*)** | 37.5 (+4.2) | **42.5 (+9.2)** |
| **`compound_sb_yaw`*** *(OOD)* | 58.8 | 63.3 (+4.6) | 63.3 (+4.6) | 58.3 (−0.4 ≡) | **62.9 (+4.2)** | **65.0 (+6.2)** | **68.8 (+10.0)** | **63.8 (+5.0)** |
| **`steer_flip`*** *(OOD)* | 49.6 | 45.0 (−4.6) | 52.5 (+2.9) | 53.8 (+4.2) | 48.3 (−1.2) | **52.9 (+3.3)** | **62.9 (+13.3\*\*)** | **65.8 (+16.2\*\*\*)** |
| **`actuator_asym`*** *(Body OOD)* | 45.4 | 52.1 (+6.7) | 47.9 (+2.5) | 50.4 (+5.0) | 43.8 (−1.7) | 45.4 (+0.0) | 50.4 (+5.0) | 45.4 (+0.0 ≡) |
| **Mean Δ (8 shifts)** | 0.0 | +1.1 | +0.8 | −0.1 | +0.8 *(+3.6 ex-neg)* | **+5.0** | **+8.8** | **+10.5** |

`≡` = TOST-equivalent to Frozen within ±5 pts. `*` `p_holm < 0.05`, `**` `p_holm < 0.01`, `***` `p_holm < 0.001` (two-sided paired permutation, Holm-corrected over the 8 arms per condition). `†` `Re-SMA` `steer_neg` failure diagnosed to `z_to_e` coupling (`net 0: −42.5`).

### 2b. Key Mechanistic Head-to-Head Contrasts (Holm-Corrected)

* **Predictive-Coding Reafference (`ReS-RMA − Raw-S-RMA`):** `lidar_yaw_pos` **`+17.08 [+11.25, +23.33]` (`p_holm = 0.0005`)**; `compound_sb_lat` **`+8.75 [+3.75, +13.75]` (`p_holm = 0.027`)**.
* **True Shift Identification vs Shuffled Control:**
  * `ReS-RMA − ReS-RMA-Shuf`: `lidar_yaw_pos` **`+15.42` (`p_holm = 0.0005`)**, `steer_neg` **`+12.08` (`p_holm = 0.012`)**, `compound_sb_lat` **`+10.42` (`p_holm = 0.038`)**.
  * `Re-SMA − Re-SMA-Shuf`: `compound_sb_lat` **`+11.25 [+5.42, +17.08]` (`p_holm = 0.0045`)**.
* **Eliminating D34's Trade-Off:** [corrected: all three contrasts below are against a non-locked D34 variant (`i_max=2^-3`, `gate_beta=0.05`) close to the rejected S5 `imax3`; suspended pending X1.]
  * `cmd_latency`: `ReS-RMA − D34` **`+12.50 [+6.67, +18.33]` (`p_holm = 0.0023`)**; `Re-SMA − D34` **`+15.42 [+8.33, +22.92]` (`p_holm = 0.0005`)**.
  * `lidar_yaw_pos`: `ReS-RMA − D34` **`+12.08 [+5.83, +19.17]` (`p_holm = 0.0054`)**.
  * `steer_neg`: `ReS-RMA − D34` **`+10.83 [+3.33, +18.75]` (`p_holm = 0.043`)**.

## 3. Online Shift Identification & Hardware / Energy Accounting

![Online identification](figures/fig_rtma_online_id.png)

![Energy and BRAM Pareto](figures/fig_rtma_energy_pareto.png)

Exact 45 nm memory-aware accounting [corrected: analytic estimate, not measured; DSP counts are hard-coded in `scripts/rtma_energy.py`, BRAM = params / 4608, CNN counted as full-window recompute; no synthesis] (`src/nmc/eval/energy_v2.py`, `energy.json`, using measured closed-loop spike rates `ReS-RMA: 2.42% nom / 5.15% shift`, `Re-SMA: 2.95% nom / 3.23% shift`):

| Method | Adapter Params | Plastic Synapses | Adapter Energy (nJ/dec) | Total Overhead incl. TM-FiLM (nJ, % of 881 nJ) | Extra Zynq-7020 BRAM36 / DSP48 | Online Weight Writes / dec |
|---|---:|---:|---:|---:|---:|---:|
| **`ReS-RMA`** (ALIF state-space) | 6,336 | **0** | **3.05 nom / 3.21 shift** | **36.0 nJ (+4.1%)** | **+6 / +6** | **0** |
| **`Re-SMA`** (3-factor plastic) | 3,096 | **512** | **9.88** | **42.7 nJ (+4.85%)** | **+7 / +10** | **512** |
| **`CNN-RMA`** (1D-CNN, win=25) | 14,432 | 0 | 124.50 | 157.3 nJ (+17.9%) | +9 / +16 | 0 |
| *F2 e-prop reference (Ch. 5/9)* | — | 55,808 | — | — | +33 / +94 | 55,808 |

* **`ReS-RMA`'s adapter is `39×` cheaper than `CNN-RMA`'s (`3.21` vs `124.5 nJ`)** [corrected: ≈8.7× vs a streaming causal CNN (≈27.8 nJ)] with zero online weight writes and `2.1×` wake-on-shift sparsity on nominal episodes.
* **`Re-SMA` cuts plastic synapses by `109×`** (`512` vs `55,808`) and extra BRAM by `4.7×` (`+7` vs `+33`) relative to F2 e-prop.

## 4. Verified Side-by-Side GIFs (25 / 25 Bit-Exact Replay MATCH)

[corrected: these episodes were picked to show arm contrasts, so read them as **best-case showcases**, not typical episodes.] All 5 GIFs (`155–178 KB`) and full-resolution 6-frame strips (`gifs/*_strip.png`) were visually inspected frame-by-frame and verified against `eval_all.csv` (`gifs/replay_check.json`: **25/25 panels exact MATCH** on `reached`, `collision`, `collision_kind`, `fell`, and `steps`).

1. **`gifs/gif_lidar_yaw_pos.gif`** (`lidar_yaw +30°`, net 0, seed 62003, ep 3):
   ![lidar_yaw](gifs/gif_lidar_yaw_pos.gif)
   * `Frozen` (`5.8 s`) and `D34-Integral` (`8.3 s`) collide with static obstacles due to the rotated scan.
   * By `t = 5.2 s` (`2.2 s` after onset), **`ReS-RMA` locks onto `e = [+0.0, −0.1, +1.1]`** (un-rotating the LiDAR by ~33° with zero crosstalk [corrected: in this episode]), threads cleanly between pillars, and reaches the goal at `12.4 s` (matching `Oracle-TM` `12.2 s` and `CNN-RMA` `13.0 s`).
2. **`gifs/gif_steer_pos.gif`** (`steer_bias +0.7`, net 0, seed 62005, ep 1):
   ![steer_pos](gifs/gif_steer_pos.gif)
   * `Frozen` pulls left into a static obstacle at `7.0 s`.
   * **`ReS-RMA`** (`e = [+0.8, 0.0, 0.0], |z| = 0.0`, `11.6 s`), **`Re-SMA`** (`e = [+1.0, +0.3, −0.1]`, `12.0 s`), `D34-Integral` (`12.4 s`), and `Oracle-TM` (`11.6 s`) all compensate and reach the goal.
3. **`gifs/gif_compound_sb_lat.gif`** (UNSEEN `steer_bias +0.7` + `cmd_latency 15`, net 1, seed 62007, ep 2):
   ![compound_sb_lat](gifs/gif_compound_sb_lat.gif)
   * `Frozen` (`26.8 s`) and `ReS-RMA-Shuf` (`15.7 s`, `e ≈ 0`) both collide with yellow movers.
   * **`ReS-RMA` (`27.9 s`)**, **`Re-SMA` (`27.9 s`)**, and **`Oracle-TM` (`31.8 s`)** simultaneously identify both shifts and weave past the movers to the goal.
4. **`gifs/gif_steer_flip.gif`** (UNSEEN dynamic reversal `+0.7 → −0.7` at `t = 12 s`, net 0, seed 62001, ep 2):
   ![steer_flip](gifs/gif_steer_flip.gif)
   * `D34-Integral` crashes at `14.1 s` right after the flip; `Frozen` curves into a mover at `24.0 s`.
   * **`ReS-RMA`** tracks `+0.9` at `t = 4.7 s`, flips to `−0.6` by `t = 14.4 s` (`2.4 s` post-flip!) and `−0.8` by `t = 19.1 s`, reaching the goal (`19.1 s`) alongside `CNN-RMA` (`19.9 s`) and `Oracle-TM` (`18.3 s`).
5. **`gifs/gif_steer_neg_resma_fail.gif`** (Failure-mode inspection: `steer_neg −0.7`, net 0, seed 62000, ep 2):
   ![steer_neg_fail](gifs/gif_steer_neg_resma_fail.gif)
   * `Frozen` (`23.0 s`), **`ReS-RMA`** (`e = [−0.9, 0.0, +0.1], |z| = 0.0`, `22.1 s`), and `Oracle-TM` (`22.7 s`) reach the goal cleanly.
   * **`Re-SMA`** outputs `e = [−1.8, −0.5, 0.0]` WITH **`|z| = 1.6`** (spurious latency-manifold activation caused by its shared `e_hat = z_to_e(z)` readout!) and loops in place next to the goal until the 60 s timeout. `D34-Integral` also overshoots into a static obstacle at `48.9 s`.

## 5. Caveats & Next Steps

* **Why `CNN-RMA` beat `ReS-RMA` on `steer_pos` and `steer_flip`:** `CNN-RMA` achieved higher `steer` $R^2$ (`0.896` vs `0.818`) and faster step tracking (`~0.8 s` vs `~1.3 s` for spiking `ReS-RMA` due to `out_beta = 0.85`). Tuning `ReS-RMA`'s fast readout decay (`out_beta` per channel) or adding a hybrid direct-reafference skip connection is a clean next step to close the remaining gap to `CNN-RMA` while keeping the `39×` energy win [corrected: ≈8.7× vs a streaming CNN; analytic].
* **`Re-SMA` v2 fix:** Decouple `Re-SMA`'s plastic readout into separate `W_z` (latency latent) and `W_e` (physical extrinsics) banks — or symmetric signed pre-synaptic ON/OFF populations — to eliminate the `steer_neg` entanglement caught in `gif_steer_neg_resma_fail.gif`.
* **Platform:** Ran on PC 1 (Windows CPU MuJoCo 3.10.0 + WSL2 RTX 4060 CUDA); per Ch. 10 §10.3 item 3, all arms (incl. `Frozen` and `D34-Integral`) were freshly paired on PC 1, never mixed with PC-2 CSVs. [corrected: PC 1 runs MuJoCo 3.10.0, while the project pin is 3.17.0. Paired results within this study are fine. Text that compares with S5/D34, P4, E2b or L-B is cross-platform.]
* **FPGA readiness:** Because `ReS-RMA` requires **0 online weight writes**, **+6 BRAM36 / +6 DSP48**, and reuses the frozen `SNN v2` core + F2's 24-bit threshold path, it is the cleanest candidate for real Zynq-7020 / KV260 synthesis and Go2 deployment. [corrected: the BRAM/DSP figures are analytic estimates (DSP hard-coded); no HLS code exists for any Track 3 module yet.]

## 6. Files & Reproduction

* Code: `src/nmc/controllers/rtma.py`, `tests/test_rtma.py` (5/5 pass)
* Scripts: `scripts/rtma_{collect,reextract_reaff,train_stage1,train_stage2,train_all_wsl.sh,prereg,eval,stats,energy,figures,gifs}.py`
* Archive: `preregistration.json/.sha256`, `eval_arms.json`, `eval_{infamily,ood,all}.csv`, `stats_{infamily,all}.json`, `energy.json`, `train_all.log`, `figures/fig_rtma_*.png`, `gifs/gif_*.gif`, `gifs/*_strip.png`, `gifs/replay_check.json`
* Git-ignored data/weights: `data/rtma/train_r{0,1,2}.npz`, `assets/rtma/{s1,s2}_*_jrtma_net{0,1,2}.pt`
