# HR — Are the plasticity nulls on SNN v2 a headroom effect? (D25 headroom regression + trainability)

**Date:** 2026-12-03 (W2, Track HR) · **Machine:** PC 2 (Linux, MuJoCo 3.17.0) for the analysis and the
trainability episodes; the analysed episode data come from PC 1 and PC 2 (see §2) · **Type:** analysis of
existing episode CSVs + one small descriptive measurement (120 clean episodes) · **Status:** done, not
committed · **Implements:** `docs/references/sota_decisions.md` D25 (b), plus the reachability question from
`archive/R7_literature_2026-12-03/README.md` ("Amendment to D25").

![headroom](fig_hr_headroom.png)

*Top: each unit's Δ(plastic − frozen) on its even episodes against its frozen success on its odd episodes
(split-half, so the two axes share no episode noise), coloured by condition; lines = within-condition
split-half slopes (net fixed effect) with 95 % seed-cluster bootstrap bands, drawn through the condition
mean. Bottom: condition means (all episodes) with 95 % seed-cluster CIs, the between-condition OLS fit and
its band; the e-prop panel also shows the P1 → P2 dropout line that motivated D25. Points are jittered
±0.012 for display only. Generator: `scripts/hr_figures.py`.*

## TL;DR

1. **The D25 headroom regression is flat once regression to the mean is removed.** The model D25 asks for
   (Δ on frozen success, P1 + P2 + P3 pooled, net as a random effect, split-half regressor) gives:
   * e-prop **+0.00 [−0.05, +0.05]** (690 units, 8 conditions);
   * R-STDP **−0.03 [−0.10, +0.04]** (600 units);
   * ThreshAdapt **−0.06 [−0.16, +0.04]** (PC 1, 480 units); on PC 2 (P4) −0.10 [−0.18, −0.02].

   The slope is the change in Δ per unit of frozen success (−0.10 = 1 pt less gain per 10 pts more
   frozen success). The naive versions are all clearly negative (−0.12, −0.27, −0.21, −0.24), but that is
   the regression-to-the-mean artefact. In a simulation where the true slope is 0, the naive slope is
   −0.77 and the split-half slope is −0.00.
2. **The between-condition slope, which is what "P1 → P2 lost the gain because SNN v2 is stronger" really
   claims, cannot be told apart from 0 or from the P1 → P2 line.**
   * e-prop: −0.07 [−0.23, +0.10]. The P1 → P2 dropout contrast implies −0.19.
   * Within SNN v2 only (5 conditions): −0.05 [−0.16, +0.07]. This excludes −0.19, but it is
     exploratory.
   * Within the P1 nets, the condition with the *most* headroom (sensor bias, frozen 16 %) gives e-prop
     −2.8 pts. So headroom alone does not produce a gain.
3. **The reachability reading (R7) is supported.** P4's offline-retrain ceilings show large headroom on
   every phase-1 shift (+7.2 to +50.4 pts). The local rules capture little of it:

   | rule | E1 | cmd_latency | lidar_yaw | steer_bias |
   |---|---|---|---|---|
   | e-prop | 4 % [0, 9] | 9 % [−10, 29] | 7 % [−3, 18] | −0 % [−5, 4] |
   | R-STDP | 8 % [−2, 17] | 3 % [−23, 29] | 11 % [−3, 26] | −18 % [−27, −11] |
   | ThreshAdapt | 37 % [19, 55] | 50 % [28, 67] | −3 % [−15, 7] | −107 % [−127, −90] |

   * Per unit, e-prop's gain does not follow the offline headroom (E1 slope −0.01 [−0.07, +0.04]).
     ThreshAdapt's does (E1 +0.23 [+0.04, +0.43]); this is exploratory.
4. **Trainability (descriptive).** There is no global "low surrogate derivative" signature.
   * SNN v2's mean ψ per tick is about 4× higher than the P1 nets'. Per decision it is equal, because
     SNN v2 runs T = 5 ticks and the P1 nets T = 20.
   * But **41 % [39–45 % across nets] of SNN v2's second hidden layer never fires** on 16.6 k clean
     decisions. For the P1 nets it is 7 % (9 % at matched exposure).
   * Those dormant units carry zero readout eligibility. They also contribute almost no ψ₂ to the
     input-layer learning signal.
5. **Verdict vs D25's fallback.** "No headroom" is not supported. The per-unit regression is flat, the
   offline headroom is large, and the synaptic rules capture ≲ 10 % of it. Following D25's own fallback,
   the null is **not explained by headroom**. Credit assignment / learning-signal reachability (P2: input
   e-prop updates 3,700× smaller on SNN v2) and dormant-unit plasticity loss stay the candidate
   explanations. R7's proposed "e-prop with ceiling labels" run is **not needed for this verdict** (§7).

## 1. Question and the D25 text implemented

D25 (PROPOSED 2026-11-27, choice (b)) asks for three things:
* "Regress the per-unit Δ(plastic − frozen) on per-unit frozen success (P1 + P2 + P3 pooled, net as a
  random effect)."
* "Measure trainability of SNN v2 vs P1 nets: fraction of units silent on clean data, and mean surrogate
  derivative."
* Fallback: "If the headroom regression is flat, say so: the null is then not explained by headroom, and
  plasticity loss / credit assignment stay the candidate explanations."

D25's 2026-12-03 Outcome note says these had not been run. This archive runs both.

**Post-hoc status (read this).** D25 was written on 27 Nov, after P1 and P2 were known and before P4. So
the regression is pre-stated relative to P4 only. It is post hoc relative to the P1 / P2 / P3 data it
pools. D25 fixed the question but not the estimator, the RTM correction, or any slope bound. All of those
were chosen here, on 3 Dec, with all data known. Treat every slope below as **exploratory**, apart from
the bare D25 question "is the pooled slope flat?". The benchmark slope −0.19 (P1 → P2 line) is derived
from the very contrast that motivated D25, so it is not an independent prediction.

## 2. Data and provenance

Unit = (training net, evaluation seed), 30 consecutive episodes with plastic state carried, success = mean
`reached`. This is exactly the unit of `scripts/powered_analysis.py` and `scripts/p3_analysis.py`. Only
units with 30 episodes in both arms are used (all of them are complete). Pairing (plastic vs frozen) is
always **within one CSV and one platform**.

| archive | platform | condition(s) | arms used | units per rule | net family |
|---|---|---|---|---|---|
| `P1_powered_retest/episodes_sensor_0.2_P1core.csv` | PC 1 (Windows) | dropout 0.20 | Frozen / e-prop / R-STDP SNN | 120 | P1 ALIF nets 0–2 |
| `P1_powered_retest/episodes_sensor_bias_3.csv` | PC 1 | sensor bias 3.0 | Frozen / e-prop / R-STDP | 60 | P1 |
| `P1_powered_retest/episodes_none_0.csv` | PC 1 | none | Frozen / e-prop | 60 | P1 |
| `P1_powered_retest/episodes_sensor_0.2_mech.csv` | PC 1 | dropout 0.20 | e-prop shufTD (control only) | 120 | P1 |
| `P2_snn_v2/episodes_sensor_0.2_pilot.csv` | PC 1 | dropout 0.20 (pilot) | Frozen / e-prop SNNv2 (η P1) | 30 | SNN v2 nets 0–2 |
| `P3_adaptation/episodes_{e1,steer_bias,cmd_latency,lidar_yaw}.csv` | PC 1 | E1, E2a, E2c, E3a | Frozen / e-prop / R-STDP / ThreshAdapt | 60 (E1), 120 | SNN v2 |
| `P3_adaptation/episodes_none.csv` | PC 1 | none | Frozen / ThreshAdapt | 60 | SNN v2 |
| `P3_adaptation/episodes_mech_{e1,cmd_latency}_merged.csv` | PC 1 | E1, latency | ThreshAdapt shufneuron (control only) | 60, 120 | SNN v2 |
| `P4_dr_ceiling/ref_pc2/<exp>/episodes_<exp>.csv` | **PC 2** (Linux, MuJoCo 3.17) | E1, E2a, E2c, E3a, none | Frozen / ThreshAdapt (re-run of P3 units) | 60, 120, 60 | SNN v2 |
| `P4_dr_ceiling/new/p4_<exp>/episodes_p4_<exp>.csv` | PC 2 | E1, E2a, E2c, E3a (+ none) | ceiling (`Frozen SNNv2@ceil`), DR-frozen, ThreshAdapt@DR (E1, latency) | 60, 120 | ceiling / DR nets |
| `DA_device_plasticity/grid_t1/episodes_grid_t1.csv` | PC 2 | dropout 0.20 | Frozen / e-prop SNN (PC-2 re-run of P1) | 120 | P1 |

Totals (from `provenance_counts.csv`, rule cells):
* PC 1: e-prop 690 units (8 conditions), R-STDP 600 (6), ThreshAdapt 480 (5), plus controls 300.
* PC 2: ThreshAdapt 660 (7, incl. 2 on DR nets), e-prop 120 (D-A re-run of P1).

Differences between archives that the pooled model ignores:
* e-prop η differs: P1 / P2 0.005; P3 input 0.077 / readout 0.0027.
* R-STDP η differs: P1 0.05, P3 0.005.
* P1 and SNN v2 nets differ in encoding, T, readout and credit path.

**Platform rule** (debug-log 2026-11-27): no PC-1 row is ever paired with a PC-2 row. Two places use
the other platform as a **unit-level covariate** only:
* the cross-platform regressor (§3, "xplat");
* the ceiling fractions for e-prop / R-STDP: numerator from PC 1, denominator from PC 2, with
  independent bootstraps.

P4 §3 showed the PC-2 re-runs reproduce the P3 aggregates within ±2.2 pts.

## 3. Model, and why the naive regression is wrong

**Regression to the mean (RTM).** Δ_u = P_u − F_u regressed on F_u shares F_u's 30-episode binomial noise
with a minus sign. So the slope is biased negative even if plasticity adds a constant. The size of the
bias is −(1 − reliability).

Here the reliability is tiny. With random maps per episode, units within a net differ in frozen success
almost only by noise:
* split-half reliability λ_half = −0.20 … +0.30 in the random-map cells;
* λ_half = 0.73–0.80 only on E1 (one fixed layout per unit).

`rtm_null_simulation.json` (true slope 0, frozen p ~ N(0.5, 0.05), 30 episodes, 120 units, 500 reps)
gives:

| estimator | mean slope ± SD |
|---|---|
| naive | **−0.77 ± 0.09** |
| split-half | **−0.00 ± 0.10** |
| Blomqvist correction | +0.40 ± 1.54 (unstable) |

**Estimators** (all within net: net fixed effect, or random intercept; `scripts/hr_headroom.py`):

| name | definition | role |
|---|---|---|
| naive | Δ(30 eps) ~ F(30 eps) | contrast only (biased) |
| **split** | Δ(even eps) ~ F(odd eps) and Δ(odd) ~ F(even), slopes averaged | **primary** |
| D25 mixed | the same split regression as `MixedLM` with a random intercept for net, both half assignments averaged | the literal D25 model per cell |
| Blomqvist | naive slope with the binomial error variance added back: b = (b_naive·Var F + s²_e)/(Var F − s²_e) | reported only where the estimated true variance is > 20 % of Var F (E1 cells); elsewhere undefined |
| xplat | Δ(30 eps, platform A) ~ F(30 eps, platform B) for the same unit (same maps, independent run on the other machine) | secondary: measures map-level difficulty, which split-half cannot see |

Why split-half is the primary estimator:
* Frozen episodes of a unit are different maps with no carried state, so the two halves' frozen noise
  is independent and the estimator is unbiased under the null.
* Its cost is attenuation toward 0 by the reliability of a 15-episode half. In random-map cells that
  reliability is ≈ 0. **There the within-cell regression is uninformative by design, not evidence of
  flatness.** E1 is the informative within-cell test.

Why the Oldham / Blomqvist corrections were not made primary:
* Oldham's method needs equal noise variances in P and F, which binomial noise violates.
* Blomqvist divides by the true between-unit variance, which is ≈ 0 here, so it blows up (see the
  simulation above).

**Pooled model per rule and platform** (D25's pooling). Both half assignments are fitted and averaged:
Δ^h ~ Fw + Fn + Fc + (1|net) + (1|condition), where
* Fw = unit − cell mean;
* Fn = cell (condition × net) mean − condition mean;
* Fc = condition mean, all computed from the *other* half.

Fc is the between-condition headroom slope, tested against the condition random effect, so its CI
reflects that there are only 5–8 conditions. Also reported:
* the literal D25 model Δ^h ~ F^other + (1|net);
* a transparent condition-level OLS (condition mean Δ on condition mean F, t-CI with n_cond − 2 df).

**CIs.** Seed-cluster bootstrap, 2,000 resamples. Units with the same evaluation seed share their 30 maps
(or the E1 layout) across nets, so the seed is the cluster. Pooled-model CIs are Wald CIs from
`statsmodels` 0.15 MixedLM (REML).

## 4. Results

### 4.1 Pooled D25 models (slope per unit of frozen success; 95 % CI)

| rule / platform | units / conditions / nets | naive (RTM-biased) | **D25 literal (split, 1\|net)** | within cell Fw | net-within-condition Fn | **between condition Fc** | condition-level OLS |
|---|---|---|---|---|---|---|---|
| e-prop, PC 1 | 690 / 8 / 6 | −0.120 [−0.159, −0.081] | **+0.001 [−0.050, +0.051]** | +0.069 [+0.003, +0.135] | +0.293 [−0.027, +0.614] | **−0.066 [−0.231, +0.099]** | −0.067 [−0.252, +0.119] |
| R-STDP, PC 1 | 600 / 6 / 6 | −0.268 [−0.329, −0.208] | **−0.032 [−0.101, +0.037]** | −0.051 [−0.130, +0.028] | +0.151 [−0.196, +0.497] | **−0.039 [−0.200, +0.122]** | −0.039 [−0.268, +0.190] |
| ThreshAdapt, PC 1 | 480 / 5 / 3 | −0.207 [−0.308, −0.106] | **−0.064 [−0.164, +0.037]** | −0.021 [−0.126, +0.083] | +0.816 [+0.309, +1.323] | **−0.219 [−1.347, +0.910]** | −0.219 [−1.777, +1.339] |
| ThreshAdapt, PC 2 (P4, incl. DR nets) | 660 / 7 / 6 | −0.244 [−0.321, −0.168] | **−0.102 [−0.181, −0.024]** | −0.079 [−0.162, +0.004] | +0.722 [+0.148, +1.296] | **−0.235 [−0.876, +0.406]** | −0.236 [−1.070, +0.598] |
| *e-prop, P1 nets only (expl.)* | 240 / 3 / 3 | −0.208 | −0.045 [−0.152, +0.063] | +0.058 | +0.115 | −0.041 [−0.716, +0.634] | (3 points) |
| *e-prop, SNN v2 only (expl.)* | 450 / 5 / 3 | −0.059 | +0.040 [−0.010, +0.091] | +0.073 [+0.009, +0.136] | +0.304 | −0.046 [−0.268, +0.176] | **−0.049 [−0.164, +0.066]** |
| *R-STDP, P1 nets only (expl.)* | 180 / 2 / 3 | −0.659 | −0.192 [−0.360, −0.025] | −0.191 | −0.278 | (2 conditions) | — |
| *R-STDP, SNN v2 only (expl.)* | 420 / 4 / 3 | −0.240 | −0.034 [−0.113, +0.044] | −0.023 | +0.316 | −0.148 [−0.523, +0.227] | −0.152 [−0.969, +0.664] |

Reading:
* Every naive slope is negative, and every RTM-corrected D25 slope is within ±0.10 of 0. The only
  corrected slope whose CI excludes 0 is ThreshAdapt PC 2 (−0.10), and even that would mean only 1 pt
  less gain per 10 pts of frozen success.
* The between-condition slopes are imprecise: 5–8 conditions, and ThreshAdapt's sign flips by shift
  (+19.9 on E1, −25.8 on steer_bias at similar frozen success, 28 % vs 47 %).
* For e-prop, the CI [−0.23, +0.10] contains both 0 and the −0.19 that the P1 → P2 contrast implies.
  The archives cannot decide between them on pooled data.
* Within SNN v2, the e-prop condition-level slope (−0.05 [−0.16, +0.07]) excludes −0.19. This is
  exploratory: 5 conditions, chosen post hoc.
* Fn (between nets within a condition, 3 nets) is *positive* for ThreshAdapt: the better net gains more.
  That is the opposite of headroom, from only 3 nets, and I do not interpret it further.
* R-STDP on the P1 nets (−0.19 [−0.36, −0.03]) is driven by a single cell, sensor bias (§4.2). With
  2 conditions it is not a pooled result.

### 4.2 Per cell (rule × condition)

Slopes within net. Holm is applied across the cells of one rule and platform, for the split slope. The
split CI and the D25 MixedLM CI agree in every cell. MixedLM converged in all 30 cells.

| rule | condition | platform | units | frozen % | Δ pts | naive | **split [95 % CI]** | Holm p | D25 MixedLM (split, 1\|net) | xplat [95 % CI] | λ_half | λ_x | Blomqvist |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e-prop | P1 dropout0.2 | PC-1 | 120 | 17.5 | +10.1 | −0.73 | **−0.07 [−0.28, +0.12]** | 1.00 | −0.10 [−0.36, +0.15] | −0.14 [−0.35, +0.11] | +0.08 | 0.53 | — |
| e-prop | P1 bias3 | PC-1 | 60 | 16.3 | −2.8 | −1.00 | **−0.20 [−0.52, +0.13]** | 0.97 | −0.22 [−0.61, +0.17] | — | +0.06 | — | — |
| e-prop | P1 none | PC-1 | 60 | 49.6 | +2.0 | −0.26 | **+0.30 [+0.08, +0.51]** | 0.05 | +0.32 [+0.02, +0.61] | — | −0.17 | — | — |
| e-prop | P2 dropout0.2 | PC-1 | 30 | 73.7 | −0.4 | −0.07 | **+0.07 [−0.05, +0.16]** | 0.97 | +0.07 [−0.10, +0.24] | — | −0.09 | — | — |
| e-prop | P3 e1 | PC-1 | 60 | 28.3 | +2.1 | −0.00 | **+0.11 [−0.01, +0.22]** | 0.37 | +0.12 [−0.04, +0.28] | +0.04 [−0.08, +0.14] | +0.73 | 0.92 | +0.19 |
| e-prop | P3 steer_bias | PC-1 | 120 | 47.0 | −0.1 | −0.11 | **+0.16 [+0.07, +0.26]** | 0.01 | +0.15 [−0.03, +0.34] | +0.10 [−0.03, +0.24] | −0.20 | 0.61 | — |
| e-prop | P3 cmd_latency | PC-1 | 120 | 49.4 | +0.6 | −0.18 | **−0.03 [−0.13, +0.06]** | 1.00 | −0.02 [−0.15, +0.11] | −0.03 [−0.15, +0.07] | +0.30 | 0.83 | — |
| e-prop | P3 lidar_yaw | PC-1 | 120 | 53.6 | +1.0 | −0.14 | **+0.03 [−0.06, +0.11]** | 1.00 | +0.03 [−0.10, +0.16] | +0.06 [−0.06, +0.16] | +0.15 | 0.69 | — |
| e-prop | P1 dropout0.2 (D-A re-run) | PC-2 | 120 | 17.5 | +10.2 | −0.57 | **−0.03 [−0.21, +0.19]** | 0.76 | −0.05 [−0.28, +0.18] | −0.15 [−0.35, +0.10] | +0.16 | 0.56 | — |
| R-STDP | P1 dropout0.2 | PC-1 | 120 | 17.5 | +0.5 | −0.65 | **−0.14 [−0.30, +0.03]** | 0.31 | −0.14 [−0.33, +0.04] | −0.19 [−0.38, −0.01] | +0.08 | 0.53 | — |
| R-STDP | P1 bias3 | PC-1 | 60 | 16.3 | −0.2 | −0.90 | **−0.37 [−0.64, −0.11]** | 0.03 | −0.37 [−0.68, −0.05] | — | +0.06 | — | — |
| R-STDP | P3 e1 | PC-1 | 60 | 28.3 | +3.8 | −0.20 | **−0.07 [−0.31, +0.17]** | 0.78 | −0.06 [−0.29, +0.17] | −0.18 [−0.39, +0.01] | +0.73 | 0.92 | −0.05 |
| R-STDP | P3 steer_bias | PC-1 | 120 | 47.0 | −4.3 | −0.30 | **+0.19 [+0.02, +0.34]** | 0.10 | +0.20 [+0.04, +0.37] | +0.05 [−0.16, +0.27] | −0.20 | 0.61 | — |
| R-STDP | P3 cmd_latency | PC-1 | 120 | 49.4 | +0.2 | −0.52 | **−0.14 [−0.29, +0.01]** | 0.28 | −0.13 [−0.30, +0.04] | −0.36 [−0.55, −0.21] | +0.30 | 0.83 | — |
| R-STDP | P3 lidar_yaw | PC-1 | 120 | 53.6 | +1.5 | −0.41 | **−0.07 [−0.23, +0.09]** | 0.78 | −0.07 [−0.24, +0.10] | −0.06 [−0.22, +0.10] | +0.15 | 0.69 | — |
| ThreshAdapt | P3 e1 | PC-1 | 60 | 28.3 | +19.9 | −0.22 | **−0.08 [−0.39, +0.19]** | 1.00 | −0.04 [−0.46, +0.37] | −0.19 [−0.59, +0.21] | +0.73 | 0.92 | −0.07 |
| ThreshAdapt | P3 steer_bias | PC-1 | 120 | 47.0 | −25.8 | −0.63 | **+0.16 [−0.03, +0.34]** | 0.34 | +0.18 [+0.01, +0.35] | −0.30 [−0.50, −0.12] | −0.20 | 0.61 | — |
| ThreshAdapt | P3 cmd_latency | PC-1 | 120 | 49.4 | +3.5 | −0.50 | **−0.18 [−0.30, −0.06]** | 0.01 | −0.18 [−0.34, −0.01] | −0.34 [−0.51, −0.19] | +0.30 | 0.83 | — |
| ThreshAdapt | P3 lidar_yaw | PC-1 | 120 | 53.6 | +0.4 | −0.31 | **+0.01 [−0.14, +0.14]** | 1.00 | +0.00 [−0.17, +0.17] | +0.06 [−0.10, +0.20] | +0.15 | 0.69 | — |
| ThreshAdapt | P3 none | PC-1 | 60 | 80.4 | +1.5 | −0.39 | **+0.05 [−0.19, +0.25]** | 1.00 | +0.04 [−0.19, +0.27] | −0.12 [−0.45, +0.16] | −0.18 | 0.84 | — |
| ThreshAdapt | P4 e1 | PC-2 | 60 | 27.4 | +18.6 | −0.22 | **−0.11 [−0.46, +0.27]** | 1.00 | −0.08 [−0.51, +0.35] | −0.10 [−0.44, +0.24] | +0.80 | 0.94 | −0.08 |
| ThreshAdapt | P4 steer_bias | PC-2 | 120 | 46.4 | −25.1 | −0.64 | **+0.06 [−0.14, +0.23]** | 1.00 | +0.07 [−0.10, +0.24] | −0.39 [−0.62, −0.12] | −0.01 | 0.82 | — |
| ThreshAdapt | P4 cmd_latency | PC-2 | 120 | 49.7 | +3.6 | −0.40 | **−0.06 [−0.21, +0.08]** | 1.00 | −0.05 [−0.22, +0.11] | −0.13 [−0.28, −0.02] | +0.26 | 0.78 | — |
| ThreshAdapt | P4 lidar_yaw | PC-2 | 120 | 53.9 | −0.4 | −0.32 | **−0.03 [−0.15, +0.09]** | 1.00 | −0.03 [−0.17, +0.11] | −0.10 [−0.26, +0.06] | +0.24 | 0.84 | (unstable) |
| ThreshAdapt | P4 none | PC-2 | 60 | 81.7 | −0.3 | −0.40 | **−0.06 [−0.18, +0.10]** | 1.00 | −0.06 [−0.26, +0.14] | −0.14 [−0.36, +0.07] | −0.17 | 0.75 | — |
| ThreshAdapt (expl.) | P4 e1, DR nets | PC-2 | 60 | 35.8 | +5.3 | −0.35 | **−0.23 [−0.51, +0.01]** | 0.60 | −0.23 [−0.47, +0.00] | — | +0.78 | — | −0.29 |
| ThreshAdapt (expl.) | P4 cmd_latency, DR nets | PC-2 | 120 | 51.2 | +1.8 | −0.32 | **+0.06 [−0.08, +0.22]** | 1.00 | +0.06 [−0.12, +0.24] | — | +0.11 | — | — |
| ctrl: e-prop shufTD | P1 dropout0.2 | PC-1 | 120 | 17.5 | +0.2 | −0.54 | +0.06 [−0.07, +0.19] | — | +0.03 [−0.16, +0.23] | −0.10 [−0.27, +0.05] | +0.08 | 0.53 | — |
| ctrl: ThreshAdapt shufneuron | P3 e1 | PC-1 | 60 | 28.3 | +2.9 | −0.07 | +0.02 [−0.12, +0.17] | — | +0.03 [−0.16, +0.22] | +0.01 [−0.13, +0.15] | +0.73 | 0.92 | +0.11 |
| ctrl: ThreshAdapt shufneuron | P3 cmd_latency | PC-1 | 120 | 49.4 | +0.9 | −0.39 | −0.11 [−0.23, +0.01] | — | −0.10 [−0.25, +0.04] | −0.20 [−0.33, −0.08] | +0.30 | 0.83 | — |

![cell slopes](fig_hr_cell_slopes.png)

*Per-cell slopes: naive (grey, RTM-biased), split-half (blue, primary), cross-platform frozen replicate (red).
Dotted: −0.19, the slope the P1 → P2 dropout contrast would imply.*

Reading:
1. **E1 is the one place with real between-unit variation in frozen success** (λ_half 0.73–0.80;
   layouts range from 0 % to 100 % frozen success). There the split slopes are flat:
   * e-prop +0.11 [−0.01, +0.22];
   * R-STDP −0.07 [−0.31, +0.17];
   * ThreshAdapt −0.08 [−0.39, +0.19] (PC 1) and −0.11 [−0.46, +0.27] (PC 2).

   e-prop's CI excludes −0.19. R-STDP's and ThreshAdapt's CIs are too wide to exclude it.
   ThreshAdapt's E1 gain is concentrated on the U cul-de-sacs (P3 §3), not on the layouts where frozen
   is worst.
2. **The nominally significant split slopes come with a negative sample λ_half.** These are e-prop P1
   none (+0.30), and e-prop / R-STDP / ThreshAdapt on steer_bias (+0.16 / +0.19 / +0.16).
   * The estimator contains the chance term −cov(F_odd, F_even)/Var F_odd, which is zero on average but
     ≈ +0.2 in these draws.
   * The three steer_bias cells share one frozen arm, so they are one chance event, not three findings.
   * Holm within a rule does not account for this sharing.
   * The ones that survive Holm have mixed signs (+0.30, +0.16, −0.37, −0.18). They do not form a
     headroom pattern.
3. **The xplat (map-level) slopes are negative for R-STDP and ThreshAdapt on latency and steer_bias.**
   I do not read this as headroom-limited learning, for two reasons:
   * The ThreshAdapt **shufneuron control** (same-size threshold shifts on the wrong neurons, no mean
     gain) shows the same sign on latency, −0.20 [−0.33, −0.08], against −0.34 for the full rule.
   * Any policy change that de-correlates per-map success from the frozen net gives a negative xplat
     slope with zero mean gain. Under steer_bias, a harmful rule can only lose on maps that frozen
     solves, so a negative slope is mechanical there.

   e-prop's xplat slopes are flat in all 5 cells where they exist, including P1 dropout, where e-prop
   gains +10.

### 4.3 Reachability: ceiling − Frozen vs plastic − Frozen (R7 request; `ceiling_fraction.csv`)

![ceiling](fig_hr_ceiling.png)

*Left: % of P4's offline-retrain headroom captured by each arm (ratio of mean Δs, 95 % seed-cluster
bootstrap). Right (exploratory): slope of unit Δ on unit offline headroom.*

| shift | ceiling − Frozen (PC 2, paired) | ThreshAdapt (PC 2, paired) | DR-frozen (PC 2, paired) | e-prop (PC-1 Δ / PC-2 gap) | R-STDP (PC-1 Δ / PC-2 gap) |
|---|---|---|---|---|---|
| E1 (60 units) | **+50.4 [+36.7, +62.9]** | +18.6 → **37 % [19, 55]** | +8.3 → 17 % [−3, 37] | +2.1 → **4 % [0, 9]** | +3.8 → 8 % [−2, 17] |
| cmd_latency (120) | **+7.2 [+5.7, +8.8]** | +3.6 → **50 % [28, 67]** | +1.4 → 20 % [−1, 38] | +0.6 → 9 % [−10, 29] | +0.2 → 3 % [−23, 29] |
| lidar_yaw (120) | **+13.6 [+11.4, +15.9]** | −0.4 → −3 % [−15, 7] | −0.6 → −4 % [−15, 5] | +1.0 → 7 % [−3, 18] | +1.5 → 11 % [−3, 26] |
| steer_bias (120) | **+23.5 [+20.8, +26.1]** | −25.1 → **−107 % [−127, −90]** | +0.4 → 2 % [−5, 8] | −0.1 → −0 % [−5, 4] | −4.3 → −18 % [−27, −11] |

* ThreshAdapt on PC 1 (P3) gives the same fractions: 39 / 49 / 3 / −110 %.
* The P4 README's ratios (37 / 50 / −3 / −107 %) are reproduced. The CIs here are wider because
  seed-cluster resampling is used instead of unit resampling.

**Per unit (exploratory, `offline_headroom_regression.csv`):** does a unit's offline headroom
H_u = ceiling_u − Frozen_u predict its Δ_u?
* For e-prop / R-STDP / ThreshAdapt (PC 1), Δ is regressed on H from PC 2. Noise is independent, but
  both sides share map difficulty.
* For ThreshAdapt on PC 2, H and Δ come from split halves.

| shift | e-prop | R-STDP | ThreshAdapt (PC-1 Δ ~ PC-2 H) | ThreshAdapt (PC 2, split) |
|---|---|---|---|---|
| E1 | −0.01 [−0.07, +0.04] | +0.05 [−0.02, +0.15] | +0.29 [+0.07, +0.53] | +0.23 [+0.04, +0.43] |
| cmd_latency | +0.12 [−0.02, +0.25] | +0.31 [+0.14, +0.49] | +0.29 [+0.13, +0.44] | +0.14 [−0.02, +0.30] |
| lidar_yaw | −0.05 [−0.17, +0.07] | +0.09 [−0.04, +0.23] | −0.04 [−0.21, +0.15] | +0.07 [−0.04, +0.18] |
| steer_bias | −0.13 [−0.23, −0.01] | +0.00 [−0.16, +0.18] | +0.18 [+0.04, +0.35] | +0.02 [−0.12, +0.15] |

Caveat: in the cross-platform version, the de-correlation effect from §4.2 point 3 also pushes the slope
positive. Only the E1 split result (+0.23, layout-level, no shared maps between halves) is free of it.
Even so, it is consistent with the reading that **ThreshAdapt reaches part of the headroom where it
exists (wall traps, latency) and e-prop does not** (E1: e-prop's gain is unrelated to how much room the
layout leaves).

### 4.4 Trainability (descriptive; `trainability/`)

The setup:
* 3 nets per family × 20 clean episodes (shift none);
* the same env seeds 8,880,000–8,880,019 for both families (disjoint from every P1–P4 range);
* each net drives its own closed loop with its frozen evaluation controller;
* PC 2, MuJoCo 3.17.0.

Per tick and hidden neuron, the script records z and v = u − θ (ALIFCell.step ops). From these,
ψ = 1/(25|v| + 1)², the snnTorch fast-sigmoid both families were trained with (v_th = 1 in both).

Checks:
* The recording forward reproduces the evaluator's output bit-for-bit for the P1 nets, and the spikes
  for SNN v2 (0 mismatching decisions).
* The SNN v2 controller loop reproduces PC-2 P4 rows exactly (seed 8000, episodes 0–3, net 0).

Clean success on this set: P1 nets 39/60, SNN v2 49/60.

| measure (mean over 3 nets, range) | P1 nets, L1 | P1 nets, L2 | SNN v2, L1 | SNN v2, L2 |
|---|---|---|---|---|
| decisions × ticks | 35.5 k × 20 | | 16.6 k × 5 | |
| **never fire on the whole set** | 12.6 % (11.7–13.3) | 6.8 % (6.6–7.0) | 3.9 % (3.1–4.5) | **40.9 % (38.7–44.5)** |
| same, exposure-matched (rate < 1/27 k ticks) | 18.2 % | 9.2 % | 4.0 % | 41.8 % |
| silent within a decision (mean) | 75.4 % | 78.2 % | 71.5 % | 85.3 % (P2 measured 84–87 %) |
| rate per neuron-tick | 0.014 | 0.015 | 0.061 | 0.030 |
| **mean ψ per neuron-tick** | 0.0047 | 0.0025 | **0.0186** | **0.0080** |
| mean ψ summed over a decision | 0.093 | 0.051 | 0.093 | 0.040 |
| neuron-ticks with ψ > 0.1 (\|v\| < 0.087) | 0.9 % | 0.5 % | 4.0 % | 1.6 % |
| neurons with mean ψ < 10⁻³ | 30 % | 45 % | 6 % | 37 % |

![trainability](fig_hr_trainability.png)

Reading (descriptive; D25 sets no thresholds):
* **No sign of a globally saturated or far-from-threshold SNN v2.** Per tick its neurons sit closer to
  threshold than the P1 nets' (ψ about 4× higher). The per-decision ψ budget is the same.
* **But SNN v2 has a large dormant population in hidden layer 2:** 41 % of units never fire on clean
  data, against 7–9 % for the P1 nets. This is the "dormant neuron" form of plasticity loss (Sokar et
  al. 2023, Lyle 2024 in R6). For P2 / P3's plastic layers it matters directly:
  * a never-firing L2 unit has readout eligibility z̄ = 0, so about 40 % of the 512 × 4 readout
    synapses cannot change under e-prop on clean-like input;
  * the input-layer learning signal passes through ψ₂ of L2 (P2 §3.1). Dormant units have mean
    ψ ≈ 4 × 10⁻⁴, so that path is largely shut.
* This adds a measured mechanism to P2's finding that SNN v2's input-layer e-prop updates are 3,700×
  smaller than on the P1 nets. Part of that is the credit path (softmax error, ψ₂ in the feedback, which
  the P1 vote credit did not have). Part is that SNN v2's L2 is 40 % dormant.
* Neither part is "lack of headroom".
* Caveats: 3 nets per family; clean data only (P3's shifts may wake some units); the families also
  differ in T, encoding and readout, so this is not a controlled comparison.

## 5. Verdict against D25

1. **Per-unit headroom regression (D25 (b), first bullet): flat.** After the RTM correction, the pooled
   slope is +0.00 (e-prop), −0.03 (R-STDP) and −0.06 / −0.10 (ThreshAdapt, PC 1 / PC 2), all within
   ±0.18 at the CI edges. On E1, the only setting with substantial between-unit variation in frozen
   success, no rule's gain grows as frozen success falls. Every apparently strong negative relation in
   the raw data is the regression-to-the-mean artefact.
2. **Between-condition (the P1 → P2 story): not established.** The pooled e-prop CI includes both 0 and
   the P1 → P2 line. Within SNN v2 the line is excluded, though only exploratorily. P1 → P2 is one
   contrast that changes the network, the encoding, the credit path and η all at once. Within the P1
   nets, the high-headroom sensor-bias fault gives no gain. "Consistent with headroom" (D25 Outcome
   note) is therefore the most the P1 → P2 drop can support, and the pooled data do not strengthen it.
3. **Reachability (R7): supported.** The offline headroom on SNN v2 is large on all four phase-1
   shifts. e-prop and R-STDP capture 0–11 % of it (R-STDP −18 % on steer_bias). ThreshAdapt captures
   37 % (E1) and 50 % (latency), ≈ 0 on yaw, and −107 % on steer_bias.
4. **Following D25's fallback, the plasticity nulls are not explained by headroom.** The candidate
   explanations that remain:
   * credit assignment / learning-signal reachability, with P2's measured 3,700× smaller input-layer
     updates;
   * dormant-unit plasticity loss, with 41 % of L2 silent (§4.4).

## 6. Caveats

1. **Post hoc** relative to P1–P3 (see §1). The estimators, the three-level model and the −0.19
   benchmark were chosen on 3 Dec with every result known. There is no pre-registered slope bound or
   TOST margin for a slope.
2. **Low power within cells.** In random-map cells, units differ in frozen success almost only by
   noise (λ_half ≈ 0). The within-cell split slope there is attenuated to ≈ 0 by construction. Only E1
   (and, at the map level, xplat) can show a within-cell headroom effect.
3. **Between-condition inference rests on 5–8 conditions and 3 + 3 nets.** It is confounded by net
   family, by η (P1 vs P3 values differ), and by the fact that shifts differ in kind, not just in
   difficulty.
4. **Shared frozen arms.** Rules in the same condition share one frozen arm, so their slopes are
   correlated (steer_bias). The split estimator has the chance term described in §4.2.
5. **Cross-platform use.** xplat and the e-prop / R-STDP ceiling fractions combine PC 1 and PC 2 at the
   unit or aggregate level, never row-paired. They rely on P4's replication (aggregates within ±2.2
   pts, unit-mean correlations 0.57–0.93; here λ_x = 0.53–0.94).
6. **The ceiling is a retrained net** (DAgger with a shift-aware teacher), not a bound on what any
   online rule could reach. "Headroom" here means offline headroom.
7. **The P4 DR-net ThreshAdapt cells are exploratory**, as in P4.
8. **Trainability is descriptive**: 3 nets, clean data, and families that differ in T, encoding and
   readout.

## 7. Is R7's "e-prop with ceiling labels" diagnostic needed?

**Not for this verdict.** The D25 question (headroom or not) is answered without it. P4 already shows the
headroom is reachable by *offline* gradient training of the same architecture, and the regression shows
the on-line rules do not track it.

The diagnostic would answer a different question: is the bottleneck the on-line *signal* (TD error on a
4-way softmax) or the *rule* (local rank-1 e-prop at batch size 1, with 40 % of L2 dormant)? That is only
needed if the thesis wants to claim *which* of the two explanations holds. The suggestion is to keep it
optional and exploratory, and to run it, if at all, after deciding whether the dormant-unit finding (§4.4)
is to be followed up. A run on clean-label input with the readout eligibility masked by dormancy would
separate the two cheaply. It was **not run here**, as instructed.

## 8. Reproduce

```bash
cd thesis
.venv/bin/python scripts/hr_headroom.py         # ~10 min on 1 core -> units.csv, cell_slopes.csv, pooled_models.json,
                                                #   ceiling_fraction.csv, offline_headroom_regression.csv,
                                                #   condition_means.csv, provenance_counts.csv, rtm_null_simulation.json
.venv/bin/python scripts/hr_trainability.py --eps 20 --family p1 &   # ~5 min
.venv/bin/python scripts/hr_trainability.py --eps 20 --family v2     # ~1 min  -> trainability/trainability_{p1,v2}.json
.venv/bin/python scripts/hr_figures.py          # fig_hr_headroom.png, fig_hr_cell_slopes.png, fig_hr_ceiling.png, fig_hr_trainability.png
```

Bootstrap seed 20261203 (analysis) and 7 (figure CIs). The trainability episodes are deterministic on PC 2
(MuJoCo 3.17.0).

## 9. Files

| file | content |
|---|---|
| `units.csv` | one row per (rule, condition, net, seed): F, P, even / odd halves, Δ, cross-platform F |
| `provenance_counts.csv` | units per archive × condition × rule |
| `cell_slopes.csv` | per-cell naive / split / Blomqvist / xplat slopes, CIs, λ, MixedLM, Holm |
| `pooled_models.json` | pooled per-rule models (levels, D25 literal, condition OLS, naive) |
| `ceiling_fraction.csv`, `offline_headroom_regression.csv` | R7 reachability tables |
| `condition_means.csv`, `rtm_null_simulation.json` | condition means; RTM null simulation |
| `trainability/trainability_{p1,v2}.json`, `trainability/run_{p1,v2}.log` | per-net / per-layer measures, ψ histograms, per-neuron rates and ψ |
| `fig_hr_*.png` | figures above |
| `hr_headroom.log` | console output of the analysis run |
| code | `scripts/hr_headroom.py`, `scripts/hr_trainability.py`, `scripts/hr_figures.py` (new files only) |
