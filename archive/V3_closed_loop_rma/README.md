# V3: closed-loop predictive-coding RMA on LiDAR mount yaw (+ residual safety trigger)

_2026-12-12 19:20 → 2026-12-13 01:40 EET · ideas I6 + I4 · PC 1 (Windows 11, MuJoCo 3.10.0, torch 2.13.0+cpu, numpy
2.4.6; the D42 / X3 platform) · 14 workers (13 in stage 4) · nothing committed · plan: `PLAN.md`_

![forest](figures/fig_forest.png)

## TL;DR

* **Question.** D42's ReS-RMA-v2 and X3's heuristic both estimate LiDAR mount yaw **open loop** from the raw scan
  (5 warp hypotheses at ±30°; estimate clipped at 39–54°). V3 closes the loop: the reafference error is measured on
  the **already-corrected** scan pair and integrated, ψ̂ ← clip((1−λ)ψ̂ + k_i·ψ_res, ±ψ_max), with no clip on the
  applied correction. Steer and latency stay exactly as in the open-loop parent.
* **Arms.**
  * **CL-Heur**: X3 Heuristic-Paths plus a closed-loop yaw. ψ_res is the X3 parabolic vertex on post-correction
    contrasts.
  * **CL-SNN**: D42 ReS-RMA-v2 plus a closed-loop yaw. ψ_res comes from a **second frozen copy** of the D42 spiking
    adapter fed post-correction reafference. No retraining.
* **H1 (closing the loop, heuristic): supported.** CL-Heur − OL-Heur on the 6 out-of-range yaw conditions (oor6):
  **+4.8 pts [+2.1, +7.1]**, Holm p = 1e-4. Positive on all 3 nets (+5.6 / +3.1 / +5.6).
* **H2 (closing the loop, spiking): supported, large.** CL-SNN − OL-SNN on oor6: **+19.2 pts [+16.3, +22.1]**, Holm
  p = 1e-4, per net +20.0 / +19.6 / +17.9.
  * yaw ±60 / +75: +25 to +37 pts.
  * The integrator removes the 36–39° saturation of the trained estimator. The loop makes up 57 % [49, 67] of the
    OL-SNN → Oracle-Paths gap, and 23 % [11, 34] for the heuristic.
* **H3 (spiking vs heuristic, closed loop): equivalent within ±5.** CL-SNN − CL-Heur on oor6 is +1.3 [−2.0, +4.6],
  with a 90 % CI of [−1.5, +4.0]. **Equivalence is not superiority:** the spiking estimator adds nothing detectable
  over a hand-crafted residual read-out.
* **H4 (no harm): NOT met.**
  * D42 mean-13, CL − OL non-inferiority at −3 pts:
    * CL-Heur −2.9 [−4.6, −1.3] (90 % lower bound −4.3);
    * CL-SNN −2.0 [−3.6, −0.5] (90 % lower bound −3.3).
    * **Both fail**, narrowly for CL-SNN. Both point estimates are negative, with 95 % CIs that exclude 0.
  * `none`, TOST ±5 vs Frozen:
    * CL-Heur −2.9 [−7.5, +2.1]: not shown equivalent;
    * CL-SNN **−5.0 [−9.6, −0.8]**: not equivalent; the nominal cost looks real.
  * **Mechanism**, seen in the traces and diagnostics: the integrator accumulates spurious residuals with no shift
    present. These come from the start-of-episode EMA transient and from steer bias misread as yaw.
    * On `none`, Pathway A is active on 23 % (CL-Heur) and 57 % (CL-SNN) of decisions, vs 1.5 % for OL-Heur.
    * |final applied yaw| > 10° in 13 % / 22 % of nominal episodes.
* **Exploratory.**
  * The loop **overshoots**. CL-SNN reaches its 90° clip in 23 % of out-of-range episodes and oscillates on
    yaw_flip_45 (traces).
  * Time to compensate (|φ − true| < 5°) has a median of 1.2–1.4 s for CL-Heur and 1.6–2.2 s for CL-SNN.
  * The post-correction spiking adapter fires **35 % less** than the open-loop adapter on steady yaw (0.13 vs 0.20
    spikes/neuron/step). That is still above its nominal 0.10, and the integrator is active on ~83 % of decisions.
  * So property (b), "the adapter goes quiet once compensated", **holds only weakly**.
* **H5 (safety trigger, stage 4; separate addendum written before any stage-4 episode): mixed.**
  * **H5a: NOT supported.** AUROC: CL-Heur 0.77 [0.75, 0.78], CL-SNN 0.69 [0.67, 0.71], against a target CI lower
    bound ≥ 0.85.
    * The post-correction statistic beats the raw-error control: +0.04 [+0.04, +0.05] for CL-Heur, +0.02 for
      CL-SNN.
    * Using the raw error, false alarms rise from 2 % to 35 % of in-manifold episodes.
    * Blackout (92–94 %) and steer ±1.5 (82–84 %) are detected. lidar_stale is never detected (0 %).
  * **H5b: supported, small.** Safe mode cuts OOM collisions by −5.1 [−7.3, −2.8] (CL-Heur) and −9.5 [−12.9, −6.4]
    (CL-SNN) pts. A stopped robot is still hit by moving obstacles.
  * **H5c: supported.** Cost on the D42 suite is −0.5 / −0.2 pts, non-inferior at −3.
  * **Surprise:** CL-Heur (ψ_max 180°) *compensates* the flipped sensor (yaw_180). The final applied yaw reaches
    |φ| > 150° in 70 % of episodes, and success is 59 % vs Frozen 38 %. But the pre-registered saturation flag then
    calls this "cannot fix" and stops the robot: success 59 → 10 %, collisions 41 → 65 %. The trigger definition is
    wrong for faults the loop *can* fix at its limit.
* **Verdict.**
  * Closing the loop is the right fix for out-of-range yaw. It is big for the spiking estimator, whose open-loop
    output saturates, and moderate for the heuristic, which already extrapolates to 45°.
  * The spiking-vs-heuristic question comes out equivalent again (as in X3).
  * The cost is a small but real loss off-target and on nominal runs (H4 fails). The plain integrator needs a
    forgetting / gating mechanism before it is safe to leave on.
  * The safety trigger is useful for blackout and steer beyond authority. It is not a general out-of-manifold
    detector.

## 1. Design (frozen in `preregistration.json` before screening)

| arm | yaw estimate | steer / latency / z | rows |
|---|---|---|---|
| Frozen | – | – | D42 (bit-checked) on the D42 suite; new on oor6 / dose |
| OL-SNN = ReS-RMA-v2 | D42 spiking adapter, raw scan, clip 54° | D42 | D42 (bit-checked); new on oor6 / dose |
| OL-Heur = Heuristic-Paths | X3 vertex, raw scan (±45°) | X3 heuristic, z = 0 | X3 (bit-checked); new on oor6 / dose |
| **CL-Heur** | integrated post-correction vertex | = Heuristic-Paths | V3 |
| **CL-SNN** | integrated output of a 2nd frozen adapter copy on post-correction features | = ReS-RMA-v2 (1st adapter) | V3 |
| Oracle-Paths | true yaw (e_clip 3.0, so 60° and 75° are not clipped) | true | X3 (bit-checked, identical to e_clip 1.8 on the D42 suite); new on oor6 / dose |

* **Closed loop** (`src/nmc/controllers/rtma_closed_loop.py`, subclasses only; `act()` is the D42 code except the
  Pathway A angle). At decision t:
  * the applied correction is φ_t = ψ̂_t if |ψ̂_t| ≥ 2°, else 0 (D42's Pathway A deadzone, **no e_clip**);
  * the previous and current **raw** scans are both un-rotated by φ_t, so the warp sees only the residual even when
    ψ̂ just changed;
  * the D42 contrast EMA, with identical arithmetic, is computed on that pair, and ψ_res is read from it;
  * the update is r = ψ_res if |ψ_res| ≥ deadband, else 0; then ψ̂ ← clip((1−λ)ψ̂ + k_i r, ±ψ_max).
* **Conditions.**
  * **oor6** (primary): yaw +60, −60, +75, −45 (D42 spec); yaw_ramp (0 → +60° from 3 s to 60 s); yaw_flip_45
    (+45° → −45° at 12 s).
  * The 14-condition **D42 suite** (H4).
  * **Dose point** yaw +15 (exploratory).
  * Onset 3 s. Seeds 63000–63019 × 3 nets × 4 episodes: 60 paired units per cell.
* **Statistics** (`scripts/v3_analysis.py`, hashed): the same as X3.
  * Hierarchical bootstrap (nets, then seeds; 10,000 reps).
  * Two-sided sign-flip permutation p.
  * Holm within each family. H1/H2 are Family H (Holm 2).
  * TOST ±5 for H3 and H4b; non-inferiority at −3 (90 % CI lower bound) for H4a.
* **Probe (exploratory, before the prereg; seeds 65900–65901).** Fixed `lag_comp = False`
  (`design/probe_summary.txt`).
  * A Smith-predictor compensation of the EMA lag was tried. It reduced spurious steer-induced corrections but
    under-compensated the true yaw.
  * The plain integrator is what PLAN.md specifies, so it was kept.
* **Screening** (seeds 65000–65009, 11 conditions, 26 arms, 34,320 episodes). Rule (`scripts/v3_choose.py`): score =
  mean success over the 10 yaw conditions − 2 × max(0, parent `none` − config `none`). Result, `choice.json`
  sha `307815f5…`:
  * **CL-Heur c7**: k_i 0.2, deadband 2°, ψ_max 180°, leak 0. Score 61.3; next best 57.1.
  * **CL-SNN c0**: k_i 0.1, deadband 0.5°, ψ_max 90°, leak 0. Score 69.8. c2 scored 70.3, but the tie rule (within
    0.5 → lowest index) picks c0.
  * k_i = 0.4 is clearly worse for CL-SNN: score 7–35, with oscillation and −7 to −18 pts on `none`.
  * Every CL-Heur config lost 5–12 pts on `none` relative to its parent **already in screening**. This was an
    early, correct warning for H4.

## 2. Stage-0 verification

* **Unit tests** (`tests/test_rtma_closed_loop.py`, **7/7 pass**, `logs/tests.log`):
  * ψ̂ = 0: post-correction contrasts are **bit-identical** to D42's raw-scan contrasts, at every step on a real
    episode.
  * ψ̂ = true yaw for a whole-bin rotation (±45°, 33.75°): post-correction contrasts are **exactly** the nominal
    raw contrasts (null residual). The raw read-out shows the yaw, and the post read-out is < 5° on average.
  * MuJoCo yaw +60° with ψ̂ held at 60°: post residual ≈ 0, while the raw read-out sits at its 45° clip.
  * closed_loop = False with k_i = 0: actions, logits and e_hat are **bit-identical** to X3 Heuristic-Paths and to
    D42 ReS-RMA-v2. The CL-SNN post adapter equals the open-loop adapter when ψ̂ = 0.
  * The integrator arithmetic (deadband, leak, anti-windup clip, one-decision application lag) is correct.
* **Bit-check** (`bitcheck/bitcheck_result.txt`): 3 units × 14 conditions × 4 episodes per arm. **168/168 rows
  identical on every column** for:
  * Frozen and ReS-RMA-v2 vs D42;
  * Heuristic-Paths and Oracle-Paths (e_clip 3.0) vs X3, including X3's diagnostic columns;
  * CL-Heur-OL vs Heuristic-Paths and CL-SNN-OL vs ReS-RMA-v2 (closed_loop = False, k_i = 0).
  * **ALL OK.** The D42 and X3 rows were then reused, as in X3. This is a 7 % subsample, not a full re-run.
* **Stage-4 extra check:** the monitor arms reproduce the stage-2 CL rows on **2400/2400** shared episodes. The
  monitor is read-only.

## 3. Results (success %, 240 episodes per cell; `results/results.md`)

| condition | Frozen | OL-SNN | OL-Heur | **CL-Heur** | **CL-SNN** | Oracle-Paths |
|---|---:|---:|---:|---:|---:|---:|
| yaw_p60 | 16.2 | 30.8 | 53.8 | 59.6 | 55.8 | 77.1 |
| yaw_m60 | 18.3 | 32.9 | 51.2 | 60.8 | 60.8 | 76.2 |
| yaw_p75 | 11.7 | 21.7 | 31.2 | 53.3 | 58.8 | 76.2 |
| yaw_m45 | 25.8 | 48.8 | 64.2 | 61.2 | 62.5 | 78.8 |
| yaw_ramp | 75.0 | 76.7 | 77.1 | 73.3 | 76.2 | 74.2 |
| yaw_flip_45 | 25.8 | 47.5 | 59.6 | 57.5 | 59.2 | 78.8 |
| **oor6 mean** | **28.8** | **43.1** | **56.2** | **61.0** | **62.2** | **76.9** |
| none | 78.8 | 81.2 | 76.2 | 75.8 | 73.8 | 78.8 |
| **D42 mean-13** | 40.9 | 56.4 | 55.8 | 52.9 | 54.4 | 59.8 |
| yaw_p15 (dose) | 67.9 | 75.0 | 69.6 | 68.8 | 70.8 | 77.1 |

The full D42 suite and the diagnostics are in `results/results.md`.

* **yaw_ramp is a weak condition.** Most episodes end before the yaw gets large: Frozen scores 75 %, and every arm
  is within ±4.

### 3a. Hypotheses

| | contrast | Δ (pts) | 95 % CI | 90 % CI | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| H1 | CL-Heur − OL-Heur, oor6 | **+4.8** | [+2.1, +7.1] | [+2.6, +6.8] | 1e-4 | **supported** (MDE80 3.1) |
| H2 | CL-SNN − OL-SNN, oor6 | **+19.2** | [+16.3, +22.1] | [+16.7, +21.6] | 1e-4 | **supported** (MDE80 4.0) |
| H3 | CL-SNN − CL-Heur, oor6 | +1.3 | [−2.0, +4.6] | [−1.5, +4.0] | 0.39 (unadj.) | **equivalent ±5** (no difference) |
| H4a | CL-Heur − OL-Heur, mean-13 | −2.9 | [−4.6, −1.3] | [−4.3, −1.6] | – | **not non-inferior (−3)** |
| H4a | CL-SNN − OL-SNN, mean-13 | −2.0 | [−3.6, −0.5] | [−3.3, −0.7] | – | **not non-inferior (−3)** |
| H4b | CL-Heur − Frozen, none | −2.9 | [−7.5, +2.1] | [−6.7, +1.2] | – | not shown equivalent |
| H4b | CL-SNN − Frozen, none | −5.0 | [−9.6, −0.8] | [−8.8, −1.2] | 0.035 (unadj.) | not equivalent (likely harm) |

**Per condition** (secondary, Holm 20 per arm; forest plot above).

* **CL-SNN − OL-SNN** improves on yaw_p60 +25.0, yaw_m60 +27.9, yaw_p75 +37.1, yaw_m45 +13.8, yaw_flip_45 +11.7 and
  lidar_yaw_45 +13.3. It **harms `none`**: −7.5 [−12.1, −3.3], Holm p 0.024. The other conditions are n.s., with
  negative point estimates on 11/14 D42 conditions; lidar_yaw_neg is −9.2.
* **CL-Heur − OL-Heur** improves on yaw_p75 (+22.1). It **harms triple_shift** (−7.9, Holm p 0.01). The steer /
  compound conditions are n.s. but negative (−5 to −7).
* **Mechanism for the D42-suite loss.** Under steer bias, the curved ego-motion is partly misread as a yaw residual.
  The integrator, which has no leak, keeps the wrong correction:
  * mean |φ − 0| ≈ 8.5° (CL-Heur) and 6° (CL-SNN) on steer_pos/neg;
  * the open-loop estimates fluctuate around 0 instead.

### 3b. Dose response (exploratory) and ψ̂(t) traces

![dose](figures/fig_dose_response.png)

* Inside the trained range (|yaw| ≤ 36°), all adaptive arms are within noise of each other. OL-SNN is best at −30°
  (71.7).
* Beyond it, OL-SNN collapses (+60°: 31 %; +75°: 22 %). OL-Heur holds until 60° and then drops at 75° (31 %).
* Both CL arms stay at 53–61 % up to ±75°, still 15–16 pts below Oracle-Paths: CL-Heur −15.9 [−20.1, −11.2],
  CL-SNN −14.7 [−19.1, −9.9]. Part of the remaining gap is the ~1.5–2 s convergence time after onset.

![traces](figures/fig_psi_traces.png)

The traces show the first unit (net 0, seed 63000, episodes 0–1). It was **not selected**, and the replays equal
the logged rows. They show the loop's failure modes plainly:

* **CL-SNN overshoots** on yaw_p60 (to the 90° clip) and yaw_flip_45 (to ~77°, then it rings).
* **CL-Heur locks onto a wrong value before onset.** In episode 1 of every condition, a start-of-episode
  contrast-EMA transient (OL-Heur shows the same −30° blip) is integrated to −90°. It is held there because the
  post-correction read-out is then gated to 0 while the robot turns. It recovers only once the robot drives and the
  real yaw appears.
* Without leak, the integrator **keeps** such errors, while the open-loop estimate would have forgotten them. This
  is the likely main source of the H4 failure. A leak and/or a "moving-only" integration gate are the obvious next
  step. They were not tested (post hoc).

### 3c. Firing / gating (exploratory; `figures/fig_firing_gating.png`, `figures/fig_diagnostics.png`)

![firing](figures/fig_firing_gating.png)

* **Firing.** On steady yaw conditions, the CL-SNN **post-correction adapter** fires 0.12–0.13 spikes/neuron/step,
  vs 0.19–0.21 for the open-loop adapter on the same episodes (≈ −35 %). On `none` both fire ≈ 0.10. So the residual
  adapter partly quiets, but never down to the nominal level.
* **Integrator duty.** CL-SNN (deadband 0.5°) moves its integrator on 81–86 % of post-onset decisions, vs 5–9 % for
  CL-Heur (deadband 2° plus the vertex depth gate).
* **For I1 (gated adapters):** the heuristic residual is the one that actually goes quiet. The spiking residual
  needs a larger deadband or an explicit gate.
* **Oscillation index** (sign changes of the applied yaw per second): 0.02–0.06 for every arm. ψ̂ direction
  reversals per second are 0.03–0.07 (CL-Heur) and 0.45 (CL-SNN). The open-loop estimates jitter far more (OL-SNN
  4.4 /s); this compares ψ̂ increments with raw-estimate increments.

## 4. Stage 4: residual safety trigger (H5; `preregistration_stage4.json`, sha `9b67c561…`, 23:52:03)

The addendum was written after the main analysis and **before any stage-4 evaluation episode**. Thresholds were
fixed on screening seeds 65000–65004 (monitor arms, 20 in-manifold conditions, 1200 episodes per arm).

* **Statistic.** Z = max(y/th_y, f/th_f, s/th_s, 2·sat), where:
  * y = EMA|post-correction yaw residual|;
  * f = EMA of ego-motion warp failures;
  * s = EMA|b̂_w|;
  * sat = integrator at ψ_max.

  Each th is the 99th percentile of the per-episode maximum on the calibration episodes.
* **Trigger and safe mode.** The trigger fires when Z > 1 for 1 s. Safe mode then runs half speed for 2 s, then
  stops (`src/nmc/controllers/rtma_safety.py`).
* **Out-of-manifold faults (OOM5):** yaw 180°, LiDAR blackout, LiDAR 2 s stale, steer ±1.5 rad/s.

| | CL-Heur | CL-SNN | control |
|---|---|---|---|
| **H5a** AUROC (OOM5 vs 20 in-manifold) | 0.767 [0.752, 0.782] **not ≥ 0.85** | 0.690 [0.671, 0.708] **not ≥ 0.85** | OL-Heur residual 0.750 [0.737, 0.763] |
| raw-error control AUROC | 0.725; post − raw +0.042 [+0.036, +0.048] | 0.666; post − raw +0.024 [+0.018, +0.030] | |
| false alarms (in-manifold episodes) | 1.8 % (raw: 34.7 %) | 4.3 % (raw: 31.8 %; 51 % on yaw_p75) | 1.7 % |
| detection: blackout / steer ±1.5 / yaw 180 / stale | 92 % / 82–84 % / 57 % / **0 %** | 94 % / 82–84 % / 32 % / **0 %** | 93 % / 82 % / 0 % / 0 % |
| **H5b** collisions OOM5, Safe − CL (Holm 2) | **−5.1 [−7.3, −2.8]** (74.9 → 69.8 %) supported | **−9.5 [−12.9, −6.4]** (78.0 → 68.5 %) supported | |
| **H5c** success, D42 suite (14), Safe − CL | −0.5 [−0.9, −0.2], non-inferior | −0.2 [−0.4, 0.0], non-inferior | |

![safety](figures/fig_safety.png)

* **What the trigger is.** It is a good blackout / beyond-authority-steer detector, with low false alarms when the
  post-correction residual is used. The raw residual floods with false alarms, because every correctable yaw looks
  like a fault before correction. That part supports the "post-correction error" idea.
* **What it is not.** It does not see stale LiDAR at all, so the AUROC is capped at ~0.8.
* **Stopping does not prevent collisions with moving obstacles.** Collision rates stay at 66–79 % on the OOM faults
  even with safe mode.
* **yaw_180 is a design error in the pre-registered trigger.**
  * CL-Heur with ψ_max = 180° drives ψ̂ to ±180° and *fixes* the flipped sensor (59 % success vs Frozen 38 %, OL-Heur
    38 %).
  * The saturation flag then calls this fixed state "cannot fix" and stops the robot: success 59 → 10 %, collisions
    41 → 65 %.
  * Saturation at the physical wrap-around (180°) is not evidence of failure.

## 5. GIFs (replay-checked: `gifs/replay_check.json`, 36/36 replays equal their logged rows)

1. **`gifs/v3_yaw_p60_net0_seed63000_ep0.gif`** (417 KB) with `…_strip.png`: LiDAR yaw +60° from 3 s.
   * Panels: OL-SNN / CL-SNN / OL-Heur / CL-Heur, same seed. The episode is **SELECTED** by the pre-registered rule
     (the first episode whose 4 outcomes differ) and is not typical.
   * OL-SNN's estimate stalls at ~30°, and OL-Heur's at its 45° clip. Both hit a static obstacle at ~6 s.
   * **CL-SNN overshoots to its 90° clip and also crashes (5.5 s).**
   * CL-Heur steps up to ~54° and **reaches the goal (11.8 s)**.
   * One episode; the condition-level rates are in §3.

   ![gif](gifs/v3_yaw_p60_net0_seed63000_ep0.gif)
2. **`gifs/v3_dose_response_animated.gif`** (32 KB): the dose-response curve built up from 0° to 75°.

   ![dose gif](gifs/v3_dose_response_animated.gif)

## 6. Deviations from PLAN.md (and why)

1. **Screening grid halved.** The full 24-cell grid became k_i (3) × a 2^(3−1) half fraction of (deadband, ψ_max,
   leak) = 12 configurations per CL arm, for compute. The screen still took 106 min. This was pre-registered.
2. **lag_comp.** A Smith-predictor option was added to the module and probed on seeds 65900–65901 before the
   prereg. It was fixed **off**, so the evaluated loop is the plain integrator of the plan.
3. **Oracle-Paths uses e_clip 3.0** (X3 used 1.8) so that 60° and 75° are not clipped. It is identical on the D42
   suite, which was bit-checked.
4. **CL-SNN runs two copies of the frozen adapter.** One on raw features, for steer, latency and z, exactly as
   OL-SNN. One on post-correction features, for the yaw residual. This keeps "steer and latency as in the open-loop
   arm" exact.
5. **Dose point yaw_p15** was added on the eval seeds (D42 had it only on its dose seeds). It is exploratory.
6. **Stage 4 specifics** (statistic, thresholds, the OOM fault set incl. lidar_stale = 50 decisions, the safe mode,
   and AUROC using in-manifold seeds 63000–63009 only, to save compute) were fixed in the addendum. Rows already
   existed only for the main stages; the stage-4 thresholds were set on screening seeds.
7. **`fig_dose_response.png` was redrawn** by `scripts/v3_gifs.py` from `results/units.csv`, with the same numbers.
   The hashed analysis script's version shaded −36…36 on the positive-yaw panel, which stretched the axis. The
   analysis script was not edited.
8. **Not done** (Stage 5 bookkeeping, left for the parent session): the ROADMAP row, the DIARY_SHORT line, the
   debug-log entries and the IDEA_BUCKET status.

## 7. Caveats

* **Equivalence is not superiority.** H3 says that the spiking residual estimator is indistinguishable from a
  vertex read-out (±5). Per-condition tests are underpowered.
* **H1/H2 are about closing the loop.** The out-of-range yaw set is exactly where the open-loop estimators saturate
  by construction. The gain is real, but it was designed to appear there. The D42-suite cost (H4) is the price,
  and it **was not shown to be acceptable**.
* **The choice among configs is weak.** CL-SNN c0 and c2 were within 0.5; CL-Heur's `none` drop appears in every
  config.
* **Clustering.** The permutation p values treat units as exchangeable. With 3 nets, a net-level test cannot go
  below 0.25. The hierarchical CIs do include the net level, and H1/H2 are positive on 3/3 nets.
* **The GIF is selected.** The psi_hat traces and firing figure are single, unselected episodes (first unit). They
  illustrate failure modes, not rates.
* **Stage 4's in-manifold negatives** include the oor6 transients, which raises th_y to 20–27°. The OOM set mixes
  faults the loop can fix (yaw 180 for CL-Heur) with ones it cannot.
* **Line endings.** The prereg hashes are of the working-copy bytes on this PC (some new files are CRLF, some LF).
  All new hashed files are pinned `-text` in `.gitattributes`.

## 8. Files, hashes, timing

* **New code** (additive; `git diff HEAD -- src scripts tests` is empty for tracked files):
  * `src/nmc/controllers/rtma_closed_loop.py`, `src/nmc/controllers/rtma_safety.py`;
  * `scripts/v3_runner.py`, `v3_prereg.py`, `v3_choose.py`, `v3_analysis.py`, `v3_probe_summary.py`,
    `v3_gifs.py`, `v3_safety.py`;
  * `tests/test_rtma_closed_loop.py`.
* **Outputs:**
  * `preregistration.json` (d5be4320…, 19:39:25), `preregistration_stage4.json` (9b67c561…, 23:52:03),
    `choice.json` (307815f5…, 21:25);
  * `bitcheck/`, `design/` (probe), `results/` (screen, eval_{d42,oor,dose}, safety_{calib,mon,safe} CSVs,
    `units.csv`, `results.json/md`, `safety_results.json/md`, `*.sessions.jsonl`);
  * `figures/` (forest, dose_response, psi_traces, firing_gating, diagnostics, safety);
  * `gifs/`;
  * `logs/` (incl. `raw_sha256.txt`, both chain scripts).
* **Episodes:** bit-check 1,008; probe 480; screen 34,320; evaluation 16,800; stage-4 calibration 3,600; monitor
  10,800; safe 10,320.
* **Wall time:** screen 106 min, evaluation 53 min, stage 4 15 + 51 + 53 min, at ~1.2 units/s with 14 workers.
* **Runs:** every stage ran in one session without restarts (`*.sessions.jsonl`). Both pre-registrations re-verify
  unchanged after all runs.

```
cd C:/Users/hapos/Desktop/thesis; export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src
PY=C:/Users/hapos/miniconda3/envs/nmc/python.exe
$PY -m pytest tests/test_rtma_closed_loop.py -q
$PY scripts/v3_runner.py bitcheck --workers 14
$PY scripts/v3_runner.py probe --workers 14 && $PY scripts/v3_probe_summary.py
$PY scripts/v3_prereg.py                       # refuses if it exists
$PY scripts/v3_runner.py screen --workers 14 && $PY scripts/v3_choose.py
for b in d42 oor dose; do $PY scripts/v3_runner.py eval --block $b --workers 14; done
$PY scripts/v3_analysis.py && $PY scripts/v3_gifs.py
$PY scripts/v3_safety.py calib --workers 14 && $PY scripts/v3_safety.py addendum
$PY scripts/v3_safety.py eval --block mon --workers 13 && $PY scripts/v3_safety.py eval --block safe --workers 13
$PY scripts/v3_safety.py analyze
```
