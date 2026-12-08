# X1: re-baselining D42's "D34-Integral" comparator with the locked D34 (and D30)

**Date:** 2026-12-08 · **Track:** X1 · **Machine:** PC 2 (Linux, MuJoCo 3.17.0, torch 2.11.0, numpy 2.2.6, Python 3.11.17, 4 workers, `OMP_NUM_THREADS=1`) · **Pre-registered:** `preregistration.json` sha256 `5ef99a84…443e`, locked 03:08:42. The first evaluation episode ran at 03:08:59. · **Episodes:** 21,120 (16,800 primary + 4,320 focus extension) + 72 bitcheck · **No shared module edited.**

## TL;DR

* **The "D34 crash" on cmd_latency comes from the parameters, not from D34.**
  * We used 240 units (the 60 D42-matched units plus 180 fresh ones), Holm over 6.
  * D42's arm (here "D34-RTMAvar") reproduces the crash on PC 2: **−11.6 [−14.6, −8.6]** vs Frozen, p_holm 5e-12. D42 reported −10.8.
  * The locked D34 gives **−2.9 [−5.9, +0.1]** (n.s.). That matches S5's PC-2 result of −3.1 [−4.7, −1.6].
  * Locked − variant = **+8.6 [+5.8, +11.5]**, p_holm 7e-8. The parameter change accounts for about three quarters of the reported crash.
  * The locked arm is **not** shown non-inferior at the pre-registered −5 margin (p = 0.087). A small latency cost of up to about 6 pts cannot be excluded. This is the cost S5 already documented.
* **D34-locked vs Frozen across the 14 D42 conditions (primary, 60 units, Holm over 14):**
  * Beats Frozen on steer_pos **+14.2**, compound_sb_lat **+13.3** and steer_extreme **+5.0**.
  * No Holm-significant loss anywhere. Mean over the 13 shifts is +2.1.
  * Every other cell is inconclusive. The D42 design has a Holm-14 MDE of 9–16 pts.
  * On `none`, the 240-unit focus analysis shows TOST equivalence: +1.0 [−1.3, +3.4], p_TOST 5e-4.
* **D42's D34 numbers mostly reproduce across platforms.** We ran the same variant on PC 2 and compared Δ vs Frozen.
  * Pooled PC2 − PC1 over the 14 conditions is −0.2 [−1.6, +1.3], TOST ±5 p 2e-8. 5 of D42's 6 Holm-significant D34 effects reproduce.
  * triple_shift does **not** reproduce: +3.8 on PC 2 vs +12.1 on PC 1.
  * D42's −5.8 on `none` does not reproduce either: 0.0 here, +0.3 at 240 units.
  * The pre-registered composite criterion "reproduced" is therefore **False**, because of triple_shift.
* **Indirect, cross-platform comparison (descriptive):** ReS-RMA-v2 (PC 1) − D34-locked (PC 2).
  * Mean over the 13 shifts is **+13.4**, against D42's direct +13.8. The ReS-RMA-v2 advantage on the yaw conditions (+24 to +33) stands.
  * On cmd_latency the advantage roughly halves, from +20.8 to **+11.7 [+4.2, +19.6]**.
  * On `none` it shrinks from +8.3 to **+4.2 [−1.7, +9.6]**, a CI that includes 0.
  * The "+30.8 pts" headline (lidar_yaw_45) is essentially unchanged: +26.7 [+20.8, +32.5].
* **D30:** the v1-RTMA gate parameters are also non-locked. On this suite the difference makes no detectable difference: locked − variant has no Holm-significant cell, and 5 cells are TOST-equivalent.

## 1. Why

An audit found that D42 (`archive/RTMA_v2_heavy/`, 2026-12-04, PC 1, MuJoCo 3.10.0) did not use the locked D34 for its "D34-Integral" arm.

* The arm is built in `scripts/rtma_v2_eval.py:244` with gate_beta 0.05, gate_lo 0.25, gate_hi 0.50 and i_max 2⁻³.
* The locked D34 (`archive/S5_integral_threshold/integral_choice.json`, variant imax4) has gate_beta 2⁻⁶, gate_lo 0.2, gate_hi 0.4 and i_max 2⁻⁴. S5's own screening **rejected** the 2⁻³ clamp ("imax3": latency −8.3 vs gated, none −3.3).
* `scripts/rtma_eval.py:162` (v1 RTMA) builds "D30 gated" with the same non-locked gate.
* D42's claims "beats D34 by up to +30.8 pts" and "D34 crashes on cmd_latency (−10.8)" therefore rest on a comparator that is not the thesis's D34.

## 2. Design

* **Conditions:** the 14 primary D42 conditions, taken verbatim from `scripts/rtma_v2_eval.py`. `build_env` / `COND_SPECS` are imported unchanged. Onset is 3 s and episodes are 60 s.
* **Units:** exactly D42's `_run_unit`.
  * Nets 0–2 × seeds 63000..63019 = 60 units, 4 episodes each.
  * Env seed = 100·seed + ep. Controller seed = unit seed.
  * Controller state is carried across the 4 episodes, with `reset_episode()` between them.
* **Focus extension (pre-registered):** cmd_latency and none, for the three D34 arms only, on 180 fresh units (seeds 63300..63359).
  * Why it was added: at 60 units × 4 episodes the paired SD is 18–31 pts. That puts the Holm-14 MDE at 9–16 pts, too coarse to tell S5's −3 latency cost from D42's −10.8.
  * At 240 units the MDE is 5.9 pts (latency) and 4.1 pts (none), Holm over 6.
* **Runner:** `scripts/x1_runner.py` (new; additive).
  * Controllers come from `nmc.controllers.snn_v2.build_controller`.
  * D42's loop is reused without its RTMA-only e_hat bookkeeping.
  * It adds `gc.collect()` after every episode and a `weight_norms()` side record (gate closure, integral saturation and drive).

| arm | controller | parameters (passed) | differs from locked in |
|---|---|---|---|
| Frozen | Frozen SNNv2 | — | — |
| **D34-locked** | ThreshIntegral SNNv2 | `integral_choice.json` verbatim: η 2⁻¹⁰, gain 1, β 2⁻⁶, rev 2⁻⁵, lo 0.2, hi 0.4, η_I 2⁻⁹, λ_I 2⁻⁸, k_sign true, I_max 2⁻⁴ | — |
| D34-RTMAvar | ThreshIntegral SNNv2 | `rtma_v2_eval.py:244` verbatim: η 2⁻¹⁰, β 0.05, lo 0.25, hi 0.50, η_I 2⁻⁹, λ_I 2⁻⁸, I_max 2⁻³ (rest = class defaults) | β (0.05 vs 0.0156), lo, hi, I_max (0.125 vs 0.0625) |
| **D30-locked** | ThreshAdapt gated SNNv2 | `gate_choice.json` verbatim: η 2⁻¹⁰, gain 1, β 2⁻⁶, rev 2⁻⁵, lo 0.2, hi 0.4 | — |
| D30-RTMAvar | ThreshAdapt gated SNNv2 | `rtma_eval.py:162` verbatim: η 2⁻¹⁰, β 0.05, lo 0.25, hi 0.50 | β, lo, hi |

The effective parameters were read back from the constructed controllers and are stored in `runs/*/run_*.json`. The only differences are the ones listed above. All other parameters (α 2⁻³, λ 2⁻⁸, dmax 2⁻², z_clip 3, gate_rev 2⁻⁵, k_sign true) are identical.

**Construction check (`bitcheck/bitcheck_result.txt`).** This runner reproduces archived PC-2 S5 rows episode for episode. It was run again after the prereg lock, with the final runner.

* Arms: Frozen, D30-locked (= S5 "ThreshAdapt gated SNNv2") and D34-locked (= S5 "ThreshIntegral SNNv2").
* Cases: cmd_latency net 0 seed 4200, cmd_latency net 2 seed 4211, none net 1 seed 4203; first 8 episodes of each 30-episode unit.
* Result: 9/9 cases, 72/72 episodes identical.

**Statistics (as pre-registered).**

* Primary test: unit-level paired t, two-sided, Holm over 14 conditions within each contrast family.
* Also reported: Wilcoxon, a sign-flip permutation p (20,000 flips, as in D42), 95 % bootstrap CI (10,000 resamples), TOST ±5, and the outcome split.
* D42 itself applied Holm to permutation p's. The permutation p's are in `results.md`, and the verdicts would be the same.

## 3. Hashes and timing

| item | sha256 / value |
|---|---|
| `preregistration.json` | `5ef99a8445a09ff38ce693369ee45dc32b53aeebd72eb94faece4852ad06443e` (locked 2026-12-08 03:08:42) |
| `scripts/x1_runner.py` (hashed in the prereg; checked at eval start) | `cee7ec078a1d50adce79bc79b107ec0f6faeeeea3cf496871b59d9fb4a816dc9` |
| `scripts/x1_prereg.py` | `fd4734df05b6a47cf7dd9fe2c9d904dfa7ebe008c2838f8ab6579bd0429445b1` |
| `scripts/x1_analysis.py` (written after the lock, before the eval finished; implements the prereg plan) | `785aba405d8ae535999b748d4959a54b6ad03ec29e300f244b2c6e7f3b7b11dd` |
| `scripts/x1_gifs.py` | `d4f0372d682adb12864188fd0ea0f3795b5a76943a77299e5586b93048d09427` |
| `runs/primary/episodes_primary.csv` (16,800 rows) | `e8d051b36cc2dad743417b6b66f16a1fd1ed09c1848b5e6eeaa2c44dca3eeece` |
| `runs/focus_ext/episodes_focus_ext.csv` (4,320 rows) | `9509635875baeb32ee9145bb8775629b516b5f3daa9f53c3627410f6cb73e4ed` |
| `results.json` | `8d7d996cdd5b0a9afd4d5dae67d8383a29d91e3e1209fd58a88256f920610b97` |
| hashed inputs | 19 files: rtma_v2_eval.py, rtma_eval.py, p2_shifts.py, go2_nav_env.py, snn_v2.py, thresh_integral.py, rtma.py, both choice JSONs, D42 CSV and prereg, 3 checkpoints, 3 loadings. See `hashed_files` in the prereg. |
| primary block | 4,200 units, 03:08:59–03:43:52, **34.9 min** wall (139 worker-min) |
| focus extension | 1,080 units, 03:43:53–03:52:25, **8.6 min** wall |
| memory | peak worker RSS 845 MB (4 workers ≈ 3.4 GB); MemAvailable stayed ≥ 22.9 GB |

## 4. Results (Δ in pts; 95 % bootstrap CI; `results.md` holds every table)

### 4.1 Primary family F1: D34-locked − Frozen (60 units, Holm over 14)

| condition | Frozen % | D34-locked % | Δ | 95 % CI | p_holm | verdict | D42's D34 (variant, PC 1) |
|---|---:|---:|---:|---|---:|---|---:|
| none | 77.1 | 75.4 | −1.7 | [−6.7, +3.3] | 1 | inconclusive (focus: **equivalent**, +1.0) | −5.8 |
| steer_pos | 41.2 | 55.4 | **+14.2** | [+5.4, +22.5] | 0.024 | **beats** | +16.7 |
| steer_neg | 61.7 | 62.5 | +0.8 | [−5.8, +7.5] | 1 | inconclusive | −5.4 |
| steer_extreme | 1.2 | 6.2 | **+5.0** | [+1.7, +8.3] | 0.046 | **beats** | +12.1 |
| lidar_yaw_pos | 43.8 | 42.1 | −1.7 | [−6.7, +3.3] | 1 | inconclusive | −3.8 |
| lidar_yaw_neg | 45.0 | 41.2 | −3.8 | [−9.6, +2.1] | 1 | inconclusive | −0.8 |
| lidar_yaw_45 | 27.5 | 26.2 | −1.2 | [−6.2, +3.8] | 1 | inconclusive | −5.4 |
| **cmd_latency** | 39.2 | 37.5 | **−1.7** | [−7.9, +4.6] | 1 | inconclusive (focus: −2.9, n.s.) | **−10.8** |
| compound_sb_lat | 22.5 | 35.8 | **+13.3** | [+6.7, +20.0] | 0.004 | **beats** | +17.1 |
| compound_sb_yaw | 56.7 | 60.0 | +3.3 | [−4.2, +10.4] | 1 | inconclusive | +6.7 |
| triple_shift | 45.4 | 49.6 | +4.2 | [−2.9, +10.8] | 1 | inconclusive | +12.1 |
| steer_flip | 46.7 | 49.6 | +2.9 | [−4.6, +10.4] | 1 | inconclusive | −5.8 |
| yaw_flip | 45.4 | 43.8 | −1.7 | [−7.5, +4.2] | 1 | inconclusive | −2.1 |
| onset_offset_onset | 61.3 | 55.0 | −6.2 | [−13.3, +0.4] | 0.92 | inconclusive | −8.3 |
| **mean, 13 shifts** | | | **+2.1** | | | | +1.7 |

### 4.2 Primary family F2: D34-locked − D34-RTMAvar (the parameter effect; Holm over 14)

* **steer_extreme −7.5 [−11.7, −3.8]**, p_holm 0.006. The variant's doubled clamp helps at +0.95 rad/s.
  * So D42's remark that "D34's open-ended integral keeps climbing" on steer_extreme describes the variant's 2⁻³ clamp. The locked 2⁻⁴ clamp saturates earlier: 19.8 % of L0 neurons sit at the clamp, against 6.8 % for the variant.
* cmd_latency +7.5 [+2.5, +12.9] (p_holm 0.13 at 60 units). Confirmed at 240 units: **+8.6 [+5.8, +11.5], p_holm 7e-8**.
* steer_neg +7.9, steer_flip +7.5 and lidar_yaw_45 +5.4 favour the locked arm. They are nominally significant (p 0.02–0.05) but not after Holm.
* The other 9 cells lie within about ±3, with no Holm-significant difference.
* Mean over the 13 shifts is +1.1.

### 4.3 Focus family: cmd_latency and none, 240 units (Holm over 6)

| condition | contrast | Δ | 95 % CI (t) | p_holm | verdict |
|---|---|---:|---|---:|---|
| cmd_latency | D34-locked − Frozen | −2.9 | [−5.9, +0.1] | 0.23 | inconclusive; non-inferiority at −5 **not met** (p 0.087); CI excludes −10.8 |
| cmd_latency | D34-locked − D34-RTMAvar | **+8.6** | [+5.8, +11.5] | 7e-8 | locked higher |
| cmd_latency | D34-RTMAvar − Frozen | **−11.6** | [−14.6, −8.6] | 5e-12 | worse (D42's −10.8 reproduced) |
| none | D34-locked − Frozen | +1.0 | [−1.3, +3.4] | 1 | **equivalent** (TOST p 5e-4) |
| none | D34-locked − D34-RTMAvar | +0.7 | [−1.5, +2.9] | 1 | equivalent |
| none | D34-RTMAvar − Frozen | +0.3 | [−2.1, +2.8] | 1 | equivalent |

* **Split-half replication.** The fresh 180 units alone give cmd_latency −3.3 (locked) and −12.4 (variant). These match the matched-unit block (−1.7 and −9.2).
* **Outcome split (cmd_latency, 240 units).**
  * Variant − Frozen: timeouts +5.6 [+4.3, +7.0] and moving collisions +6.6 [+3.4, +9.7].
  * Locked − Frozen: timeouts +1.0 and moving collisions +3.0.
  * S5 found the same pattern for the locked arm (timeouts +1.5, moving collisions +2.8). The variant's crash is mostly *more* of that same failure: more stalling/spinning and more time exposed to movers.

### 4.4 Mechanism (exploratory; episode means of the logged controller state)

On cmd_latency the variant's gate is closed 52 % of the time, against 35 % for the locked arm. Its mean signed integral drive is 0.060 against 0.028. Three settings combine to produce this:

* β 0.05 is a faster EMA, about 20 decisions against about 64.
* lo/hi 0.25/0.50 are only slightly higher thresholds, so they do not offset the faster EMA.
* The doubled clamp lets the integral trim grow twice as large.

The 1-s command latency makes the frozen policy weave and sometimes spin. The faster gate signal follows the weave, so the integral trims in whatever direction the robot is currently turning. The GIFs below show this directly.

### 4.5 D30 (secondary)

* **D30-locked − Frozen:** no Holm-significant cell. Equivalent on none, steer_extreme, lidar_yaw_45 and compound_sb_lat. cmd_latency +5.8 [+0.8, +10.8] is nominal only. S5/S4′ found +0.8 on PC 2 with 120 units × 30 episodes.
* **D30-RTMAvar − Frozen:** no Holm-significant cell.
* **D30-locked − D30-RTMAvar:** no Holm-significant cell, 5/14 TOST-equivalent, mean −0.3. The v1-RTMA D30 deviation does not matter at this power.
* **D34-locked − D30-locked (the integral term):** steer_extreme +6.2 (p_holm 0.002) and compound_sb_lat +12.1 (0.018). cmd_latency −7.5 is nominal, p_holm 0.26. This is in line with S5, where the integral trades latency for steering.

### 4.6 Q3: platform reproducibility (D34-RTMAvar − Frozen, PC 2 vs D42's PC-1 CSV, unit-matched)

| condition | PC 1 Δ (D42) | D42 p_holm | PC 2 Δ | PC 2 95 % CI | reproduced? (D42-significant only) |
|---|---:|---:|---:|---|---|
| steer_pos | +16.7 | 3e-4 | +13.8 | [+5.0, +22.1] | yes |
| steer_extreme | +12.1 | 3e-4 | +12.5 | [+7.5, +17.9] | yes |
| lidar_yaw_45 | −5.4 | 0.042 | −6.7 | [−11.7, −1.7] | yes |
| cmd_latency | −10.8 | 0.023 | −9.2 | [−15.4, −2.9] (240 units: −11.6) | yes |
| compound_sb_lat | +17.1 | 0.001 | +14.6 | [+7.1, +22.1] | yes |
| triple_shift | +12.1 | 0.012 | +3.8 | [−4.2, +11.7] | **no** (PC2 − PC1 −8.3 [−16.2, −0.4]) |
| none (not D42-significant) | −5.8 | 0.14 | 0.0 | [−5.4, +5.4] | PC2 − PC1 +5.8 [+0.4, +11.2]; 240 units +0.3 |

* **Pooled PC2 − PC1:** −0.18 [−1.6, +1.3] (unit-cluster bootstrap), TOST ±5 p 2e-8. Over the 14 conditions the Δ-vs-Frozen numbers transfer between MuJoCo 3.10.0 and 3.17.0.
* Single conditions can still differ by up to about 8 pts, as triple_shift does.
* **Pre-registered composite:** "reproduced" = **False**, because of triple_shift.
* **Frozen across platforms:** on the same seeds, 88.5 % of episode outcomes agree, but only 13.2 % have an identical step count (16.1 % in episode 0). The two MuJoCo versions give *different trajectories*. They are statistically similar, not bit-identical. Frozen success per condition differs between platforms by −3.7 to +5.0 pts.

### 4.7 Q4: INDIRECT, CROSS-PLATFORM comparison

This compares ReS-RMA-v2 (PC 1, Δ vs PC-1 Frozen) with D34-locked (PC 2, Δ vs PC-2 Frozen), unit-matched.

| condition | ReS-RMA-v2 Δ (PC 1) | D34-locked Δ (PC 2) | **indirect ReS − D34-locked** | 95 % CI | D42 direct ReS − D34-variant (PC 1) |
|---|---:|---:|---:|---|---:|
| none | +2.5 | −1.7 | +4.2 | [−1.7, +9.6] | +8.3 |
| steer_pos | +20.0 | +14.2 | +5.8 | [−1.7, +13.8] | +3.3 |
| steer_neg | +2.1 | +0.8 | +1.2 | [−5.8, +8.3] | +7.5 |
| steer_extreme | +8.8 | +5.0 | +3.8 | [−0.4, +7.5] | −3.3 |
| lidar_yaw_pos | +22.5 | −1.7 | **+24.2** | [+16.7, +31.7] | +26.2 |
| lidar_yaw_neg | +29.6 | −3.8 | **+33.3** | [+26.7, +40.4] | +30.4 |
| lidar_yaw_45 | +25.4 | −1.2 | **+26.7** | [+20.8, +32.5] | +30.8 |
| cmd_latency | +10.0 | −1.7 | **+11.7** | [+4.2, +19.6] | +20.8 |
| compound_sb_lat | +15.0 | +13.3 | +1.7 | [−7.1, +10.4] | −2.1 |
| compound_sb_yaw | +12.9 | +3.3 | +9.6 | [+2.1, +17.5] | +6.2 |
| triple_shift | +16.2 | +4.2 | +12.1 | [+4.2, +19.6] | +4.2 |
| steer_flip | +12.1 | +2.9 | +9.2 | [−1.7, +19.6] | +17.9 |
| yaw_flip | +19.2 | −1.7 | **+20.8** | [+12.1, +29.2] | +21.2 |
| onset_offset_onset | +7.9 | −6.2 | +14.2 | [+7.5, +20.8] | +16.2 |
| **mean, 13 shifts** | | | **+13.4** | | +13.8 |

* 8 of the 14 CIs exclude 0, all of them positive. These are descriptive CIs with no multiplicity correction.
* Using the variant on PC 2 instead gives a mean of +14.5 (`fig_indirect_q4.png`). That puts the platform part at about +0.7 pts and the parameter part at about −1.1 pts on average. Both are small next to the ReS-RMA-v2 effect, with two exceptions. On cmd_latency the parameter part is ≈ −7.5 (indirect: locked +11.7 vs variant +19.2). On `none` the drop from D42's +8.3 is a *platform/noise* part: the variant's `none` Δ is −5.8 on PC 1 and 0.0 on PC 2, so the indirect variant value is +2.5; the parameter part there is +1.7.
* **Read this as indirect.** ReS-RMA-v2 was not re-run on PC 2, and the comparison assumes Δ-vs-Frozen transfers across platforms. §4.6 supports that on pooled data but not for every condition.

## 5. GIFs (`gifs/`; the rules were fixed in the prereg before any replay; every panel replay-matched)

The panels are Frozen / D34-locked / D34-RTMAvar. `replay_check.json` re-drives episodes 0..ep of each unit and compares (reached, steps) with the CSV: **12/12 panels match** (`all_match: true`). Each GIF has a 6-frame strip PNG with two trace panels: the gate signal *s*, and the integral term projected on the steering loading (I·k). I looked at every strip and at frames extracted from the GIFs.

* **`gif_cmd_latency_divergent_net0_seed63002_ep0.gif`** (first episode where locked ≠ variant).
  * All three trajectories are identical until about 5 s. Before onset, the robot's own initial left turn toward the goal charges *s* and the integral in **both** D34 arms, already before the shift.
    * Variant: s reaches 0.93 (gate fully closed) and I·k 0.044.
    * Locked: s 0.52, I·k 0.027.
  * After the 3-s onset, the latency makes the robot weave. The variant's fast *s* swings with the weave and changes sign 9 times.
  * The variant then turns hard left: 152 left and 63 right of 248 decisions. It loops back toward the obstacle cluster and hits a static obstacle at 9.9 s.
  * Frozen weaves north-west and hits a static obstacle at 13.1 s.
  * The locked arm (s 0 sign changes, 193 of 288 decisions forward) drives almost straight and **reaches the goal at 11.5 s**.
* **`gif_cmd_latency_allfail_net0_seed63000_ep0.gif`** (first all-fail episode).
  * The 1-s latency throws all three arms into a spin/loop limit cycle near the start.
  * Frozen and the variant circle in place for the full 60 s (timeout). The locked arm loops, drifts out, and hits a static obstacle at 20.2 s.
  * The variant's trace is the clearest failure signature: *s* swings ±1 repeatedly, then from about 32 s locks at +1 (1,032 of 1,501 decisions are "left").
  * Its I·k winds up monotonically to 0.091, near its 2⁻³ clamp. The integral *reinforces* the spin, because it trims the vote in the direction the controller is already turning. This is integral wind-up driven by a latency-induced limit cycle, not by a steering bias. The locked arm's smaller clamp and slower EMA keep I·k ≤ 0.041.
* **`gif_none_divergent_net1_seed63000_ep2.gif`** (no shift; locked ≠ variant).
  * The paths are nearly identical for the first 7 s; the two D34 arms carry slightly different integral trims over from episodes 0–1.
  * Frozen and locked both reach the same gap at the same moment and are hit by the same moving obstacle (8.5 s and 8.4 s). The variant arrives a few frames later, slips past, and reaches the goal at 12.0 s.
  * This is a timing difference around a mover, i.e. luck. It is not adaptation.
* **`gif_none_allfail_net0_seed63000_ep3.gif`** (first all-fail episode, no shift).
  * The robot spawns next to a moving obstacle. Frozen (2.9 s) and locked (3.2 s) are hit almost immediately.
  * The variant, whose carried trim differs (I·k −0.01 at t = 0), swerves slightly, survives, wanders south, and hits a static obstacle at 15.0 s.
  * This is a spawn-adjacent, near-unavoidable collision, not a controller property.

**What the GIFs show overall.**

* The cmd_latency harm of D42's D34 arm is visible as integral wind-up during latency-induced weaving and spinning, which the faster gate EMA and the doubled clamp amplify.
* The D34 trim is also charged by the robot's own goal-directed turns at episode start, before any shift. The integral cannot tell "I am turning because of a bias" from "I am turning because the goal is to my left".
* On `none`, locked and variant differ only through carried trims that move the timing near movers, which is consistent with the TOST-equivalent outcome.

## 6. Caveats

1. **Primary block power.** At D42's design (60 units × 4 episodes) the Holm-14 MDE is 9–16 pts.
   * Most cells are "inconclusive", and TOST ±5 seldom passes. "No significant difference" in the primary tables is **not** evidence of no effect.
   * That is why the 240-unit focus analysis exists. It was pre-registered, but I added it myself; the lead did not request it.
2. **H2 not met as pre-registered.** The locked D34's latency cost is −2.9 [−5.9, +0.1]. Non-inferiority at −5 has p = 0.087, so "D34 does not crash" is supported (the CI excludes −10.8), but "D34 is harmless on latency" is not. This matches S5 (−3.1 [−4.7, −1.6]).
3. **Cross-platform.** MuJoCo 3.10.0 and 3.17.0 produce different trajectories: only 13 % identical step counts for Frozen on the same seeds.
   * All confirmatory statements here are within PC 2.
   * Q3 and Q4 compare Δs across platforms. Per-condition Δs can differ by up to about 8 pts (triple_shift), even though the pooled difference is 0.
4. **Q4 is indirect.** ReS-RMA-v2 was not re-run on PC 2 (its checkpoints and RTMA controller were not part of this track). The unit-matched CI ignores between-platform variance in ReS-RMA-v2 itself.
5. **D42's `none` −5.8 for its D34 arm is not reproduced:** 0.0 at 60 units, +0.3 at 240 units. With 60 units it was most likely noise. The "+8.3* on none" in D42's ReS − D34 contrast inherits that.
6. **Mechanism columns are exploratory.** They are episode-end summaries, and the GIF traces are single episodes.
7. **Mid-run look.** After the lock I printed partial arm means for cmd_latency/none once, at about 10 % progress, to check the pipeline. Nothing in the plan or the code changed afterwards. The analysis script was written after the lock and implements the pre-registered plan. Its figure label positions were changed once after the first run (cosmetic only; the numbers are identical because the RNG is seeded).
8. **Palette.** The figures use the reference categorical palette in fixed order, plus marker shapes. The palette validator could not be run because node is not installed on PC 2.

## 7. Draft text for a D42 amendment (for the lead and the student to edit)

> **Amendment (2026-12-08, X1 re-baseline).** The comparator labelled "D34-Integral" in this archive was built with gate_beta 0.05, gate_lo 0.25, gate_hi 0.50 and I_max 2⁻³ (`scripts/rtma_v2_eval.py:244`). It is not the locked D34 of S5 (`integral_choice.json`: gate_beta 2⁻⁶, gate_lo 0.2, gate_hi 0.4, I_max 2⁻⁴); S5's screening had rejected the 2⁻³ clamp. X1 (`archive/X1_d34_rebaseline/`, PC 2, MuJoCo 3.17.0, pre-registered) re-ran both versions on the same 14 conditions and the same 60 units.
>
> (i) The variant's cmd_latency loss reproduces on PC 2: −11.6 [−14.6, −8.6] vs Frozen, 240 units. The locked D34 loses −2.9 [−5.9, +0.1] (n.s.; as in S5). The statement "D34 crashes on cmd_latency (−10.8)" should therefore read "the non-locked D34 variant used here loses −10.8 on cmd_latency; the locked D34 has a small latency cost of about −3 (S5, X1)".
>
> (ii) The locked D34 beats Frozen (Holm over 14) on steer_pos (+14.2), compound_sb_lat (+13.3) and steer_extreme (+5.0). It has no Holm-significant loss, is TOST-equivalent to Frozen on `none` (+1.0, 240 units), and averages +2.1 over the 13 shifts (variant: +1.7 on PC 1, +1.1 on PC 2).
>
> (iii) An indirect, cross-platform comparison of ReS-RMA-v2 (PC 1) with the locked D34 (PC 2) leaves the headline yaw advantages essentially unchanged (lidar_yaw_45 +26.7, lidar_yaw_neg +33.3, lidar_yaw_pos +24.2, yaw_flip +20.8). It roughly halves the cmd_latency advantage (+11.7 [+4.2, +19.6] instead of +20.8). It removes the `none` advantage (+4.2 [−1.7, +9.6] instead of +8.3; D42's D34 `none` value of −5.8 does not reproduce). The mean over the 13 shifts is +13.4, against the reported +13.8.
>
> The "beats D34 on 8 conditions" count and the "by up to +30.8 pts" figure refer to the variant and should be labelled as such, or replaced by the indirect numbers above until a same-platform run of ReS-RMA-v2 against the locked D34 exists. The v1-RTMA "D30 gated" arm (`scripts/rtma_eval.py:162`) is also non-locked. On this suite, locked and variant D30 are indistinguishable (no Holm-significant difference, 5/14 TOST-equivalent).

## 8. Files

* `preregistration.json` / `.sha256`: questions, arms with exact kwargs, blocks, hypotheses, families, MDE, GIF rules and hashed inputs.
* `bitcheck/bitcheck_result.txt`: S5 row reproduction, 72/72 episodes.
* `runs/primary/`:
  * `episodes_primary.csv`: 16,800 episodes, with mechanism columns.
  * `units_primary.csv`: per-unit wall time, worker RSS and success.
  * `run_primary.json`: versions incl. **MuJoCo 3.17.0**, effective params, sessions and timing.
* `runs/focus_ext/`: the same three files for the 4,320 focus-extension episodes.
* `units_primary.csv` (top level): unit means, arm × condition.
* `results.json`, `results.md`: every family, focus, outcome split, Q3, Frozen cross-platform, Q4 and mechanism table.
* `figures/`:
  * `fig_forest_delta_vs_frozen.png`: the 4 adaptive arms with D42's PC-1 point.
  * `fig_focus_240.png`
  * `fig_platform_q3.png`
  * `fig_indirect_q4.png`
* `gifs/`: 4 GIFs (281–372 KB), 4 strips and `replay_check.json`.
* `logs/`: `bitcheck.log`, `eval_primary.log`, `eval_focus_ext.log`, `analysis.log`, `gifs.log`, `eval_chain.pid`.
* Code (all new): `scripts/x1_runner.py`, `scripts/x1_prereg.py`, `scripts/x1_analysis.py`, `scripts/x1_gifs.py`.

## 9. Reproduce

```bash
OMP_NUM_THREADS=1 .venv/bin/python scripts/x1_runner.py bitcheck
.venv/bin/python scripts/x1_prereg.py                      # refuses if eval data or a prereg already exist
OMP_NUM_THREADS=1 .venv/bin/python scripts/x1_runner.py eval --block primary --workers 4     # ~35 min
OMP_NUM_THREADS=1 .venv/bin/python scripts/x1_runner.py eval --block focus_ext --workers 4   # ~9 min
.venv/bin/python scripts/x1_analysis.py
OMP_NUM_THREADS=1 .venv/bin/python scripts/x1_gifs.py
```
