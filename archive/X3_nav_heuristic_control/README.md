# X3: heuristic-estimator control for the navigation spiking RMA (D42)

_2026-12-10 13:40 → 15:35 EET · track X3 · PC 1 (Windows 11, MuJoCo 3.10.0, torch 2.13.0+cpu, numpy 2.4.6; this is
D42's platform) · laptop on battery, 14 workers · nothing committed_

![forest](figures/fig_forest.png)

## TL;DR

* **Why.** D42 (`archive/RTMA_v2_heavy`) reports that ReS-RMA-v2 (a spiking estimator on reafference signals; all
  SNN v2 weights frozen) gains +15.5 pts mean success over 13 navigation shifts. `RTMAController.act` acts through
  three channels:
  * the latent z, which feeds the threshold manifold. With D42's Stage-1 checkpoints (`latency_manifold=True`) the
    manifold is trained for latency only;
  * **Pathway A**, a hand-designed LiDAR un-rotation by the estimated yaw;
  * **Pathway B**, a hand-designed Jacobian threshold trim from the estimated steering bias.

  No D42 arm drove these channels with a hand-crafted estimator. X3 is the navigation analogue of X2.
* **Design.**
  * Pre-registered: `preregistration.json`, sha `cb54a966…`, written 13:58:58, before the first screening or
    evaluation episode.
  * Heuristic choice locked in `choice.json` (sha `d7f70516…`, 14:32:22). The evaluation started at 14:32:29.
  * The same 14 conditions, 3 nets × 20 seeds (63000–63019) × 4 episodes as D42's primary suite: 60 paired units per
    cell.
  * Four new arms, 13,440 new episodes in total. D42's Frozen, ReS-RMA-v2 and Oracle-TM rows were reused after a
    bit-check: 168/168 rows identical per arm.
* **The heuristic** (`src/nmc/controllers/rtma_heuristic.py`, no training, no privileged input) reads three things
  that D42's `ReafferenceExtractor` already computes:
  * steer = 1.15 · `b_hat_w` / 0.7;
  * yaw = the parabolic vertex of the 5-angle warp-residual contrasts (`yaw_ema`), gated by a contrast depth
    > 0.08;
  * latency = the parabolic vertex of the delay contrasts (`lat_ema`), gated by a depth > 0.02.

  It feeds the **identical** D42 downstream: priv_enc → z, Pathway A and Pathway B. `act()` is not overridden.
* **P1. Heuristic-TM − Frozen, mean of 13 shifts: +14.6 pts [+10.5, +18.8]**, Holm p = 1e-4 (the minimum
  attainable), positive on all 3 nets (+12.4 / +18.6 / +12.7). By Holm it improves 9 of 13 shifts.
* **P2. ReS-RMA-v2 − Heuristic-TM, mean of 13: +1.0 pts [−2.4, +4.3]**, Holm p = 0.47. The 90 % CI is [−1.9, +3.8],
  so the two are **equivalent within ±5 (TOST)**. MDE80 = 3.5 pts.
  * Per condition (Holm 14), 12/14 are n.s.
  * The spiking estimator is better on lidar_yaw_neg: +10.4 [+2.9, +17.5].
  * The heuristic is better on lidar_yaw_45: −10.0 [−18.3, −0.8]. Its vertex extrapolates to 45°, while ReS-RMA-v2
    saturates near its 36° training range.
  * The per-condition tests are underpowered (Holm-MDE80 of 6–13 pts).
* **P3. Share of Oracle-TM headroom (mean of 13):**
  * Heuristic-TM **79.9 % [57.5, 107.4]**;
  * ReS-RMA-v2 **85.2 % [71.3, 101.6]**;
  * difference +5.3 share-pts [−13.6, +23.2].

  No detectable advantage for the learned spiking estimator over a hand-crafted one.
* **Pathway decomposition (secondary).** **The hand-designed pathways carry the effect; the learned threshold
  manifold adds about nothing on average.**
  * **Oracle-Paths** (oracle e, z = 0): +19.0 [+16.4, +21.3], a **104 %** share, numerically above Oracle-TM. The
    oracle manifold adds −0.8 [−2.1, +0.7] (equivalent).
  * **Heuristic-Paths** (z = 0): +14.9 [+10.9, +19.2]. The heuristic z adds −0.4 [−1.1, +0.3] (equivalent).
  * **ReS-RMA-v2-NoPaths** (the trained spiking z only, both pathways off): only **+2.1 [+0.4, +3.9]**, an 11 %
    share. Adding the pathways to it brings +13.4 [+10.7, +15.7].
  * The one place where the learned z may matter is **cmd_latency**: NoPaths − Frozen is +7.9 [+0.4, +16.7]
    (Holm p 0.051, n.s.), ReS-RMA-v2 − Frozen is +10.0 (improves), and Heuristic-TM − Frozen is +2.9 (n.s.).
* **Nominal safety** (`none`, TOST ±5):
  * Heuristic-TM −2.9, 90 % CI [−6.7, +0.8], and Heuristic-Paths −2.5 [−6.2, +1.2]: **not shown equivalent**
    (inconclusive, not shown harmful).
  * NoPaths −0.8: equivalent. Oracle-Paths: identical to Frozen.
  * The likely cause is visible in the diagnostics: the heuristic's steer channel crosses Pathway B's deadzone on
    ~41 % of nominal decisions, vs ~5 % for ReS-RMA-v2.
* **Verdict.** As in X2 (locomotion), credit for D42's navigation gains belongs mainly to the **hand-designed
  compensators** (Pathways A and B). The learned spiking estimator is equivalent (±5) on the mean to a training-free
  heuristic driving the same compensators. The latency-only threshold manifold contributes no detectable mean
  benefit, possibly a few points on cmd_latency.
* **GIFs.** 2 replay GIFs (Frozen / ReS-RMA-v2 / Heuristic-TM, same seed) plus an animated forest plot. The episodes
  were **selected** by a pre-registered rule (the first divergent episode), so they are not typical. **6/6 replayed
  panels equal the logged rows.**

## 1. Question

The D42 audit (`archive/RTMA_v2_heavy/README.md`, header) and the meeting brief
(`docs/meeting_hatzilygeroudis/MEETING_BRIEF_2026-12.md`) list each trained family's own hand-designed pathway as a
caveat on "zero-shot OOD". X2 showed for locomotion that a one-line heuristic driving the hand-designed compensator
gets 77 % of the oracle gain. X3 asks the same for navigation:

* Does a hand-crafted estimator, routed through exactly D42's z / Pathway A / Pathway B code, match ReS-RMA-v2?
* How much of ReS-RMA-v2's gain goes through the learned manifold, and how much through the pathways?

## 2. Design (fixed in `preregistration.json` before screening)

| arm | e_hat source | z (threshold manifold) | Pathway A / B | rows |
|---|---|---|---|---|
| Frozen | – | – | – | D42 (bit-checked) |
| ReS-RMA-v2 | trained spiking adapter | adapter z | on | D42 (bit-checked) |
| Oracle-TM | true shift | priv_enc(e) | on | D42 (bit-checked) |
| **Heuristic-TM** | heuristic (choice.json) | priv_enc(e), D42 masking | on | X3 |
| **Heuristic-Paths** | heuristic | 0 | on | X3 |
| **ReS-RMA-v2-NoPaths** | trained spiking adapter | adapter z | **off** (`sensory_realign=False, jacobian_alpha=0`) | X3 |
| Oracle-Paths (optional) | true shift | 0 | on | X3 |

* **Code (additive only).**
  * `HeuristicRTMAController` subclasses `RTMAController` and replaces only `_infer_latent`.
  * ReS-RMA-v2-NoPaths uses existing constructor flags.
  * D42's environments, oracle and arms are imported from `scripts/rtma_v2_eval.py`, unchanged.
  * `git diff HEAD -- src scripts` is empty. All X3 code is in new files.
* **Heuristic** (`heuristic_e_hat`). e_hat is normalised as in D42 (steer / 0.7 rad/s, latency / 25 steps,
  yaw / 30°):
  * e0 = k_s · b_s / 0.7, with b_s = `b_hat_w`, or an extra EMA if lam_s > 0.
  * e2 = s_y · k_y · ψ* / 30. ψ* is the 3-point parabolic vertex around the argmin of
    [c(−30), c(−15), 0, c(+15), c(+30)] (`yaw_ema`), clipped to ±45°. It is 0 unless min c < −tau_y.
  * e1 = k_l · d* / 25. d* is the vertex of [0, c(5), …, c(25)] (`lat_ema`), clipped to 0–30 steps. It is 0 unless
    min c < −tau_l.
  * Downstream is unchanged: e_clip 1.8, Pathway A deadzone 2°, Pathway B deadzone 0.08, and priv_enc fed only e1
    (latency_manifold).
* **Exploratory probe** (before the prereg; `design/probe_summary.txt`; seeds 64900–64901; ReS-RMA-v2 used as the
  behaviour policy). It fixed the conventions:
  * s_y = +1: yaw +30° → median ψ* +31°; −30° → −37°; +45° → +45°.
  * k_y = 1.
  * tau_l = 0.02. Nominal delay contrasts are never negative.
  * b_hat_w / 0.7 reads 0.86–0.90 for a true 1.0, which motivated k_s ∈ {1, 1.15}.
  * Under cmd_latency, b_hat_w swings ±1, which motivated the extra steer smoothing lam_s.
  * The probe also showed that the latency estimate reads about half the truth (25 steps → ~9–12).
* **Screening.**
  * Seeds 64000–64004: 3 nets × 5 seeds × 4 episodes on all 14 conditions, 7,560 rows.
  * Disjoint from D42's 63000–63019 and 63100–63109 and from the training env seeds ≥ 11,000,000. No archive CSV uses
    64000–64999.
  * Grid: a 2^(4−1) fractional factorial over k_s {1, 1.15}, lam_s {0, 0.95}, tau_y {0.03, 0.08} and k_l {1, 2}.
* **Choice rule** (`scripts/x3_choose.py`):
  1. Eligible: `none` success ≥ Frozen's screening `none` − 5 pts.
  2. Pick the highest mean over the 13 shifts.
  3. Ties (within 0.5 pts) go to the lowest index.

| config | k_s | lam_s | tau_y | k_l | none % | mean-13 % |
|---|---|---|---|---|---|---|
| Frozen (screen) | | | | | 88.3 | 59.1 |
| c0 | 1.00 | 0 | 0.03 | 1 | 90.0 | 71.0 |
| c1 | 1.15 | 0 | 0.03 | 2 | 93.3 | 70.1 |
| c2 | 1.00 | 0.95 | 0.03 | 2 | 91.7 | 69.0 |
| c3 | 1.15 | 0.95 | 0.03 | 1 | 91.7 | 70.3 |
| c4 | 1.00 | 0 | 0.08 | 2 | 83.3 | 70.1 |
| **c5 (chosen)** | **1.15** | **0** | **0.08** | **1** | 88.3 | **72.8** |
| c6 | 1.00 | 0.95 | 0.08 | 1 | 88.3 | 70.3 |
| c7 | 1.15 | 0.95 | 0.08 | 2 | 90.0 | 70.6 |

All 8 configurations beat Frozen by 10–14 pts on the screening seeds. They differ from each other by less than the
screening noise, so the result does not depend on the specific choice.

* **Statistics** (`scripts/x3_analysis.py`, hashed in the prereg):
  * Unit = (net, seed), the mean of 4 episodes, 60 units per cell, paired.
  * 95 % and 90 % CIs: hierarchical bootstrap (nets, then seeds within net; 10,000 reps; the same resamples for every
    contrast).
  * p: two-sided sign-flip permutation (20,000 flips), Holm within each family.
  * "improves/harms" needs Holm p < 0.05 **and** a 95 % CI that excludes 0. "equivalent" means the 90 % CI is within
    ±5. Otherwise n.s.
  * Families:
    * A = {P1, P2 on mean-13} (Holm 2);
    * B = P2 per condition (Holm 14);
    * P1 per shift (Holm 13);
    * each decomposition contrast (Holm 14) plus its mean-13.
  * Rows were deduplicated on (arm, cond, net, seed, ep); 0 duplicates.

## 3. Bit-check (reuse of D42 rows)

`python scripts/x3_runner.py bitcheck`, 13:54–13:57, before the prereg. The result is in
`bitcheck/bitcheck_result.txt`.

* This runner re-ran 3 units (net 0 / seed 63000, net 1 / 63007, net 2 / 63014) × 14 conditions × 4 episodes for
  Frozen, ReS-RMA-v2 and Oracle-TM. **All 168/168 rows per arm are identical** to `eval_v2_primary.csv` on every
  column: env_seed, reached, collision, kind, fell, steps, spikes/decision, adapter_rate, mean_z_norm and e_mae.
* `HeuristicRTMAController` with the oracle estimator and `use_manifold=True` ("Oracle-TM-sub") also reproduces all
  168 Oracle-TM rows. So the subclass downstream is D42's code path exactly.
* Platform: MuJoCo 3.10.0, torch 2.13.0+cpu, numpy 2.4.6, Windows 11 (D42's PC 1).
* This is a 7 % subsample (42 of 600 units per arm), not a full re-run.

## 4. Results (success %, 240 episodes per cell)

| condition | Frozen | **Heuristic-TM** | Heuristic-Paths | ReS-RMA-v2-NoPaths | **ReS-RMA-v2** | Oracle-Paths | Oracle-TM |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 78.8 | 75.8 | 76.2 | 77.9 | 81.2 | 78.8 | 78.8 |
| steer_pos | 40.4 | 57.9 | 58.3 | 42.9 | 60.4 | 57.9 | 57.9 |
| steer_neg | 60.8 | 62.9 | 63.8 | 59.6 | 62.9 | 63.3 | 63.3 |
| steer_extreme | 0.4 | 13.3 | 12.9 | 0.4 | 9.2 | 16.2 | 16.2 |
| lidar_yaw_pos | 45.4 | 65.8 | 65.8 | 45.4 | 67.9 | 76.2 | 76.2 |
| lidar_yaw_neg | 42.1 | 61.2 | 61.2 | 44.2 | 71.7 | 77.1 | 77.1 |
| lidar_yaw_45 | 26.2 | 61.7 | 61.7 | 26.2 | 51.7 | 78.8 | 78.8 |
| cmd_latency | 42.9 | 45.8 | 45.0 | 50.8 | 52.9 | 42.9 | 47.9 |
| compound_sb_lat | 22.1 | 39.2 | 44.6 | 25.0 | 37.1 | 45.8 | 36.7 |
| compound_sb_yaw | 53.3 | 64.2 | 63.3 | 60.4 | 66.2 | 59.2 | 59.2 |
| triple_shift | 40.4 | 58.3 | 58.8 | 50.0 | 56.7 | 53.3 | 47.5 |
| steer_flip | 47.5 | 60.0 | 59.6 | 48.3 | 59.6 | 61.2 | 61.2 |
| yaw_flip | 48.3 | 64.2 | 64.2 | 47.9 | 67.5 | 75.8 | 75.8 |
| onset_offset_onset | 61.2 | 65.8 | 66.2 | 57.1 | 69.2 | 70.0 | 70.0 |
| **mean of 13 shifts** | **40.9** | **55.4** | 55.8 | 42.9 | **56.4** | 59.8 | 59.1 |

* The Frozen, ReS-RMA-v2 and Oracle-TM columns equal D42's table.
* Rows where Heuristic-TM = Heuristic-Paths, or Oracle-TM = Oracle-Paths, are not a coincidence. priv_enc only
  receives the latency estimate, so z is exactly 0 wherever no latency is estimated.

### 4a. Primary contrasts (pts, hierarchical 95 % CI)

| | contrast | Δ | 95 % CI | 90 % CI | Holm p | per net | verdict |
|---|---|---|---|---|---|---|---|
| P1 | Heuristic-TM − Frozen, mean-13 | **+14.6** | [+10.5, +18.8] | [+11.1, +18.1] | 1e-4 | +12.4 / +18.6 / +12.7 | **improves** |
| P2 | ReS-RMA-v2 − Heuristic-TM, mean-13 | **+1.0** | [−2.4, +4.3] | [−1.9, +3.8] | 0.47 | +3.7 / −1.7 / +1.0 | **equivalent (±5)** |

MDE80 (α = 0.05): P1 4.1 pts, P2 3.5 pts.

**P2 per condition** (Holm 14; `figures/fig_p2_res_vs_heuristic.png`):

| condition | ReS − Heur | 95 % CI | Holm p | verdict |
|---|---|---|---|---|
| none | +5.4 | [+0.4, +10.0] | 0.22 | n.s. |
| steer_pos | +2.5 | [−5.0, +10.0] | 1 | n.s. |
| steer_neg | +0.0 | [−8.8, +8.3] | 1 | n.s. |
| steer_extreme | −4.2 | [−9.2, +0.0] | 0.24 | n.s. |
| lidar_yaw_pos | +2.1 | [−4.6, +8.3] | 1 | n.s. |
| **lidar_yaw_neg** | **+10.4** | [+2.9, +17.5] | 0.013 | **ReS better** |
| **lidar_yaw_45** | **−10.0** | [−18.3, −0.8] | 0.034 | **heuristic better** |
| cmd_latency | +7.1 | [−0.8, +15.0] | 0.57 | n.s. |
| compound_sb_lat | −2.1 | [−9.2, +4.2] | 1 | n.s. |
| compound_sb_yaw | +2.1 | [−6.7, +10.0] | 1 | n.s. |
| triple_shift | −1.7 | [−9.2, +5.4] | 1 | n.s. |
| steer_flip | −0.4 | [−6.2, +5.8] | 1 | n.s. |
| yaw_flip | +3.3 | [−2.5, +9.2] | 1 | n.s. |
| onset_offset_onset | +3.3 | [−4.6, +11.2] | 1 | n.s. |

No single condition is TOST-equivalent: the per-condition CIs are about ±7 pts wide. The Holm-adjusted MDE80 is
6–13 pts. The equivalence claim applies only to the 13-shift mean.

**P1 per shift** (Heuristic-TM − Frozen, Holm 13):
* **improves** on 9 shifts: steer_pos +17.5, steer_extreme +12.9, lidar_yaw_pos +20.4, lidar_yaw_neg +19.2,
  lidar_yaw_45 +35.4, compound_sb_lat +17.1, triple_shift +17.9, steer_flip +12.5, yaw_flip +15.8;
* n.s. on 4: steer_neg +2.1, cmd_latency +2.9, compound_sb_yaw +10.8 (CI [−5.4, +25.0]), onset_offset_onset +4.6.

For comparison, ReS-RMA-v2 − Frozen (re-analysed with the same statistics) improves 11/13, including cmd_latency
+10.0 and compound_sb_yaw +12.9.

### 4b. Headroom shares (P3; `figures/fig_headroom.png`)

![headroom](figures/fig_headroom.png)

| arm | share of Oracle-TM − Frozen (mean-13) | 95 % CI |
|---|---|---|
| **Heuristic-TM** | **79.9 %** | [57.5, 107.4] |
| **ReS-RMA-v2** | **85.2 %** | [71.3, 101.6] |
| ReS − Heuristic | +5.3 share-pts | [−13.6, +23.2] |
| Heuristic-Paths | 82.0 % | [59.6, 109.7] |
| ReS-RMA-v2-NoPaths | 11.4 % | [2.1, 21.3] |
| Oracle-Paths | 104.2 % | [96.4, 112.8] |

* **Oracle-TM is not a ceiling.** Oracle-Paths ≥ Oracle-TM, and online arms beat it on compound_sb_lat, triple_shift
  and compound_sb_yaw (per-condition shares > 100 %: triple_shift 253 % for the heuristic, 229 % for ReS).
* Per-condition shares are exploratory and are in `results/results.json` → `exploratory_per_condition_shares`. The
  pattern: the heuristic captures **82 %** of steer_extreme vs 55 % for ReS, and **67 %** of lidar_yaw_45 vs 48 %. ReS
  captures 85 % of lidar_yaw_neg vs 55 %, and its cmd_latency gain (+10) is twice Oracle-TM's (+5).

### 4c. Pathway decomposition (secondary; each Holm 14 + mean-13)

| contrast | mean-13 Δ [95 % CI] | verdict | notable conditions |
|---|---|---|---|
| Heuristic-Paths − Frozen | +14.9 [+10.9, +19.2] | improves | 9 improve (as P1) |
| Heuristic-TM − Heuristic-Paths (heuristic z) | −0.4 [−1.1, +0.3] | equivalent | compound_sb_lat −5.4 (n.s.) |
| ReS-RMA-v2-NoPaths − Frozen (spiking z alone) | **+2.1 [+0.4, +3.9]** | improves (small) | triple_shift +9.6 improves; cmd_latency +7.9 [+0.4, +16.7] p 0.051 n.s.; yaw and steer ≈ 0 |
| ReS-RMA-v2 − NoPaths (pathways given spiking z) | **+13.4 [+10.7, +15.7]** | improves | 9 improve: yaw +20 to +28, steer_pos +17.5 |
| ReS-RMA-v2 − Heuristic-Paths | +0.6 [−2.8, +3.9] | equivalent | lidar_yaw_neg +10.4, lidar_yaw_45 −10.0 |
| Oracle-Paths − Frozen | **+19.0 [+16.4, +21.3]** | improves | 10 improve; cmd_latency 0 by construction |
| Oracle-TM − Oracle-Paths (oracle z) | −0.8 [−2.1, +0.7] | equivalent | cmd_latency +5.0, compound_sb_lat −9.2, triple −5.8 (all n.s.) |

* **Reading.** With the D42 checkpoints, the threshold manifold encodes latency only. On the 13-shift mean it adds
  nothing detectable, whichever estimator drives it (oracle −0.8, heuristic −0.4, both equivalent).
* Almost all of the gain of every estimator comes through Pathways A and B.
* The trained spiking z alone reaches 11 % of the headroom. Its only sizeable effect is on latency-containing
  conditions (cmd_latency +7.9, triple +9.6, compound_sb_yaw +7.1). This is the one place where the learned estimator
  may be better than the heuristic: cmd_latency ReS − Heur +7.1 [−0.8, +15.0], n.s.

### 4d. Nominal safety (`none`, TOST ±5 vs Frozen)

| arm | Δ | 90 % CI | |
|---|---|---|---|
| Heuristic-TM | −2.9 | [−6.7, +0.8] | not shown equivalent |
| Heuristic-Paths | −2.5 | [−6.2, +1.2] | not shown equivalent |
| ReS-RMA-v2-NoPaths | −0.8 | [−4.6, +2.9] | equivalent |
| Oracle-Paths | 0.0 | (identical rows) | equivalent |
| ReS-RMA-v2 (D42 rows, X3 statistics) | +2.5 | [−0.8, +5.9] | not shown equivalent with the hierarchical CI (D42 reported equivalence with an iid bootstrap) |

**Estimator diagnostics** (exploratory; `pA_frac` and `pB_frac` = fraction of decisions above the Pathway A/B
deadzone; ReS-RMA-v2 values come from the 3 bit-check units only):

| | none: Pathway B active | yaw ±30: Pathway B active (false) | cmd_latency: Pathway B active (false) | e_mae steer_pos | e_mae yaw_pos | e_mae yaw_45 | e_mae cmd_latency |
|---|---|---|---|---|---|---|---|
| Heuristic-TM | 41 % | 45–47 % | 70 % | **0.058** | 0.208 | **0.190** | 0.395 |
| ReS-RMA-v2 | 5 % | 6–8 % | 35 % | 0.085 | **0.161** | 0.315 | **0.258** |

* The heuristic estimates steer more accurately when steer is present.
* It fires Pathway B spuriously much more often. Its small nominal |e0| (0.08–0.15) just exceeds the 0.08 deadzone.
  This is the plausible source of its −2.9 on `none`.
* The spiking estimator is better at ±30° yaw and latency. The heuristic is better at 45° yaw, where it extrapolates.
* Not tested (an idea for future work): a larger steer deadzone on the heuristic side.

## 5. GIFs (strips at full resolution; looked at frame by frame)

**Selection** (pre-registered): per condition, the first evaluation episode in the order (net, seed, ep) whose
three outcomes are not all equal. **These are selected divergent episodes, not typical ones.** Each panel re-drives
its unit up to that episode. `gifs/replay_check.json` shows **6/6 panels with (reached, collision, steps) equal to the
logged rows**.

1. **`gifs/x3_lidar_yaw_pos_net0_seed63000_ep0.gif`** (324 KB): LiDAR yaw +30° from 3 s, net 0, seed 63000, ep 0.
   ![yaw](gifs/x3_lidar_yaw_pos_net0_seed63000_ep0.gif)
   * **Frozen** steers on the rotated scan and hits a static obstacle at 5.6 s.
   * **ReS-RMA-v2**'s yaw estimate (strip, bottom) ramps to 0.8 by 4.5 s, then decays to about 0.1 by 7 s. It hits a
     static obstacle at 7.3 s.
   * **Heuristic-TM**'s yaw estimate stays 0 until about 5 s (the depth gate), then jumps to ≈ 1.0 (truth 1.0). It
     **reaches the goal at 11.5 s**.
   * The heuristic's estimate also drops to 0 at 7.2–8.5 s, when the robot slows and `yaw_ema` decays. That is a
     visible weakness of the heuristic, even though it won this episode.
   * Over all 240 episodes in this condition, ReS-RMA-v2 (67.9 %) and the heuristic (65.8 %) are about equal. **This
     episode is not representative.**
2. **`gifs/x3_steer_pos_net0_seed63000_ep0.gif`** (261 KB): steer bias +0.7 rad/s from 3 s, same unit.
   ![steer](gifs/x3_steer_pos_net0_seed63000_ep0.gif)
   * **Frozen** curls left and is hit by a moving obstacle at 8.8 s.
   * **ReS-RMA-v2** and **Heuristic-TM** both reach the goal at 19.6 s along nearly the same path. Both estimates sit
     around 1.0 after about 1 s.
   * The strip also shows the heuristic's **false steer estimate before onset** (about −0.3 from 0.5 to 2.8 s), which
     trims Pathway B during nominal driving. This is the nominal-safety weakness from §4d.
3. **`gifs/x3_forest_animated.gif`** (47 KB): the forest plot builds up arm by arm: Heuristic-TM, ReS-RMA-v2,
   Oracle-TM, Heuristic-Paths, NoPaths, Oracle-Paths.
   ![forest](gifs/x3_forest_animated.gif)

## 6. Hashes, timing, resources

| item | sha256 | time (EET, 2026-12-10) |
|---|---|---|
| `preregistration.json` (29 hashed files, all re-verified unchanged after the analysis) | `cb54a966de549576e06d13f47a3c03d6aa8ec9ee04a17b0e51204228a179bcc2` | 13:58:58; first screen row 13:59:00 |
| `choice.json` | `d7f70516f713bce52f97ea69d69847fdbe414f09e4db909d791b2207c1a8783a` | 14:32:22 (screen done 14:32:11) |
| `results/screen.csv` (= choice `source_sha256`) | `2dcb5346…8fbed` | 13:59:00 – 14:32:11 |
| `results/eval_primary.csv` | `7b82f83b8c69c1e2c26fe72425e41670e84dcb2b78c415862b7f9f77848cfa32` | 14:32:29 – 15:16:53 |
| `results/eval_optional.csv` (Oracle-Paths) | `7983e23b…61ebb9` | 15:17:06 – 15:30:32 |
| `bitcheck/bitcheck_rows.csv` | `0a97dec4…3d9e` | 13:54:44 – 13:57:25 |
| `results/results.json` | `4916ca01…8abf` | |

* All hashes are in `logs/raw_sha256.txt`.
* Each runner stage ran in one session with no restarts (`results/*.sessions.jsonl`). The laptop did not sleep
  during the runs.
* An API outage interrupted my session once, before the bit-check. No runner process was active at the time, and
  nothing was lost.
* Workers: 14, `OMP_NUM_THREADS=1`. Throughput was about 1 unit (4 episodes) per second.
* Wall time: screen 33 min (7,560 episodes), primary evaluation 44 min (10,080 episodes), Oracle-Paths 13 min
  (3,360 episodes).

## 7. Caveats (honest list)

1. **"Hand-crafted" still uses design knowledge.**
   * The heuristic knows that the three shift families exist, and it knows D42's normalisation (PRIV_SCALES) and
     pathway conventions.
   * Its sign and scale were fixed on an exploratory probe that used ReS-RMA-v2 as the behaviour policy, on seeds
     disjoint from the evaluation.
   * The trained adapter is supervised on exactly the same three axes, so the comparison is fair. Neither estimator
     discovers new shift types.
   * The heuristic has no training and no privileged online input.
2. **Equivalence holds only for the 13-shift mean.** Per condition, the comparison is underpowered (MDE80 6–13 pts
   after Holm), and the two significant conditions go in opposite directions.
3. **Clustering.** Permutation p values treat the 60 units as exchangeable and ignore clustering by net. With 3 nets,
   a net-level test cannot go below p = 0.25. The hierarchical CIs do reflect the net level. Every primary verdict
   holds on each net's own sign (P1 positive on 3/3 nets; P2 mixed: +3.7 / −1.7 / +1.0).
4. **Bit-check scope.** It covers 42 units × 3 arms (504 episodes per arm, all 14 conditions, all 3 nets), not all
   600 units. Because the code path, platform and seeds are identical and every column matched, I reused D42's rows
   for the other 558 units.
5. **The choice among configurations is weakly informed.** The eight screened configurations are within screening
   noise of each other. c5 was picked by the rule; any of them beat Frozen by 10–14 pts on the screening seeds.
6. **Nominal safety of the heuristic is not established.** It is −2.9 with a CI reaching −6.7. The ReS-RMA-v2 D42
   rows are also "not shown equivalent" under the hierarchical CI (+2.5, upper 90 % bound +5.9).
7. **Oracle-TM is a reference, not a ceiling.** Oracle-Paths ≥ Oracle-TM, and several per-condition shares are
   above 100 %.
8. **Platform.** PC 1 runs MuJoCo 3.10.0; the project pin is 3.17.0. This matches D42, so all X3 contrasts are
   within one platform.
9. **File format.** `src/nmc/controllers/rtma_heuristic.py` has CRLF line endings. The prereg hash was taken on the
   CRLF bytes. If git normalises line endings on commit or checkout, the recorded hash
   will no longer match the working copy, and `x3_runner.py` would then refuse to run. Re-verify with the LF→CRLF
   conversion in mind.
10. **The GIFs are selected, not typical.** In particular, the yaw GIF shows a heuristic win where ReS-RMA-v2 fails;
    on the full condition the two are tied.

## 8. Files and reproduction

New code (nothing shared was edited):
* `src/nmc/controllers/rtma_heuristic.py`: `HeuristicRTMAController`, `heuristic_e_hat`, `vertex_estimate`.
* `scripts/x3_runner.py`: resumable runner (bitcheck / screen / eval).
* `scripts/x3_prereg.py`, `scripts/x3_choose.py`, `scripts/x3_analysis.py`, `scripts/x3_gifs.py`,
  `scripts/x3_probe.py`, `scripts/x3_probe_analysis.py`.

Outputs, in `archive/X3_nav_heuristic_control/`:
* `preregistration.json/.sha256` and `choice.json/.sha256`;
* `PROGRESS.md`;
* `design/` (`feature_probe.npz`, `probe_summary.txt`);
* `bitcheck/`;
* `results/`: `screen.csv`, `eval_primary.csv`, `eval_optional.csv`, `units.csv`, `results.json`, `results.md`,
  `*.sessions.jsonl`;
* `figures/`: `fig_forest.png`, `fig_p2_res_vs_heuristic.png`, `fig_headroom.png`;
* `gifs/`: 3 GIFs, 2 strips, `replay_check.json`;
* `logs/`.

```
cd C:/Users/hapos/Desktop/thesis; export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE
PY=C:/Users/hapos/miniconda3/envs/nmc/python.exe
$PY scripts/x3_probe.py && $PY scripts/x3_probe_analysis.py        # exploratory probe
$PY scripts/x3_runner.py bitcheck --workers 14                     # D42 rows reproduced?
$PY scripts/x3_prereg.py                                           # (refuses if it exists)
$PY scripts/x3_runner.py screen --workers 14 && $PY scripts/x3_choose.py
$PY scripts/x3_runner.py eval --block primary --workers 14
$PY scripts/x3_runner.py eval --block optional --workers 14
$PY scripts/x3_analysis.py && $PY scripts/x3_gifs.py
```
All runner commands are resumable: re-issue the same command after an interruption.

**Line-ending note (added at commit).** The pre-registration hashes are of the Windows working-copy bytes on this PC.
`rtma_heuristic.py` and `scripts/x3_*.py` are pinned with `-text` in `.gitattributes`, so they stay byte-exact on any
OS. The older shared files (`snn_v2.py`, `go2_nav_env.py`, etc.) follow `core.autocrlf=true`. On a Linux checkout,
convert them to CRLF before running the hash check.
