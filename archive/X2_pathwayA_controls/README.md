# X2: Pathway A controls for D43 (heuristic, constant and oracle estimators) on the archived L9 walkers

_2026-12-08 ~03:00 → 04:58 EET · track X2 · PC 2 (Linux, MuJoCo 3.17.0) · shared machine (X1 used 4 workers at the same time) · nothing committed_

![forest](figures/fig_forest.png)

## TL;DR

* **Why.** D43 (`archive/LRTMA_locomotion`) reports that a spiking fault estimator (L-ReS-RMA, 0 weight writes) cuts
  task failure under weak legs by about 19 pts (mean of 9 shifts), which is 65 % of its oracle's gain. With
  `use_manifold=False`, every D43 adapter changes the action **only** through the hand-designed
  `physics_compensate_action` ("Pathway A"). The networks only supply `e_hat`. No D43 arm drove Pathway A with a
  simple hand-crafted estimator. D43 also used new, weaker base walkers.
* **Design.** Pre-registered (`preregistration.json`, sha `b15e2c59…`, 03:12:30). Screening choice locked in
  `choice.json` (sha `fa47a7eb…`, 03:50:29). The evaluation started 03:50:39.
  * Walkers: the archived L9 `t2c_sp` seeds 0–2.
  * Conditions, commands, episode length and metric: D43's Suite 1.
  * Eval seeds 75000–75039. They overlap no seed used in any archive.
  * Size: 5 arms × 10 conditions × 3 walkers × 40 blocks × 16 commands = **96,000 episodes**.
  * Unit: (walker, block), 120 units per cell. CIs are hierarchical: resample walkers, then blocks.
* **P1 (primary). Heuristic-A − Frozen, mean of 9 shifts: −18.6 pts [−21.6, −16.3]**, Holm p < 1e-3.
  * Task failure falls from 52.6 % to 34.0 %. The effect is negative on every walker seed (−18.0 / −21.7 / −16.2).
  * The estimator is one line of the existing reafference extractor, `e_leg = clip(1.5·underreach_rel, 0, 0.72)`,
    plus a yaw-slip ice channel. It has no training and no privileged information.
  * Per shift (Holm over 9):
    * **improves** on 7 shifts: weak_RL_0.6 −28.1, weak_FR_0.5 −26.8, weak_FL_0.5 −46.3, weak_FL_RL_0.6 −30.8,
      weak_FR_RL_0.55 −18.3, mid_stride_injury −10.5, payload_4kg −2.0;
    * n.s. on weak_RL_0.35 (−8.3 [−16.5, +3.4]);
    * **harms** ice_0.15 (+3.3 [+0.9, +5.8]).
* **Headroom share: Heuristic-A captures 76.9 % [66.8, 83.9] of Oracle-A's mean-9 gain (24.2 pts).**
  * D43's spiking L-ReS-RMA captured 65.5 %. Re-analysed hierarchically from D43's own rows, that is [55.6, 75.4].
  * **Indirect comparison**: different (weaker) walkers, a different PC, 96 iid units in D43.
  * The heuristic is at least as good. There is no evidence here that the learned spiking estimator adds anything over
    a one-line hand-crafted one, except possibly on ice (see the caveats).
* **P2 (primary). Heuristic-A − Constant-A (c = 0.2 on all legs), mean of 9: −3.1 pts [−4.0, −2.1]**, Holm p < 1e-3.
  The fault-specific estimator beats generic stiffening, but by little.
  * **Constant-A alone captures 64.2 % [54.4, 74.5]** of the oracle headroom (mean-9 Δ vs Frozen −15.6).
  * Where the heuristic is better (per shift, Holm over 9): weak front legs (FR −13.1, FL −12.7), FL+RL −5.5,
    ice −2.1.
  * Where Constant-A is better: weak_FR_RL_0.55 (+5.8) and payload (+1.8).
  * *Exploratory*: Constant-A at c = 0.3 had the best screening score but was excluded by the pre-registered nominal
    rule (by about one episode). On the eval seeds it **equals the heuristic on task failure** (H − C0.3 +1.5
    [−0.9, +3.4]; 83 % headroom share). It costs +2.0 pts of nominal failure and has more falls than the heuristic
    (−2.9 [−5.8, −0.7] in the heuristic's favour). **Most of the "adaptation" effect on these walkers is reproduced by a
    fixed, fault-agnostic stiffness boost.**
* **Nominal safety** (TOST ±5 on `none`): Heuristic-A +0.2 (90 % CI [−0.3, +0.7]), Constant-A +1.1, Oracle-A 0.0.
  All three are equivalent.
* **Heading drift** (weak_RL_0.6, forward commands, survived episodes, signed ω_z − c):
  * Frozen +0.097 rad/s, Heuristic-A +0.011, Oracle-A +0.002, Constant-A +0.089 rad/s.
  * Heuristic − Frozen: −0.086 [−0.115, −0.061].
  * Generic stiffening does **not** remove the leftward drift; the leg-specific boost does.
* **Closed-loop parity.** The torch threshold-manifold path (D43's adapter path) and the native NumPy walker are
  TOST-equivalent in every condition (mean-9 −0.1, 90 % CI [−0.6, +0.5]). Open-loop action difference: ~1e-9, with
  rare spike flips on walker 2.
* **GIFs.** 4 GIFs × 4 arms, and **16/16 replayed panels equal the logged rows**.
  * The weak leg (tinted red) visibly buckles at the moment the frozen walker falls.
  * The boost does not change the visible gait shape. Its signature is a level trunk and less drift.
  * They also show a real heuristic failure: its yaw-slip "ice" channel fires during a weak-front-leg sprint and the
    damping drops the robot at 4.7 s.

## 1. Question and audit context

The audit of D43 found two things:
* **(a) Pathway A does all the acting.** With `use_manifold=False` every adapter arm acts only through
  `physics_compensate_action` (`lrtma.py` ~247–286). That function applies, per leg, a gain-scheduled restoring term
  `0.85·(1/ĝ − 1)·(PD tracking error)` plus ice damping. No arm tested Pathway A driven by a simple estimator.
* **(b) D43's base walkers were weaker** than the archived `t2c_sp`. D43 Frozen weak_FR_0.5 task failure was 68.8 %;
  here it is 37.0 % for the archived walker on the same protocol (falls 68.8 % vs 32.8 %).

An exploratory audit pilot (2 seeds per command) suggested that a hand-crafted estimator gets 56–69 % of the oracle
headroom. X2 is the proper pre-registered version of that check.

## 2. Design (all fixed in `preregistration.json` before screening)

* **Walkers.** `data/l9_final/t2c_sp_s{0,1,2}.pt`. Their sha256 values (`a732d25d…`, `1b26b039…`, `9c7f6536…`) equal
  the L-B, L-C2, L-C3 and L-C4 preregistrations.
* **Conditions.** D43's 10 Suite-1 conditions, imported from `scripts/lrtma_eval.py` (`LOCO_CONDS`,
  `apply_cond_to_batch`) and run on `lrtma_collect.PerEnvBodyShiftBatch`:
  * none;
  * single weak legs: weak_RL_0.6, weak_FR_0.5, weak_FL_0.5, weak_RL_0.35;
  * dual weak legs: weak_FL_RL_0.6, weak_FR_RL_0.55;
  * mid_stride_injury: healthy, then RL × 0.5 from 5 s, then FR × 0.5 from 12 s;
  * ice_0.15;
  * payload_4kg.
  * A weak leg has kp, kd and torque limit × g.
* **Commands, episode and metric.**
  * 16 commands (10 canonical + 6 novel).
  * 1000 steps (20 s) per episode.
  * Task failure = fell OR planar error > 0.35 m/s (steps 100–L), on all episodes. This is D43's, L9b's and L-B's
    metric.
* **Seeds.**
  * Exploratory feature probe: 74900–74903.
  * Screening: 74000–74007 (8 blocks).
  * Evaluation: 75000–75039 (40 blocks).
  * A block is the 16 commands with one reset seed (D43's convention).
  * Disjointness check: I scanned every seed-named column in `archive/**/*.csv|jsonl(.gz)` (34,588 distinct values)
    and every prereg/README range. Nothing uses 74000–79999 except the L9 demo 77000–77019.
* **Arms.** All arms except Frozen-native run D43's adapter path:
  `ThresholdManifoldPopSAN(walker).step_norm(x, state, z=None)` → `physics_compensate_action(a, obs, e, phys_scale=0.85)`.
  `lrtma.py` is imported, not edited.

| arm | e fed to Pathway A |
|---|---|
| Frozen-native | (no Pathway A; NumPy `NpPopSAN`, D43's Frozen path) – parity reference |
| **Frozen-TM** (primary reference) | e = 0 (Pathway A's exact-zero point) |
| **Heuristic-A** | `e[:4] = clip(k_w·underreach_rel, 0, 0.72)`, with underreach_rel = reafference[24:28]/1.5 (cross-leg signed-underreach contrast); `e[4] = clip(k_i·slip_w_ratio, 0, 1)` (reafference[30]); `e[5] = 0`. Pathway A's deadzones (0.14 legs, 0.30 ice) unchanged. |
| **Constant-A** | `e[:4] = c` on all four legs at every step; no ice and no payload term |
| **Oracle-A** | true `shift_to_e_body` at every step (= D43 L-Oracle-TM with `use_manifold=False`) |

* **Ice feature.** Chosen from the exploratory probe (`results/design/feature_probe.jsonl`, `logs/feature_probe.log`)
  before the prereg.
  * The planar slip ratio is not ice-specific: weak legs give 0.10–0.34, ice gives 0.30.
  * The yaw slip ratio is: ice 0.98, ≤ 0.40 elsewhere, 0.15 nominal.
* **Screening grid.** Heuristic k_w ∈ {1, 1.5, 2, 3, 4} × k_i ∈ {0, 0.4, 0.6}; Constant c ∈ {0.15, 0.2, 0.3, 0.4, 0.5}.
* **Mechanical rule** (`x2_choose.py`, the same for both families):
  1. Eligible: nominal failure ≤ Frozen-TM's + 2 pts.
  2. Pick the lowest mean task failure over the 9 shifts.
  3. Ties (≤ 0.1 pt) go to the smaller gain.
* **Statistics** (`x2_analysis.py`, hashed in the prereg):
  * Unit = (walker, block): the mean over 16 commands, 120 units per cell, paired across arms.
  * 95 % CI: hierarchical bootstrap (walkers, then blocks within walker; 10,000 reps; the same resamples for every
    contrast).
  * p: sign-flip permutation on the 120 unit differences (20,000 flips), Holm within each family.
  * Verdict "improves/harms" needs Holm p < 0.05 **and** a 95 % CI that excludes 0.
  * TOST ±5 pts via the 90 % CI.
  * Families:
    * A = {P1 H−F mean-9, P2 H−C mean-9} (Holm 2);
    * B = H−F per shift (Holm 9);
    * secondary: H−C, C−F, O−F, O−H per shift (Holm 9 each), falls, nominal TOST, drift, parity.

## 3. Results

### 3a. Rates (task failure % / falls %; 1,920 episodes per cell)

| condition | Frozen-native | **Frozen-TM** | **Heuristic-A** | **Constant-A** (c 0.2) | **Oracle-A** | Const 0.3 *(expl.)* | Heur. k_i=0 *(expl.)* |
|---|---|---|---|---|---|---|---|
| none | 0.5 / 0.4 | 0.5 / 0.4 | 0.7 / 0.6 | 1.6 / 1.3 | 0.5 / 0.4 | 2.5 / 2.5 | 0.6 / 0.5 |
| weak_RL_0.6 | 38.7 / 28.5 | 38.6 / 28.1 | 10.5 / 4.4 | 6.7 / 6.2 | 8.5 / 4.4 | 3.5 / 3.2 | 9.0 / 4.4 |
| weak_FR_0.5 | 37.0 / 32.8 | 37.0 / 32.9 | 10.2 / 7.1 | 23.3 / 21.0 | 7.8 / 2.2 | 22.5 / 21.7 | 9.8 / 7.1 |
| weak_FL_0.5 | 65.8 / 62.4 | 65.8 / 62.3 | 19.5 / 4.0 | 32.2 / 31.6 | 14.2 / 6.9 | 22.0 / 21.7 | 15.7 / 5.2 |
| weak_RL_0.35 | 84.4 / 66.2 | 84.8 / 66.2 | 76.5 / 66.2 | 83.0 / 68.9 | 76.5 / 66.2 | 76.9 / 64.8 | 76.2 / 65.2 |
| weak_FL_RL_0.6 | 68.0 / 62.2 | 67.7 / 62.0 | 36.8 / 31.4 | 42.3 / 40.6 | 17.7 / 9.9 | 32.3 / 29.9 | 38.8 / 33.9 |
| weak_FR_RL_0.55 | 35.8 / 23.5 | 36.1 / 23.4 | 17.8 / 10.5 | 12.0 / 5.9 | 24.0 / 11.5 | 5.7 / 4.0 | 18.3 / 11.5 |
| mid_stride_injury | 49.3 / 46.5 | 48.6 / 45.2 | 38.1 / 33.9 | 37.3 / 36.7 | 27.2 / 20.3 | 28.1 / 27.9 | 37.0 / 34.2 |
| ice_0.15 | 86.1 / 85.0 | 85.8 / 84.4 | 89.2 / 82.8 | 91.3 / 91.1 | 70.5 / 42.0 | 94.7 / 94.6 | 93.0 / 92.7 |
| payload_4kg | 9.0 / 8.9 | 9.1 / 9.0 | 7.1 / 7.1 | 5.3 / 5.2 | 9.1 / 9.0 | 6.1 / 5.9 | 7.4 / 7.4 |
| **mean of 9 shifts** | 52.7 / 46.2 | **52.6 / 45.9** | **34.0 / 27.5** | **37.0 / 34.2** | **28.4 / 19.2** | 32.4 / 30.4 | 33.9 / 29.1 |

![rates](figures/fig_rates.png)

### 3b. Primary contrasts (task failure, pts, 95 % hierarchical CI; Holm)

| | contrast | Δ | 95 % CI | Holm p | per walker seed | verdict |
|---|---|---|---|---|---|---|
| P1 | Heuristic-A − Frozen-TM, mean-9 | **−18.6** | [−21.6, −16.3] | 1e-4 (min. attainable ×2) | −18.0 / −21.7 / −16.2 | improves |
| P2 | Heuristic-A − Constant-A, mean-9 | **−3.1** | [−4.0, −2.1] | 1e-4 | −4.0 / −2.2 / −3.0 | improves |

Falls: P1 −18.5 [−19.7, −17.1]; P2 −6.7 [−8.5, −4.6].

**Per shift** (Δ task failure, 95 % CI; Holm over 9 within each column; ✓ improves, ✗ harms, · n.s.):

| shift | H − F | C − F | O − F | H − C |
|---|---|---|---|---|
| weak_RL_0.6 | −28.1 [−35.2, −22.7] ✓ | −32.0 [−34.3, −29.6] ✓ | −30.2 [−33.6, −27.2] ✓ | +3.9 [−1.6, +7.7] · |
| weak_FR_0.5 | −26.8 [−30.9, −22.8] ✓ | −13.6 [−20.4, −5.3] ✓ | −29.2 [−32.7, −26.0] ✓ | −13.1 [−21.5, −7.1] ✓ |
| weak_FL_0.5 | −46.3 [−56.8, −34.3] ✓ | −33.6 [−44.5, −25.4] ✓ | −51.6 [−62.7, −41.2] ✓ | −12.7 [−17.0, −8.6] ✓ |
| weak_RL_0.35 | −8.3 [−16.5, +3.4] · | −1.8 [−4.4, +0.4] · | −8.3 [−16.1, +0.5] · | −6.5 [−16.5, +7.7] · |
| weak_FL_RL_0.6 | −30.8 [−33.9, −27.4] ✓ | −25.4 [−31.8, −20.7] ✓ | −50.0 [−54.2, −44.8] ✓ | −5.5 [−8.8, −1.9] ✓ |
| weak_FR_RL_0.55 | −18.3 [−27.2, −12.7] ✓ | −24.1 [−31.8, −16.7] ✓ | −12.1 [−15.6, −7.8] ✓ | +5.8 [+2.6, +9.7] ✗ |
| mid_stride_injury | −10.5 [−15.1, −6.9] ✓ | −11.2 [−14.1, −8.6] ✓ | −21.4 [−26.0, −17.9] ✓ | +0.7 [−2.0, +3.0] · |
| ice_0.15 | **+3.3 [+0.9, +5.8] ✗** | +5.5 [+2.3, +9.0] ✗ | −15.4 [−18.1, −12.9] ✓ | −2.1 [−4.3, −0.1] ✓ |
| payload_4kg | −2.0 [−4.3, −0.2] ✓ | −3.8 [−7.2, −1.0] ✓ | 0.0 (identical) · | +1.8 [+0.1, +3.5] ✗ |

* Holm p ≤ 0.0005 for every ✓/✗ cell except: H−F ice 0.001, H−F payload 0.0025, H−C ice 0.03, H−C payload 0.01.
* On weak_RL_0.35 the permutation p is small (0.0004), but the hierarchical CI crosses 0. One walker goes the other
  way (−16.7 / +3.6 / −11.7). By the pre-registered rule this is **n.s.**
* Oracle − Heuristic, mean-9: −5.6 [−8.1, −4.0]. Most of the remaining gap is dual-leg FL+RL (−19.2), ice (−18.7) and
  mid-stride injury (−10.9).

### 3c. Headroom shares (task failure; the share of Oracle-A − Frozen-TM)

![headroom](figures/fig_headroom.png)

| | mean-9 share | 95 % CI |
|---|---|---|
| **Heuristic-A** | **76.9 %** | [66.8, 83.9] |
| Constant-A (c 0.2) | 64.2 % | [54.4, 74.5] |
| Constant 0.3 *(exploratory)* | 83.2 % | [76.0, 91.7] |
| Heuristic k_i = 0 *(exploratory)* | 77.1 % | [63.2, 86.5] |
| D43 L-ReS-RMA *(indirect: D43 walkers/PC)* | 65.5 % | [55.6, 75.4] (my hierarchical re-analysis of `eval_loco.csv`, `results/d43_reanalysis_exploratory.json`) |

* On falls: Heuristic 69.0 % [64.1, 73.1], Constant 44.0 % [37.4, 53.4].
* Per shift (exploratory), Heuristic-A captures:
  * RL 0.6: 93 %;
  * FR 0.5: 92 %;
  * FL 0.5: 90 %;
  * FL+RL: 62 %;
  * FR+RL: 151 %;
  * mid-stride: 49 %;
  * ice: −22 %;
  * RL 0.35: unstable (headroom 8 pts).
* **Oracle-A is not a ceiling.** On weak_FR_RL_0.55, both Heuristic-A and Constant-A beat it (shares 151 % and 199 %).
  On weak_RL_0.6, Constant-A is 106 %. Boosting both diagonal legs by their true deficits is worse than boosting only
  RL (which is what the heuristic does: its FR estimate is 0.06 there) or boosting all legs a little. "Share of oracle
  headroom" is therefore a share of a reference, not of a maximum.

### 3d. Secondary

* **Nominal safety** (`none`, TOST ±5, 90 % CI): all three are equivalent.
  * H − F +0.2 [−0.3, +0.7];
  * C − F +1.1 [+0.4, +1.9];
  * O − F 0.0;
  * (expl.) C0.3 − F +2.0 [+1.2, +2.9].
* **Survived-only forward heading drift** (signed mean ω_z − c_ωz, fwd 0.3/0.6/0.8/1.0, episodes that did not fall):

| | Frozen-TM | Heuristic-A | Constant-A | Oracle-A |
|---|---|---|---|---|
| weak_RL_0.6 (pre-registered) | +0.097 (n 477) | **+0.011** (n 475) | +0.089 (n 477) | +0.002 (n 476) |
| Δ vs Frozen-TM [95 % CI] | | **−0.086 [−0.115, −0.061]** | −0.008 [−0.016, −0.003] | −0.095 [−0.118, −0.056] |
| weak_FR_0.5 (expl.) | −0.001 (n 273) | −0.037 (n 395) | +0.016 (n 330) | −0.050 (n 458) |
| none | +0.008 | +0.008 | +0.008 | +0.008 |

  * The weak rear-left leg turns the frozen walker left (L-B saw the same: +0.12 on fwd 0.6). The heuristic removes
    that drift. A constant all-leg boost does not, so this is the clearest **fault-specific** benefit.
  * weak_FR_0.5: both the heuristic and the oracle over-correct slightly to the right.
  * Survivor sets differ in size between arms, so the comparisons on weak_FR / weak_FL are confounded by
    survivorship. weak_FL_0.5 is omitted: only 50 frozen survivors.
  * D43-style drift (mean |ω_z − c| over all fwd episodes) on weak_RL_0.6: Frozen 0.100, Heuristic 0.026,
    Oracle 0.030, Constant 0.089.
* **Parity Frozen-TM − Frozen-native:** TOST ±5 holds in all 10 conditions (largest |Δ| 0.7 pts; mean-9 −0.1, 90 % CI
  [−0.6, +0.5]).
  * Open loop (`results/parity_openloop.json`): mean |Δa| is 1e-9 on walkers 0–1 and 3e-4 on walker 2 (occasional
    spike flips). Closed-loop trajectories therefore diverge episode by episode, but the rates do not.
  * So routing the walker through D43's torch adapter path does not by itself change performance.
* **Estimator diagnostics (exploratory; `figures/fig_estimator.png`):**
  * The heuristic's weak-leg estimate is close to the truth on single-leg faults: RL 0.6 → 0.42 (truth 0.40);
    FR 0.5 → 0.46; RL 0.35 → 0.68 (truth 0.65). It over-reads FL 0.5 (0.64).
  * It **halves dual-leg faults** (FL+RL → 0.24 / 0.32, truth 0.40), because the contrast is taken against the median
    leg. It **misses FR in the diagonal FR+RL fault** (0.06).
  * On ice it boosts legs spuriously (0.12–0.15, boost on 77 % of steps).
  * On `none` it boosts on 7 % of steps (mean |Δa| 0.001, vs 0.042 for Constant-A).
  * Its ice channel fires (≥ 0.30) on 19–34 % of alive steps under weak legs (false positives) and on 78 % on ice.

  ![estimator](figures/fig_estimator.png)

### 3e. Exploratory follow-ups (not in any pre-registered family)

1. **Constant c = 0.3** (`x2_explore.py`, `results/explore_c03_analysis.json`).
   * Decided after screening and before any eval row was seen: it had the best screening S9 (32.4 %) but failed the
     nominal rule (2.60 % vs the 2.26 % limit, about one episode in 384).
   * On the eval seeds: mean-9 −20.2 [−23.9, −17.1] vs Frozen.
   * **Heuristic − C0.3 = +1.5 [−0.9, +3.4]** on task failure (no detectable advantage for the estimator).
   * Falls: heuristic better by −2.9 [−5.8, −0.7].
   * C0.3 costs +2.0 pts nominal failure and is the worst arm on ice (94.7 %).
   * So P2's positive verdict depends on the pre-registered nominal constraint, which removed the strongest constant
     level.
2. **Heuristic with the ice channel off** (k_i = 0; `x2_explore_ki0.py`, `results/explore_ki0_analysis.json`).
   * Decided **after** seeing the GIFs (false ice damping).
   * The ice channel's net effect on mean-9 task failure is 0.0 [−0.9, +0.9]: it helps on ice (−3.9) and costs
     slightly under weak legs (FL 0.5 +3.8, RL 0.6 +1.5).
   * Without it, the heuristic harms ice by +7.2 (spurious leg boosts on slippery ground).
3. **D43 re-analysis** (`x2_d43_reanalysis.py`): D43's own mean-9 numbers with a hierarchical CI.
   * L-ReS-RMA − Frozen: −19.3 [−23.6, −15.3].
   * Oracle: −29.5 [−33.7, −25.6].
   * Share: 65.5 % [55.6, 75.4].

### 3f. Screening and choice (`choice.json`, `figures/fig_screen.png`)

Frozen-TM on screening: S9 52.7 %, N0 0.26 % → eligibility limit N0 ≤ 2.26 %.

| config | S9 % | N0 % | | config | S9 % | N0 % |
|---|---|---|---|---|---|---|
| H k_w1 k_i0/0.4/0.6 | 37.0 / 37.0 / 36.5 | 0.5 / 0.5 / 0.0 | | C 0.15 | 41.1 | 0.8 |
| H k_w1.5 k_i0/0.4/**0.6** | 33.9 / 33.6 / **33.5** | 0.3 / 0.3 / 0.8 | | **C 0.2** | **37.2** | 0.8 |
| H k_w2 | 34.7 / 35.0 / 35.6 | 0.5 / 0.5 / 0.3 | | C 0.3 | 32.4 | 2.6 (excluded) |
| H k_w3 | 38.1 / 37.9 / 39.3 | 5.7 / 6.5 / 6.5 (excl.) | | C 0.4 | 33.6 | 4.7 (excl.) |
| H k_w4 | 40.9 / 41.6 / 42.1 | 17.7 / 16.2 / 13.0 (excl.) | | C 0.5 | 37.4 | 8.3 (excl.) |

* Chosen: Heuristic k_w 1.5, k_i 0.6; Constant c 0.2. No fallback was needed.
* Gains of 3 or more make the heuristic over-boost healthy legs and break the nominal gait (6–18 % failure).

## 4. GIFs (looked at frame by frame; strips at full resolution)

* **Episode selection** (pre-registered, mechanical, `x2_render.py --pick`): the first episode in the order walker 0→2,
  block 0→39, command order, where:
  * *rescue*: Frozen-TM fell and Heuristic-A did not;
  * *all fail*: all four arms have task_fail = 1.
* **Replay.** Each panel re-runs the whole 20-block eval job and renders the env kinematically from recorded qpos. The
  replayed row equals the logged row on every outcome field in **16/16 panels** (`gifs/*_replay.json`).
* **Panel layout:**
  * chase camera behind and beside the trunk (smoothed heading);
  * weak-leg geoms tinted red;
  * top-left bars: e fed to Pathway A (FR FL RR RL ice; orange = above Pathway A's deadzone, blue tick = truth);
  * inset: trunk path in the start frame (red = actual, grey = commanded).
* **Files.** The GIFs are downsized (60 %, every 2nd frame, 32 colours, ~1.3–1.5 MB). Full-resolution copies are in
  `data/x2_gifs_full/` (not committed).

1. **`weak_FR_0.5_rescue.gif`**: walker 0, seed 75000, yawR 0.8 (turn right in place).
   ![FR rescue](gifs/weak_FR_0.5_rescue.gif)
   * **Frozen** turns but its trunk wanders in loops (inset). At 13–13.7 s the trunk dips at the front right (h 0.25 m),
     the red FR leg folds under the body, and it **falls at 13.9 s**, rolling onto the weak side.
   * **Heuristic-A**: the FR bar rises to ≈ 0.5 within ~2 s (truth 0.5), the other legs stay at 0, and the ice bar
     stays low. It turns on the spot with a tight path, trunk level at 0.30 m: OK, xy 0.11.
   * **Constant-A** (all bars 0.2) survives (OK, xy 0.11) but loops like frozen.
   * **Oracle-A** looks like the heuristic: OK, xy 0.10.
2. **`weak_FR_0.5_allfail.gif`**: walker 0, seed 75000, fwd 1.0.
   * **Frozen** curves right (towards the weak leg) and falls at 16.5 s.
   * **Heuristic-A falls first, at 4.7 s.** Its FR estimate has barely started (≈ 0.03). Its yaw-slip **ice channel
     ramps to full** (orange) during the sprint, so Pathway A damps every action by up to 35 %. The trunk sinks
     (0.26 m at 4 s) and the robot collapses. This is a heuristic-specific failure; it motivated exploratory
     follow-up 2.
   * **Constant-A** curves right and falls at 15.4 s.
   * **Oracle-A** stays up but hooks right at the end: task fail on speed, xy 0.45.
3. **`weak_FL_RL_0.6_rescue.gif`**: walker 0, seed 75000, fwd 0.6 (unseen-in-D43 dual fault). The camera shows the
   weak left side.
   * **Frozen** curves left, sags and **falls at 19.0 s**.
   * **Heuristic-A** (FL and RL bars ≈ 0.24, under the 0.40 truth; ice bar intermittently grey/orange) also curves
     left but survives: OK, xy 0.28.
   * **Constant-A** survives with a similar left curve: OK, xy 0.27.
   * **Oracle-A** has the straightest path: OK, xy 0.30.
4. **`weak_FL_RL_0.6_allfail.gif`**: walker 0, seed 75000, fwd 1.0.
   * **Frozen** rolls over onto its left side at **4.5 s**: the left legs give way between 4.0 and 4.3 s (h 0.27 → 0.21).
   * **Constant-A** falls at 12.0 s.
   * **Heuristic-A** and **Oracle-A** stay upright for 20 s but move far too slowly (xy 0.63 / 0.67). The heuristic's
     ice channel is lit for long stretches, which damps its stride.

**Is the weak leg visibly weak?**
* Yes at the moment of failure: the red leg folds and the trunk dips or rolls towards it (strips, rows 5–6 of the FR
  rescue; rows 3–4 of the FL+RL fail).
* It is also visible in the paths: drift and curving towards the weak side.
* During normal walking the weak leg is not obviously different by eye.

**Does the boost look like stiffening?**
* Not visibly in the gait: Pathway A adds a term proportional to the PD tracking error, so no posture change is
  expected.
* What is visible is the outcome: a level trunk (0.29–0.31 m vs a sagging frozen trunk before the fall), and turns or
  forward walking without the drift loops.
* The constant boost survives in several episodes where frozen falls, but keeps frozen's curved or looping path. This
  matches the drift numbers (stiffening prevents collapse; only the leg-specific boost straightens the gait).

## 5. Hashes, timing, resources

| item | sha256 | time (EET) |
|---|---|---|
| `preregistration.json` | `b15e2c59adeeb8e5544b3a6b2d7516073d5b46e766d05eaee48aff08a03d9764` | written 03:12:30; `screen.jsonl` created 03:12:46 |
| `choice.json` | `fa47a7eb9494e0b3c0a24f2ba9989ea763268718a574663e92de6893ae02c817` | written 03:50:29 (screen finished 03:50:18) |
| `results/eval.jsonl` (uncompressed) | `e768035e7f9d372464ec075d693b31f7f4eb41f4dbf404f0cd5f55e10e796583` | created 03:51:13 (launch 03:50:39), done 04:25:34 |
| `results/screen.jsonl` | `f5abc1eb…be7b` (= choice.json `source_sha256`) | 03:12:46–03:50:18 |
| exploratory `eval_explore_c03.jsonl` / `eval_explore_ki0.jsonl` | `26002b1f…295a` / `ce1da9b2…805d` | 04:25:49–04:35:49 / 04:45–04:52:59 |
| walkers `t2c_sp_s0/1/2.pt` | `a732d25d…`, `1b26b039…`, `9c7f6536…` (= L-B prereg) | |

* **Hashes.** All 17 files hashed in the prereg (X2 scripts, `lrtma.py`, `lrtma_eval.py`, `lrtma_collect.py`,
  `mujoco_walker.py`, `np_popsan.py`, `l9_io.py`, `l9_protocol.py`, `popsan_actor.py`, walkers) were re-verified
  unchanged after the evaluation. The uncompressed raw sha256 values are in `logs/raw_sha256_uncompressed.txt`.
* **No shared module was touched.** `git diff HEAD -- src scripts/lrtma_*` is empty. All X2 code is in new files
  (`scripts/x2_*`). For this reason no L9 bit-identity re-run was needed.
* **Internal checks:**
  * Pathway A with e = 0, Constant c = 0.1 (below the deadzone) and Oracle on `none` all reproduce Frozen-TM rows
    exactly.
  * Recording qpos does not change outcomes.
  * Every paired Δ equals the difference of pooled rates.
  * Every job has 320 (eval) or 128 (screen) rows, with no duplicates.
* **Resources.**
  * Workers: 4 → 3 during the screen, 3 → 4 during the eval; ≤ 4 at all times. `OMP_NUM_THREADS=1`.
  * **RSS budget exceeded twice** (`logs/rss_monitor.log`):
    * 5.3–5.5 GB for ~1 min at 03:14 (4 workers + my parity check);
    * **5.2–7.4 GB for ~10 min (03:19–03:29)**: worker RSS grew from 1.2 to 2.4 GB per process.
  * I diagnosed the growth as glibc heap fragmentation from creating a new MjModel/MjData batch per job: `malloc_trim`
    in a test process held RSS flat. I fixed it without code changes, by restarting with
    `MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072 MALLOC_ARENA_MAX=2`.
  * After the fix, peak X2 RSS was 4.3 GB (eval, 4 workers × 320 envs). Available RAM was ≥ 18 GB whenever I sampled it (`free -m`).
  * Restarts (resume; completed jobs are skipped): screen 03:14:53 (4 → 3 workers) and 03:30:00 (malloc settings);
    eval 03:53:44 (3 → 4 workers). Each kill used exact PIDs. Afterwards every job was complete (all 128/320 rows),
    with no partial or duplicate jobs.
* **Wall time.** Screen ≈ 38 min (80,640 episodes). Eval ≈ 35 min (96,000 episodes). Exploratory arms 2 × ~10 min
  (2 × 19,200 episodes). GIFs ~7 min.

## 6. Caveats and deviations (honest list)

1. **The D43 comparison is indirect.**
   * Different walkers: D43's fresh walkers are weaker, so the oracle headroom is 29.5 there vs 24.2 here.
   * Different PC; D43 used 2 reset seeds and episodes as iid units.
   * D43's checkpoints are not on this PC, so L-ReS-RMA could not be run on the archived walkers. The question "does
     the learned estimator beat the heuristic on the *same* walkers" stays open. What X2 shows is that a one-line
     heuristic driving the same Pathway A reaches a share at least as large as D43 reported.
2. **Pathway A version.** The current `lrtma.py` (git HEAD, sha `e80ee8d8…`) differs from the hash in D43's prereg
   (`22508d5e…`). The VSR push-recovery code was added later. I could not verify that `physics_compensate_action` is
   byte-identical to the version D43 evaluated, because there is no history before the single commit.
3. **Oracle-A is not an upper bound** (shares > 100 % on FR+RL; Constant ≥ Oracle on RL 0.6). Headroom shares should be
   read as "relative to D43's oracle reference".
4. **Generic stiffening explains most of the effect.**
   * Constant c 0.2: 64 % share.
   * Exploratory c 0.3: 83 %, equal to the heuristic on task failure.
   * P2 ("heuristic beats constant") holds for the pre-registered constant, but the margin is small (−3.1) and
     depends on the nominal-safety rule that excluded c 0.3.
   * The fault-specific value of the estimator is concentrated in three places: weak front legs (−13 vs C0.2, −12 vs
     C0.3 on FR), heading drift, and falls.
5. **Ice.** The heuristic harms ice (+3.3). D43's learned L-ReS-RMA reported large fall reductions on ice (84 → 56 %)
   on its own walkers. Ice is the one place where D43's learned estimator may genuinely beat a heuristic (indirect).
6. **Permutation p values ignore walker clustering.** With 3 walkers, a walker-level test has a minimum p of 0.25. The
   unit-level sign-flip p is anti-conservative when walkers disagree (weak_RL_0.35). The verdict rule therefore also
   requires the hierarchical CI to exclude 0. Per-seed Δs are reported everywhere. The bootstrap is coarse in the
   seed dimension.
7. **Ice feature chosen from a design probe** (seeds 74900–74903, Frozen-TM only, declared in the prereg). The probe
   chose the feature, not a gain.
8. **Payload.** Pathway A has no payload term, so Oracle-A = Frozen-TM exactly on payload, and payload is excluded
   from per-shift shares. The small heuristic/constant gains on payload come from leg boosts that the payload fault
   does not call for.
9. **Survivorship.** Survived-only drift compares different survivor sets. It is used as pre-registered for
   weak_RL_0.6, where survivor counts are almost equal (477/475/477/476).
10. **Deviations.**
    * (i) Screen and eval restarts and the RSS excursion (§5).
    * (ii) Two exploratory arms were added: c 0.3 (after screening) and k_i 0 (after the GIFs). Both are labelled and
      kept out of the families.
    * (iii) GIF files were downsized after rendering; full-resolution copies are kept outside the archive.
    * (iv) `x2_figures.py` axis labels were adjusted after the first render (presentation only).

## 7. Files

* **Locks:** `preregistration.json/.sha256`, `choice.json/.sha256`.
* **`results/`:**
  * `eval.jsonl.gz`: 96,000 per-episode rows, with e-estimate diagnostics, boost/ice-on fractions and mean |Δa|;
  * `screen.jsonl.gz`: 80,640 rows;
  * `eval_explore_c03.jsonl.gz`, `eval_explore_ki0.jsonl.gz`;
  * `analysis.json` (every contrast, verdict, share, drift, diagnostic, per-command table);
  * `explore_c03_analysis.json`, `explore_ki0_analysis.json`, `d43_reanalysis_exploratory.json`,
    `parity_openloop.json`;
  * `design/feature_probe.jsonl`.
* **`figures/`:** `fig_rates.png`, `fig_forest.png`, `fig_headroom.png`, `fig_estimator.png`, `fig_screen.png`.
* **`gifs/`:** 4 GIFs, plus full-resolution `_strip.png` and `_replay.json` for each.
* **`logs/`:** feature probe, screen, choose, eval, analysis, exploratory runs and analyses, parity, render, RSS
  monitor, uncompressed raw hashes.
* **Code (new, `scripts/`):**
  * `x2_pathwayA.py` (arms + job runner);
  * `x2_launch.py`, `x2_choose.py`, `x2_analysis.py`, `x2_prereg.py`, `x2_probe.py`;
  * `x2_render.py`, `x2_figures.py`, `x2_parity.py`;
  * `x2_explore.py`, `x2_explore_ki0.py`, `x2_explore_analysis.py`, `x2_d43_reanalysis.py`;
  * `x2_rss_monitor.py`.
* **Not committed:** `data/x2_gifs_full/`.

## 8. Reproduce

```bash
cd thesis; export OMP_NUM_THREADS=1 MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072 MALLOC_ARENA_MAX=2
PY=.venv/bin/python; A=archive/X2_pathwayA_controls
$PY scripts/x2_probe.py $A/results/design/feature_probe.jsonl          # exploratory design probe
$PY scripts/x2_prereg.py                                               # refuses to overwrite
$PY scripts/x2_launch.py screen --workers 3
gunzip -k $A/results/screen.jsonl.gz; $PY scripts/x2_choose.py $A/results/screen.jsonl   # refuses to overwrite
$PY scripts/x2_launch.py eval --workers 4
gunzip -k $A/results/eval.jsonl.gz; $PY scripts/x2_analysis.py $A/results/eval.jsonl $A/results/analysis.json
$PY scripts/x2_figures.py
$PY scripts/x2_parity.py $A/results/parity_openloop.json
$PY scripts/x2_explore.py 3;     $PY scripts/x2_explore_analysis.py                       # Constant 0.3 (expl.)
$PY scripts/x2_explore_ki0.py 4; $PY scripts/x2_explore_analysis.py Heuristic-ki0-expl ki0
$PY scripts/x2_d43_reanalysis.py archive/LRTMA_locomotion/eval_loco.csv $A/results/d43_reanalysis_exploratory.json
for c in weak_FR_0.5 weak_FL_RL_0.6; do for p in rescue allfail; do
  MUJOCO_GL=egl $PY scripts/x2_render.py --cond $c --pick $p --out $A/gifs/${c}_${p}.gif; done; done
```

## 9. Proposed text for the lead (not applied)

**D43 amendment (draft).** *Amendment 2026-12-08 (X2, `archive/X2_pathwayA_controls/`, prereg `b15e2c59…`, choice
`fa47a7eb…`; archived L9 `t2c_sp` × 3 seeds, D43 Suite 1, 96,000 episodes, hierarchical CIs).*

* **What changes the action.** In D43's locked configuration (`use_manifold=False`), the networks only estimate the
  fault. All actuation comes from the hand-designed Pathway A.
* **A one-line hand-crafted estimator is enough.** Driving Pathway A with the existing reafference extractor's
  underreach contrast (`e_leg = clip(1.5·underreach_rel, 0, 0.72)`, plus a yaw-slip ice channel; no training, no
  privileged information) cuts task failure by **−18.6 pts [−21.6, −16.3]** (mean of 9 shifts). That is
  **76.9 % [66.8, 83.9]** of the oracle's gain, versus 65.5 % [55.6, 75.4] for D43's L-ReS-RMA (indirect: different
  walkers and PC). It is nominally safe (+0.2 pts, TOST ±5) and removes the weak-RL heading drift
  (+0.097 → +0.011 rad/s).
* **Generic stiffening gets most of the way.** A constant all-leg Pathway A boost (c 0.2) already captures 64 %.
  The exploratory c 0.3 reaches 83 % (equal to the heuristic on task failure, at +2 pts nominal failure).
  * The fault-specific estimator adds −3.1 [−4.0, −2.1] pts over the pre-registered constant.
  * That gain is mostly on weak front legs, heading drift and falls.
* **The oracle is not a ceiling.** On the diagonal FR+RL fault, the constant and the heuristic both beat Oracle-A.
* **What D43 can and cannot claim.** D43's locomotion gains should therefore be attributed to Pathway A (a
  gain-scheduled PD-error boost) rather than to spiking latent inference. The spiking estimator's contribution beyond
  a hand-crafted one is **not demonstrated** on the archived walkers. Two things remain open:
  * ice, where the heuristic fails (+3.3) and D43 reported gains;
  * a same-walker head-to-head of L-ReS-RMA vs Heuristic-A, which needs D43's checkpoints from the other PC.
* **Methods corrections.** The "65 % of oracle" figure should cite a hierarchical CI ([55.6, 75.4]), not 96 iid
  episodes. D43's Frozen used the native path and its adapters the torch path; this is harmless, because X2 shows
  TOST parity in all 10 conditions.

**Suggested follow-ups (not run):**
* bring D43's `assets/lrtma/` to this PC and add L-ReS-RMA as a fifth arm on the same 75000-block seeds;
* a heuristic with a median-free (absolute) underreach estimate for dual-leg faults;
* an ice detector that is not confused by weak-leg yaw error.
