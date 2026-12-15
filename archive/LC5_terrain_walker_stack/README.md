# L-C5: the T1 spiking terrain walker S_star under the frozen SNN v2 navigator (full stack, MuJoCo)

![S_star in the full stack, first successful evaluation episode](gifs/success_c_sstar_n0_s170000.gif)

_2026-12-15 · Windows PC, MuJoCo 3.10, CPU only (6 workers) · nothing committed (the main session commits)_

## TL;DR
* **Question.** Can the new spiking terrain walker **S_star** (T1) replace the flat-ground L9 spiking walker underneath
  the frozen SNN v2 navigator? If so, the thesis can use one spiking walker for everything.
* **Primary result (fixed in advance in PLAN.md): PASS.** (c) S_star − (b) L9 `t2c_sp` success is **+19.9 pts**
  [95 % CI +17.5, +22.3] over 120 paired units (3000 episodes per arm). The non-inferiority margin was −5 pts, so
  the pre-set reading applies: **"S_star can replace the L9-recipe walker (b) in the stack."**
* **⚠ Baseline caveat (read before citing).** Baseline (b) is **not** the best L9 stack:
  - L-C2's walker (`data/lc2_final`) and the L9 originals (`data/l9_final`) are not on this PC, on Windows or in WSL.
  - (b) is the L9-recipe `t2c_sp` retrained for L-RTMA (`assets/lrtma`). L-RTMA already documented it as weaker than
    the archived walker, and here it falls in **16.9 %** of episodes (archived L-C t2c_sp: 2.7 %).
  - So the +19.9 pts is mostly a weak baseline, and **the primary test alone does not show that S_star ≥ L-C2**.
* **The indirect evidence against the best L9 stack is favourable.**
  - S_star sits **−1.0 pts [−2.7, +0.6]** from the MLP teacher walker, run paired on the same seeds here.
  - The archived L9-family walkers sat 5–6 pts below the same teacher: L-C t2c_sp −5.9 [−7.4, −4.3]; L-C2 −5.0
    [−6.4, −3.6].
  - S_star's success, **80.8 %**, also equals the kinematic unicycle's 81.8 % (−1.1 [−2.6, +0.5], Holm p 0.17), while
    the archived L-C2 reached 76.4 %.
  - Different seeds, OS and MuJoCo, so this is not a paired test. Still, **S_star closes the walker gap that no
    L9-family fix closed (L-C2, L-C3, L-C4)**.
* **Why it works (secondary family, Holm).**
  - Falls: 0.1 % vs 16.9 %.
  - Tracking error: half or less of L9's (xy 0.098 vs 0.243 m/s; yaw rate 0.184 vs 0.467 rad/s), about the teacher's
    level (0.127 / 0.163).
  - Speed: 4.0 s faster to the goal (0.48 vs 0.37 m/s).
  - Fewer moving-obstacle collisions (14.5 vs 19.7 %), slightly more static ones (4.6 vs 2.6 %).
* **The price: energy.**
  - The S_star stack costs **81.9 µJ/m** vs 67.8 for the (b) stack (+14.0 [+13.4, +14.7]) and 55.5–59.2 for the
    archived L9 stacks.
  - The walker alone runs at 327 nJ/step vs 43 for t2c_sp (7.6×): S_star's 256-wide layers and dense input stage
    (T1 §4.3).
  - The stack still needs **0.48×** the MLP-teacher stack (170 µJ/m).
  - "One walker for everything" therefore costs about +14–26 µJ/m in stack compute.
* **Robustness (descriptive, 300 episodes per arm).**
  - **Ice μ 0.15:** both walkers fail. S_star 11.3 % success / 82.7 % falls; L9 2.0 % / 89.0 %. S_star never
    trained below μ 0.3, and the clip shows its feet sliding out in the first in-place turn.
  - **Weak rear-left leg × 0.6:** S_star is practically unaffected (80.7 % / 0.3 % falls); L9 collapses to 22.0 % /
    58.0 % falls. The same relative fault is much milder for S_star's actuator model (caveat 4).
* **Scan choice.**
  - The primary arm's height scan sees the cylinders as 0.51 m walls.
  - The floor-only scan (c2, descriptive) is +1.5 pts [+0.5, +2.5] better, all through fewer static collisions.
  - So seeing the obstacles in the scan costs a little and helps nothing.

## 1. Design (PLAN.md, sha256 `09c319b5…` in PLAN.sha256, written before any evaluation episode)
* **World.** `Go2NavEnv` with the p2_shifts `none` config, unchanged:
  - 10 m arena, 8 static + 3 moving cylinders (r 0.4 m, 0.51 m tall);
  - 32-ray LiDAR, 60 s limit.
* **Episode logic.** `lc_core.run_episode` (L-C, hash-locked, used read-only) for every arm.
* **Timing.** The navigator decides at 25 Hz; the walker runs at 50 Hz with zero-order hold (2 ticks per decision).
* **Navigators.** Frozen SNN v2 nets 0, 1, 2.
* **Seeds.** Net k uses 170000 + 1000k + i, i < 1000, which is fresh. Units are blocks of 25 seeds: 120 per nominal
  arm, 12 per robustness arm.
* **Statistics** (as L-C):
  - unit means; paired t on units; bootstrap 95 % CI with 10 000 unit resamples; Holm over the secondary family;
  - **primary rule:** non-inferior if the one-sided paired t against −5 pts gives p < 0.05 **and** the 95 % CI lower
    bound is > −5.

| arm | role | walker |
|---|---|---|
| (a) `a_kin` | upper bound | kinematic unicycle (lc_core) |
| (b) `b_l9` | **baseline** | L9-recipe `t2c_sp_s{k}` (assets/lrtma), float, Playground Go2, 250 Hz physics; walker k with navigator k |
| (c) `c_sstar` | **test** | T1 `S_star_g1none_it150.pt` on the T1 MuJoCo bridge; height scan sees floor + cylinders + walls |
| (c2) `c2_sstar_fl` | descriptive | S_star, floor-only height scan |
| (t) `t_teacher` | descriptive anchor | Playground MLP teacher walker (= L-C arm b) |
| `*_ice` | robustness, descriptive | (b), (c) on floor μ 0.15 from t = 0 |
| `*_weak` | robustness, descriptive | (b), (c) with RL hip/thigh/calf kp, kd and torque limit × 0.6 from t = 0 |

## 2. Integration decisions
1. **Robot model = the validated T1 bridge, proven bit-identical.**
   - `SStarBot` is a subclass of `Go2TerrainSim`. It builds the Menagerie Go2 with the bridge's physics lines copied
     verbatim:
     - no joint damping or frictionloss;
     - ctrlrange ±23.5;
     - dt 0.005 with 4 sub-steps (1.25 ms);
     - stiff foot contact (the 2026-12-14 heightfield fix);
     - floor friction 1.0, priority 0.
   - It then adds the arena objects, parsed from Go2NavEnv's own `_arena_xml` output.
   - Go2NavEnv constructs its robot through the module name `Go2RLWalker`; that name is swapped for `SStarBot` only
     while the env is built.
   - PD (25 / 0.5 with the Isaac DC-motor box), action scale 0.25, decimation 4, observation order and the head-contact
     fix are reused unchanged. In the nominal arms, `Go2TerrainSim.step` itself runs.
   - **Parity:** a closed-loop S_star rollout on the arena model (obstacles parked) vs the unchanged
     `Go2TerrainSim(build_model(None))` gives **max |Δqpos| = 0.0** over 300 steps (`lc5_core.parity_check`).
2. **Floor contact priority.**
   - Go2NavEnv's constructor sets the floor priority to 2, for its own ice plumbing. That would hand foot contact to the
     floor's parameters.
   - I reset it to the bridge's 0, so the foot's priority-1 friction 0.8 / condim 6 governs as validated
     (debug-log `2026-12-15_lc5-sstar-stack-integration.md`).
3. **Command interface.**
   - Isaac cfg: `heading_command: true`, `rel_heading_envs: 1.0`, so S_star only ever saw yaw-rate commands
     clip(0.5 · heading error, ±1.0) rad/s. Linear ranges were ±1 m/s.
   - The bridge's heading controller is removed. The navigator's (vx, vy, wz) goes **directly** into the 3-dim command
     slot: body frame, m/s and rad/s, z-up, + = left.
   - The navigator's actions are (0.6, 0, 0), (0.3, 0, ±1.0) and (0, 0, 0). All are inside the trained ranges (±1.0 at
     the edge), so no scaling is applied.
   - Sign check (`results/cmdcheck.json`, 4 s holds on open floor):

     | command | S_star yaw rate | L9 yaw rate |
     |---|---|---|
     | (0.3, 0, +1.0) | +0.74 rad/s | +0.50 rad/s |
     | (0.3, 0, −1.0) | −0.74 rad/s | −0.77 rad/s |
     | (0.6, 0, 0) | vx 0.56 m/s | vx 0.55 m/s |

     Same sign convention for both walkers.
4. **Height scan.**
   - Primary (c): the 187 rays (T1 grid, value base_z − hit_z − 0.5, clipped to ±1) hit geom group 0 (floor) and
     group 4 (cylinders, walls). The walker sees obstacles as 0.51 m walls. This is far taller than anything it trained
     on (≤ 25 cm stairs and boxes).
   - Secondary (c2): floor only, as in the bridge.
5. **Timing.**
   - S_star keeps the bridge's 200 Hz physics × 4 sub-steps; (a)/(b)/(t) keep the Playground 250 Hz.
   - Walker 50 Hz and navigator 25 Hz for all arms.
6. **Terminations** are Go2NavEnv's for every arm:
   - collision: any robot–obstacle or wall contact;
   - fall: base height < 0.15 m or up_z < 0.3.

   T1's trunk-floor contact is logged as `base_contacts` and was 0 in all 6600 S_star episodes.
7. **Energy.**
   - Navigator: P2 accounting (lc_core).
   - L9: `l9_energy.energy_row` (lc_core).
   - S_star: `t1s_energy.direct_snn_nj("p_dsnn+scan64+nc", per-episode closed-loop layer rates)`, as in
     `t1s_energy_final.py`.
   - All E1-v2 45 nm int8. Headline = navigator SRAM + walker state in registers (L-C convention).
8. **Faults** (L9 mechanisms):
   - **Ice:** floor priority 2 and floor μ 0.15. For (b) through Go2NavEnv's own priority; for (c) set explicitly.
   - **Weak leg:** kp, kd and torque limit × 0.6 on the 3 RL joints. For (b) via `mujoco_walker.apply_shift` on the
     position servos; for (c) on the Python PD's KP / KD / SAT / ELIM arrays.

## 3. Results (3000 paired episodes per nominal arm, 300 per robustness arm; mean [95 % CI over units])

### 3.1 Outcomes
| arm | success % | collision % (static / moving) | fall % | time to goal s (succ.) | track xy m/s | track wz rad/s |
|---|---|---|---|---|---|---|
| (a) kinematic | 81.8 [80.4, 83.2] | 18.1 (2.4 / 15.7) | 0.0 | 11.37 | 0 | 0 |
| (b) L9 t2c_sp (lrtma) | **60.9** [59.1, 62.6] | 22.4 (2.6 / 19.7) | **16.9** [15.6, 18.2] | 17.33 | 0.243 | 0.467 |
| **(c) S_star** | **80.8** [79.1, 82.4] | 19.1 (4.6 / 14.5) | **0.1** [0.0, 0.2] | 13.35 | 0.098 | 0.184 |
| (c2) S_star, floor-only scan | 82.3 [80.8, 83.7] | 17.7 (3.6 / 14.1) | 0.1 | 13.40 | 0.096 | 0.180 |
| (t) MLP teacher (anchor) | 81.8 [80.6, 83.1] | 17.8 (2.0 / 15.8) | 0.4 [0.2, 0.7] | 12.70 | 0.127 | 0.163 |

* **Per-net success (nets 0 / 1 / 2):**
  - (c) 81.3 / 79.5 / 81.5;
  - (b) 55.6 / 64.3 / 62.7;
  - (t) 80.5 / 81.3 / 83.6.
* **Timeouts:** 1 episode each in (a) and (c).
* **Paired episode outcomes, (b) vs (c):** (c) reaches the goal in 825 episodes where (b) fails, and the reverse
  happens in 228.

![outcomes](figures/fig_outcomes.png)

### 3.2 Archived stacks, descriptive only (NOT paired: different seeds, walker weights, OS, MuJoCo 3.17 vs 3.10)
| source | walker | success % | collision % (static / moving) | fall % | µJ/m |
|---|---|---|---|---|---|
| L-C (14000+) | MLP teacher | 80.9 | 18.5 (1.2 / 17.3) | 0.5 | 170.2 |
| L-C (14000+) | L9 t2c_sp float | 75.1 | 22.3 (2.2 / 20.1) | 2.7 | 59.2 |
| L-C2 (86000+) | MLP teacher | 81.4 | 18.0 (1.4 / 16.5) | 0.6 | 170.0 |
| L-C2 (86000+) | **LC2 (best L9 stack)** | **76.4** | 21.8 (1.9 / 19.9) | 1.9 | 55.5 |
| L-RTMA (PC 1, Windows) | lrtma t2c_sp, Frozen, nav_none | 63.9 | – | – | – |
| **L-C5 (this, 170000+)** | MLP teacher | 81.8 | 17.8 (2.0 / 15.8) | 0.4 | 170.1 |
| **L-C5 (this)** | lrtma t2c_sp (baseline b) | 60.9 | 22.4 (2.6 / 19.7) | 16.9 | 67.8 |
| **L-C5 (this)** | **S_star** | **80.8** | 19.1 (4.6 / 14.5) | 0.1 | 81.9 |

* **The teacher replicates across platforms:** 80.9 / 81.4 / 81.8. That makes the teacher a usable common anchor.
* **Walker − teacher gaps:**
  - L-C t2c_sp: −5.9 [−7.4, −4.3];
  - L-C2 LC2: −5.0 [−6.4, −3.6];
  - L-C5 S_star: **−1.0 [−2.7, +0.6]** (paired here).
* The lrtma baseline reproduces its documented weakness: 60.9 % vs L-RTMA's 63.9 %.

### 3.3 Primary (pre-set)
| contrast | Δ pts [95 % CI] | 90 % CI | non-inferiority p (vs −5) | two-sided p | reading |
|---|---|---|---|---|---|
| (c) − (b) success | **+19.9 [+17.5, +22.3]** | [+17.9, +21.9] | < 1e-15 | 5.2e-32 (Wilcoxon 1.9e-19) | **non-inferior (also superior): "S_star can replace the L9-recipe walker (b)"**, subject to the baseline caveat |

### 3.4 Secondary family (Holm over 10)
| contrast | Δ [95 % CI] | Holm p |
|---|---|---|
| (c) − (a) success | −1.1 [−2.6, +0.5] pts | 0.17 |
| (b) − (a) success | −21.0 [−23.0, −18.8] pts | 2.2e-38 |
| (c) − (b) fall | −16.8 [−18.2, −15.5] pts | 5.2e-47 |
| (c) − (b) collision | −3.2 [−5.3, −1.2] pts | 0.005 |
| (c) − (b) moving-obstacle collision | −5.2 [−7.0, −3.5] pts | 2.6e-07 |
| (c) − (b) static collision | **+2.0 [+1.1, +2.9] pts** | 1.0e-4 |
| (c) − (b) time to goal (1598 both-reached episodes) | −4.0 [−4.2, −3.8] s | 6.7e-63 |
| (c) − (b) tracking xy | −0.145 [−0.147, −0.143] m/s | 3.6e-130 |
| (c) − (b) tracking wz | −0.283 [−0.287, −0.279] rad/s | 1.4e-128 |
| (c) − (b) µJ/m headline | **+14.0 [+13.4, +14.7]** | 2.5e-73 |

**Descriptive contrasts** (no tests):
* (c2) − (c): success +1.5 [+0.5, +2.5], collision −1.4 [−2.4, −0.5], fall −0.03.
* (c) − (t): success −1.0 [−2.7, +0.6], fall −0.3 [−0.6, −0.1], collision +1.3 [−0.2, +3.0].
* (b) − (t): success −20.9 [−22.9, −18.9].

### 3.5 Energy (E1-v2 int8; headline = navigator SRAM + walker registers)
| arm | navigator nJ/decision | walker nJ/step | **µJ/m** | navigator part | walker part |
|---|---|---|---|---|---|
| (a) | 883 | 0 | 42.3 | 42.3 | 0 |
| (b) L9 lrtma | 883 | 43.3 | **67.8** | 61.8 | 6.1 |
| (c) S_star | 865 | 326.9 | **81.9** | 46.6 | 35.2 |
| (c2) S_star, floor scan | 865 | 325.3 | 81.5 | 46.5 | 35.0 |
| (t) teacher | 872 | 1143.2 | 170.1 | 46.9 | 123.1 |

* **Two opposite effects:**
  - S_star's **walker** costs 7.6× more per step than t2c_sp (327 vs 43 nJ; 256-wide layers, dense 48→256 and 187→64
    input MACs, T1 §4.3);
  - because S_star is faster, the **navigator** part per metre drops from 61.8 to 46.6 µJ/m.
* **Net:** +14 µJ/m vs the (b) stack, and ≈ +23–26 µJ/m vs the archived L-C / L-C2 stacks (59.2 / 55.5, not paired).
* **Against the teacher stack:** 0.48×.
* S_star's walker rate in the arena (327 nJ/step) matches the T1 terrain evaluation (329 nJ).

![energy](figures/fig_energy.png)

### 3.6 Robustness (descriptive, 300 paired episodes per arm, 12 units)
| condition | arm | success % | fall % | collision % | track xy | track wz | µJ/m |
|---|---|---|---|---|---|---|---|
| ice μ 0.15 | (b) L9 | 2.0 [1.0, 3.0] | 89.0 [86.7, 91.3] | 9.7 | 0.355 | 0.753 | 87.9 |
| ice μ 0.15 | (c) S_star | 11.3 [8.3, 14.7] | 82.7 [78.3, 87.0] | 6.0 | 0.260 | 0.471 | 100.7 |
| weak RL × 0.6 | (b) L9 | 22.0 [18.3, 26.3] | 58.0 [51.7, 64.7] | 20.7 | 0.335 | 0.553 | 87.1 |
| weak RL × 0.6 | (c) S_star | **80.7** [78.0, 83.3] | **0.3** [0.0, 1.0] | 19.0 | 0.121 | 0.195 | 87.6 |

Δ (c) − (b), descriptive:
* ice: success +9.3 [+6.3, +13.0], fall −6.3 [−12.0, −1.3];
* weak: success +58.7 [+54.0, +64.0], fall −57.7 [−64.7, −51.0].

![robustness](figures/fig_robustness.png)

**Ice.** Neither walker can navigate on μ 0.15 under these commands: more than 80 % falls for both. S_star never
trained below μ 0.3. It typically falls during the first in-place turn (clip: 1.68 s). L9 typically skates further
before falling (clip: 11.8 s). S_star's 11 % is "survives slightly more often", not "works on ice".

**Weak leg.**
* S_star walks almost exactly as in nominal: 80.7 vs 80.8 % success; tracking xy 0.121 vs 0.098; time to goal
  +0.9 s.
* The diagnostic (`results/weakdiag.json`, 10 s at 0.6 m/s) shows why the fault barely bites. S_star's RL joints use a
  mean |τ| ≈ 2.5–3.0 Nm, and the scaled limit (14.1 Nm) is hit in only 0.13 % of samples. The fault mainly softens
  the RL PD gain (25 → 15).
* The L9 walker runs on Playground position servos (kp 50 → 30, limit 24 → 14.4 Nm) and limps and falls (58 %), as
  in L-B/LRTMA (~29–30 % isolated-walking falls).
* **So the fault has the same relative size but is not equally severe for the two actuator models.** Read the weak-leg
  row as "S_star's gait has torque headroom on RL", not as an adaptation result.

## 4. Video verdicts (PLAN §6 rule; I viewed every strip; replays match the logged rows, 7/7, `gifs/replay_check.json`)
| clip | outcome | verdict |
|---|---|---|
| [success](gifs/success_c_sstar_n0_s170000.gif) (S_star n0 170000) | reached 9.76 s | Steady trot. It follows the navigator's turn, then an S-curve to the goal, with no stumble or drift. |
| [mover pass](mover_scan/mover_c_sstar_n0_s170039.gif) / [same seed, L9](mover_scan/mover_b_l9_n0_s170039.gif) | reached 8.44 s / L9 hit 7.68 s | Added 15 Dec (post hoc): the success clip above has no mover nearby. Here a mover drifts into the goal corridor; S_star slips past with a small jog, L9 arrives later and is hit. Mostly timing. |
| [mover dodge](mover_scan/mover_c_sstar_n0_s170010.gif) | reached 18.92 s | A mover crosses in front at ~4 s; the navigator turns away and arcs around. Selection and stats: `mover_scan/INDEX.md`. |
| [failure](gifs/failure_c_sstar_n0_s170013.gif) (S_star n0 170013) | moving collision 3.20 s | Navigation failure, not a gait failure. The navigator threads between a static and a moving cylinder, and the mover hits the upright robot. |
| [same seed, L9](gifs/failure_sameseed_b_l9_n0_s170013.gif) | moving collision 4.24 s | Same squeeze, same mover, reached later because L9 is slower. |
| [ice](gifs/ice_c_sstar_ice_n0_s170000.gif) (S_star) | fall 1.68 s | Feet slide out in the first in-place left turn; it rolls onto its side before walking anywhere. |
| [ice, L9](gifs/ice_sameseed_b_l9_ice_n0_s170000.gif) | fall 11.76 s | Slips through a wobbly ~2.5 m walk, then falls in a left turn. |
| [weak leg](gifs/weak_c_sstar_weak_n0_s170000.gif) (S_star) | reached 10.56 s | Hard to tell from nominal: same route, 0.8 s slower, no visible limp. |
| [weak leg, L9](gifs/weak_sameseed_b_l9_weak_n0_s170000.gif) | reached 17.88 s | Visible limp and a zig-zag trail; arrives 7 s after S_star. |

There are also smoke-test clips with strips in `smoke/` (seeds 179900–179903, not evaluated); all were viewed before
the bulk run. One shows L9 falling at 2.4 s on a left→right command switch; that failure mode is common in (b).

## 5. Caveats
1. **The baseline is not the best L9 stack.**
   - (b) is `assets/lrtma/t2c_sp_s{k}`, documented as weaker than the archived t2c_sp; L-C2 / L9 checkpoints are
     missing on every disk here.
   - The primary PASS says S_star replaces *this* walker. Against L-C2 there is only the unpaired, cross-platform
     teacher-anchored comparison in §3.2. It is favourable (gap −1.0 vs −5.0 pts), but it is not a test.
2. **Platform.** Windows, MuJoCo 3.10. L-C/L-C2 ran on Linux with MuJoCo 3.17. The teacher anchor matches across
   platforms (80.9 / 81.4 / 81.8 %).
3. **Different bodies and simulators per arm.**
   - S_star runs on the Menagerie Go2 with Isaac-matched torque PD at 200 Hz × 4.
   - (b)/(t) run on the Playground Go2 with position servos at 250 Hz.
   - Collision geometry differs slightly between the two models. This is inherent to "replace the walker": each walker
     runs in the body model it was validated on.
4. **The weak-leg fault is not equally severe** (§3.6): same relative scaling, different actuator models and torque
   usage.
5. **Single S_star network.** S_star is used under all three navigator nets, while L9 has one walker seed per net. So
   S_star's CIs cover navigator and episode variation, not walker training-seed variation (T1 had one training seed).
6. **Energy is analytical** (E1-v2). S_star's int8 pricing assumes int8 weights, but S_star is float; T1 §4.5 found that
   post-training int8 shifts its actions about 6× more than the MLP's. An int8 S_star stack is untested.
7. **Height scan with obstacles.** The 0.51 m walls are out of S_star's training distribution. The realistic scan costs
   about 1.5 pts vs floor-only (more static collisions), and S_star has more static collisions than the teacher
   (4.6 vs 2.0 %). Its turning or footprint near obstacles is a plausible cause; this was not analysed.
8. **Pilot outcomes seen before the plan was frozen.** 6 units on disjoint seeds (PLAN §0). The design and the margin
   were fixed before any evaluation seed.
9. **Pre-registration strength.** PLAN.md is an internal hash-locked plan, not an external pre-registration. Two
   scripts were written after it: `lc5_gifs.py` (clip rendering by the plan's rule) and `lc5_weakdiag.py` (a
   diagnostic). Neither touches the evaluation data.

## 6. Reproduce
```bash
cd thesis; export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src
P=/c/Users/hapos/miniconda3/envs/nmc/python.exe
sha256sum archive/LC5_terrain_walker_stack/PLAN.md            # 09c319b5c68e7701807c543459594297223e2bb677e1692aa8934c8beb6c3b8a
$P scripts/lc5_core.py                                        # parity check (max |dq| = 0.0) + one episode
$P scripts/lc5_cmdcheck.py                                    # command sign / tracking per action
bash archive/LC5_terrain_walker_stack/run_all.sh              # 16200 episodes, resumable (~1h45 on 6 workers)
$P scripts/lc5_analysis.py                                    # results/analysis.{json,md}, episodes.csv
$P scripts/lc5_figures.py; $P scripts/lc5_gifs.py; $P scripts/lc5_weakdiag.py
```

## 7. Files
| path | content |
|---|---|
| `PLAN.md`, `PLAN.sha256` | plan with the fixed primary rule and code/checkpoint hashes |
| `PROGRESS.md`, `run_all.sh` | log + resume guide; bulk driver |
| `results/units/*.jsonl` | 648 unit files (raw rows) |
| `results/episodes.csv` | all 16200 episodes, flat |
| `results/analysis.json`, `analysis.md` | analysis output |
| `results/cmdcheck.json`, `weakdiag.json` | command-interface check; weak-leg torque diagnostic |
| `figures/fig_outcomes.png`, `fig_energy.png`, `fig_robustness.png` | figures |
| `gifs/` (+ `INDEX.md`, `replay_check.json`) | 7 clips with strips |
| `smoke/`, `pilot/` | smoke-test clips; throughput pilot (not analysed) |
| `logs/` | bulk, pilot, analysis and GIF logs |

Code (new, additive): `scripts/lc5_core.py`, `lc5_run.py`, `lc5_analysis.py`, `lc5_render.py`, `lc5_gifs.py`,
`lc5_figures.py`, `lc5_cmdcheck.py`, `lc5_weakdiag.py`. No existing file was modified.

Debug log: `docs/debug-log/2026-12-15_lc5-sstar-stack-integration.md`.
