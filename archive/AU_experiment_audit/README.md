# AU — Experiment audit: are the listed experiments sound, and what do the failures look like?

_2026-12-03 15:30 → 16:30 EET · Track AU of W2 · PC 2 (Linux, MuJoCo 3.17.0) · ≤ 3 worker processes, ≤ 5 GB ·
nothing committed (the lead commits) · no shared code or other archive edited; new scripts `scripts/au_*.py` only._

**Student's request:** check and try the listed experiments, look for problems in the experiments themselves,
and save GIFs so that behaviour is checked by eye, not only by metrics.

## TL;DR

1. **No shift is inert, mis-timed or mis-scaled.** All 12 nav-env shifts act at the documented onset
   (t = 3.0 s), with the documented sign and size (§3.1). The terrain shift really changes the foot–floor
   friction in the navigation env (0.6 → 0.2), so L9's friction bug does not carry over. Frozen arms are
   really frozen and the S4′ gate really gates.
2. **The biggest "plasticity gains" come mostly from turning timeouts into successes, and the timeouts
   are standstill deadlocks.**
   * E1 ThreshAdapt (PC 2 rows): +18.6 pts success, −22.7 pts timeouts, +4.8 pts static collisions.
   * P1 e-prop under dropout (D-A float rows): +10.2 pts, of which −7.0 pts are timeouts.
   * Replays of 16 frozen E1 timeouts: in 9 the robot brakes and stands motionless for 40–57 s. That
     includes every U- and V-trap timeout.
   * Reason: a deterministic reactive net facing a static scene is at a fixed point.
   * Any slow drift (threshold homeostasis, weight updates, device programming error) can break this
     fixed point. No arm has yet controlled for "just escape the deadlock" (§3.2, problem A).
3. **Moving obstacles set a failure floor that the controllers cannot move.**
   * With no shift, about 90 % of all failures are moving-obstacle collisions (16–20 % of episodes). This
     holds in every L-C/L-C2 arm, including the kinematic robot with perfect tracking.
   * They are avoidable in principle. In all 150 replayed kinematic collisions, some 4-action sequence
     started ≥ 0.8 s before contact escapes. Only 0 of 3000 spawns are unavoidable within 2 s.
   * Still, 85 % are side hits, and in half of them the robot was not moving towards the obstacle.
     Movers also pass through static obstacles, so they can approach from behind cover.
   * This floor dilutes every navigation Δ (problem B).
4. **Other problems** (§3):
   * the 5 sliding-door E1 layouts are insensitive to every arm, including the retrained ceiling (C);
   * D-A linear-device contrasts rest on 3 programmed networks, not 120 units (D);
   * the fall detector misses robots that have collapsed but are still above 0.15 m (E);
   * P3's PC-1 episode rows do not replay on PC 2 (F);
   * plus documentation and cosmetic items (G–I).
5. **14 GIFs (12 show failures), every replay checked against its logged row.**
   * All 27 replays compared with PC-2 rows reproduce exactly.
   * 4 of 6 PC-1 (P3) rows do not replay on PC 2. This is known and distributional (P4 §2). Those
     replays do match the PC-2 re-run rows.
6. **Listed but never run:**
   * E4 world shifts (not even implemented);
   * E7 held-out family + M10 meta-ES (the R1 H1 test) and the M11 evaluation;
   * E2 body shifts with e-prop / R-STDP / DR / ceiling arms;
   * L-B as designed (CPG-modulation and DR-walker arms);
   * D-A tier 2; L-A seeds 1–2; FPGA synthesis/board.
   * Recommended order in §5.

## 1. What was done

| step | script (new) | output |
|---|---|---|
| shift sanity: every shift vs `none`, same reset seed + scripted actions, onset/effect/contact friction, walker yaw tracking | `scripts/au_shift_sanity.py` | `shift_sanity.json` |
| outcome-definition + seed-range scan over every per-episode CSV (co-occurring flags, timeouts, step counts, seed ranges) | `scripts/au_outcomes.py` | console (numbers quoted below) |
| moving-obstacle avoidability: (A) 3000 L-C spawns × 4 constant actions, kinematic robot; (B) 150 logged L-C arm-a dynamic collisions replayed, 16 two-phase escape sequences from 0.4–3 s before contact, contact geometry | `scripts/au_dyn_collision.py` | `dyn_spawn_14000-16999.json`, `dyn_counterfactual.json`, `logs/dyn_*.log` |
| what an E1 timeout is: 16 frozen E1 timeout episodes (ep 0, PC-2 rows) replayed with displacement/action logs | `scripts/au_e1_deadlock.py` | `e1_timeouts.json` |
| failure GIFs (nav / L-C+L-C2 / D-A) + filmstrips; replay-vs-log checks | `scripts/au_gifs.py`, `au_gifs_lc.py`, `au_gifs_da.py`; L9 via the existing `scripts/l9_render.py` | `gifs/<experiment>/`, `gifs/replay_check*.json` |

Reproduce (repo root, `OMP_NUM_THREADS=1`, `MUJOCO_GL=egl` for GIFs):
`.venv/bin/python scripts/au_shift_sanity.py`; `… au_dyn_collision.py spawn --seeds 14000-16999`;
`… au_dyn_collision.py cf --max 150`; `… au_e1_deadlock.py`; `… au_gifs.py`; `… au_gifs_lc.py`; `… au_gifs_da.py`;
`… l9_render.py --spec t2c_sp_s0_L16dev=data/l9_final/t2c_sp_s0.pt --variant dev:L16@0 --cmd 0.3,0,0 --seed 9000 --t0 0 --t1 80 --every 2 --out …`.

## 2. Status of every listed experiment

Visual column: **S** = success/demo replay GIF existed before AU, **F** = a failure replay existed, **fig** =
only an animated figure, **—** = none; **+AU** = added here.

| experiment (source) | status | archive | visual check |
|---|---|---|---|
| R4 phase 0: SNN v2 freeze + ports | done | `P2_snn_v2/` | fig |
| R4 phase 0′: E1/E2/E3 shifts implemented + severity screen | done | `R4_shifts/` | S (one GIF per shift); AU `shift_sanity.json` confirms numerically |
| **E1** repeated trap map | done, all arms (P3), DR/ceiling (P4), gate (S4) | `P3_adaptation/`, `P4_dr_ceiling/`, `S4_homeostatic_gate/` | S (3 ep-30 replays) **+AU F** (U-trap deadlock, sliding door) |
| **E2a** actuator_asym | partly: Frozen / ThreshAdapt / gated only (S4b); e-prop, R-STDP, DR, ceiling **never** | `S4b_gate_heldout/` | S **+AU F** (TA static collision, collapse-stall-fall) |
| **E2a′** steer_bias | done (P3, P4, S4, E6) | as above + `E56_dose_onset/` | F (S4) **+AU F** |
| **E2b** torque_loss, payload | partly: 3 arms (S4b) | `S4b_gate_heldout/` | **— (never watched)** |
| **E2c** cmd_latency | done (P3, P4, S4, E6) | as above | **— before AU; +AU** (latency 35 loops) |
| **E2d** terrain ice/sand | partly: friction 0.2, 3 arms (S4b) | `S4b_gate_heldout/` | **—** |
| **E3a** lidar_yaw | done (P3, P4) + ASD (S4) | | S (R4 shift GIF only) |
| **E3b** range_noise | partly: ASD vs Frozen only (S4) | `S4_homeostatic_gate/` | S (R4) |
| **E3c** lidar_stale | partly: 3 arms (S4b) | `S4b_gate_heldout/` | S (R4) |
| **E3d** scan_rate | screen only (null control, as documented) | `R4_shifts/` | S (R4) |
| **E4** world shifts (faster / pursuer obstacles, denser crowds) | **never run — not implemented** (no registry entry; only the old M4 `obstacles` density doubling exists) | — | — |
| **E5** onset → offset → second shift | done (TA / gated) | `E56_dose_onset/` | S |
| **E6** severity sweep | done (steer_bias, cmd_latency; TA / gated) | `E56_dose_onset/` | fig **+AU** |
| **E7** held-out family + **M10** meta-ES | **never run** (M10 code ready; queued in W2) | — | — |
| M11 DR-ALIF leave-one-family-out | trained (12 nets), **evaluation never run** | `M11_dr_alif/` | fig |
| R4 phase 1b: DR-frozen + ceilings | done | `P4_dr_ceiling/` | S |
| R4 phase 2 (E3, then E7 + M10) | partly (E3 lidar_yaw only with all arms; E7 never) | | |
| R4 phase 3 (L-B, E4–E6, L-C) | E5/E6/L-C done; L-B partly; E4 never | | |
| **L-A** CPG + spiking residual (Isaac) | done, 1 seed; seeds 1–2 + held-out walk test **never** (CPG arms re-run with 3 seeds in MuJoCo in L9) | `LA_cpg_residual/`, `L9_mujoco_spiking_walker/` | S |
| **L-B** weak-leg adaptation | partly: ThreshAdapt + gates on the walker (L9 2c, L9b); CPG amp/phase modulation, DR walker and weight-plasticity arms **never** | `L9_…/`, `L9b_…/` | S (L9b) |
| **L-C** full stack | done | `LC_full_stack/` | S **+AU F** (moving-obstacle collision in 3 arms, spiking-walker fall) |
| L-C2 closed-loop DAgger | done (negative) | `LC2_closed_loop_dagger/` | S **+AU F** |
| L9 / L9b / L9c spiking walker | done / done / running | `L9_…`, `L9b_…`, `L9c_…` | S, F (L9c) **+AU F** (L16-programmed walker rolls over) |
| S4′ gate + adaptive-SD encoder | done | `S4_homeostatic_gate/` | S, F |
| S4b gate on held-out shifts | done | `S4b_gate_heldout/` | S **+AU F** |
| S5 integral threshold | running (other agent) | `S5_integral_threshold/` | — |
| **D-A** pilot + tier 1 (Track A) | done | `DA_device_plasticity/` | fig **+AU** (episode replay) |
| D-A tier 2 | **never** (recommended in W1) | — | — |
| D-A2 accumulate-then-write | running (other agent) | `DA2_accumulate_write/` | fig |
| CIM discussion paragraph | done (docs/thesis §10.4) | | n/a |
| Track B (P4) / C (S4) | done | | |
| Track D: F1 golden model, F2 HLS engine | done (C-sim only); synthesis / board / power rig **never** (no toolchain) | `F1_fixed_point/`, `F2_plasticity_engine/` | fig / — |
| Track E: L-A seeds 1–2, L7-style PPO | PPO done in L9/L9b; L-A seeds 1–2 never | | S |
| Track F (R6, R7) / G (thesis) | done | | n/a |
| HR headroom | done (analysis only) | `HR_headroom/` | — |
| M12 navigator base improvement, M7′ FPGA in PL | open, never | | |

## 3. Problems found (ranked by severity)

### 3.1 Checks that passed (no problem)

* **Shifts (`shift_sanity.json`, same reset seed and scripted actions as `none`).**
  * Observations first differ at decision 74 (t = 3.0 s) for the sensor shifts. Dynamics shifts show up
    one decision later.
  * Effects after onset:

    | shift | effect after onset |
    |---|---|
    | steer_bias 0.7 | yaw rate under "forward" +0.84 vs +0.05 rad/s |
    | cmd_latency 25 | the first "left" is executed at decision 125, issued at 100, i.e. exactly 25 decisions late |
    | lidar_yaw 30° | mean \|Δ lidar\| 0.21 |
    | range_noise 1 m | 0.093 |
    | lidar_stale 30 | 0.197 |
    | scan_rate 2 | 0.010 (tiny; the documented null control) |
    | actuator_asym 0.6 | vx 0.48 vs 0.57 m/s, height 0.276 vs 0.296 m, yaw drift +0.10 rad/s |
    | torque_loss 0.57 | vx 0.40, height 0.270 |
    | payload 9 kg | vx 0.47, height 0.266 |
    | terrain 0.2 | contact friction of the actual foot–floor contacts 0.60 → 0.20, vx 0.47 |
    | sensor_bias, sensor dropout | act as documented |

  * The floor has priority 2 against the foot's 1, so the terrain shift is *not* inert here (unlike the
    L9 harness bug).
  * The walker tracks steer_bias's out-of-range "left" command (1.7 rad/s) at about 1.5–2.0 rad/s, so
    it saturates mildly (see G).
* **Arms really differ.**
  * D-A Frozen-dev arms: 0 write pulses and a constant programmed-vs-float deviation in all 960 Frozen-dev
    weight logs. ThreshAdapt / gated are distinct classes with numeric type guards.
  * The gate is fully closed (c = 1.00, s ≈ −0.7…−0.8) during steer_bias corrections in the GIF, and
    toggles 0 ↔ 1 under cmd_latency 35. That toggling is why the gate gives up the latency gain (E6).
* **Seeds.**
  * Evaluation env seeds: E1 3,100,000+; E2/E3 800,000+; S4b 920,000+; E6 950,000+; E5 960,000+;
    L-C 14000–16999; L-C2 86000–88999; D-A 700,000+ (old nets).
  * Screening: 5,000,000+ / 6,000,000+ (unit seeds 50000+ / 60000+), and the R4 layout screen used env
    seeds 60000–60029. Training: T2 20000–2xxxx; P4 DR as listed in `dr_distribution.md` §6.
  * No overlap found between selection/screening and evaluation.
  * One minor point: S4's `asd_trained_faults` reuses the T2 evaluation set (seeds 30000–30149) that SNN
    v2 was assessed on. This is not training data, and the result was inconclusive anyway.
* **Trap layouts are solvable.** Every E1 layout has some arm at ≥ 44 % success. The ceiling reaches
  69–100 % on all 15 static traps.
* **Timeout logic works.** Truncation happens at decision 1501 (t = 60.04 s, float accumulation) in every
  file. E1 has 19 % timeouts.
* **The single L-C timeout in 12000 episodes is explained.** Random maps are open: successful episodes
  take 11–15 s on average and ≤ 40 s at most, so the 60 s limit is generous. The one timeout (arm a,
  net 0, seed 14430) is a kinematic standstill deadlock: 1124 of 1501 decisions were "brake", the robot
  moved 0 m in the last 20 s, and it stopped 2.46 m from the goal (replayed).
* **Replays.** All 27 arm-episode replays compared with PC-2 rows match (outcome, kind, steps):
  * nav: 17, of which 4 are compared with `P4_dr_ceiling/ref_pc2` rows;
  * L-C / L-C2: 7;
  * D-A: 3 (the 3 D-A replays are of P1 old-net rows that were re-run on PC 2);
  * plus 150/150 L-C arm-a collisions in the counterfactual run.

### A. Plasticity "gains" are mostly deadlock escapes (severity: **changes the interpretation** of the P3/P4 E1 ThreshAdapt result and possibly of the P1/D-A e-prop gain; the numbers stand)

* **Outcome decomposition.**
  * E1, PC-2 reference rows (`P4_dr_ceiling/ref_pc2/e1`), Frozen → ThreshAdapt:
    * success 27.4 → 46.0 %;
    * timeouts 27.3 → 4.6 %;
    * static collisions 29.9 → 34.7 %;
    * dynamic collisions 13.7 → 13.4 %.
  * The entire gain is timeouts turned into successes, at the cost of more static collisions.
  * P1 dropout, float rows of `DA_device_plasticity/grid_t1`, Frozen → e-prop: +10.2 success, of which
    −7.0 is timeouts (69 %) and −3.1 collisions.
* **What a timeout is** (`e1_timeouts.json`, 16 frozen E1 timeouts replayed, all reproduce):
  * 9/16 are **pure brake deadlocks**. Brake is 100 % of the last 20 s, the robot moves 0.000 m, and it
    sits motionless for 40–57 s.
  * These are every U-trap (114, 116, 11) and V-trap (132, 134) timeout, plus zigzag 130/99 and end-gap
    121.
  * The other 7 are wandering loops (end-gap / zigzag / door layouts, 6–9 m of path in the last 20 s).
  * GIF `e1_U116`: Frozen stops at the U mouth at 11 s and brakes until 60 s. ThreshAdapt creeps in and
    hits the back wall at 38.7 s. The retrained ceiling walks straight into the back wall at 12.5 s.
  * GIF `da_…L8`: the float Frozen P1 net brakes from ~20 s to the timeout, while the 8-level-programmed
    frozen copy of the same net drives to the goal.
* **Why this matters.**
  * SNN v2 resets its state every decision and its event channels go silent when nothing moves. A
    braking robot in a static scene therefore gets an identical observation every step, so the action is
    a fixed point.
  * Anything that drifts slowly breaks it: threshold homeostasis, small weight updates, programming
    error (Frozen dev L8 31 % vs 17.5 %).
  * P3's mechanism controls are evidence against pure noise: neuron-shuffle removes the gain, and the
    per-episode reset removes ⅔ of it. They do not test the simplest alternative, a deadlock-escape
    reflex.
  * The pre-registered criteria were met, and those results are not wrong. But "adapts / learns" needs
    this control before the thesis can attribute the E1 gain to adaptation.
* **Proposed fix (new arms, no change to old results):**
  * (i) report every navigation Δ decomposed into timeout / static / dynamic / fall;
  * (ii) add an exploratory **Frozen + escape-reflex** arm: if the robot has moved < 0.1 m over 2 s,
    issue a random turn for 1 s. Optionally also a **Frozen + ε-noise** arm. Run on E1 and on the P1
    dropout units.
  * (iii) optionally terminate an episode after 5 s of standstill and label it "deadlock". This saves
    ~40 s of compute per such episode.

### B. Moving obstacles set a controller-insensitive failure floor (severity: **design; dilutes every navigation effect**, no number is wrong)

* **Scale.**
  * No-shift share of failures that are moving-obstacle collisions: P3 `none` 598 of 662 collisions;
    L-C arm a 16.4 of 18.2 pts, b 17.3 of 19.1, c 20.1 of 24.9.
  * The kinematic robot with perfect tracking has the same rate as the walkers. The floor comes from the
    navigator and the world, not from locomotion.
* **Avoidable in principle** (`dyn_counterfactual.json`).
  * All 150 replayed kinematic dynamic collisions had an escape sequence (16 two-phase 4-action
    sequences, survive to 1.5 s past the original contact).
  * Latest start time that still escapes, in seconds before contact:

    | lookback | episodes |
    |---|---|
    | 0.4 s | 27 |
    | 0.8 s | 51 |
    | 1.2 s | 44 |
    | 1.6 s | 20 |
    | 2.0 s | 6 |
    | 3.0 s | 2 |

  * Spawn test: 0/3000 seeds make all four constant actions collide with a mover within 2 s, 4/3000
    within 3 s, 13/3000 within 4 s (any hazard). So spawn-time unavoidable hits are ≤ 0.4 %.
* **But hard for a reactive LiDAR net.**
  * 127/150 contacts are side hits (bearing 45–135°), 20 frontal, 3 rear.
  * In 75/150 the robot's velocity was not towards the obstacle (the mover ran into the robot).
  * Movers bounce only at the arena margin and **pass through static obstacles and over the goal**
    (seen in the GIFs). So they can emerge from behind cover with no LiDAR warning.
  * The navigator has no obstacle-velocity input; it sees only one-step sigma-delta events.
* **Consequences.**
  * Every navigation contrast sits on a ~16–20 % failure floor that no tested arm moves. That limits
    headroom.
  * L-C2 found the L-C walker gap scales with exposure time. That is the same mechanism: slower walkers
    spend more seconds among the movers.
* **Proposed fix:**
  * report dynamic-collision rate per 100 s of exposure (as L-C2 did) and separate static from dynamic
    failures in every headline;
  * for future runs, make movers bounce off static obstacles too, as a new registry flag that keeps the
    defaults bit-identical;
  * consider an obstacle-velocity / looming channel as a navigator improvement (M12).

### C. Sliding-door E1 layouts are insensitive to every arm (severity: **changes E1 effect sizes and % of ceiling**; exploratory)

* Layouts 86, 93, 90, 37 and 88 make up 5 of the 20 E1 layouts. Success on them:

  | arm | success |
  |---|---|
  | Frozen | 32–46 % |
  | retrained ceiling | 30–50 % |
  | ThreshAdapt | 28–46 % |
  | e-prop | 31–50 % |

* Over these 5 layouts, the ceiling's failures are 223/450 dynamic collisions and the frozen net's
  239/450.
* GIF `e1_slidedoor37`: the ceiling net walks straight into the doorway and is side-swiped by the door
  disc at 9.6 s. The frozen net loiters for 20 s and passes when the door is open.
* These layouts add only noise to E1 contrasts and shrink "% of ceiling recovered".
* Their mover segment also runs 0.3 m into the wall discs; physically it is a pocket door, which is harmless.
* **Fix:** report E1 per template (static traps vs sliding doors) as an exploratory breakdown. Future E1
  variants should use door timing that a reactive policy can perceive.

### D. D-A linear-device contrasts are pseudo-replicated (severity: **changes CIs / p-values** of the tier-1 linear rows)

* Noiseless linear programming is deterministic per net, so each linear Frozen-dev or e-prop-dev arm
  holds 3 distinct programmed networks repeated over 40 seeds.
* The tier-1 table nevertheless gives CIs over 120 units:
  * L32 linear "101 % [78, 129]", driven by nets 1–2 (+14.3, +13.8; net 0 +2.8);
  * L8 "−16.7, p 3e-18", where Frozen dev L8 = 31.3 % comes from net 2 alone (+34).
* The README flags this only as exploratory observation 2. The realistic arms seed device-to-device
  variation per (net, seed) unit (`eprop_device.py:31, 336`), so they have 120 instances and are fine.
* **Fix:**
  * re-analyse the linear rows with net as the cluster (3 clusters → state "n = 3 programming
    instances"), or
  * give the linear arms per-unit programming instances in a re-run (e.g. a per-unit random rounding
    offset).
  * State the L32 "keeps the gain" conclusion as resting on the realistic L32 arm (120 instances, 91 %).

### E. Fall detector misses collapsed robots (severity: **changes the fall/timeout split and time-to-failure**, not success)

* GIF `actuator_asym_fall_net1_seed9202_ep0` (S4b, Frozen, log matched): under actuator_asym 0.6 the
  robot sags and stays immobile from 12 s to 47 s.
  * Measured over that window: trunk height 0.175 m, vx −0.003 m/s, yaw rate 0.025 rad/s, 0.20 m
    displacement, while issuing 832 "right" commands.
  * The fall flag (height < 0.15 m or tilt > 60°) fires only at 59.6 s.
* S4b's 43 actuator_asym and 53 torque_loss "timeouts" are probably the same state. Only one episode was
  checked.
* **Fix:** add a "collapsed" outcome (trunk < 0.20 m for > 1 s), or log the final height with every
  timeout. Success is unaffected.

### F. P3 (PC-1) episode rows are not replayable on PC 2 (severity: **low**, known)

* 4 of 6 P3 rows I replayed differ on PC 2:
  * steer_bias net 2 seed 8001 ep 0: ThreshAdapt "collision at step 305" on PC 1, "reached at 411" on PC 2;
  * Frozen 299 vs 319 steps;
  * E1 ThreshAdapt 677 vs 967 steps;
  * sliding-door Frozen 643 vs 678 steps.
* All of them match the PC-2 re-run rows in `P4_dr_ceiling/ref_pc2/`. P4 §2 already reports that only
  2–23 % of episodes are identical across PCs.
* Consequence: P3's per-episode rows (and P3-based GIF picks) cannot be visualised on PC 2. Use the
  ref_pc2 rows; `au_gifs.py` does this for the steer_bias case.

### G. Shift documentation vs design (severity: **cosmetic / interpretation**)

* **lidar_yaw** is evaluated at 30°, while R4 §3 E3a specifies 5–15°. The severity screen chose 30°,
  which is recorded only in `p2_shifts.R4_CHOSEN`. Say this in the thesis.
* **steer_bias** adds 0.7 rad/s to every action:
  * "left" becomes 1.7 rad/s, above the walker's |ω| ≤ 1.2 training range (it tracks about 1.5–2.0);
  * "brake" becomes a 0.7 rad/s spin, so the robot cannot stand still under steer_bias.
  * The second point means steer_bias also removes the brake deadlocks of problem A. Keep this in mind
    when comparing shifts.

### H. Outcome flags are not mutually exclusive (severity: **cosmetic**)

* 0–12 episodes per file are both "collision" and "fell", and 0–10 are "reached" plus collision/fall in
  the same step. Example: the L-C table rows sum to 100.1 %.
* **Fix:** use one priority order, reached > collision > fall > timeout, in tables.

### I. Minor

* The time limit triggers at 1501 decisions (60.04 s) instead of 1500.
* E1 trail GIFs in the earlier archives show only success replays; failures were never shown before AU.

## 4. GIF gallery (`gifs/`; all < 400 KB; each `*_strip.png` holds the key frames I inspected)

| GIF | what it shows (replay ≡ log?) |
|---|---|
| `P3_adaptation/steer_bias_pc2_net1_seed8005_ep0.gif` | steer_bias 0.7, three arms, top-down + chase. Frozen and gated weave through with sustained "right" corrections (gate closed, c = 1.0). **ThreshAdapt picks "forward" at 10.2 s and curves left into a static obstacle (11.0 s)**: the S4′ diagnosis, visible. (≡ PC-2 rows) |
| `P3_adaptation/steer_bias_net2_seed8001_ep0.gif` | picked from a P3 PC-1 row where ThreshAdapt collided. **On PC 2 it reaches**, and Frozen takes 319 vs 299 steps (problem F; ≡ ref_pc2 rows) |
| `P3_adaptation/e1_U116_net0_seed31004_ep0.gif` | U-trap 116: Frozen **brakes motionless at the U mouth from 11 s to 60 s (deadlock timeout)**; ThreshAdapt drifts in and hits the back wall at 38.7 s; the retrained ceiling walks straight into the wall at 12.5 s (≡ ref_pc2) |
| `P4_dr_ceiling/e1_slidedoor37_net1_seed31014_ep0.gif` | sliding door: **the ceiling net is side-swiped by the door disc in the doorway (9.6 s)**; Frozen loiters 20 s and passes when the door is open (≡) |
| `P3_adaptation/none_dyncoll_net0_seed8003_ep0.gif` | no shift: two movers spawn about 1 m from the robot. It turns towards one and is hit at 3.9 s (≡) |
| `E56_dose_onset/cmd_latency35_net0_seed9520_ep0.gif` | 1.4 s latency: all arms overshoot into loops near the goal for 30 s. ThreshAdapt gets in at 31.6 s; Frozen and gated are hit by a mover while looping. The gate toggles 0 ↔ 1 with the left/right swings (≡) |
| `S4b_gate_heldout/actuator_asym_net0_seed9201_ep1.gif` | weak left side: Frozen squeezes between two static obstacles; ThreshAdapt and gated (after one carried episode) take a slightly different line and graze an obstacle (≡) |
| `S4b_gate_heldout/actuator_asym_fall_net1_seed9202_ep0.gif` | **collapse-stall**: the robot sags to 0.175 m and stands still for 35 s commanding "right"; the fall flag fires only at 59.6 s (problem E; ≡) |
| `LC_full_stack/lc_dyncoll_all_arms_net1_seed15057.gif` | the same seed, kinematic / teacher / spiking walker: **all three are hit from the side by a mover** (4.8 / 7.1 / 8.1 s). Three movers converge near the start and one passes through a static obstacle (problem B; ≡) |
| `LC_full_stack/lc_snn_fall_net0_seed14101.gif` | spiking walker collapses during the first turn (2.24 s, nothing nearby) where the teacher walker reaches the goal (≡) |
| `LC2_closed_loop_dagger/lc2_dyncoll_net0_seed86032.gif` | L-C2 walker vs teacher: the trajectories diverge within 1 s (different walker dynamics → different navigator decisions). The L-C2 robot walks into a crossing mover at 4.4 s; the teacher reaches (≡) |
| `L9_mujoco_spiking_walker/l9_dev_L16_fall_s0_seed9000_fwd03.gif` | 16-level programmed `t2c_sp` at 0.3 m/s **rolls over within 1.3 s** (tilt fall while height is still 0.25 m), matching the logged fall at step 65. The float walker on the same episode (`l9_float_…gif`) trots upright (h 0.315) |
| `DA_device_plasticity/da_frozen_vs_dev_L8_net2_seed7000_ep0.gif` | P1 dropout, old net 2: float Frozen **brakes from ~20 s to the timeout**; the 8-level-programmed frozen copy drives to the goal; e-prop dev L8 spins and falls at 13.7 s (problems A, D; ≡) |

Replay checks: `gifs/replay_check.json` (nav; the 4 "mismatch" entries are P3 PC-1 rows, each equal to the
ref_pc2 row), `gifs/replay_check_lc.json`, `gifs/replay_check_da.json`.

## 5. Never-run experiments and recommended order

1. **Deadlock-escape control** (new, cheap, about 1 h on 3 workers). Run Frozen + escape reflex /
   ε-noise on E1 (60 units × 30 eps) and the P1 dropout units. It decides how much of the E1 ThreshAdapt
   and P1 e-prop gains survive a trivial baseline (problem A). Do it before writing the H1′ conclusion.
2. **E7 + M10 meta-ES and the M11 evaluation.** The R1 H1, the thesis's stated headline hypothesis, has
   never been tested. The M11 nets are already trained.
3. **E2 body shifts with DR / ceiling.** actuator_asym is the only body shift where any arm differs from
   Frozen. Watch torque_loss, payload and terrain once (no GIF exists).
4. **E4 world shifts.** Implement them first (faster movers, pursuer, density), additive and
   bit-identical. H1′ predicts no mechanism helps, which is cheap to confirm with Frozen / ThreshAdapt,
   and E4 also measures problem B directly.
5. **L-B as designed:** CPG amplitude/phase modulation and DR-walker arms.
6. **D-A tier 2** (one-factor sweeps at L32), after D-A2 reports.
7. L-A seeds 1–2 (low priority; superseded by L9's 3-seed MuJoCo CPG arms).
8. FPGA synthesis / board / power rig (needs a licensed toolchain; the student's decision).

## 6. Files

`README.md` (this file) · `shift_sanity.json` · `dyn_spawn_14000-16999.json` · `dyn_counterfactual.json` ·
`e1_timeouts.json` · `logs/` · `gifs/<experiment>/*.gif` + `*_strip.png` · `gifs/replay_check*.json`.
Scripts: `scripts/au_outcomes.py`, `au_shift_sanity.py`, `au_dyn_collision.py`, `au_e1_deadlock.py`,
`au_gifs.py`, `au_gifs_lc.py`, `au_gifs_da.py`.
