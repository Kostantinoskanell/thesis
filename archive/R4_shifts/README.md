# R4 phase 0′: new shifts (E1 trap layouts, E2 body shifts, E3 miscalibration), implemented and severity-screened

**Date:** 2026-11-26 · **Part of:** R4 (`../R4_experiment_design/README.md`, phase 0′) ·
**Navigator screened:** frozen SNN v2 (`assets/t2/s3/s5/seq_T5_reset_dm_sd{,_seed1,_seed2}_s5r2.pt`), MLP r9
(`assets/t2/mlp_r9_motion.pt`) as reference, privileged MPC teacher (`src/nmc/controllers/mpc_teacher.py`) for E1 ·
**Status:** done. Nothing here is committed.

| E2 body shifts (top: constant "forward"; bottom: SNN v2 on the same map) | E1 traps: SNN v2 vs MPC (same start) |
|---|---|
| ![E2](gif_e2_body.gif) | ![E1](gif_e1_traps.gif) |

| E3a mount yaw 30° | E3b range noise σ 1 m | E3c stale scans 30 steps | E3d scan held 2 steps |
|---|---|---|---|
| ![yaw](gif_e3_lidar_yaw.gif) | ![noise](gif_e3_range_noise.gif) | ![stale](gif_e3_lidar_stale.gif) | ![rate](gif_e3_scan_rate.gif) |

*Top-down replays of real Go2NavEnv episodes (MuJoCo dynamics, real raycasts). The trail turns red at the shift
onset. In the E3 GIFs (robot-centred 5.6 m window, from 0.5 s before to 7 s after the 3 s onset), the red outline is
the scan the net receives, drawn at the bearings the net assumes for each ray index. The grey area is the true scan,
and the dotted line is the assumed "ahead" (ray 16). Generator: `scripts/r4_shift_gifs.py` (e1 / e2 / e3).*

## TL;DR

1. **Implemented** (additive, `src/nmc/envs/go2_nav_env.py` + new `src/nmc/envs/trap_layouts.py`). With the defaults
   the env is **bit-identical** to git HEAD: 42 recorded episodes (7 configs × SNN v2 + MLP r9 × 3 seeds) give
   identical SHA-1 trajectory hashes (`bitcheck_before.txt` = `bitcheck_after.txt`). Every shift is registered in
   `scripts/p2_shifts.py` (`make_env_cfg(shift, severity, onset_s)`). The chosen severities are in `R4_CHOSEN` there
   and in `chosen.json`.
2. **Chosen severities.** Frozen SNN v2 sits at 20–60%. Screening seeds were 50000–50019, 3 nets × 20 seeds = 60
   episodes per cell, onset 3 s. The no-shift baseline on the same seeds is **72%** (MLP r9 90%).

   | family | shift (registry name) | chosen severity | SNN v2 | Δ vs no shift (paired) | MLP r9 | SNN falls | how SNN v2 fails | recommendation |
   |---|---|---|---|---|---|---|---|---|
   | E2a | `steer_bias` (walker yaw-rate offset) | **0.7 rad/s** | 47% | −25 [−40, −10] | 40% | 2% | static collisions | **primary E2 asymmetry**: learnable, no balance loss |
   | E2a | `actuator_asym` (left legs' PD + torque limit) | **×0.6** | 52% | −20 [−33, −7] | 55% | 22% | falls | locomotion-level; better for L-B |
   | E2b | `torque_loss` (all legs) | **×0.57** | 37% | −35 [−48, −22] | 55% | 37% | falls | locomotion-level, cliff-like |
   | E2b | `payload` (trunk mass) | **+9 kg** | 50% | −22 [−33, −10] | 55% | 23% | falls | locomotion-level |
   | E2c | `cmd_latency` | **25 steps (1.0 s)** | 47% | −25 [−38, −12] | 45% | 2% | collisions | usable; the delay is large |
   | E2d | `terrain` ice (existing) | **μ = 0.2** | 42% | −30 [−43, −18] | 50% | 28% | falls | as before (M4b) |
   | E3a | `lidar_yaw` (mount rotation) | **30°** | 43% | −28 [−43, −15] | 40% | 2% | static collisions | **primary E3 shift**: learnable; 5–15° do nothing |
   | E3b | `range_noise` | **σ = 1.0 m** | 58% | −13 [−23, −3] | 75% | 0% | collisions | weak; the effect saturates |
   | E3c | `lidar_stale` | **30 steps (1.2 s)** | 50% | −22 [−35, −10] | 55% | 0% | collisions | only very large delays matter |
   | E3d | `scan_rate` | (2 = halved) | 78% | +7 [+2, +13] | 75% | 0% | — | **no effect at any severity ≤ 12**; null-control only |
3. **E1: 20 trap layouts** (`trap_layouts.E1_LAYOUTS`, select with `make_env_cfg("trap", layout_id)`):
   * 6 cul-de-sacs, 5 end-gap detours, 5 sliding doors, 2 zigzags, 2 V funnels.
   * Frozen SNN v2: **12–46% per layout (mean 28.8%)**, pooled over 90 episodes per layout (30 screening + 60 fresh
     confirmation episodes).
   * MPC teacher: **90–100% per layout (98.3% of 400 episodes)**, so every trap is solvable.
   * MLP r9: ≈ 24% on the same layouts, so the traps are not specific to the SNN.
   * SNN v2 fails for structural reasons. Cul-de-sacs: it enters the U and hits the inside. End gaps: it oscillates at
     the wall until timeout. Sliding doors: it is hit by the door. Zigzag / V: collisions and timeouts.
4. **Honest caveats** (details in §5):
   * Only `steer_bias`, `lidar_yaw` and (partly) `cmd_latency` give a navigation-level deficit that is plausibly
     learnable by the navigator.
   * Real actuator weakness, torque loss, payload and ice degrade the **walker**, and SNN v2 mostly fails by falling.
     Those suit L-B (locomotion adaptation) better than navigator plasticity.
   * Realistic magnitudes of mount yaw (≤ 15°), staleness (≤ 0.4 s) and scan rate (2–12× slower) cost nothing
     measurable. The frozen net is already robust to them.

## 1. Implementation

All new behaviour is gated on `shift_type` (or `layout_id >= 0`) and starts at `shift_time_s`, like the M4 shifts. New
`Go2NavConfig` fields (defaults are no-ops):

| shift_type | fields | what happens at onset |
|---|---|---|
| `actuator_asym` | `asym_legs=("FL","RL")`, `asym_scale`, `body_scale_mode="pd"` | The listed legs' position servos get kp, kd and the torque limit (`forcerange`) scaled by `asym_scale` (same torque at the same tracking error, lower saturation; the legged-gym "motor strength" convention). `body_scale_mode="limit"` scales only the torque limit. |
| `torque_loss` | `torque_scale`, `body_scale_mode` | Same scaling on all 12 actuators. |
| `payload` | `payload_kg` | Added to the trunk (`base`) mass at its centre of mass. `body_mass` only: no `mj_setConst`, nothing else changes. |
| `steer_bias` | `steer_bias_rad_s` | Added to the yaw-rate command of every action: the walker curves under "forward" with no loss of balance. Added after the first screen, because the real actuator asymmetry fails through falls rather than a pull (§2). |
| `cmd_latency` | `cmd_latency_steps` | The walker executes the action issued k decisions (k × 40 ms) ago. The history runs from reset, so at onset the robot keeps executing pre-onset actions. |
| `lidar_yaw` | `lidar_yaw_deg` | Rays are cast at yaw + offset + the nominal angles; observation indices are unchanged, so every obstacle appears at the wrong bearing (30° ≈ 2.7 rays). |
| `range_noise` | `range_noise_m` | Zero-mean Gaussian noise on every range in metres, clipped to [0, 8 m]. "Nothing there" rays become noisy too. |
| `lidar_stale` | `lidar_delay_steps` | The LiDAR part of the observation is k decisions old (v, ω, goal channels stay current). |
| `scan_rate` | `lidar_hold_steps` | A new scan arrives only every k decisions and is held in between (2 = halved rate). |
| — | `layout_id` | E1: fixed trap layout (below). Random static and dynamic obstacles are not placed. |

The originals (actuator gains, bias, force range, trunk mass) are stored at construction and restored at every
`reset()` if a body shift was applied. The scan and action buffers are reset per episode.

**E1 layouts** (`src/nmc/envs/trap_layouts.py`):
* **Representation.**
  * A `TrapLayout` holds wall segments, a start pose with jitter (±0.3 m, ±0.5 rad), a fixed goal, and optional
    movers: a disc going back and forth along a segment, e.g. a sliding door.
  * Walls become chains of overlapping mocap discs (r = 0.2 m, 0.3 m spacing). These are extra bodies `obst_w*`,
    added to the XML **only** when `layout_id >= 0`, in geom group 4.
  * So the LiDAR sees a continuous wall, collisions count as `static`, and `privileged_state()` reports the discs as
    ordinary static obstacles. The MPC teacher therefore handles walls unchanged, with its default config.
* **Per-episode variation.** Start jitter and each mover's phase are drawn from the reset seed.
* **Templates.** U cul-de-sac, wall with a gap at the far end, doorway, sliding door, zigzag, alcove, V funnel. They
  are generated in a canonical frame (start left, goal right) and mapped by the 8 symmetries of the square arena.
* **Candidates.** 136 in `CANDIDATES`: 58 in batch 1, plus 78 in batch 2 (the remaining symmetries of near-band
  instances and new parameter variants).
  * IDs are stable.
  * `TrapLayout.signature()` identifies 12 exact duplicates: the mirror-symmetric templates repeat under the
    y → −y mirror.

**Registry** (`scripts/p2_shifts.py`, created by the phase-0 agent and committed in 0896993 with my entries):
* `actuator_asym` (params `legs=FL+RL`, `mode=pd|limit`), `steer_bias`, `torque_loss`, `payload`, `cmd_latency`,
  `lidar_yaw`, `range_noise`, `lidar_stale`, `scan_rate` and `trap` (severity = layout id).
* `R4_ONSET_S = 3.0` and `R4_CHOSEN = {...}` were added after that commit (uncommitted edit).
* **Onset:** the registry default onset is P1's 0.5 s. The screen used **3.0 s**, so pass `--onset 3`.
* **E1 with the P2 runner:** use `--shift trap --severity <id> --layout random`.
  * In that mode the env seed changes per episode (seed·100 + ep), so start jitter and mover phase vary while the map
    stays fixed.
  * `--layout fixed` would replay the identical episode 30 times. The env and the frozen net are deterministic, so
    each unit would score 0 or 1.
  * The screen used env seeds 60000–60029, which never collide with seed·100 + ep for unit seeds ≥ 1000.

## 2. Verification

* **Bit identity** (`scripts/r4_bitcheck.py`). Recorded before any edit, re-run on the final env:
  * 7 configs: none, obstacles, sensor dropout, terrain ice, sensor_bias, goal_drift, sensor_noise_std.
  * × SNN v2 seed 0 and MLP r9 × 3 seeds = 42 episodes. Hashed: full obs, reward and action trajectories.
  * Result: identical. The screen also reproduced the 12 duplicate layouts exactly, which is a free determinism
    check.
* **Physical sanity, open loop** (`scripts/r4_body_sanity.py` → `body_sanity.md`). Empty arena, constant "forward"
  command, onset 1 s, 12 s, 4 runs with a small start-yaw jitter.

  | case | speed (m/s) | heading change (deg) | fell | note |
  |---|---|---|---|---|
  | none | 0.54 | −2 | 0/4 | |
  | steer_bias 0.35 / 0.7 rad/s | 0.26 / 0.10 (net) | +239 / +499 | 0/4 | circles left: forward + 0.7 rad/s ≈ 0.8 m radius |
  | actuator_asym left ×0.8 / 0.7 / 0.6 / 0.55 | 0.53 / 0.49 / 0.22 / 0.37 | +16 / +30 / +10 / +38 | 0, 0, 2, 2 /4 | mild pull to the weak side, then falls |
  | actuator_asym left ×0.6 / 0.4, limit only | 0.51 / 0.13 | +6 / +14 | 0/4 | threshold: fine at 0.6, stalls (sits) at 0.4 |
  | torque_loss ×0.7 / 0.6 / 0.57 / 0.5 | 0.46 / 0.28 / 0.34 / 0.11 | | 0, 2, 0, 3 /4 | slower, then falls |
  | payload 5 / 7 / 9 / 12 kg | 0.51 / 0.40 / 0.41 / 0.23 | | 0, 2, 1, 3 /4 | slower, then falls |

  Body shifts that scale the servos are very nonlinear for this RL walker (kp = 50, limit 24 N·m). Down to ×0.7 there
  is almost no effect. Between ×0.6 and ×0.5 it goes from "slower, sometimes falls" to "falls or sits down". The
  walker does **not** fall immediately: falls come after seconds of degraded walking. In the closed-loop screen at the
  chosen severities, the median fall time after onset is 7.5 s (asym ×0.6), 10.4 s (torque ×0.57) and 6.6 s
  (+9 kg), with the earliest at 2.2 s. On ice μ 0.2 it is 4.5 s (earliest 1.4 s). Fall rates per severity are in the screen table (§3).
* **Visual check** (GIFs above). E2 top row: under steer bias "forward" turns into a tight circle; the weak-left-legs
  robot curves left; +9 kg falls 2.3 s after onset. Bottom row (seed 50005):
  * no shift: reaches the goal;
  * steer bias: hits a static obstacle while drifting;
  * 1 s latency: walks into a moving obstacle it reacted to too late;
  * +9 kg: falls.

  E3: the rotated (red) scan is visibly offset from the true (grey) one; noise jitters the outline; the stale scan
  lags the motion; the held scan steps. E1: SNN v2 enters the U and collides, is hit by the sliding door, and
  oscillates at the end-gap wall for 60 s. MPC detours in all three.

## 3. E2 / E3 severity screen

`scripts/r4_screen.py` (resumable; env from `p2_shifts.make_env_cfg`), tables by `scripts/r4_screen_tables.py`.
* Full table with per-net values, Wilson CIs, collision split, timeouts and "stalled" episodes: `screen_e23.md`.
  Raw rows: `screen_e23.csv`.
* Each cell: 3 nets × 20 seeds (50000–50019) for SNN v2, 20 for MLP r9, one episode each, onset 3 s.
* Δ is the paired difference vs the no-shift baseline on the same (net, seed), with a bootstrap 95% CI.

| shift | severities → SNN v2 success (MLP r9) |
|---|---|
| none | 72% (90%) |
| steer_bias rad/s | 0.2: 75 (90) · 0.35: 73 (80) · 0.5: 60 (65) · **0.7: 47 (40)** · 0.9: 12 (0) |
| actuator_asym × | 0.9: 70 (75) · 0.8: 72 (75) · 0.7: 68 (70) · **0.6: 52 (55)** [falls 22%] · 0.55: 27 (15) [38%] · 0.5: 5 (0) [48%] |
| torque_loss × | 0.8: 72 (85) · 0.7: 63 (75) · 0.6: 53 (60) [18%] · **0.57: 37 (55)** [37%] · 0.55: 22 (20) [47%] · 0.5: 3 (0) [78%] |
| payload kg | 3: 72 (80) · 5: 62 (65) · 7: 52 (70) [18%] · **9: 50 (55)** [23%] · 10.5: 30 (25) [53%] · 12: 17 (15) [72%] |
| cmd_latency steps | 3: 72 · 6: 72 · 10: 73 · 15: 62 (70) · **25: 47 (45)** · 35: 23 (30) · 50: 10 (10) |
| terrain μ | 0.08: 0 [93%] · 0.15: 25 [50%] · 0.17: 25 [50%] · **0.2: 42 (50)** [28%] · 0.28: 65 (70) · sand 1.6: 65 (85) |
| lidar_yaw ° | 5: 65 · 10: 72 · 15: 67 · 25: 50 (60) · **30: 43 (40)** · 40: 32 (40) · 60: 20 (25) |
| range_noise m | 0.1: 67 · 0.25: 65 · 0.5: 60 · **1.0: 58 (75)** · 2.0: 57 (70) · 4.0: 52 (50) |
| lidar_stale steps | 2: 70 · 5: 70 · 10: 72 · 20: 65 (55) · **30: 50 (55)** · 40: 43 (50) · 60: 32 (40) |
| scan_rate hold | 2: 78 · 3: 75 · 5: 75 · 8: 70 · 12: 73 (no severity has an effect) |

[x%] = SNN v2 fall rate. With 60 episodes per cell the CI half-width is ≈ ±12 pts, so the choice targets the middle of
the band. The steep families (torque_loss, actuator_asym, payload, terrain, steer_bias above 0.7) will move a lot
with small severity changes.

## 4. E1 trap layouts

**Screen** (`screen_trap.csv`, `trap_summary.md`, all candidates: `fig_trap_candidates.png`):
* Every candidate got SNN v2, 3 nets × 10 env seeds (60000–60009); batch-1 candidates also MLP r9.
* The 60 unique candidates with SNN v2 in 10–55% got MPC (default `MPCConfig`) on the same 10 seeds. MPC was ≥ 80% on
  all except the three fastest sliding doors (70%).
* Many first-batch traps were floored (0%): the large U's, the long end-gap walls, the narrow zigzags. Easy ones
  (plain doorways ≥ 1 m, alcoves) were ~90–100%.
* Success depends strongly on orientation (the nets are not mirror-symmetric). That is why batch 2 adds the other
  symmetries.

**Selection and confirmation:**
* 20 layouts were picked, spread over the templates, preferring layouts where no net was at 0.
* They were re-run on fresh seeds 60010–60029: SNN v2 3 × 20, MLP r9 20, MPC 10.
* Four picks regressed above 50% on the fresh seeds and were replaced by confirmed candidates: 123 → 121, 124 → 86,
  125 → 93, 55 → 132 (regression to the mean: picking by a 30-episode estimate biases toward the band).

Final set (`e1_layouts.md`, `fig_e1_layouts.png`):

| id | template | SNN v2 pooled (s0/s1/s2), n = 90 | failure mode (static / dynamic / timeout / fell, %) | MLP r9 | MPC (n = 20) |
|---|---|---|---|---|---|
| 115 | U(w 2.4, d 2.2) | 43% (57/40/33) | 56 / 0 / 0 / 1 | 95% | 100% |
| 64 | U(w 3.0, d 2.0, goal offset) | 43% (30/63/37) | 27 / 0 / 29 / 1 | 15% | 100% |
| 67 | U(w 3.0, d 2.0, goal offset), mirrored | 26% (37/13/27) | 36 / 0 / 36 / 3 | 0% | 100% |
| 114 | U(w 2.4, d 2.2) | 26% (37/40/0) | 59 / 0 / 12 / 3 | 0% | 100% |
| 116 | U(w 2.2, d 2.6) | 19% (7/47/3) | 36 / 0 / 43 / 2 | 15% | 100% |
| 11 | U(w 2.0, d 3.0) | 22% (37/27/3) | 74 / 0 / 2 / 1 | 3% | 100% |
| 121 | end gap 2.0 m | 32% (10/80/7) | 0 / 0 / 66 / 2 | 60% | 95% |
| 120 | end gap 2.0 m | 46% (57/10/70) | 17 / 0 / 32 / 6 | 0% | 100% |
| 75 | end gap 1.6 m | 12% (13/3/20) | 51 / 0 / 33 / 3 | 65% | 100% |
| 17 | end gap 1.6 m | 16% (0/37/10) | 2 / 0 / 79 / 3 | 0% | 100% |
| 79 | end gap 2.0 m, offset wall | 14% (0/27/17) | 24 / 0 / 61 / 0 | 45% | 100% |
| 86 | sliding door 1.6 m, 0.4 m/s | 37% (40/37/33) | 1 / 62 / 0 / 0 | 45% | 90% |
| 93 | sliding door 1.4 m, 0.3 m/s | 44% (47/57/30) | 6 / 48 / 2 / 0 | 20% | 100% |
| 90 | sliding door 1.4 m, 0.3 m/s | 33% (30/37/33) | 6 / 59 / 1 / 1 | 55% | 100% |
| 37 | sliding door 1.6 m, 0.4 m/s | 32% (30/40/27) | 0 / 67 / 0 / 1 | 17% | 100% |
| 88 | sliding door 1.4 m, 0.3 m/s | 34% (37/23/43) | 2 / 59 / 1 / 3 | 35% | 95% |
| 130 | zigzag, gaps 2.4 m | 18% (43/0/10) | 66 / 0 / 12 / 4 | 0% | 95% |
| 99 | zigzag, gaps 2.0 m | 17% (30/20/0) | 26 / 0 / 51 / 7 | 0% | 95% |
| 132 | V funnel | 26% (3/37/37) | 23 / 0 / 50 / 1 | 5% | 100% |
| 134 | V funnel | 36% (23/47/37) | 48 / 0 / 11 / 6 | 0% | 95% |

Mean 28.8% (range 12–46%). MPC 98.3% of 400 episodes, min 90% per layout.

Some units are near the floor: about 15 of 60 (layout, net) units are ≤ 10%, e.g. 116/s0, 114/s2, 17/s0. A plastic
arm can only show learning there by escaping from scratch. For E1's DiD this is fine (it is paired), but report
per-layout effects.

## 5. Notes: realism and learnability

* **`steer_bias`** (walker-level yaw drift).
  * Persistent, never trained.
  * Learnable from TD and from the observed yaw_rate: the fix is a constant action bias (prefer "right" to go
    straight).
  * Realistic as an asymmetric or miscalibrated locomotion layer: IMU yaw-rate bias, asymmetric gait. It is not a
    motor model.
  * Clean failure mode (no falls). **Best E2 candidate for navigator plasticity.**
* **`actuator_asym`, `torque_loss`, `payload`, `terrain` ice.**
  * Physically realistic.
  * The deficit is mostly the walker falling (22–37% of episodes at the chosen severities). The pull that actuator
    asymmetry produces (+10…+38° over 12 s) is compensated by the navigator's goal-heading feedback anyway.
  * A navigator can only reduce falls indirectly (fewer turns and brakes). Expect small adaptation effects. These are
    the natural testbed for L-B (per-leg CPG modulation), not E2 navigator plasticity.
  * The dose-response is a cliff (torque ×0.6 → ×0.55: 53 → 22%).
* **`cmd_latency` 1.0 s.**
  * Deficit through late reactions: collisions, no falls.
  * Only very large delays matter (≤ 0.4 s costs nothing). 1 s is realistic only for a remote or networked
    navigator.
  * Learnable in principle (act earlier, brake earlier), but it needs anticipation, not a remap.
* **`lidar_yaw` 30°.**
  * A pure, constant input remap (≈ 2.7 rays). Ideal for "input-level adaptation" if the mechanism can mix
    neighbouring rays (input-layer synaptic plasticity). A per-ray gain gate (S4) cannot rotate.
  * Realistic mount errors (≤ 15°) cost nothing measurable (−7 to +0, n.s.). 30° is a loose or knocked mount.
* **`range_noise`.**
  * The frozen net is very robust: σ = 0.5–2 m costs only 12–15 pts, and even 4 m only 20.
  * Zero-mean white noise can only be fought by temporal filtering, which a reset-per-decision net does not do.
  * Low headroom and low learnability. Keep at most as a secondary shift.
* **`lidar_stale` 1.2 s.** Like latency: only implausibly large delays matter. Low priority.
* **`scan_rate`.**
  * No effect at all, even at one scan per 0.48 s. The robot moves at most 0.25 m per held scan, and the policy is
    mostly reactive to static geometry.
  * No headroom. Use only as a null-control shift: H1′ predicts no mechanism helps.
* **E1 traps.**
  * Deterministic layout, varied start, fixed failure structure.
  * Learnable across episodes (which way round, when to pass the door), and the MPC proves a solution exists.
  * Caveat: walls are disc chains, a geometry absent from training (training used isolated discs). Part of the deficit
    may be "wall-like obstacles are out of distribution", not only "the greedy path is a dead end". The plain
    doorways (≥ 1 m) and alcoves are ~90–100%, so walls per se are not the problem.

## 6. Files

| file | content |
|---|---|
| `src/nmc/envs/go2_nav_env.py` | new config fields + shift code (diff vs HEAD is additive) |
| `src/nmc/envs/trap_layouts.py` | `TrapLayout`, templates, `CANDIDATES` (136), `E1_LAYOUTS` (20), `get_layout` |
| `scripts/p2_shifts.py` | registry entries for all new shifts + `R4_ONSET_S`, `R4_CHOSEN` |
| `scripts/r4_bitcheck.py` | default-path bit check → `bitcheck_before.txt`, `bitcheck_after.txt` |
| `scripts/r4_body_sanity.py` | open-loop body-shift sanity → `body_sanity.md` |
| `scripts/r4_screen.py` | resumable screen (SNN v2 / MLP r9 / MPC) → `screen_<tag>.csv` |
| `scripts/r4_screen_tables.py` | E2/E3 tables → `screen_e23.md` |
| `scripts/r4_trap_summary.py`, `scripts/r4_e1_table.py` | E1 tables → `trap_summary.md`, `e1_layouts.md` |
| `scripts/r4_fig_layouts.py` | layout figures → `fig_trap_candidates.png`, `fig_e1_layouts.png` (panel labels = confirmation-seed success) |
| `scripts/r4_shift_gifs.py` | GIFs (`gif_e1_traps.gif`, `gif_e2_body.gif`, `gif_e3_*.gif`, each ≤ 300 KB) |
| `chosen.json` | chosen severities + onset |
| `screen_*.log` | run logs |

Seeds used: E2/E3 screen env seeds 50000–50019; E1 60000–60029. No evaluation seeds (30000–30149) or P1 seeds
(7000-range) were used.
