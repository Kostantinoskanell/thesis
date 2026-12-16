# I9: why the spiking terrain walker S_star wobbles in yaw, and what fixes it

**Status:** done 16 Dec 2026. Steps 1-2 done 00:40; Step 3 (pre-registered fixes) main eval + regression finished 01:59, analysed and clips viewed the same morning. Nothing is committed.
Plan: `PLAN.md`, sha256 `07a836fd…ffae7` (`PLAN.sha256`), locked 15 Dec 20:08 before any Step 3 episode.

## Plain summary
* **The problem (T1C C1):** S_star = `p_dsnn+scan64+nc` passes 5/26 command-tracking cells, p_mlp_ref (an MLP trained
  on the same data) 24/26. The failures are yaw: about 0.06 rad/s of yaw error when no turn is commanded (teacher
  0.02-0.04), and under-turning in place.
* **What the error is (Step 1).** With no turn commanded, S_star's steady yaw bias is the same as the teacher's
  (0.017 rad/s); the whole excess is a within-episode fluctuation (0.045 vs 0.019). Turning in place, the deficit is a
  steady low gain (0.75 at +0.5 rad/s, 0.90 at +1.0), the same on all five terrains.
* **Cause (Step 2).** S_star's action error against the teacher, on the same states, is 3x p_mlp_ref's and almost
  white: it decorrelates after one 20 ms control step. Each control step of the T = 2, no-carry spiking net is an
  independent set of threshold decisions, so a tiny input change flips spikes and jumps the action (6.5x p_mlp_ref's
  response to a 0.003 input perturbation). The jitter matters most on the four small **hip-abduction** actions, which
  set yaw: taking only those four outputs from the teacher removes the wobble (0.063 -> 0.042 rad/s; teacher 0.040)
  and the under-turn (gain 0.77 -> 1.01).
  - **Not the cause:** the scan encoder (freezing its input changes nothing; 0.3 % of its spikes change between
    steps), the scaling of the yaw-command input (S_star's sensitivity to it is 0.94x the teacher's, same direction).
  - **Not sign-correlated drift.** The I9 hypothesis expected CRPI-style error accumulation. The errors are white
    instead; the yaw wobble is broadband (6x the teacher's power above 4 Hz).
* **Fixes (Step 3, pre-registered, main seeds).**
  - **None of them removes the wobble.**
  - (a) Output EMA: fails. Wobble 0.064 rad/s vs S_star's 0.061; more smoothing adds falls.
  - (b) Yaw-rate PI on the gyro: fails the wobble bar (1.60x teacher [1.53, 1.67], bar 1.5x; 3/14 no-turn cells).
    It **fixes the under-turn**: gain 0.99 at +0.5 and +1.0 rad/s, against 0.75 / 0.89. It gives the best C1 count
    (8/26 vs 6/26; int8 7/26), with no falls, no regressions and +1.4 nJ/step.
  - (c) Learned readout carry: not claimed. 6/26 C1 cells, wobble unchanged; it only partly improves the turn gain
    (0.88 / 0.93).
  - Every arm keeps flat / rough / slope / stairs success and falls, in float and int8; energy 319-325 nJ/step.
  - The wobble needs a fix inside the spiking net's hip-abduction outputs (untested).

## Step 1: the C1 data split into bias and fluctuation (no GPU)
Source `archive/T1C_walker_checks/data/c1_raw.csv` (seeds 7101 / 7201, 32 episodes per cell). Script
`scripts/i9_step1.py`; tables `step1_tables.md` (all 5 terrains, every command, S_star - teacher differences with
episode-bootstrap 95 % CIs), `step1_cells.csv`, figure `step1_yaw_split.png`.
Per episode: err = mean |wz - c|; bias = |mean wz - c|; fluct = err - bias (a lower bound on the oscillating part).

| flat + rough_04 | arm | err | bias | fluct |
|---|---|---|---|---|
| no turn (7 commands) | S_star | 0.061 | 0.017 | 0.045 |
| | teacher | 0.035 | 0.017 | 0.019 |
| | p_mlp_ref | 0.031 | 0.013 | 0.018 |
| turn (6 commands) | S_star | 0.164 | 0.126 | 0.038 |
| | teacher | 0.175 | 0.142 | 0.033 |
| | p_mlp_ref | 0.140 | 0.103 | 0.037 |

* No-turn error ratio S_star / teacher on every terrain: flat 1.78, rough_04 1.70, slope_up_20 1.75,
  stairs_up_10 1.47, stairs_down_10 1.43. The fluctuation part is 2-3x the teacher's on all of them.
* Turn gain (achieved / commanded), S_star / teacher / p_mlp_ref, flat: +0.5: 0.75 / 1.11 / 1.06; +1.0: 0.90 / 1.03 /
  0.97; -0.5: 0.54 / 0.07 (teacher dead zone) / 0.78; -1.0: 0.75 / 0.41 / 0.65. Same S_star numbers on all terrains.
* A small systematic yaw bias exists too (backward 0.3 m/s: +0.031 rad/s, SD across episodes 0.007), but it is no
  larger on average than the teacher's.

## Step 2: per-step diagnosis (fresh seeds 9101 / 9201; evaluation only)
`scripts/i9_probe.py`: same eval env, command setup and scoring window as T1C C1; flat + rough_04; commands fwd03,
fwd06, bwd06, latp03, yawp05, yawp10; 16 episodes per cell, the first 8 logged per step (full observation, action,
pose, foot contacts); same spawns for every driver. Offline analysis `scripts/i9_step2.py` -> `step2_results.md`,
`step2_results.json`, `step2_spectrum_acf.png`, `step2_interventions.png`.

### Closed-loop drivers (no-turn = fwd03, fwd06, bwd06, latp03; 128 episodes; 95 % episode-bootstrap CI)
| driver | what it tests | no-turn yaw err | bias / fluct | turn gain +0.5 / +1.0 | falls |
|---|---|---|---|---|---|
| S_star | baseline | 0.063 [0.062, 0.064] | 0.018 / 0.045 | 0.77 / 0.88 | 0/192 |
| teacher | MLP teacher | 0.040 [0.036, 0.043] | 0.024 / 0.016 | 1.09 / 1.03 | 2/192 |
| p_mlp_ref | MLP student, same data | 0.031 [0.029, 0.033] | 0.012 / 0.019 | 1.03 / 0.99 | 0/192 |
| S_int8 | true integer S_star (`dsnn_int`) | 0.061 [0.060, 0.063] | 0.012 / 0.050 | 0.74 / 0.88 | 0/192 |
| S_hyb_hipab | 4 hip-abduction outputs from the teacher (diagnostic) | **0.042 [0.040, 0.044]** | 0.020 / 0.022 | **1.01 / 0.99** | 0/192 |
| S_hyb_legs | 8 thigh + calf outputs from the teacher (diagnostic) | 0.056 [0.055, 0.057] | 0.018 / 0.039 | 0.99 / 0.98 | 0/192 |
| S_dither | mean of 16 copies with input noise sigma 0.1 (smoothed S_star) | 0.047 [0.046, 0.048] | 0.016 / 0.031 | **0.17** / 0.77 | 0/192 |
| mlp_dither | control: the same dither on p_mlp_ref | 0.035 [0.032, 0.037] | 0.013 / 0.022 | 1.05 / 1.02 | 0/192 |
| S_scanfreeze | scan input held after 2 s (encoder test) | 0.064 [0.062, 0.065] | 0.020 / 0.043 | 0.74 / 0.89 | 0/192 |
| S_cmdgain13 | yaw command input x 1.3 (scaling test) | 0.063 [0.062, 0.064] | 0.018 / 0.045 | 1.06 / 1.18 | 0/192 |

### Same-state action error (offline shadows on S_star's own states, no-turn cells)
| error | joint group | rms | rms / teacher action SD | lag-1 autocorrelation |
|---|---|---|---|---|
| S_star - teacher | hip abduction | 0.162 | **0.48** | 0.24 |
| | thigh | 0.190 | 0.32 | 0.29 |
| | calf | 0.244 | 0.26 | 0.28 |
| p_mlp_ref - teacher | hip abduction / thigh / calf | 0.050 / 0.062 / 0.076 | 0.15 / 0.11 / 0.08 | 0.60 / 0.62 / 0.58 |
| S_int8 - S_star | hip abduction / thigh / calf | 0.103 / 0.116 / 0.144 | 0.30 / 0.20 / 0.15 | 0.02 |

The same picture holds on the teacher's states (`step2_results.md` section 3).

### Other probes
* **Yaw-rate spectrum** (no-turn): S_star 0.0025 rad^2/s^2 above 4 Hz vs teacher 0.0004 (6x); 2-4x more below 1.5 Hz;
  no single gait-locked peak. S_star also steps faster (2.1 touch-downs per second per foot vs 1.5).
* **Discontinuity:** mean |a(x + delta) - a(x)| for delta = 0.003 in normalised input units: S_star 0.019 / 0.022 /
  0.028 (hip / thigh / calf), p_mlp_ref 0.003 / 0.005 / 0.006. Even CPU vs GPU float rounding flips single spikes
  (max action difference 0.097; mean 7e-7).
* **Command and gyro sensitivity** on the same states (d action / d input, mean Jacobian column): S_star 0.94x
  (command) and 0.93x (gyro) the teacher's norm, cosine 0.99-1.00. Not mis-scaled; the turn deficit is closed-loop.
* **Spike flips between consecutive steps:** encoder 0.3 %, h1 2.1 %, h2 4.7 %, h3 4.5 % of (neuron, tick) states.

### Clip verdicts (Step 2; `clips/index_step2.md`, viewed by me)
* S_star straight (flat fwd06): regular trot at 0.61 m/s, feet lift 5-8 cm; the trail is straight at room scale but
  the heading wanders +3.3 to -1.9 deg with sharp yaw-rate spikes, where teacher and p_mlp_ref are smooth
  (`clips/i9s2_9101_flat__fwd06_trails.png`). **Wobble confirmed; gait normal.**
* S_star turning in place at +0.5 (flat yawp05): pivots with small steps (shuffle-turn, as the teacher, T1C); turns
  431 deg in 20 s vs the teacher's 617; the yaw rate repeatedly stalls to about 0 for fractions of a second. **The
  under-turn is these stalls.**
* Hip abduction from the teacher: straight and smooth; turns like the teacher (585 deg).
* Dithered S_star: straight is smoother, but at +0.5 rad/s it turns 59 deg and then **freezes** with all feet planted.
* int8: same as float S_star.

## Step 3: pre-registered fixes (main seeds 9103 / 9203)
Selection on the tuning seed (9102 / 9202, rule in `PLAN.md`), stored in `choice.json`:
* (a) output EMA with beta 0.25. beta 0.40 / 0.55 / 0.70 were excluded for 5 / 18 / 188 falls.
* (b) yaw-rate PI with kp 0.6, ki 0.5, gyro filter tau 0.1 s, integral clamp 0.5, command clamp 1.2.

Learned readout carry (c), trained by DAgger on its own rollouts (`scripts/i9_carry_train.py`, 100 iterations):
* the spiking body is frozen; only the readout, its leak and alpha (initialised at 0) are trained;
* final alpha is 0.21-0.33 on 11 outputs and 0 on the FL hip.
* Control c0 (`S_refit`) has the same training without the carry.

Main C1 evaluation: flat + rough_04, 13 commands, 32 episodes per cell, the same spawns for every arm.
CIs are 95 % episode bootstraps. Falls are tested by TOST against S_star (margin 0.02, 90 % CI).

| arm | C1 cells (26) | no-turn yaw cells <= 1.5x teacher (14) | no-turn yaw err (rad/s) | ratio to teacher [95 % CI] | turn gain +0.5 / +1.0 / -0.5 / -1.0 | falls / 832 | TOST falls | E1-v2 energy (nJ/step) |
|---|---|---|---|---|---|---|---|---|
| S_star | 6 | 3 | 0.061 | 1.73 [1.66, 1.81] | 0.75 / 0.89 / 0.54 / 0.74 | 0 | - | 320.0 |
| (a) S_ema | 5 | 2 | 0.064 | 1.82 [1.74, 1.90] | 0.72 / 0.87 / 0.52 / 0.72 | 1 | EQ | 322.7 |
| (b) S_pi | **8** | 3 | **0.056** | **1.60 [1.53, 1.67]** | **0.99 / 0.99 / 0.95 / 0.89** | 0 | EQ | 321.4 |
| (a+b) S_ema_pi | 6 | 3 | 0.059 | 1.70 [1.62, 1.78] | 0.99 / 0.98 / 0.94 / 0.82 | 2 | EQ | 324.4 |
| (c) S_carry | 6 | 2 | 0.061 | 1.73 [1.65, 1.81] | 0.88 / 0.93 / 0.67 / 0.81 | 0 | EQ | 320.4 |
| c0 S_refit | 5 | 2 | 0.062 | 1.76 [1.68, 1.84] | 0.74 / 0.86 / 0.53 / 0.76 | 0 | EQ | 319.4 |
| S_int8 | 5 | 2 | 0.061 | 1.74 [1.67, 1.82] | 0.75 / 0.88 / 0.55 / 0.76 | 0 | EQ | 319.7 |
| (a) int8 | 4 | 2 | 0.064 | 1.81 [1.73, 1.90] | 0.72 / 0.87 / 0.52 / 0.73 | 0 | EQ | 322.6 |
| (b) int8 | 7 | 2 | 0.057 | 1.63 [1.56, 1.70] | 0.98 / 0.98 / 0.95 / 0.91 | 1 | EQ | 321.1 |
| (a+b) int8 | 5 | 2 | 0.059 | 1.70 [1.62, 1.77] | 0.98 / 0.98 / 0.94 / 0.81 | 4 | EQ | 324.5 |
| (c) int8 | 6 | 2 | 0.061 | 1.75 [1.67, 1.83] | 0.88 / 0.93 / 0.71 / 0.82 | 1 | EQ | 320.6 |
| p_mlp_ref | 25 | 14 | 0.031 | 0.90 [0.85, 0.95] | 1.04 / 1.01 / 0.71 / 0.64 | 0 | EQ | (MLP) |
| teacher | - | - | 0.035 | 1.00 | 1.09 / 1.04 / 0.28 / 0.69 | 4 | - | - |

The per-cell no-turn ratios are in `step3_results.md`. The failing cells are mostly the same for every spiking arm:
* flat: fwd06, fwd10, bwd, lat;
* rough: fwd06, bwd, lat.

Energy is the repo's E1-v2 accounting (`t1s_energy.direct_snn_nj`, with the measured spike rates of each arm), plus
the extra operations:
* EMA: 12 MUL + 24 ADD;
* PI: 3 MUL + 10 ADD;
* carry: 12 MUL.

The arms are equal within 1.5 % (319-325 nJ/step).

**Regression (T1 protocol, seeds 9104 / 9204, 32 episodes per terrain): no regressions.** Every arm, float and true
int8 (`dsnn_int`), scores 30-32/32 on each of flat, rough_04, slope_up_20 and stairs_up_10:
* S_star: 31/32 on stairs, 0 falls.
* S_ema and S_ema_int8: 30/32 on stairs.
* (a+b) int8: one fall on stairs.
* Everything passes the bar (success >= S_star - 0.05, falls <= +0.05).

**Decisions against the pre-registered bars:**
* **(a) EMA: FAIL.** No-turn wobble 0.064, unchanged or slightly worse. It also fails the gait rule in the turn
  clip, and larger beta destabilises the gait.
* **(b) yaw PI: FAIL on the wobble bar.** Ratio 1.60 against the bar of 1.5x; only 3/14 no-turn cells pass. So the
  wobble is **not** fixed classically.
  - The PI **does fix the under-turn**: turn gain 0.99 / 0.99 at +0.5 / +1.0 rad/s, against 0.75 / 0.89 for
    S_star.
  - It gives the best C1 count (8/26, int8 7/26), with no falls and no regression, for +1.4 nJ/step.
* **(a+b): FAIL.** 6/26 C1 cells.
* **(c) learned carry: not claimed.** 6/26 C1 cells is not more than the PI's 8/26, and the wobble is unchanged
  (0.061).
  - It partly fixes the turn gain (0.88 / 0.93), which the refit control without carry does not (0.74 / 0.86).
  - So the carry, not the extra training, gives that gain. That is a small, real effect, but below the bar.

**Why the fixes miss.** Step 2 showed that the wobble is white jitter from one control step to the next, mostly above
4 Hz.
* A PI with a 0.1 s gyro filter can correct only the slow part: the under-turn and the bias.
* An action EMA feeds a lagged action back through S_star's last-action input, a state it was never trained on, and
  adds phase lag to the gait.
* The carry learned only alpha of about 0.2-0.3.

In Step 2, the only change that removed the wobble was taking the 4 hip-abduction outputs from the teacher. This
points at the output precision of the spiking net on those channels: more ticks, or a population or
higher-resolution readout for hip abduction, trained with the body. That is untested, and it would need retraining of
the spiking model.

**Clips (main seed, flat, same episode for all arms; `clips/index_step3.md`, every strip viewed).**
* S_star straight: small heading oscillation; gait normal. Turning: 446 deg in 20 s vs the teacher's 628, with
  stalls.
* (a) EMA:
  - Straight: adds a slow heading drift to -9 deg.
  - Turning: 412 deg, with FR and RL barely lifting, so it **fails the shuffle rule**.
* (b) PI:
  - Straight: same small oscillation as S_star.
  - Turning: 568 deg on the spot, close to the teacher. **Under-turn fixed, gait OK.**
* (a+b): turns 569 deg but wanders 0.53 m off its spot.
* (c) carry:
  - Straight: slow drift to -9.6 deg.
  - Turning: 519 deg, wandering 0.31 m.
* None freezes or falls. Overlays: `clips/i9main_9103_flat__fwd06_trails.png`,
  `clips/i9main_9103_flat__yawp05_trails.png`.

Debug-log: `docs/debug-log/2026-12-16_i9-fixes-fail.md`. Figure: `step3_bars.png`.

## Caveats
* Simulation only; one training seed per network; Step 2 uses one terrain seed and 16 episodes per cell; the CIs
  cover episode variation only.
* The hybrid drivers use the teacher's outputs and are diagnostics, not deployable arms.
* "Fluctuation" from the episode aggregates is a lower bound on the oscillating part (Step 1).
* The C1 bar compares yaw error where none is commanded; there the teacher's own error is 0.02-0.04 rad/s.
* Energy figures are E1-v2 model numbers, not measurements.
* Step 3:
  - The tuning-seed selection step ran with the Windows python, because the WSL python has no pandas. The script
    and the rule were unchanged (PROGRESS 01:12).
  - The clips are single episodes on flat.
  - The carry has one training seed and 100 iterations.

## Files
* `PLAN.md`, `PLAN.sha256`, `PROGRESS.md` (log + resume commands).
* Step 1: `step1_tables.md`, `step1_cells.csv`, `step1_yaw_split.png`.
* Step 2: `step2_results.md`, `step2_results.json`, `step2_spectrum_acf.png`, `step2_interventions.png`,
  `clips/` (GIFs, strips, top-down trails, `index_step2.md`).
* Step 3: `step3_results.md`, `step3_results.json`, `step3_bars.png`, `clips/i9main_9103_*` (GIFs, strips, trails), `clips/index_step3.md`; selection `assets/t1_terrain/i9/choice.json`.
* Code (new; nothing existing changed): `scripts/i9_probe.py`, `i9_step1.py`, `i9_step2.py`, `i9_clips.py`,
  `i9_carry.py`, `i9_carry_train.py`, `i9_select.py`, `i9_step3.py`, `i9_queue.sh`.
* Large data (git-ignored): `assets/t1_terrain/i9/` (per-step logs, trajectories, tiles, carry checkpoints).
* Debug-logs: `docs/debug-log/2026-12-16_i9-yaw-wobble-cause.md`, `docs/debug-log/2026-12-16_i9-fixes-fail.md`.
