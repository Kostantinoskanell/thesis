# I9: S_star's yaw wobble, diagnosis and fixes (plan for Step 3; written before any Step 3 episode)

Written 2026-12-15 ~20:10, after Step 1 (CPU tables from T1C `c1_raw.csv`) and during Step 2 (diagnostic rollouts on
seeds 9101 / 9201, no training). No Step 3 rollout, tuning or training has run. The sha256 of this file is in
`PLAN.sha256` (`.gitattributes`: `-text`, byte-exact). Any later change is a dated amendment at the end; nothing above
it is edited.

**Walker:** S_star = `p_dsnn+scan64+nc` (`assets/t1_terrain/t1s_final/S_star_g1none_it150.pt`), T = 2, no carried
state, membrane readout. **References:** MLP teacher (`assets/t1_terrain/teacher/teacher_final.pt`), p_mlp_ref
(`assets/t1_terrain/t1s_final/p_mlp_ref.pt`). Simulator: Isaac Lab eval env `T1-Go2-Eval-v0` (no pushes, no
observation noise, nominal mass), 50 Hz, 20 s. One Isaac job at a time (`scripts/i9_queue.sh`). Code:
`scripts/i9_probe.py` (drivers + modifiers), `scripts/i9_carry.py`, `scripts/i9_carry_train.py`, `scripts/i9_select.py`,
`scripts/i9_step3.py`.

## 1. Question and what Steps 1-2 are for
T1C C1 failed S_star on yaw (5/26 cells; p_mlp_ref 24/26): mean |yaw-rate error| 0.058-0.064 rad/s with no turn
commanded (teacher 0.02-0.04) and under-turning in place (0.38 / 0.90 for +0.5 / +1.0). Steps 1-2 are diagnostic
(descriptive, no bar). Candidate causes examined: output quantisation of the small hip-abduction actions, the 64-LIF
scan encoder, the scaling of the yaw-command input, the T = 2 rate resolution (step-to-step threshold jitter).

**Known at lock time (Step 2, seeds 9101 / 9201, partial):** S_star's action error vs the teacher on the same states is
about 3x p_mlp_ref's and nearly white (lag-1 autocorrelation 0.24-0.30, vs 0.6 for p_mlp_ref); a 0.003 input
perturbation moves S_star's action 6x more than p_mlp_ref's; taking only the 4 hip-abduction outputs from the teacher
brings S_star's no-turn yaw error to the teacher's level and its turn gain to about 1.0; a 16-copy input-dither average
of S_star reduces the wobble somewhat but stops turning in place at +0.5 rad/s. The arms below were chosen before these
numbers and are not changed by them.

## 2. Arms (Step 3)
| arm | what | spiking body | trained? |
|---|---|---|---|
| S_star | baseline | yes | no |
| teacher, p_mlp_ref | references (ratios use the teacher of the same seed) | no | no |
| **(a) S_ema** | heuristic output low-pass a_t = beta a_{t-1} + (1 - beta) pi(o_t), reset at episode start | yes | no; beta tuned (3.2) |
| **(b) S_pi** | heuristic yaw-rate PI outer loop on the command: gyro = base angular velocity z in the policy observation (IMU gyro), low-pass tau = 0.1 s; e = wz_cmd - gyro_f; I = clip(I + e dt, +-0.5); wz_in = clip(wz_cmd + kp e + ki I, +-1.2). Only the policy's command input changes | yes | no; kp, ki tuned (3.2) |
| (a+b) S_ema_pi | both selected heuristics together | yes | no; descriptive |
| **(c) S_carry** | learned readout-only carry: the 12-unit readout membrane is carried across control steps, u_start = alpha u_end(t-1), alpha = clamp(alpha_raw, 0, 0.95), alpha_raw init 0; alpha, W_o, b_o, d_o trained; spiking body frozen | yes | DAgger (3.3) |
| c0 S_refit | control for (c): identical training with alpha frozen at 0 (readout refit only, no carry) | yes | DAgger; descriptive |
| int8 versions | S_int8, S_ema_int8, S_pi_int8, S_carry_int8 (+ S_ema_pi_int8): true integer forward pass (`nmc.fpga.dsnn_int`; carry: `i9_carry.CarryInt`, alpha in Q.15; EMA in integer Q.12 on the action) | yes | no further training |

No new non-spiking student is trained (user rule). The teacher appears only as the DAgger label source for (c)/(c0)
and as the reference.

## 3. Procedure
### 3.1 Order (sequential GPU queue)
(1) train (c) and c0 -> (2) tuning run -> (3) automatic selection (`i9_select.py`, rule 3.2) -> (4) main C1 evaluation ->
(5) regression evaluation -> (6) clips. Steps (4)-(5) use fresh seeds not used anywhere before.

### 3.2 Tuning of (a) and (b) (tuning seeds only)
* Seeds: terrain 9102, spawn 9202. flat + rough_04, all 13 C1 commands, 16 episodes per cell, num-rows 4.
* Grid. (a): beta in {0.25, 0.40, 0.55, 0.70}. (b): kp in {0.3, 0.6} x ki in {0.5, 1.5} (tau = 0.1 s, I limit 0.5,
  command limit 1.2 fixed). Also run: S_star, teacher (reference).
* Rule per family: exclude a setting with total falls > S_star's + 2 or pooled planar error > 1.15 x S_star's;
  maximise the number of passing C1 cells (26; planar and yaw-rate error <= 1.5 x teacher of the same seed, fall
  rate <= 1/16); ties -> lowest pooled no-turn yaw-rate error (a) / lowest pooled yaw-rate error over all 13 commands
  (b); then the smaller beta / kp / ki. Written to `assets/t1_terrain/i9/choice.json`; no manual override.

### 3.3 Training of (c) and c0 (`scripts/i9_carry_train.py`)
On-policy DAgger (beta = 0: the carry student acts) in S_star's training env `T1-Go2-Rough-Teacher-v0` (training
terrains + curriculum, stock observation noise, random commands with heading control); labels = the teacher's
deterministic action on the same observation; 100 iterations x 32 steps x 1024 envs; ring buffer of 4 chunks;
32 Adam steps per iteration on (chunk, 512-env) blocks with truncated BPTT over the 32-step chunk (readout reset at
episode starts); lr 3e-3 (alpha) / 3e-4 (W_o, b_o, d_o), cosine to 10 %; seed 0 (env seed 7400). **The final
iteration is the arm** (no selection). c0: same with alpha frozen at 0.

### 3.4 Main evaluation (C1 protocol, fresh seeds)
* Seeds: terrain 9103, spawn 9203. flat + rough_04 (the C1 bar cells), all 13 C1 commands, 32 episodes per cell,
  num-rows 4, heading command off, fixed command per episode; scoring window as T1C C1 (until 3.25 m from spawn or
  20 s; errors averaged over t >= 2 s). Same spawns for every arm. Record 1 episode per cell for clips.
* Arms: S_star, teacher, p_mlp_ref, S_ema, S_pi, S_ema_pi, S_carry, S_refit, S_int8, S_ema_int8, S_pi_int8,
  S_ema_pi_int8, S_carry_int8.

### 3.5 Regression evaluation (T1 protocol, fresh seeds)
* Seeds: terrain 9104, spawn 9204. Cells flat, rough_04, slope_up_20, stairs_up_10; T1 success rule (no fall and
  >= 3.25 m forward in 20 s; forward 0.6 m/s with the stock heading controller, heading 0); 32 episodes per cell,
  num-rows 1. Arms: S_star and every fix arm, float and int8.
* No-regression bar (as T1C C3), per cell: success(arm) >= success(S_star float) - 0.05 AND
  falls(arm) <= falls(S_star float) + 0.05, all 4 cells.

## 4. Decision bars (main evaluation, seeds 9103 / 9203)
* **Classical fix (a) or (b)** -- reported as "fixed by a classical method" if, for that arm (float):
  1. every no-turn C1 cell (7 commands fwd03, fwd06, fwd10, bwd03, bwd06, latp03, latm03 x flat, rough_04 = 14 cells)
     has yaw-rate error <= 1.5 x the teacher's (same seeds; point estimates decide; bootstrap CIs reported);
  2. no fall increase: TOST on the fall rate over all 26 C1 cells, arm - S_star paired by episode (same spawns),
     equivalence margin +-0.02, the 90 % bootstrap CI (10,000 resamples of episodes) inside the margin;
  3. no regression (3.5, float) and the gait check (section 5) passes.
  The full 26-cell C1 bar (planar and yaw <= 1.5 x teacher, falls <= 1/32) is reported for every arm as well.
* **Learned fix (c)** -- claimed only if ALL of:
  1. S_carry passes more of the 26 C1 cells than BOTH S_ema and S_pi (strictly more);
  2. equal energy: S_carry's E1-v2 energy per step within +-2 % of S_ema's and of S_pi's (at each arm's measured
     spike rates, filter / controller arithmetic included);
  3. TOST on falls vs S_star as above;
  4. no regression (3.5, float) and the gait check passes.
  Otherwise (c) is reported as "not claimed", with its numbers. c0 tells whether a gain of (c) comes from the carry
  or from the readout refit (descriptive).
* int8 rows: same bars computed and reported (descriptive for C1; deciding for the regression bar of 3.5).

## 5. Video evidence and gait check
MuJoCo kinematic replays (`scripts/i9_clips.py`; side view via `t1c_clips.render_one` + top-down view with the base trail
and a heading arrow) of the FIRST recorded episode (k = 0) of flat fwd06 (straight, no turn) and flat yawp05 (turn in
place at +0.5 rad/s) for S_star, teacher and every fix arm, same spawn. I view every strip and write one verdict line.
Gait check FAILS for an arm if its clip shows freezing (standing still under a non-zero command), a shuffling exploit
(swing feet not lifting where S_star's do: 90th-percentile swing clearance < 50 % of S_star's on 2 or more legs), a fall,
or motion in the wrong direction.

## 6. Energy (E1-v2, as T1 / T1C)
`t1s_energy.direct_snn_nj` at each arm's measured closed-loop spike rates (main C1 run, flat + rough_04 pooled), state
in registers; plus the extra arithmetic at int16 state precision per control step: EMA 12 x (1 MUL + 2 ADD);
PI 3 MUL + 10 ADD; carry 12 x 1 MUL (alpha u). Reported in nJ / step.

## 7. Caveats fixed in advance
One training seed for (c); one tuning seed; simulation only; the C1 bar compares yaw error where no yaw is commanded
(teacher error 0.02-0.04 rad/s, so small absolute differences decide); 32 episodes per cell.
