# T1C: three checks on the spiking terrain walker S_star (plan, fixed before any C1 / C3 episode)

Written 2026-12-15 ~13:20, before the C1 and C3 runs. Only GPU smoke tests (seeds 1/2, 4 episodes, 3 s) have run.
C4 is analytic and was computed while this plan was written (it has no pass bar). The sha256 of this file is in
`PLAN.sha256`. Any later change is logged as a dated amendment at the end; the criteria above it are not edited.

**Walker:** S_star = `p_dsnn+scan64+nc` (`assets/t1_terrain/t1s_final/S_star_g1none_it150.pt`). **Comparators:**
the MLP teacher (`assets/t1_terrain/teacher/teacher_final.pt`) and the MLP reference student
(`assets/t1_terrain/t1s_final/p_mlp_ref.pt`). Training seed: one per arm (as T1). Simulator: Isaac Lab, eval env
`T1-Go2-Eval-v0` (no pushes, no observation noise, nominal mass), 20 s episodes, 50 Hz. One GPU job at a time.

## C1. Command tracking (is S_star a general walker or a 0.6 m/s forward walker?)
* **Training distribution (checked in the Isaac Lab cfg):** stock Go2 rough commands, vx, vy ~ U(-1, 1) m/s;
  heading ~ U(-pi, pi) with the yaw-rate command = clip(0.5 x heading error, -1, 1) rad/s; resampled every 10 s;
  2 % standing envs. The T1 evaluation only used forward 0.6 m/s with heading 0.
* **Commands (vx, vy, wz)**, 13 cells: fwd03 (0.3, 0, 0), fwd06 (0.6, 0, 0), fwd10 (1.0, 0, 0), bwd03 (-0.3, 0, 0),
  bwd06 (-0.6, 0, 0), latp03 (0, 0.3, 0), latm03 (0, -0.3, 0), yawp05 (0, 0, 0.5), yawm05 (0, 0, -0.5),
  yawp10 (0, 0, 1.0), yawm10 (0, 0, -1.0), fwdyawp (0.5, 0, 0.5), fwdyawm (0.5, 0, -0.5).
  Heading command OFF (direct yaw-rate command); the command is fixed for the whole episode.
* **Terrains:** flat, rough_04, slope_up_20, stairs_up_10, stairs_down_10 (T1 eval tiles; pyramids, so every
  direction out of the centre goes up / down). Note: a robot turning in place stays on the 3 m centre platform of the
  stairs / slope tiles, so those turning cells are effectively flat.
* **Seeds (fresh):** terrain seed 7101, spawn seed 7201; 32 episodes per (terrain, command) cell, num-rows 4
  (8 episodes per tile). Same spawns for every arm. Arms: S_star, teacher, p_mlp_ref.
* **Scoring window:** from spawn until the base is 3.25 m (planar) from its spawn point (it is then leaving its own
  tile) or 20 s. Tracking errors are averaged over window steps with t >= 2 s and before any fall.
* **Metrics per cell:** mean abs error of vx, vy and yaw rate (m/s, rad/s), each also as % of the command where the
  component is non-zero; planar error |v_xy - c_xy|; fall rate (termination or tilt inside the window); survival
  = 1 - fall rate, plus mean time alive in the window. Episode means first, then mean over episodes.
* **Pre-set pass bar, "S_star is a general walker":** on flat AND rough_04, in every one of the 13 command cells
  (26 cells): planar error(S_star) <= 1.5 x planar error(teacher) AND yaw-rate error(S_star) <= 1.5 x yaw-rate
  error(teacher), AND S_star fall rate <= 5 % (<= 1/32). All 26 must pass. Point estimates decide; episode-bootstrap
  95 % CIs of the ratios are reported descriptively. Per-axis errors are reported but are not part of the bar (the
  zero-command axes have tiny teacher errors, so a per-axis ratio would mostly test noise).
  The same comparison for p_mlp_ref is descriptive. Stairs and slopes are descriptive only.
* **Video gate (S_star; part of the C1 verdict):** MuJoCo kinematic replay GIFs (`scripts/t1c_clips.py`, 360x270,
  stride 5) of the FIRST recorded episode (k = 0) of: flat yawp10, flat yawm05, flat bwd06, flat latp03, flat latm03,
  flat fwdyawp, stairs_down_10 bwd03, stairs_down_10 bwd06. Teacher clips of the same episodes for reference. I view
  every strip / GIF and write one-line verdicts. **FAIL a clip** if the robot spins or pivots in place without
  stepping, shuffles (feet sliding, no visible lift on some legs), moves in the wrong direction, or falls.
  Supporting numbers (not deciding): touch-down rate and duty per foot, swing clearance, achieved velocity.
  C1 passes only if the numeric bar AND the video gate pass.

## C3. 8-bit check (does S_star walk in int8 with true integer arithmetic?)
* **Fine-tune choice: QAT self-distillation, not `t1s_tgrl.py --qat 8` PPO.** S_star's last stage was PPO with no
  imitation at lr 1e-6, which barely moves the weights (T1 README §2). Under fake-quant with a straight-through
  estimator, steps of that size almost never cross an int8 rounding boundary, so a same-settings PPO run would leave the
  PTQ weights essentially unchanged. Raising the PPO lr is what degraded S3. Self-distillation targets the actual
  question (an int8 network that reproduces float S_star), uses no reward and no teacher, and cannot drift towards a
  different gait. Recipe (`scripts/t1c_qat_distill.py`): student = S_star + per-row int8 fake-quant on every weight
  matrix (`terrain_qat.enable_qat`); label = float S_star's action on the same input; on-policy rollouts of the QAT
  student (DAgger, beta = 0) on `T1-Go2-Rough-Teacher-v0` (S_star's training env: training terrains + curriculum,
  stock noise, random commands); MSE loss; **no firing penalty** (neither encoder nor hidden); 150 iterations x 32
  steps x 2048 envs, 64 Adam steps of 4096 samples per iteration, lr 1e-4 -> 1e-5 cosine; seed 0. **The final
  iteration is the arm** (no selection on any evaluation).
* **Integer model:** `src/nmc/fpga/dsnn_int.py` (spec in its docstring): host-side float normalisation, then int16 Q.12
  inputs, int8 per-row weights (the QAT grid), integer LIF state with Q.15 leak multipliers, integer thresholds and
  biases, membrane readout ACT in Q.12 by one multiply-shift. Torch and numpy implementations are bit-identical
  (self-test). This is what is evaluated, not fake-quant in float.
* **Arms:** `S_star` (float), `ptq_int8` (S_star's float weights quantised per row, integer model, no QAT: the
  reference), `qat_int8` (QAT final, integer model: **the tested arm**), `qat_float` (QAT weights in float arithmetic,
  diagnostic only).
* **Protocol:** T1 quick-screen cells flat, rough_04, slope_up_20, stairs_up_10, stairs_up_15; T1 success rule (no
  fall and >= 3.25 m forward within 20 s, forward 0.6 m/s, heading 0); fresh terrain seed 7102, spawn seed 7202;
  32 episodes per cell; num-rows 1 (T1 protocol). Same spawns for every arm. Every non-teacher arm also runs float
  S_star in shadow and logs the mean |action difference|.
* **Pre-set pass bar:** on each of the 5 cells, success(qat_int8) >= success(S_star float) - 0.05 AND
  fall(qat_int8) <= fall(S_star float) + 0.05. All 5 must pass. The same numbers for ptq_int8 are reported as the
  reference (if PTQ already passes, that is reported plainly and QAT is "not needed on these cells").
  Note: with 32 episodes a 0.05 margin is 1.6 episodes, so the bar is strict.
* **Energy:** E1-v2 accounting (`scripts/t1c_energy.py`, same functions as `t1s_energy_final.py`) at the integer
  qat_int8 model's measured spike rates (pooled over the 5 cells), next to float S_star's rates measured on the same 5
  cells in the same run, and the T1 final-eval figure (329 nJ, 32 cells).

## C4. Fair energy comparison (analytic, CPU)
Same 45 nm int8 accounting as `scripts/t1s_energy_final.py`. Rows: teacher MLP, p_mlp_ref MLP, an MLP with S_star's
exact layout (dense 187 -> 64 scan compression, then [64 + 48] -> 256 -> 256 -> 256 -> 12, no sparsity), an MLP with
the scan compression at p_mlp_ref's widths (decomposition row), S_star at rate 1.0 and at the T1 final-eval measured
rates. Also a compute-only column (no memory). No pass bar: the question is how much of S_star's saving vs p_mlp_ref
comes from the architecture and how much from spiking sparsity.

## Outputs
`archive/T1C_walker_checks/`: README.md, PLAN.md + PLAN.sha256, PROGRESS.md, CSV / JSON results, figures, clips/
(GIFs + strips + index with verdicts). Bulky data in `assets/t1_terrain/t1c/` (git-ignored). Nothing committed.

## Amendment A1 (2026-12-15 13:42, after QAT run 1, before any C3 evaluation episode)
* **QAT run 1 (lr 1e-4 -> 1e-5) diverged from its goal.** On-policy MSE to float S_star rose from 0.027 at iteration
  0 (that is the PTQ starting point) to about 0.049 by iteration 10-76, and the training MSE never went below its
  starting value. With Adam, 64 steps of up to 1e-4 move a weight by several int8 quantisation steps per iteration;
  the update is too large for a T = 2 spiking net whose output depends on spike flips. Run 1 also crashed once at
  iteration 50 (`terrain_qat.bake_qat` deep-copy bug, debug-log `2026-12-15_t1c-qat-run1.md`) and was stopped by me
  at iteration 76. Its log is kept (`assets/t1_terrain/t1c/qat_run1_lr1e-4/`) and reported.
* **Change:** lr 1e-5 -> 1e-6 (cosine), everything else unchanged (150 iterations, final iteration is the arm, no
  selection). The bake uses a safe copy instead of `bake_qat`. The C3 pass bar, cells, seeds and arms are unchanged.
  Run 1's iteration-50 snapshot (`qat_it50.pt`, saved before the crash) is evaluated as an extra descriptive arm
  `qat_run1_it50_int8`.
