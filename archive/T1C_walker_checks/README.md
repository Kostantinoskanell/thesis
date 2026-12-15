# T1C: three checks on the spiking terrain walker S_star (before the 17 Dec supervisor meeting)

**Status:** done 2026-12-15 14:15. Nothing is committed. Plan: `PLAN.md`, sha256 `434dd539…416d` (`PLAN.sha256`),
locked before any C1 / C3 episode. Amendment A1 (C3 learning rate, after QAT run 1, before any C3 episode):
sha256 `56957e04…377e` (`PLAN_A1.sha256`). Every number below was re-read from the raw CSVs (`data/`).

**Walker:** S_star = `p_dsnn+scan64+nc`, the T1 perceptive spiking actor. **Comparators:** the MLP teacher and the MLP
reference student p_mlp_ref. Simulation only (Isaac Lab, RTX 4060 Laptop). One training seed per arm, as in T1.

## Verdicts in one table
| check | question | pre-set bar | result |
|---|---|---|---|
| **C1** | Is S_star a general walker, or only a 0.6 m/s forward walker? | flat + rough_04, all 13 commands: planar and yaw-rate error ≤ 1.5× teacher, falls ≤ 5 %; plus a video gate | **FAIL.** Numeric bar 5/26 cells; video gate 2/8 clips. |
| **C3** | Does S_star walk in int8 with true integer arithmetic? | 5 quick-screen cells: success ≥ float − 0.05 and falls ≤ float + 0.05 | **FAIL, on stairs_up_15 only.** QAT −3 episodes, PTQ −2 episodes; identical to float on the other 4 cells. |
| **C4** | How much of the energy saving is architecture, how much is spiking? | none (analytic) | Both matter. Scan compression explains about 63 % of the gap to p_mlp_ref; against its own dense twin, sparsity cuts the cost 3.1×. |

How to read the failures:
* **C1.** The failure is in **yaw**, not in walking ability:
  - S_star never falls on flat, rough or slope in any direction: 2 falls in 2,080 episodes, vs 9 for the teacher and
    10 for p_mlp_ref.
  - It tracks forward, backward and sideways speed as well as the teacher.
  - When no turn is commanded it has a yaw wobble of about 0.06 rad/s, twice the teacher's.
  - In place, it turns only 76–90 % of the commanded rate.
  - On video, its backward, sideways and in-place gaits are ground-skimming shuffles. **The teacher's gait in the same
    clips is the same**, so this is inherited, not added by spiking.
* **C3.** The int8 walker is equivalent to float S_star on every cell except stairs_up_15:
  - stairs_up_15 is a coin-flip cell (S_star 15/32 successes here; 39 % in T1);
  - the paired 95 % CIs of the int8 − float difference include 0;
  - but the bar was set at 5 points, and both int8 arms miss it.
  - **QAT did not help.** The QAT arm moved the actions further from float S_star than plain PTQ did.

## C1. Command tracking
**Design** (PLAN §C1):
* **What the walker saw in training.** The commands follow the stock Go2 rough ranges, checked in the Isaac Lab source:
  - vx, vy ~ U(−1, 1);
  - the yaw rate comes from a heading controller, clip(0.5 × heading error, ±1);
  - commands are resampled every 10 s;
  - 2 % of the envs are standing.
* **Commands tested.** 13 fixed commands with the heading command off (direct yaw rate):
  - forward 0.3, 0.6, 1.0; backward −0.3, −0.6; sideways ±0.3;
  - turn in place ±0.5, ±1.0;
  - forward + turn (0.5, ±0.5).
* **Terrains:** flat, rough_04, slope_up_20, stairs_up_10, stairs_down_10.
* **Seeds and episodes:** fresh seeds 7101 / 7201; 32 episodes per cell; 3 arms, 6,240 episodes in total.
* **Scoring window:** from spawn until the base is 3.25 m from its spawn point (it is then leaving its tile), or 20 s.
  The errors are averaged over the window for t ≥ 2 s.
* **Scripts:** `scripts/t1c_eval.py` (`--cmds`), `scripts/t1c_analyze.py c1`.

**Results** (full per-cell tables for all 5 terrains and 3 arms: `c1_results.md`; data: `c1_cells.csv`, `c1_bar.csv`,
raw `data/c1_raw.csv`). Figure: `c1_tracking.png` (planar error, yaw-rate error and fall rate per command, by terrain).

Pre-set bar, S_star vs teacher (ratio = S_star error / teacher error; bold = the cell fails):

| cmd | flat planar | flat yaw | rough_04 planar | rough_04 yaw | S_star falls |
|---|---|---|---|---|---|
| fwd03 | 1.06 | 0.79 | 0.96 | 0.99 | 0 |
| fwd06 | 1.06 | **2.29** | 1.19 | **2.16** | 0 |
| fwd10 | 1.09 | **1.73** | 1.07 | **1.59** | 0 |
| bwd03 | 0.71 | **3.38** | 0.80 | **2.29** | 0 |
| bwd06 | 0.92 | **2.63** | 1.05 | **2.16** | 0 |
| latp03 | 1.05 | **1.97** | 0.99 | **1.82** | 0 |
| latm03 | 0.86 | **2.25** | 0.96 | **1.89** | 0 |
| yawp05 | 0.86 | **1.64** | 0.97 | **1.79** | 0 |
| yawm05 | **9.36** (teacher stands still) | 0.50 | 1.01 | 1.14 | 0 |
| yawp10 | 0.76 | **1.52** | 0.93 | **1.73** | 0 |
| yawm10 | 0.96 | 0.45 | 0.69 | 0.99 | 0 |
| fwdyawp | 0.94 | **1.66** | 1.06 | **1.72** | 0 |
| fwdyawm | 1.17 | **2.06** | 1.25 | **1.97** | 0 |

**S_star: 5/26 cells pass → FAIL.** p_mlp_ref on the same bar (descriptive): 24/26. Its two failing cells are flat
yawm05 (the teacher's stand-still, below) and rough_04 yawm10 (yaw 1.68×). The episode-bootstrap CIs of every ratio are
in `c1_results.md`.

What the numbers say (from `c1_results.md`; errors in m/s and rad/s):
* **Translation: as good as the teacher.**
  - Planar error 0.043–0.091 on flat (teacher 0.045–0.090).
  - Achieved speed per command, flat: forward 0.28 / 0.61 / 1.05, backward −0.26 / −0.57, sideways +0.25 / −0.26.
    The teacher gets 0.28 / 0.63 / 1.05, −0.24 / −0.56 and +0.24 / −0.25.
* **Yaw wobble.** With no turn commanded, S_star's mean |yaw-rate error| is 0.058–0.064 (mean yaw rate about 0, so it
  is an oscillation of about 3.5°/s). Teacher and p_mlp_ref: 0.02–0.04.
* **Turning in place.** S_star reaches +0.38 / +0.90 / −0.27 / −0.75 for ±0.5 / ±1.0. The teacher reaches
  0.55 / 1.03 / −0.03 / −0.41.
  - **The teacher does not turn at all at −0.5 rad/s**: it stands still in 32/32 episodes on flat, slope and stairs.
  - It does turn on rough_04 (−0.31).
  - Debug-log `docs/debug-log/2026-12-15_t1c-teacher-yaw-dead-zone.md`.
  - In negative turning, S_star is better than its teacher.
* **Falls, all 5 terrains** (out of 13 × 32 = 416 episodes per terrain):

  | arm | flat | rough_04 | slope_up_20 | stairs_up_10 | stairs_down_10 |
  |---|---|---|---|---|---|
  | S_star | 0 | 0 | 0 | 0 | 2 (fwd03, fwd06: 1 each) |
  | teacher | 2 | 2 | 1 | 1 | 3 |
  | p_mlp_ref | 1 | 0 | 0 | 5 | 4 |

* **Stairs and slope (descriptive).**
  - On stairs_up_10 at 1.0 m/s every arm is slowed by the risers: planar error 0.38–0.45.
  - Backward and sideways on both stairs tiles work for all arms.
  - Mean planar error, S_star / teacher / p_mlp_ref:
    - slope_up_20: 0.057 / 0.054 / 0.055;
    - stairs_up_10: 0.123 / 0.109 / 0.114;
    - stairs_down_10: 0.082 / 0.081 / 0.083.
  - Turning in place on stairs or slopes happens on the 3 m centre platform, which is flat.

**Video gate** (`clips/index_c1_7101.md`, viewed by me):
* **Clips.** S_star and the teacher, first recorded episode, 8 pre-declared cells.
* **Close-ups.** An 8-frame side-view close-up per clip (`clips/closeup_*.png`). It was added because foot lift is
  invisible at the overview strips' scale.
* **Foot numbers** (`scripts/t1c_footcheck.py`): clearance, planted fraction, lift-offs per second.

| clip (S_star) | verdict |
|---|---|
| flat yawp10 | FAIL: turns at 0.87 rad/s, but 3 of 4 feet stay < 1 cm off the floor (shuffle-turn) |
| flat yawm05 | FAIL: pivots on planted front feet (planted 95 %); only the rear-left leg steps |
| flat bwd06 | FAIL by the rule: regular 3.1 Hz trot rhythm, stance feet stationary, but swing feet skim the floor (≤ 0.4 cm) |
| flat latp03 | FAIL by the rule: side-steps at 0.24 m/s; front feet barely lift (0.5 / 1.5 cm) |
| flat latm03 | FAIL by the rule: side-steps at −0.27 m/s; FL does not lift (0.1 cm) |
| flat fwdyawp | PASS: walks a 1 m-radius circle in a trot, rear feet lift 5–6 cm |
| stairs_down_10 bwd03 | FAIL by the rule: backs down tread by tread with no fall, but feet slide off the tread edges (0–0.7 cm on three legs) |
| stairs_down_10 bwd06 | PASS: backs down the flight at −0.51 m/s, 3–7 cm clearance |

**The teacher's clips show the same gait in every case.**
* It backs up with 0 cm clearance and side-steps with skimming feet.
* At −0.5 rad/s it does not move at all.
* So the skimming gait is the stock-reward teacher's (Go2 rough: feet_air_time weight 0.01, no collision term), which
  S_star copied. Spiking did not add it.
* It still fails the pre-set gate. On flat forward 0.6 (the T1 command), S_star's rear feet lift 5.5–5.7 cm and its
  front feet 2.0–2.6 cm.

## C3. 8-bit check
**Fine-tune: QAT self-distillation, not `t1s_tgrl.py --qat 8` PPO** (`scripts/t1c_qat_distill.py`).
* Why not PPO:
  - S_star's last stage was PPO at lr 1e-6 with no imitation;
  - under the straight-through estimator, updates that small almost never cross an int8 rounding boundary;
  - raising the PPO lr is what degraded S3.
* Recipe:
  - student = S_star with per-row int8 fake-quant on every weight matrix;
  - label = float S_star's action on the same input;
  - on-policy rollouts of the QAT student (DAgger, β = 0) on S_star's training env;
  - MSE loss; **no firing penalty** of any kind;
  - 150 iterations × 32 steps × 2,048 envs;
  - the final iteration is the arm, with no selection.
* **Run 1 (lr 1e-4 → 1e-5) went the wrong way.**
  - On-policy MSE to float S_star went from 0.027 (= plain PTQ) to about 0.05.
  - It also crashed at its first snapshot (`terrain_qat.bake_qat` deep-copy bug).
  - I stopped it at iteration 76. Amendment A1 lowered the lr.
  - Debug-log `2026-12-15_t1c-qat-run1.md`.
* **Run 2 (lr 1e-5 → 1e-6)** did not improve either: on-policy MSE went 0.027 → 0.030, while the training-terrain level
  rose from 3.5 to 5.7 (`data/qat_run2_log.csv`).
* **Bottom line: surrogate-gradient QAT did not move this T = 2 SNN closer to its float self than plain rounding does.**

**Integer model** (`src/nmc/fpga/dsnn_int.py`; the full spec is in its docstring):
* The host does a float normalisation, then everything is integer:
  - int16 Q.12 inputs, int8 per-row weights;
  - integer LIF state with Q.15 leak multipliers;
  - integer thresholds and biases;
  - the membrane readout gives ACT in Q.12 by one multiply-shift.
* The torch and numpy implementations are bit-identical (self-test).
* Agreement with the fake-quant model: MAE 0.0025–0.0026 on random inputs.
* **Bit widths:** no saturation at 32-bit state in any closed-loop run. Observed widths:
  - scan-encoder state: 28 bits (its unit is s·2^-12; it can be narrowed by a shift);
  - hidden state: 20–23 bits;
  - accumulators: 12 bits;
  - ACT: 17 bits.

**Results** (T1 protocol: forward 0.6 m/s, success = no fall and ≥ 3.25 m in 20 s; seeds 7102 / 7202; 32 episodes per
cell; num-rows 1; the same spawns for every arm). Files: `c3_results.md`, `c3_cells.csv`, `c3_verdict.json`,
`c3_stairs15_paired.json`, raw `data/c3_raw.csv`.

| arm | flat | rough_04 | slope_up_20 | stairs_up_10 | stairs_up_15 (succ / falls) | mean \|Δa\| vs float S_star |
|---|---|---|---|---|---|---|
| S_star (float) | 32/32 | 32/32 | 32/32 | 32/32 | 15/32 / 0 | 0 |
| ptq_int8 (integer, no QAT) | 32/32 | 32/32 | 32/32 | 32/32 | 13/32 / 0 | 0.108 |
| **qat_int8 (integer, tested arm)** | 32/32 | 32/32 | 32/32 | 32/32 | **12/32 / 1** | 0.124 |
| qat_float (QAT weights, float arithmetic; diagnostic) | 32/32 | 32/32 | 32/32 | 32/32 | 9/32 / 0 | 0.123 |
| qat_run1_it50_int8 (run 1 snapshot; descriptive) | 32/32 | 32/32 | 32/32 | 32/32 | 17/32 / 0 | (not logged) |

There are no falls anywhere except the single qat_int8 fall on stairs_up_15.

**Pre-set bar:**
* **qat_int8: FAIL.** stairs_up_15 success −0.094 (bar −0.05); falls +0.031 (bar +0.05, passes). The other 4 cells are
  identical to float.
* **ptq_int8 (reference): FAIL**, stairs_up_15 −0.062.

Paired differences on stairs_up_15 (same spawns; episode bootstrap, 95 % CI):

| arm − float S_star | difference | 95 % CI |
|---|---|---|
| ptq_int8 | −0.06 | [−0.31, +0.19] |
| qat_int8 | −0.09 | [−0.25, +0.06] |
| qat_float | −0.19 | [−0.44, +0.06] |
| run-1 snapshot | +0.06 | [−0.19, +0.31] |

* The cell is close to a coin flip per episode: ptq_int8 and float succeed together in only 5 episodes and disagree in 18.
* So these differences are not distinguishable from noise. The bar is strict: 0.05 = 1.6 episodes.
* qat_int8 and qat_float drift from float S_star by the same amount (0.124 vs 0.123). The integer arithmetic adds
  essentially nothing beyond the int8 weights.

**Energy at the int8 model's measured rates** (`c4_energy.json`; E1-v2 accounting):

| arm | nJ / step | rates (enc, h1, h2, h3) |
|---|---|---|
| qat_int8 (C3 run, 5 cells) | 329.0 | 0.450, 0.053, 0.086, 0.097 |
| ptq_int8 (C3 run, 5 cells) | 326.6 | 0.449, 0.054, 0.083, 0.094 |
| S_star float (C3 run, 5 cells) | 327.3 | 0.449, 0.054, 0.083, 0.093 |
| S_star float (T1 final, 32 cells) | 329.0 | 0.453, 0.054, 0.084, 0.095 |

**So the 329 nJ/step figure does describe a walker that walks in true int8:**
* identical on flat, rough, slope and 10 cm stairs;
* within noise, but outside the pre-set 5-point bar, on 15 cm stairs.

## C4. Fair energy comparison
Same E1-v2 accounting as `scripts/t1s_energy_final.py`: 45 nm, int8 weights, int32 accumulators, int16 state, one
weight fetch per MAC / synaptic event, state in registers. Script `scripts/t1c_energy.py`; data `c4_energy.json`.

| row | nJ / step | compute only (no memory) | weight fetches |
|---|---|---|---|
| teacher MLP 235-512-256-128-12 | 2,052 | 86 | 287 k |
| p_mlp_ref MLP 235-256-128-128-12 | 528 | 33 | 111 k |
| **MLP with S_star's exact layout** (187→64, [64+48]→256→256→256→12, dense) | **1,015** | 53 | 176 k |
| MLP, p_mlp_ref widths + S_star's scan compression (187→64, [64+48]→256→128→128→12) | 402 | 28 | 92 k |
| S_star, every neuron spiking every tick | 1,811 | 41 | 325 k |
| **S_star, measured rates** | **329** | 14 | 58 k |

**How much comes from where:**
* **Against p_mlp_ref (528 → 329, a saving of 199 nJ):**
  - the scan compression alone takes an MLP to 402 nJ, which is 126 nJ (63 %);
  - the remaining 73 nJ (37 %) is what the spiking network saves over a scan-compressed MLP of p_mlp_ref's widths.
* **Against its own dense twin (1,015 → 329):** event-driven sparsity cuts the cost 3.1×. S_star's 3 × 256 body is
  wider than p_mlp_ref's; dense, it would cost about twice p_mlp_ref. Sparsity is what makes that width affordable.
* **The T1 README sentence "an architecture effect, not a spiking-sparsity effect" is therefore only half right.**
  Debug-log `2026-12-15_t1c-energy-attribution.md`. The T1 README is not edited.
* **With versus without SRAM weight fetches.** The headline already includes them: memory is 93–98 % of every row.
  - Compute-only, S_star costs 14 nJ vs 53 for its dense twin and 33 for p_mlp_ref.
  - SRAM-state variant for S_star: 356 nJ (T1).

## Caveats
* **Training seeds and simulator.** One training seed per arm. Simulation only.
  - C1 has one terrain seed with 32 episodes per cell; C3 has one terrain seed.
  - The CIs cover episode variation only.
* **C1 bar wording.** The bar compares yaw error even in cells where yaw is not commanded. There the teacher's error is
  about 0.02–0.03 rad/s, so a 0.03 rad/s absolute difference fails the 1.5× ratio.
  - This was decided in advance and kept.
  - A post-hoc "planar error only" reading would pass 25/26. The 26th is the teacher stand-still cell. That reading
    is not the pre-set bar.
* **Video-gate rule.** "Shuffle = no visible lift on some legs" was applied with clearance numbers from the replay.
  - The teacher fails the same rule.
  - The gate judges S_star alone, as planned.
* **C3 lr amendment.** The C3 learning rate was changed after run 1 (amendment A1, logged before any C3 evaluation).
  Run 1's snapshot is reported too.
* **C3 integer-model boundary.** The integer model takes normalised inputs from the host in float (the normalisation is
  not folded into integer constants, unlike F5). Leak and threshold constants are rounded to Q.15 / integer units.
  Neither is trained for.
* **C3 cell coverage.** C3 covers the 5 quick-screen cells only. The 32-cell int8 behaviour (stairs down, gaps, boxes)
  is not tested.
* **Energy figures.** They are model numbers (E1-v2), not measurements.

## Files
* Plan and progress: `PLAN.md`, `PLAN.sha256`, `PLAN_A1.sha256`, `PROGRESS.md` (log and resume commands).
* C1:
  - `c1_results.md`, `c1_cells.csv`, `c1_bar.csv`, `c1_verdict.json`, `c1_tracking.png`;
  - `clips/` (16 GIFs at 360×270, overview strips, close-ups, `index_c1_7101.md` with verdicts, `clips_c1_7101.json`,
    `footcheck_c1_7101.json`).
* C3: `c3_results.md`, `c3_cells.csv`, `c3_verdict.json`, `c3_stairs15_paired.json`.
* C4: `c4_energy.json`.
* Raw data (`data/`): `c1_raw.csv`, `c3_raw.csv`, `c1_rates.json`, `c3_rates.json` (including the integer-model
  ranges), `qat_run{1,2}_log.csv`.
* Code (new, additive):
  - `src/nmc/fpga/dsnn_int.py`;
  - `scripts/t1c_eval.py`, `t1c_qat_distill.py`, `t1c_analyze.py`, `t1c_energy.py`, `t1c_clips.py`,
    `t1c_footcheck.py`, `t1c_chain.sh`, `t1c_chain2.sh`.
* Large files: `assets/t1_terrain/t1c/` (git-ignored): trajectories, tiles, QAT checkpoints (`qat/qat_final.pt`,
  `qat_run1_lr1e-4/qat_it50.pt`).
* Debug-logs: `docs/debug-log/2026-12-15_t1c-{teacher-yaw-dead-zone,qat-run1,energy-attribution}.md`.
