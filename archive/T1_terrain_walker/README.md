# T1: spiking Go2 walker on uneven ground, stairs, slopes and obstacles

**Status:** finished 2026-12-15. The pre-registered final evaluation is complete; verdicts are below.
Nothing is committed. Large checkpoints and recordings are in `assets/t1_terrain/` (git-ignored).

## One-paragraph result
A **spiking** Go2 walker (`S_star`) now walks on terrain in simulation:
* **Final pre-registered evaluation** (Isaac Lab, fresh terrain seeds 5001–5003, 32 episodes per cell per seed):
  - climbs **10 cm stairs in 96/96 episodes**;
  - crosses rough ground up to 8 cm, slopes up to 40° up and down, 15 cm obstacles and 15 cm boxes about as well as
    its MLP teacher;
  - descends stairs up to 25 cm.
* **The user's T1-S success criterion is met:**
  - H1a–H1c pass on the numbers;
  - H1d passes on video: the clips show real climbing and crossing; it is not a metric loophole.
  - Gait caveat: on flat ground S_star's front feet step lower and less regularly than the teacher's (§5).
* **Where it fails:**
  - 15 cm stairs: 39 % [23, 54], vs 24 % for the teacher;
  - 20 cm and 25 cm stairs up: 0 %, same as the teacher;
  - gaps of 20 cm and more: falls into them.
* **Energy:** about **329 nJ per 50 Hz step** (E1-v2, 45 nm, int8), vs 2,052 nJ for the teacher MLP and 528 nJ for a
  same-input MLP student. **[Corrected 15 Dec by T1C/C4, see `archive/T1C_walker_checks/`:]** the saving has two
  parts. Against the MLP student, the scan compression (187→64) gives about 63 % and spiking sparsity about 37 %.
  An MLP with S_star's exact layout would cost 1,015 nJ, so sparsity cuts S_star's own dense cost 3.1×, and that is
  what makes the 3×256 spiking body affordable.
* **MuJoCo sim-to-sim:** the result holds on flat, rough, slopes, 10 cm stairs up, stairs down and boxes. It does
  **not** hold on 15 cm stairs up: 0/10 in MuJoCo vs 39 % in Isaac.
* **What did not work:**
  - **PPO fine-tuning:** it made the walker worse.
  - **Spiking RMA:** the latent collapsed, so no estimator was learned.
  - **The blind spiking walker:** it cannot handle stairs of 15 cm or more.
* **Where the credit goes:** what made the spiking walker work is the **architecture change plus DAgger** (direct
  input, no carried membrane state, membrane readout, a 64-neuron spiking scan encoder), not RL.

## 1. Goal and history
Goal: make the thesis' spiking Go2 walker, which had only ever been trained and tested on flat ground (L9 `t2c_sp`),
walk on uneven ground, stairs, slopes and obstacles.

**Stages:**
1. **Literature and plan.** `PLAN.md` §1–§6. The literature list is appended to `docs/references/locomotion.md`
   ("T1 sweep").
2. **Teacher.** Isaac Lab Go2 rough-terrain PPO (Rudin et al. 2022 recipe):
   - stock config plus a base-height target and an out-of-bounds timeout (task `T1-Go2-Rough-Teacher-v0`);
   - 3,000 iterations, 4,096 envs, about 8 h on the RTX 4060 Laptop;
   - terrain level 6.0 at the end;
   - training curve in `results/teacher_curve.png`; gate in `results/teacher_gate.md`; GIFs in `gifs/`.
3. **DAgger students (T1 proper, PLAN §7).**
   - PopSAN-style spiking students (the L9 recipe) failed the binding stop rule twice (gates A and B, `snn_gate/`):
     crouched and stumbling climbs, falls at the first step.
   - The plan then fell back to the MLP students.
4. **T1-S, a user override (PLAN §8).** "Spiking must work."
   - MLP/GRU students paused. One P-MLP is kept as an evaluation-only reference row.
   - Stages:
     1. architecture pilot (§8.2);
     2. S1/S1b DAgger (§8.3b);
     3. S2 TGRL-style PPO pilot and G1 (§8.3c);
     4. S3 main RL run and G2 (§8.3d–e);
     5. S4 spiking RMA (§8.4, §8.4a);
     6. pre-registration, then the final evaluation (this README).

## 2. Design (final)
* **Teacher**
  - MLP 235→512→256→128→12, inputs proprio 48 + 187-ray height scan.
  - PPO with an asymmetric privileged critic.
  - `assets/t1_terrain/teacher/teacher_final.pt`.
* **S_star: perceptive spiking student** (`p_dsnn+scan64+nc`, `src/nmc/locomotion/terrain_snn2.py`)
  - Inputs:
    - height scan (187) → 64 LIF scan encoder (direct current input);
    - proprio (48) → first hidden layer.
  - Body: LIF 256-256-256, T = 2 ticks per 50 Hz step, **no carried membrane state**, linear membrane readout of
    12 actions.
  - Training:
    - DAgger from the teacher (S1b: 600 iterations, 512 envs, encoder firing penalty off);
    - then 150 iterations of PPO at lr 1e-6 with the teacher's critic and no imitation term (G1 `none`; selected
      on screening seeds, PLAN §8.3e).
  - At lr 1e-6 the PPO stage barely moves the weights. S1b alone scored 0.862 on the screen vs 0.912 after PPO, a
    one-cell difference within noise. **S_star is effectively a DAgger-distilled spiking network.**
* **blind_s1: blind spiking student** (`b_dsnn+nc`). Same body, input = 5-frame proprio stack (240), DAgger only (S1).
* **s3a.** S_star's lineage after 600 PPO iterations (the S3 rule winner); descriptive arm.
* **s4_rma_snn / s4_rma_gru / s4_plain.** ROA-style RMA on the blind body (PLAN §8.4):
  - a spiking ALIF adapter (14.9 k parameters) vs a GRU adapter with an equal budget (14.9 k) vs no adapter;
  - the latent collapsed (debug-log `2026-12-15_t1s-rma-latent-collapse.md`).
* **p_mlp_ref.** The paused perceptive MLP DAgger student (235→256→128→128→12, seed 0, iteration 600). Evaluation
  only; no non-spiking arm was trained after the override.

## 3. Evaluation protocol (pre-registered)
* **Pre-registration:** `preregistration.json`, sha256 `2e1f4466…de4c` (`preregistration.sha256`).
  - Locked 02:03 on 12-15, before any final-evaluation episode.
  - It also hashes 25 code, plan and checkpoint files; all 25 were re-verified unchanged after the evaluation.
* **Simulator and terrain:** Isaac Lab, 32 cells:
  - flat; rough 2/4/6/8 cm; slopes up and down 10/20/30/40°;
  - pyramid stairs up and down 5/10/15/20/25 cm;
  - boxes 5/10/15 cm; gaps 10/20/30 cm; obstacles 5/10/15 cm.
* **Seeds:** terrain seeds 5001–5003, spawn seeds 6001–6003, 32 episodes per cell per seed, command 0.6 m/s forward.
* **Success:** no fall, and ≥ 3.25 m forward progress within 20 s.
* **Statistics:** bootstrap over terrain seed, then episode (10,000 replicates); Holm over the H4 family.
* **Training seeds:** one per arm (the budget). **The CIs cover evaluation variation only, not training-seed
  variation.**

## 4. Results

### 4.1 Pre-registered hypotheses (S_star)
| hypothesis | criterion | result | verdict |
|---|---|---|---|
| H1a stairs_up_10 success | 5th percentile ≥ 0.80 | 1.00 (96/96), 5th percentile 1.00 | **MET** |
| H1b rough 2/4/6 cm falls | 95th percentile ≤ 0.20 | 0/288 falls, 95th percentile 0.00 | **MET** |
| H1c slopes ±10/20/30° falls | 95th percentile ≤ 0.20 | 0/576 falls, 95th percentile 0.00 | **MET** |
| H1d video (stairs_up_10, rough_04, slope_up_20) | real climbing / crossing | see §5 | **MET** (§5) |
| **H1 (all four)** | | | **PASS** |
| H2 highest level with success ≥ 0.5 | descriptive | see the table below | |
| H3 energy | descriptive; advantage only if below the MLP row | 329 nJ vs MLP row 528 nJ | lower (deterministic accounting) |
| H4a rma_snn − plain (15 cells) | 5th percentile > 0 (Holm) | −0.008 [−0.019, 0.001]; Holm p = 0.97 | **not confirmed** |
| H4b rma_snn − rma_gru | two-sided 90 % CI excludes 0 | −0.006, 90 % CI [−0.012, −0.001]; Holm p = 0.047 | excludes 0, but uninformative (latent collapsed) |

**H2, the highest level with success ≥ 0.5:**

| arm | rough | slope up | slope down | stairs up | stairs down | boxes | gap | obstacles |
|---|---|---|---|---|---|---|---|---|
| teacher | 8 cm | 40° | 40° | 10 cm | 25 cm | 15 cm | 10 cm | 15 cm |
| S_star (SNN) | 8 cm | 40° | 40° | 10 cm | 25 cm | 15 cm | 10 cm | 15 cm |
| blind_s1 (SNN) | 8 cm | 40° | 40° | 10 cm | **15 cm** | 15 cm | 10 cm | 15 cm |
| s4 arms (SNN) | 8 cm | 40° | 40° | 10 cm | **15 cm** | 15 cm | 10 cm | 15 cm |
| s3a (SNN) | 8 cm | 40° | 40° | 10 cm | 25 cm | 15 cm | 10 cm | 15 cm |
| p_mlp_ref (MLP) | 8 cm | 40° | 40° | 10 cm | 25 cm | 15 cm | 10 cm | 15 cm |

Per-cell success with 95 % CIs and fall rates for all 8 arms are in `t1s/final_results.md` (`.json`). The data are
in `t1s/final.csv`.

### 4.2 Hard cells (success [95 % CI] / fall rate; final seeds)
| cell | teacher | **S_star** | blind_s1 | p_mlp_ref | s3a | s4_rma_snn |
|---|---|---|---|---|---|---|
| stairs_up_15 | 0.24 [0.12, 0.36] / 0 | **0.39 [0.23, 0.54] / 0** | 0.00 / 0.14 | 0.19 [0.09, 0.29] / 0 | 0.10 / 0 | 0.01 / 0.07 |
| stairs_up_20 | 0.00 / 0 | **0.00 / 0** | 0.00 / 1.00 | 0.00 / 0 | 0.00 / 0.47 | 0.00 / 1.00 |
| stairs_down_20 | 0.98 / 0.02 | **0.96 / 0.04** | 0.26 / 0.74 | 0.99 / 0.01 | 0.90 / 0.10 | 0.48 / 0.52 |
| stairs_down_25 | 0.83 / 0.17 | **0.82 / 0.18** | 0.01 / 0.99 | 0.84 / 0.15 | 0.70 / 0.30 | 0.00 / 1.00 |
| boxes_15 | 0.78 / 0.03 | **0.80 / 0.06** | 0.60 / 0.09 | 0.69 / 0.03 | 0.59 / 0.16 | 0.55 / 0.07 |
| gap_20 | 0.10 / 0.71 | **0.17 / 0.83** | 0.19 / 0.50 | 0.30 / 0.67 | 0.20 / 0.73 | 0.07 / 0.30 |
| gap_30 | 0.01 / 0.60 | **0.02 / 0.91** | 0.01 / 0.66 | 0.05 / 0.78 | 0.03 / 0.95 | 0.00 / 0.70 |
| slope_up_40 | 0.91 / 0 | **1.00 / 0** | 1.00 / 0 | 0.95 / 0 | 0.69 / 0.01 | 1.00 / 0 |

How to read the high stairs:
* **20 cm and 25 cm stairs up:** every perceptive arm, teacher included, stops at the first riser without falling.
* **Blind arms on stairs up:** they keep trying and fall.
* **High stairs down:** the blind arms fall; the perceptive arms do not.

**Exploratory paired contrasts** (`t1s/final_contrasts_exploratory.md`): not pre-registered, no multiplicity
correction.
* **S_star − teacher:**
  - all 32 cells: +0.01 [−0.00, 0.03];
  - stairs_up_15: +0.15 [−0.02, 0.30];
  - slope_up_40: +0.09 [0.02, 0.19].
  - **No "student beats teacher" claim is made.** The only CI that excludes 0 is slope_up_40, where the teacher
    occasionally stalls. S_star was also selected on screening seeds, among 7 candidates, for its stairs_up_15
    score.
* **S_star − p_mlp_ref:**
  - all cells: +0.00 [−0.01, 0.02];
  - stairs_up_15: +0.20 [0.02, 0.38];
  - gap_20: −0.14 [−0.31, 0.03].
  - The spiking student is **not worse** than the same-input MLP student overall. This is **not** a formal
    non-inferiority test: the MLP row was not pre-registered as a comparator, and it is a single training seed of a
    differently trained (DAgger-only) network.
* **S_star − blind_s1:**
  - stairs_down_25: +0.81 [0.69, 0.92];
  - stairs_up_15: +0.39 [0.23, 0.54];
  - all cells: +0.06 [0.04, 0.08].
  - **Perception is what makes high stairs possible.**

### 4.3 Energy (H3; `t1s/energy_final.json`, `scripts/t1s_energy_final.py`)
E1-v2 accounting: 45 nm, int8 weights, int32 accumulators, int16 state. The headline figures keep the state in
registers, as in L9/F5. Spike rates are the closed-loop means over the 3 final seeds and all 32 cells.

| arm | nJ / step (state in registers) | state in SRAM | mean rates (enc, h1, h2, h3) |
|---|---|---|---|
| teacher MLP 235-512-256-128-12 | 2,052 | | dense |
| p_mlp_ref MLP 235-256-128-128-12 | 528 | | dense |
| **S_star** | **329** | 356 | 0.45, 0.05, 0.08, 0.10 |
| s3a | 329 | 357 | similar |
| blind_s1 | 532 | 557 | –, 0.11, 0.09, 0.10 |
| s4_plain | 524 | 549 | |
| s4_rma_snn | 553 + ≤ 5 (adapter, upper bound) | 578 | |
| s4_rma_gru | 553 + 31 (GRU adapter) | 578 | |

Reading:
* **S_star vs the MLP student:** 0.62×. **S_star vs the teacher:** 0.16×.
* Most of S_star's cost is the dense input stage, which is computed once per step and held over T = 2. That cost is
  small only because the scan is compressed by a 64-neuron encoder.
* The blind SNN has a 240×256 dense input and costs as much as the MLP student (532 vs 528 nJ).
* ~~So the energy result is an architecture effect, not a spiking-sparsity effect.~~ **Corrected (T1C/C4, 15 Dec):** it
  is both. Against p_mlp_ref, compression gives 126 of 199 nJ (63 %) and sparsity 73 nJ (37 %). S_star's dense twin
  costs 1,015 nJ vs 329 nJ measured (3.1×).
* The accounting is deterministic, with no CI. Rates vary little across seeds.

### 4.4 MuJoCo sim-to-sim (exploratory, H5; `t1s/sim2sim_final.md`)
**Setup:**
* MuJoCo 3.10, Menagerie Go2, heightfield copies of the final terrain tiles;
* height scan from MuJoCo ray casts;
* 10 episodes per cell, no retuning.

| cell | teacher MJ / Isaac | S_star MJ / Isaac | blind_s1 MJ / Isaac |
|---|---|---|---|
| flat, rough 4/8, slopes ±20, stairs down 10, boxes 10 | 10/10 everywhere | 10/10 everywhere | 10/10 everywhere |
| stairs_up_10 | 9/10 / 0.96 | **10/10** / 1.00 | 10/10 / 0.94 |
| stairs_up_15 | 4/10 / 0.24 | **0/10** [0, 0.28] / 0.39 | 1/10 / 0.00 |
| stairs_down_20 | 9/10 / 0.98 | 8/10 / 0.96 | 5/10 / 0.26 |

* The ≤ 10 cm stairs, rough-ground and slope results **transfer to a second simulator**.
* The 15 cm stairs result does **not** transfer for S_star: 0/10 in MuJoCo. The teacher does better in MuJoCo (4/10).
  - So S_star's Isaac edge over the teacher at 15 cm is simulator-specific.
  - 15 cm is the edge of what any of these policies can do, and it is sensitive to contact modelling.

### 4.5 FPGA note (estimate only, not synthesised; `t1s/fpga_note_t1s.md`, `scripts/t1s_fpga_note.py`)
* **Weights (int8):**
  - S_star: 174,784, about 43 BRAM36 for weights + 6.5 for the rest = 35 % of a Zynq-7020;
  - blind_s1: 195,584 (48 BRAM36).
* **Scan cost:** the height scan costs only 187 × 64 = 12 k weights (3 BRAM36), thanks to the scan encoder. The
  memory is dominated by the two 256×256 hidden layers, which are 4× F5's 128-wide layers.
* **Fit:**
  - **Zynq-7020:** it fits alone, but not next to the F5 navigator (that stack already uses 139/140 BRAM36).
  - **KV260:** it fits in URAM.
* **Logic:**
  - the dense input stage needs about 4 MAC DSPs;
  - estimated latency is about 0.22 ms per step at mean rates, < 1.5 ms dense bound (the period is 20 ms).
* **Quantisation:** post-training int8 quantisation shifts this SNN's actions about 6× more than the MLP's. An FPGA
  port therefore needs QAT (`src/nmc/locomotion/terrain_qat.py`, written and unit-tested, not yet used in a final arm)
  and a closed-loop re-check.

## 5. Video verdicts (H1d and the rest)
**Selection rule (pre-registered).**
* Per arm × cell: the first recorded episode and the lowest-progress recorded episode of terrain seed 5001.
* Rendered by MuJoCo kinematic replay of the Isaac states on the same tile.
* The extra GIFs use rules declared in PROGRESS before viewing:
  - side-by-side = recorded episode k = 0;
  - failure = first recorded non-success episode (`--pick fail`).
* Verdicts marked EYE were viewed by me; the others in `t1s/final_clips/index_t1s_final_5001.md` are auto-generated
  from the gait metrics and say so.

**H1d (pre-registered clips).**
* **stairs_up_10:** S_star climbs the flight tread by tread to the top platform in both clips.
  - The slowest recorded episode climbs at 0.38 m/s; the first episode crosses at 7.2 s (teacher 6.8 s, side by
    side).
  - All four feet lift on stairs: duty 0.63–0.79, swing clearance about 17 cm.
* **rough_04:** walks across at 0.56–0.60 m/s with alternating legs.
* **slope_up_20:** walks up and crosses.
* Base height is normal (0.32–0.34 m) and stance slip is 0.05 m/s, the same as the teacher.
* No stalling, sliding or metric loophole. **H1d MET.**

**Other observations (EYE).**
* **Flat-ground gait.** S_star's rear legs trot regularly at about 2 Hz with 4–7 cm swings. Its **front feet swing
  low (< 2–6 cm) and irregularly**: duty 0.92–0.97 at the 2 cm contact threshold.
  - The teacher also lifts its front feet little (front-left duty 0.96, 2–4 cm swings), but at a regular rhythm.
  - So the low front swing is inherited. S_star's irregular front stepping on flat ground is **more shuffle-like
    than the teacher's**, although speed tracking (0.60 m/s) and slip are identical.
  - On stairs this goes away (all feet lift).
  - Plots: `t1s/final_clips/*flat*_gait.png`, `t1s/final_gait_ref/`.
* **15 cm stairs up:** climbs one or two treads, then stands with its front legs on a riser for the rest of the
  20 s. The teacher stalls at the same riser in the same episode (side-by-side); so does MuJoCo.
* **20 cm stairs up:** front legs reach the first riser; stuck for 20 s, no fall. Same for the teacher.
* **Stairs down 20 cm and 25 cm:** walks down step by step and crosses. Side-by-side with the teacher on 20 cm:
  same behaviour; S_star crosses at 7.5 s, the teacher at 8.2 s.
* **boxes_15 (lowest-progress clip):** wedges its front legs on a box at about 4 s; stuck, no fall.
* **gap_20 / gap_30:** front legs drop into the gap and the robot ends lying in it. No gap-stepping skill; the
  teacher fails here too.
* **Blind spiking (blind_s1):**
  - on 25 cm stairs down it walks off the platform edge without slowing, pitches over and falls (3.4 s);
  - on 15 cm stairs up it keeps pushing at the riser.
  - s4_rma_snn: same pitch-over fall on 25 cm stairs down.
  - **A blind spiking walker cannot see the drop.**
* **Sim-to-sim:** S_star in Isaac vs MuJoCo on 15 cm stairs, episode 0: both stall at the same riser. On 10 cm
  stairs both climb.

## 6. Deviations from the plan (all logged in PLAN §7–§8.4a and PROGRESS)
1. **T1 → T1-S.** The binding SNN stop rule fired, then the user overrode it (PLAN §7.4, §8). The MLP/GRU students
   were paused, and the original MLP-student hypotheses were withdrawn before any final episode.
2. **New architecture.** PopSAN with carried state (L9) → DirectSNN without carry (pilot rule, §8.2).
3. **S1 dead scan encoder → S1b** with the encoder penalty off (§8.3b).
4. **Fixed lr instead of KL-adaptive.** An lr pilot was run; its guard was amended before the comparison was seen
   (§8.3a).
5. **S2 at 2,048 envs** instead of 4,096 (VRAM).
6. **S3 collision / air-time fix** (Rudin et al. 2022, Table 2 terms) after the gait analysis (§8.3d).
   - It did not help.
   - **Oversight:** `t1s_tgrl.py` still penalised scan-encoder firing (`fire = ac + en`) in the perceptive S2/S3
     runs. This is the likely driver of the S3 decay (debug-log `2026-12-14_t1s-rl-degrades-stairs.md`).
   - S_star's 150 iterations at lr 1e-6 were too short for the penalty to matter: its encoder fires at 0.45 in the
     final evaluation. The S4 arms are blind and have no scan encoder.
7. **Post-hoc S_star selection** on screening seeds (§8.3e). The final seeds are fresh.
8. **S4 amendments** (§8.4a); a GPU-contention restart (debug-log `2026-12-15_t1s-gpu-contention.md`).
9. **Order of the video verdicts:** the pre-registration says they are written before the statistics; **in fact the
   analysis script ran first** (02:45).
   - The clip-selection rule was fixed in the pre-registration: first + lowest-progress recorded episode of seed 5001.
   - The verdicts below are written against that fixed set, so no clip choice was influenced.
   - It is still an order deviation.
10. **GIF storage.** All 32 cells × {S_star, teacher} clips are in `assets/t1_terrain/t1s_final/clips_all/`. The
    archive keeps 11 cells per arm, under a rule written in PROGRESS before the clips were viewed.

## 7. Caveats (read before citing)
* **Training seeds:** one per arm. All CIs are over evaluation terrain and episodes only.
* **Simulation only:** no hardware. MuJoCo agrees except at the 15 cm stairs edge.
* **Where S_star's ability comes from:** DAgger distillation from a strong teacher. It does not exceed the teacher
  in a way that transfers across simulators. RL fine-tuning, as run, degraded it (S3).
* **Spiking RMA:** H4 is uninformative because the latent collapsed. The two-phase RMA (train the encoder first,
  then the adapter) was not run.
* **Selection:** S_star was selected among 7 screened candidates. The final seeds remove the selection bias from
  the final numbers, but not the choice of the stairs-15-favouring candidate.
* **Energy:** E1-v2 model numbers, not measurements. The headline assumes state in registers.
* **The dense input stage:** it is computed on analog (non-spike) inputs, as in standard direct encoding. Calling it
  "fully spiking" would be inaccurate: the input layer is a dense int8 MAC.
* **Prior work:** fully spiking walkers on stairs exist (Jiang et al. 2023). T1 does not claim a first.

## 8. GIF list
Archive copies are reduced (360×270, stride 5). Full-resolution versions are in
`assets/t1_terrain/t1s_final/gifs_fullres/` and `clips_all/` (git-ignored).

* **`t1s/final_clips/`:** 44 GIFs, plus a contact-strip PNG and a gait plot/JSON for each.
  - Arms: S_star and teacher. Clips: first + lowest-progress episode.
  - 11 cells: flat, rough_08, slope_up_40, slope_down_40, stairs_up_10, stairs_up_15, stairs_down_20,
    stairs_down_25, boxes_15, gap_20, obstacles_15.
  - Index with verdicts: `index_t1s_final_5001.md`.
  - All 32 cells (128 GIFs) are in `assets/t1_terrain/t1s_final/clips_all/`.
* **`t1s/final_gifs/`:**
  - side-by-side teacher | S_star: `sbs_teacher_vs_Sstar_{stairs_up_10, stairs_up_15, stairs_down_20, rough_08,
    boxes_15}.gif`;
  - failure, one per arm at its hardest failing level: `fail_teacher_stairs_up_20`, `fail_S_star_stairs_up_20`,
    `fail_S_star_gap_30`, `fail_blind_s1_stairs_up_15`, `fail_blind_s1_stairs_down_25`, `fail_s3a_stairs_down_25`,
    `fail_s4_rma_snn_stairs_down_25`, `fail_s4_rma_gru_stairs_down_25`, `fail_s4_plain_stairs_down_25`,
    `fail_p_mlp_ref_stairs_up_20`;
  - Isaac vs MuJoCo: `sim2sim_Sstar_isaac_vs_mujoco_{stairs_up_10, stairs_up_15}.gif`.
* **Earlier gates:**
  - `t1s/gates/` (pilot, S1, G1, G2 clips with verdicts);
  - `gifs/` (teacher screening set and teacher sim2sim);
  - `snn_gate/` (failed PopSAN DAgger students).

## 9. Files
* **Plan and protocol:** `PLAN.md`, `PROGRESS.md` (resume guide and log), `preregistration.json` + `.sha256`.
* **Teacher and T1 MLP phase:** `results/` and `gifs/` (teacher), `snn_gate/` (failed DAgger SNN gates A/B),
  `paused_students/`.
* **T1-S, `t1s/`:**
  - training logs (`pilot_arch_log.csv`, `s1*_log.csv`, `s2_*`, `s3*`, `s4_*`, `lrpilot/`);
  - gates `gates/index_*.md` (G1/G2 videos with verdicts);
  - `gait_cadence.{png,json}`;
  - final results `final.csv`, `final_results.{md,json}`, `final_contrasts_exploratory.{md,json}`;
  - `energy_final.json`, `sim2sim_final.{csv,md,json}`, `fpga_note_t1s.md`;
  - clips `final_clips/`, `final_gifs/`.
* **Code (all new, additive):**
  - `src/nmc/locomotion/terrain_*.py`;
  - `scripts/t1_*.py`, `scripts/t1s_*.py` / `.sh`.
* **Checkpoints:** `assets/t1_terrain/` (teacher, t1s_final/*.pt, trajectories, tiles).
* **Debug logs:** `docs/debug-log/2026-12-14_t1*.md`, `docs/debug-log/2026-12-15_t1s*.md`.

## 10. Next steps (recommended)
1. **Re-run S3 properly:** no encoder penalty, a Lagrangian imitation anchor, the collide env and ≥ 3 training
   seeds. Target 15 cm stairs in **both** simulators.
2. **Two-phase RMA** for the blind spiking walker: privileged encoder first, then a frozen-latent adapter
   regression. Our ROA run collapsed.
3. **QAT fine-tune of S_star**, a closed-loop int8 check, then F5-style HLS. Shrink the hidden layers to 128 to fit
   next to the navigator.
4. **Hardware:** a real Go2 with a depth camera / elevation map, if available.
