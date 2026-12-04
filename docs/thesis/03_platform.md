# Chapter 3 — Platform: simulated Go2, environments, teachers and evaluation protocol

> Status: **outline + draft paragraphs**. Numbers copied from the cited archives. This chapter
> describes the *apparatus*; results are in Chapters 4–8. W2 additions (2026-12-04): mover behaviour
> and the fall-flag limitation found by the audit, the E4 world shifts, studies per shift family.

## 3.1 Two-layer architecture

A Unitree Go2 quadruped is simulated in MuJoCo with full rigid-body dynamics (the official
MuJoCo Menagerie model). Control has two layers [src: WEEKEND_PROMPT_2026-11-28.md §1; ROADMAP.md
"ENGINE PIVOT"]:

1. a **navigator** (SNN or MLP) reads LiDAR, goal and velocity, and at 25 Hz chooses one of four
   discrete actions {forward, left, right, brake}, which map to velocity commands
   [vx, vy, ω];
2. a pretrained RL **locomotion policy** tracks those commands at 50 Hz with 250 Hz physics.

The choice of a real-dynamics Go2 (the lab has a physical Go2) over a kinematic unicycle was made
on 2026-07-17 (decision D3) [src: docs/references/sota_decisions.md D3].

![architecture](../assets/img/architecture.svg)
*Figure 3.1 — Two-layer control architecture. [src: docs/assets/img/architecture.svg]*

## 3.2 The locomotion layer used by the navigator

* MuJoCo Playground has no Go2 task, so the Go1 joystick environment was ported to the Menagerie
  Go2 model (adding the sensors the task needs). PPO (brax/MJX) on an RTX 4060, 200M steps
  (~2.8 h). Commanded 1.0 m/s → actual 0.84 ± 0.07 m/s, base height 0.27–0.30 m, upright for 20 s
  [src: archive/D2_go2_rl_go2model/README.md].
* Exported to a pure-NumPy runtime on the evaluation machine; parity with the training runtime:
  max |err| = 2.7 × 10⁻⁷ over 64 vectors. Four-phase command test tracked all phases (e.g.
  vx 0.8 → 0.72 ± 0.05 m/s; ~10–15 % vx undershoot is a property of the policy) [src:
  archive/D3a_policy_export_windows/README.md].

![Windows tracking](../../archive/D3a_policy_export_windows/fig_windows_tracking.png)
*Figure 3.2 — Velocity tracking of the exported walker. [src: archive/D3a_policy_export_windows/]*

## 3.3 The navigation environment (`Go2NavEnv`)

[src: archive/D3_go2_nav_env/README.md]

* Observation (37-d): 32 LiDAR ranges (normalised by 8 m), goal dx/dy, heading error, vx, yaw rate.
* LiDAR: 32 `mj_ray` casts filtered to obstacles and walls (11.25° spacing).
* Static and dynamic obstacles (mocap cylinders; dynamic ones bounce off walls, ≤ 0.4 m/s). Movers
  bounce only at the arena margin and **pass through static obstacles and over the goal**, so they
  can emerge from behind cover with no LiDAR warning; the navigator has no obstacle-velocity input
  [src: archive/AU_experiment_audit/README.md §3 problem B].
* Mid-episode shifts are pre-allocated and switched on at `shift_time_s`.
* Failure modes: static collision, dynamic collision, fall, 60 s timeout. The fall flag is trunk height
  < 0.15 m or tilt > 60°; it misses robots that collapse and stay above 0.15 m (e.g. 0.175 m for 35 s
  under actuator_asym), so such episodes end as timeouts or as collisions with a mover. E2b added a
  secondary "collapsed" relabel (trunk < 0.20 m for > 1 s) [src: archive/AU_experiment_audit/README.md
  §3 problem E; archive/E2b_body_shifts/README.md §3].
* Speed ≈ 20× real time, which makes 10⁴–10⁵-episode studies feasible on a CPU.
* **Defaults are bit-identical** across all later additions: the R4 shift implementation was
  verified on 42 recorded episodes with identical SHA-1 trajectory hashes before and after
  [src: archive/R4_shifts/README.md §2].

![nav episode](../../archive/D3_go2_nav_env/nav_episode.gif)
*Figure 3.3 — A navigation episode with a mid-episode shift. [src: archive/D3_go2_nav_env/]*

### 3.3.1 Shift families

| family | shifts | used in | source |
|---|---|---|---|
| trained sensor faults | LiDAR dropout, range bias, range loss, compass drift (one per episode, random onset, p_none 0.2) | T2 training and the 150-seed evaluation set | archive/T2_student_v2/README.md "Recipe" |
| P1 faults | dropout of beams 8–13 from t = 0.5 s; sensor bias 3.0 | P1, P2 pilot, D-A | archive/P1_powered_retest/README.md |
| E1 repeated trap map | 20 trap layouts (U cul-de-sacs, end gaps, sliding doors, zigzags, V funnels); the 5 sliding-door layouts are inert for every arm incl. the ceiling (W2 audit) | P3, P4, S4′, S5, BL | archive/R4_shifts/README.md §4; archive/AU_experiment_audit/README.md §3 C |
| E2 body | steer_bias, actuator_asym, torque_loss, payload, cmd_latency, ice | P3 (steer_bias, cmd_latency); S4b (actuator_asym, torque_loss, payload, ice); E2b (the same four, all arms); E7 (steer_bias held out) | archive/R4_shifts/README.md §1, §3 |
| E3 sensing | lidar_yaw, range_noise, lidar_stale, scan_rate | P3 (lidar_yaw); S4b (lidar_stale) | same |
| E4 world (W2) | fast_movers (mover speed × factor), pursuer (one extra mover in pure pursuit), crowd (+n movers); random maps only, onset 3 s; added additively, defaults bit-identical (14/14 golden digests) | E4 (× 5, 0.45 m/s, +9) | archive/E4_world_shifts/README.md §1 |

**Severity selection.** Severities were screened with frozen SNN v2 on seeds never used for
evaluation (3 nets × 20 seeds, onset 3 s), targeting 20–60 % success. Chosen: steer_bias
0.7 rad/s (47 %), cmd_latency 25 steps = 1.0 s (47 %), lidar_yaw 30° (43 %); no-shift baseline
on the same seeds 72 % [src: archive/R4_shifts/README.md TL;DR item 2]. The W2 audit confirmed that
all 12 shifts act at the documented onset with the documented sign and size, and that the terrain shift
really changes the foot–floor friction in the navigation env [src: archive/AU_experiment_audit/README.md
TL;DR 1]. E4's world-shift severities were chosen by the same 20–60 % band rule on fresh seeds; the
fast-mover factor was escalated to × 5 because × 1.5 and × 2 left Frozen above 60 % [src:
archive/E4_world_shifts/README.md §3]. Realistic mount errors
(≤ 15°), staleness (≤ 0.4 s) and scan-rate reductions cost nothing measurable; actuator
weakness, torque loss, payload and ice mostly make the *walker* fall, so they suit locomotion
adaptation rather than navigator plasticity [src: archive/R4_shifts/README.md TL;DR item 4, §5].

**E1 trap layouts.** Walls are chains of discs. Frozen SNN v2 scores 12–46 % per layout (mean
28.8 % on screening + confirmation seeds); the MPC teacher 98.3 % of 400 episodes (min 90 % per
layout); the MLP ≈ 24 %. Caveat: disc-chain walls are absent from training [src:
archive/R4_shifts/README.md TL;DR item 3, §5].

![E1 layouts](../../archive/R4_shifts/fig_e1_layouts.png)
*Figure 3.4 — The 20 E1 trap layouts. [src: archive/R4_shifts/]*

![E2 body shifts](../../archive/R4_shifts/gif_e2_body.gif)
*Figure 3.5 — E2 body shifts, open loop and with SNN v2. [src: archive/R4_shifts/]*

## 3.4 Teachers

* **A\* teacher (v1):** geometric planner + pure pursuit; 62 % (D3, 60 episodes) / 72 % (T1,
  100 paired seeds) base success [src: archive/D3_go2_nav_env/README.md;
  archive/T1_teacher_v2/README.md §1].
* **MPC teacher (v2):** sampling MPC on a system-identified unicycle model of the walked Go2
  (τ_v 0.19 s, τ_ω 0.05 s; 3 s open-loop position error median 0.12 m), exact obstacle prediction,
  320+ candidate sequences per 40 ms step (lattice + random + warm-started previous plan), Dijkstra
  cost-to-go, soft labels softmax(−(Q − min Q)/0.5). **98/100 vs 72/100** for A\* on the same seeds
  (exact McNemar p = 2.2 × 10⁻⁷) [src: archive/T1_teacher_v2/README.md §2–§4]. It is privileged and
  clairvoyant by design; its two failures are analysed in the archive.

## 3.5 Locomotion testbed (L-track)

Spiking-walker experiments run in Isaac Lab (rsl_rl PPO, PhysX) on the Go2 flat-terrain velocity
task, with MuJoCo used only to replay recorded trajectories as videos. MLP baseline: 2048 envs,
1500 iterations, reward 36.25, velocity-tracking error 0.16 m/s [src: ROADMAP.md rows L0–L1;
archive/L8_temporal_shrink/README.md §1]. Walk tests: L8 single-env protocol (held command,
20 s, 3 episodes) and the L-A batched 17-episode, 5-command protocol (Chapter 7).

## 3.6 Evaluation protocol (all navigation studies from P1 on)

[src: archive/P1_powered_retest/README.md "Design"; archive/R4_experiment_design/README.md §5;
WEEKEND_PROMPT_2026-11-28.md §7]

* **Training seed = replicate.** Three independently trained networks per arm.
* **Paired units** = (network, evaluation seed); every arm sees identical environment seeds.
* **Per-episode logs**, 30 consecutive episodes per unit for plasticity studies.
* Paired t-tests on unit means with Holm correction, Wilcoxon, bootstrap 95 % CIs, **TOST ±5 pts**
  for nulls, learning-curve DiD, GEE slope interaction, **MDE at 80 % power**.
* Severities and learning rates chosen on screening seeds/layouts never evaluated; P3's choice is
  hash-locked (`eta_choice.json`).
* Evaluation seed ranges are disjoint by construction (e.g. 150 faulted evaluation seeds
  30000–30149; P1 7000–7039; P3 E1 env seeds 3,100,000+, E2/E3 800,000+; screening 50000–60029)
  [src: archive/P3_adaptation/README.md §1; archive/R4_shifts/README.md §6].

## 3.7 Energy model

Analytical, 45 nm arithmetic + SRAM/DRAM access model (`src/nmc/eval/energy_v2.py`); described in
Chapter 8 §8.2.

## 3.8 Software and compute

* Navigation: Python 3.11, PyTorch (CPU), MuJoCo ≥ 3.10; GPU training of SNN students with a fused
  Triton ALIF kernel [src: WEEKEND_PROMPT_2026-11-28.md §2, §5; archive/P2_snn_v2/README.md §1].
* Locomotion: Isaac Lab + rsl_rl in WSL2 (GPU) for the L-track up to L-A; MuJoCo (CPU rollouts,
  GPU training) for L9/L9b, because Isaac Lab could not be installed on PC 2 (it needs an EULA
  acceptance) [src: archive/L9_mujoco_spiking_walker/README.md §1].

| | PC 1 (until 26 Nov 2026) | PC 2 (from 27 Nov 2026) |
|---|---|---|
| OS | Windows (science stack, conda `nmc`) + WSL2 (RL and GPU SNN training) | Ubuntu 26.04.1 LTS, native |
| CPU / RAM | 20 cores (thread-capped runs) / — | 20 logical cores / 30 GiB |
| GPU | RTX 4060 (WSL2) | RTX 5060 Ti 16 GB |
| Python / env | 3.11 (Windows, torch CPU), 3.12 (WSL venvs) | 3.11, one `uv` venv, torch CUDA |
| MuJoCo | Windows build (version not pinned) | **3.17.0, pinned** |
| studies run | training of all navigators up to SNN v2; P1, P2, P3, D-A pilot, M-series, Isaac L-track | P4 (incl. DR and ceiling training), S4′, S4b, E5/E6, D-A grid, F1, L9, L9b (incl. walker training), and the W2 runs |

*Table 3.x — [src: docs/references/compute_environments.md; archive/W1_weekend_2026-11-28/README.md
"Step 0"]. PC-1 rows are not bit-reproducible on PC 2 (platform floating point amplified by contact
dynamics; each machine is deterministic on its own); PC-1 and PC-2 rows are therefore never paired
(Chapter 10 §10.3 item 3). `TODO`: PC 1 RAM and exact MuJoCo version are not recorded in
`compute_environments.md`.*
* Reproducibility: every archive README lists the exact commands; tests in `tests/`.
