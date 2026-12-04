# L-B — Weak-leg adaptation as designed (per-leg / CPG amplitude-phase modulation, R-STDP, DR walker) on the MuJoCo spiking walker

_2026-12-03 22:58 → 2026-12-04 02:40 EET · Track L-B (W2) · PC 2 (Linux, MuJoCo 3.17.0, RTX 5060 Ti) · shared machine (E2b, E4, D-A2 running) · nothing committed (the lead commits)_

Builds on `archive/L9_mujoco_spiking_walker` (walker `t2c_sp`, CPG walker, harness, weak-leg shift), `archive/L9b_walker_followups`
(task-failure metric and its erratum, the reafference gate) and D31. Closes the audit gap
`archive/AU_experiment_audit` row L-B / §5 item 5: the CPG amplitude/phase modulation, DR-walker and weight-plasticity arms of
R4's L-B design had never been run.

![adaptation curves](figures/fig_curves_weakRL0.6.png)

## TL;DR

* **Pre-registered** (`preregistration.json`, sha256 `c1900b34…`, 23:15:48; rule choice `choice.json` `fd9e16b4…`, 00:42:42;
  DR checkpoint lock `dr_checkpoints.json` `c5091176…`, 00:43:09). Evaluation started 00:43:15, after all three locks.
  The evaluation has 72,000 episodes: 10 arms × 3 shifts × 3 walker seeds × 40 blocks × 20 consecutive 20-s episodes.
* **No online adaptation rule adapts the walker.** Primary metric: late-window task failure (episodes 11–20 of each block),
  computed on ALL episodes, weak rear-left leg × 0.6 (kp, kd, torque limit). Δ in pts, 95 % hierarchical CI:
  * **P1 per-leg reward-modulated amplitude/phase/offset (rm) − frozen: +29.4 [+22.5, +36.2]** (Holm p < 1e-4, *harm*).
    **P2 rm − perturbation-only control: +28.5 [+21.7, +35.0]** (harm). So it is the *learning* that hurts, not the
    exploration noise. The noise control is ≈ frozen (+1.0).
  * **P3 CPG amplitude/phase modulation (cpg_rm) − frozen CPG walker: +11.2 [+5.8, +17.2]** (harm); **P4 vs its noise control
    +10.4 [+3.5, +17.2]** (harm).
  * **P5 R-STDP weight plasticity (L4 port) − frozen: +2.2 [−1.2, +5.2]**, TOST-equivalent within ±5 pts (90 % CI
    [−0.6, +4.9]). The permutation test still gives a small Holm p of 0.0024, so this is "no useful effect", with a hint of
    slight harm.
  * None of the three arms meets the pre-registered "adapts" criterion. All learning curves (DiD) go the wrong way:
    rm +16.7 pts [+8.8, +24.8], cpg_rm +6.9 [+1.1, +12.8], rstdp +1.7 [−2.2, +5.3]. With no fault, rm and cpg_rm also
    destabilise the gait: falls 35.5 % vs 0.3 % frozen, and 25.7 % vs 5.8 % for the CPG walker.
* **The DR-trained walker is the only arm that helps.**
  * **P6 dr − frozen: −15.8 [−18.7, −13.3]** (task failure 40.8 → 25.0 %; falls 29.8 → 15.0 %).
  * **P7 dr − nominal-fine-tune control: −13.8 [−19.0, −9.3]**. The gain comes from the DR data, not the extra training:
    nomft ≈ frozen, falls −1.2 [−4.4, +1.3].
  * **P8 rm − dr: +45.2 [+37.5, +52.8].**
  * Mechanism (exploratory, per command): DR mostly removes the in-place left-turn falls (yawL 0.8: 94 → 4 % falls) and
    half of the step-left falls (latL: 100 → 49 %). It does **not** remove the forward-walking heading drift: on fwd 0.6,
    survived episodes drift +0.11 rad/s with DR vs +0.12 frozen. In the GIF, DR and frozen both curve left.
  * On the secondary front-right × 0.5 fault the DR benefit is small: task failure −4.2 [−7.7, −0.5], falls +1.4 [−3.2, +5.8].
* **ThreshAdapt reference (exploratory)**: weak RL task failure +41.8 [+36.2, +47.1] and falls +17.3 vs frozen. This
  replicates the direction of L9's +24.5-pt fall harm. D31's "no homeostasis on the walker" stands.
* Bit-identity: no shared module was modified. Re-running an archived L9 frozen weak-leg job and an L9b `tagpe` unit
  reproduced **140/140 and 140/140 rows** on every field. All 12 GIF panels replay their logged row exactly.

## 0. Progress log (EET)

| time | event |
|---|---|
| 22:58 | Read the R4 design, the AU audit, the L9 / L9b / L9c READMEs, D31, and the walker code (`mujoco_walker`, `np_popsan`, `mujoco_cpg`, `l9_variants`, `l9b_gate`, `popsan_rstdp`, `stdp`). Machine: 20 cores, E2b (5) + E4 (4) + D-A2 (3) running. |
| 22:59 | Started the DR / nominal-FT training queue (2 parallel jobs; first version of `lb_collect_dr.py` with one `Go2Batch` per 16-env shift group). |
| 23:01 | `src/nmc/locomotion/lb_adapt.py` written. Identity checks: LegModulator θ = 0, CPGModulator θ = 0, RMPerturbation σ = 0, R-STDP η = 0 all give **bit-identical actions and qpos** to the frozen walkers. |
| 23:03–23:06 | Design probe, EXPLORATORY, on screening seeds 23000–23002 (`lb_probe_oracle.py`): fixed settings of the weak leg's own parameters. t2c_sp: RL amplitude +0.2…+0.4 and offset −0.1 lower falls 30 → 10–20 % (n = 30). CPG T3: RL d_alpha −0.3 lowers falls 40 → 30 %; d_phi does little. So both families have some headroom. |
| 23:06 | **Collector RSS 2.8–4.5 GB per process** (one MjModel per shift group). Killed my queue by exact PIDs, deleted every output, and rewrote the collector to one shared model with per-env actuator rows (`PerEnvShiftBatch`, bit-identical; debug-log `2026-12-03_lb-dr-collector-rss.md`). Restarted the queue; at 23:09 reduced it to 1 job at a time (2 trainers ≈ 5.6 GB). The aborted v1 logs are in `logs/dr_train_aborted_v1/`. `progress.log` also has two 23:08–23:09 lines of a nominal-s0 job that was killed and requeued. |
| 23:07 | Severity screen (frozen t2c_sp, 3 seeds × 10 screening blocks): weak RL × 0.6 falls 29.7 %; FR × 0.6 / 0.5 / 0.4 / 0.3: 14.5 / 32.2 / 72.3 / 93.0 %; no shift 0 %. |
| 23:15:48 | **Pre-registration frozen** (sha `c1900b34…`): arms, constants, grids, choice rule, Holm family, verdict rules, code and walker hashes. Secondary shift by the L9 rule → FR × 0.5. Written before the rule screen and before any evaluation episode. |
| 23:16–00:03 | Rule-tuning screen (pre-registered grids; 51 jobs). At 23:17 restarted from 2 workers to 1 to stay near the RSS budget; finished jobs were skipped. The restart overlap wrote one config (s0.05_e0.5, rm + cpg_rm) twice; **the 1,200 duplicate rows are identical** (kept in `screen_rules_raw_with_dups.jsonl.gz`, deduplicated file used). The DR queue finished 23:59 (12 checkpoints). The session was then idle until 00:42 (API usage limit). The screen itself had completed (51/51 jobs, log ends "done"); nothing was rerun. |
| 00:42:42 | `choice.json` (mechanical rule): rm σ 0.05 η 0.5; cpg_rm σ 0.1 η 0.5; rstdp η 0.05. **Every screened config was worse than frozen** (rm 63–100 % vs frozen 41 % late task failure). A check of the θ trajectories found no bug: at episode 0 the perturbations already raise falls (43 vs 30 %), and θ then random-walks. Run as pre-registered. |
| 00:43:09 | `dr_checkpoints.json` locked (deviation: the prereg said these hashes would be in choice.json, which lb_choose does not write). |
| 00:43:15–02:13 | Evaluation: 90 jobs, 3 workers, 5,419 s, 72,000 episodes. Peak L-B RSS 4.9 GB. |
| 02:14–02:31 | Analysis, figures, 3 GIFs (replays 12/12 identical to the log), bit-identity re-runs of archived L9 / L9b jobs (140/140, 140/140), README. |

## 1. Question

R4 L-B: under a weak leg, does online adaptation of a few per-leg CPG amplitude / phase parameters with a reward-modulated
rule recover the gait better than (a) the frozen walker, (b) a walker trained with leg-weakness randomisation, and
(c) weight plasticity (L4)? R4 criterion: "an adaptation curve beating frozen on heading drift / falls without
destabilising the gait". Until now only threshold homeostasis had been tried on the walker (L9 2c: +24.5 pts falls;
L9b: the gate removes 80 % of that harm).

## 2. Design (all fixed in `preregistration.json`)

**Fault.** L9's weak-leg shift: the 3 actuators of one leg get kp, kd **and** torque limit × g. This is slightly more
than "torque scaled" in the brief, and is kept for comparability with L9 / L9b.
* Primary: RL × 0.6 (L9's lock; frozen falls ≈ 30 % on fresh screening blocks).
* Secondary: FR × 0.5, chosen by L9's rule (mildest of 0.6 / 0.5 / 0.4 / 0.3 with ≥ 20 % frozen falls; 32 %).
* No shift: to measure what each arm costs on a healthy robot.

**Blocks.**
* Unit = (walker seed k ∈ {0, 1, 2}, block b ∈ 0…39). This gives 120 units per arm and shift.
* A block is 20 consecutive 20-s L9 walk-test episodes. Episode j has command CANONICAL[(b + j) mod 10] and reset seed
  24000 + 20b + j. Every 10-episode window holds each of the 10 canonical commands once, so the early (1–10) and late
  (11–20) windows have identical command mixes.
* Seeds are disjoint from L9 / L9b / L9c (100–199, 9000–9359, 17000–17159). Screening used 23000–23199.
* Learned state carries across a block's episodes. Network state is reset per episode, as in L9.

**Arms.**

| arm | walker | mechanism |
|---|---|---|
| frozen | t2c_sp (D31) | – |
| **rm** | t2c_sp | 12 per-leg output parameters, 4 legs × [log-gain on the leg's action (amplitude), phase lead k(a − a_prev), thigh +o / calf −o posture offset]. Learned by an **antithetic reward-modulated perturbation rule**: per env, ξ ~ N(0, σ²) is held for 25 steps (+ξ) and then 25 steps (−ξ); θ += η (R₊ − R₋)/2 · ξ/σ; \|θ\| ≤ 0.5. Reward r = −(\|v_xy − c_xy\| + 0.5 \|ω_z − c_ωz\|) from the IMU velocimeter, gyro and command only. No learning in the first 1 s of an episode. |
| rm_noise | t2c_sp | the same perturbations with η = 0 (exploration-only control) |
| **cpg_rm** | cpg_t3c_sp (L9 CPG + spiking residual, T3: the CPG arm that met L9's "walks" criterion) | per-leg CPG amplitude offset Δα (added to the walker's own α) and per-leg CPG phase offset Δφ (added to the trot offsets), 8 params, the same rule. This is the literal R4 "CPG amplitude / phase modulation". |
| cpg_frozen / cpg_noise | cpg_t3c_sp | frozen / η = 0 |
| **rstdp** | t2c_sp | batched NumPy port of L4's `PopSpikingRSTDPController`. Pair-based STDP traces → eligibility (τ_e 200 ms) → Δw = η · (r − r̄) · e; input fc0 + readout fc3 plastic (D9), elastic anchor 0.005, bounds ±2 max\|W0\|, same reward. Per-env weight deltas carry across the block. |
| **dr** | t2c_sp + 2 DAgger rounds under leg-weakness DR | each round: 512 envs × 1000 steps, student-driven, teacher-labelled, with pushes. Per-env DR draw: p 0.2 nominal, else leg U{FR, FL, RR, RL}, gain U(0.4, 1.0). Then an L9 stage-C fine-tune (λ 0.3, 10 epochs, cosine 5e-4 → 5e-5) on teacher_k + pilot r4 + own_t2c_sp_k + the rounds so far. Round 2 is the arm, with no selection. ≈ 4 min of GPU per fine-tune; 12 fine-tunes ≈ 50 GPU-min in total. |
| nomft | as dr, but nominal rounds | the "more DAgger training" control for DR |
| ta (exploratory) | t2c_sp + L9 ThreshAdapt (per-episode reset) | reference to L9 / L9b |

**Rule tuning** (screening blocks only, pre-registered grids; `choice.json`):
* Grids: rm and cpg_rm σ ∈ {0.05, 0.1} × η ∈ {0.5, 2, 8}; rstdp η ∈ {0.05, 0.5, 5}.
* Choice: lowest mean late task failure over 30 screening units.
* Chosen: rm σ 0.05 η 0.5; cpg_rm σ 0.1 η 0.5; rstdp η 0.05 (L4's default).
* Every rule config was worse than frozen on screening (table in `choice.json`). The smallest η won in all three
  families, i.e. less learning was always better.

**Metrics.**
* Task failure: fell OR planar error > 0.35 m/s (L9b). Defined for every episode, never conditioned on survival.
* Unit outcome: the late-window mean (primary), early and all (secondary).
* Secondary: falls; heading drift \|mean ω_z − c_ωz\| (all episodes > 2 s, and survived only); forward-speed error on
  fwd/back commands; jitter; height; per-episode adaptation curves; θ trajectories.

**Statistics** (`scripts/lb_stats.py`, `lb_analysis.py`, hashed in the prereg):
* Paired by unit.
* Two-sided sign-flip permutation p on unit differences (20,000 flips), Holm over P1–P8.
* 95 % hierarchical bootstrap CI (walker seeds, then blocks; 10,000 reps). TOST ±5 pts via the 90 % CI.
* "Adapts" requires all four: (i) Δ vs reference < 0 (Holm p < .05, CI upper < 0); (ii) DiD < 0; (iii) no-shift
  task-failure Δ with 90 % CI upper < +5 pts; (iv) arm − dr ≤ 0.
* Cross-check, the lesson of the L9b erratum: every paired Δ equals the difference of pooled rates (verified,
  `logs/analysis.log`).

## 3. Results

### 3a. Primary family (weak RL × 0.6, late-window task failure, all episodes, 120 units)

| | contrast | A / B (%) | Δ pts [95 % CI] | 90 % CI | Holm p | per seed | verdict |
|---|---|---|---|---|---|---|---|
| P1 | rm − frozen | 70.2 / 40.8 | **+29.4 [+22.5, +36.2]** | [+23.8, +35.1] | < 1e-4 | +23.5 / +32.0 / +32.7 | harm; adapts = no (0/4 criteria) |
| P2 | rm − rm_noise | 70.2 / 41.8 | **+28.5 [+21.7, +35.0]** | | < 1e-4 | | harm (learning, not noise) |
| P3 | cpg_rm − cpg_frozen | 69.9 / 58.7 | **+11.2 [+5.8, +17.2]** | [+6.6, +16.1] | < 1e-4 | +11.2 / +6.0 / +16.5 | harm; adapts = no |
| P4 | cpg_rm − cpg_noise | 69.9 / 59.5 | **+10.4 [+3.5, +17.2]** | | < 1e-4 | | harm |
| P5 | rstdp − frozen | 43.1 / 40.8 | +2.2 [−1.2, +5.2] | [−0.6, +4.9] | 0.0024 | +3.5 / −1.2 / +4.5 | equivalent (TOST ±5); adapts = no |
| P6 | dr − frozen | 25.0 / 40.8 | **−15.8 [−18.7, −13.3]** | | < 1e-4 | −14.8 / −17.8 / −15.0 | DR helps |
| P7 | dr − nomft | 25.0 / 38.8 | **−13.8 [−19.0, −9.3]** | | < 1e-4 | −10.5 / −19.2 / −11.8 | DR data, not extra training |
| P8 | rm − dr | 70.2 / 25.0 | +45.2 [+37.5, +52.8] | | < 1e-4 | | online rule far worse than DR |

"< 1e-4" = no permutation null as extreme in 20,000 flips (before the Holm × 8). Unit-difference SD 0.08–0.22.

**The pre-registered "adapts" criteria** (`results/analysis.json` → verdicts):
* rm fails all four: effect +29.4; DiD +16.7 [+8.8, +24.8]; no-shift task failure +37.9 [+29.8, +45.7]; worse than DR.
* cpg_rm fails all four: DiD +6.9 [+1.1, +12.8]; no-shift +21.3 [+17.9, +25.6].
* rstdp passes only gait safety (no-shift +0.3 [−0.2, +0.9]); its DiD is +1.7 [−2.2, +5.3].

### 3b. Secondary metrics, weak RL × 0.6 (late window; unit means)

| arm | task fail % | falls % | heading drift, all eps > 2 s (rad/s) | drift, survived | speed err fwd/back, survived (m/s) | jitter | height (m) |
|---|---|---|---|---|---|---|---|
| frozen | 40.8 | 29.8 | 0.156 | 0.050 | 0.224 | 0.111 | 0.289 |
| rm | 70.2 | 64.6 | 0.231 | 0.103 | 0.216 | 0.138 | 0.274 |
| rm_noise | 41.8 | 31.6 | 0.162 | 0.049 | 0.226 | 0.114 | 0.288 |
| rstdp | 43.1 | 31.3 | 0.160 | 0.054 | 0.222 | 0.111 | 0.289 |
| dr | **25.0** | **15.0** | **0.097** | 0.053 | 0.204 | 0.109 | 0.292 |
| nomft | 38.8 | 28.7 | 0.170 | 0.056 | 0.202 | 0.115 | 0.289 |
| ta (expl.) | 82.6 | 47.2 | 0.238 | 0.090 | 0.433 | 0.107 | 0.286 |
| cpg_frozen | 58.7 | 37.1 | 0.184 | 0.059 | 0.284 | 0.092 | 0.287 |
| cpg_rm | 69.9 | 56.0 | 0.242 | 0.062 | 0.280 | 0.098 | 0.284 |
| cpg_noise | 59.5 | 40.3 | 0.195 | 0.058 | 0.278 | 0.093 | 0.287 |

* The "all episodes" drift is dominated by the commands that fall (yaw, lateral), where the trunk spins before
  falling. DR's lower value there reflects fewer falls, not a straighter forward gait.
* Per command, survived episodes, mean ω_z − c_ωz on fwd 0.6: frozen +0.12, dr +0.11, nomft +0.14, rstdp +0.13 rad/s.
  **No arm removes the leftward drift of forward walking.**
* Falls per command, late window:

| arm | fwd 0.3 / 0.6 / 1.0 | back | yawL | yawR | latL | latR | arc | stop |
|---|---|---|---|---|---|---|---|---|
| frozen | 0 / 1 / 1 | 0 | **94** | 95 | **100** | 7 | 0 | 0 |
| dr | 0 / 0 / 1 | 0 | **4** | 93 | **49** | 3 | 0 | 0 |
| rm | 62 / 68 / 91 | 40 | 70 | 82 | 81 | 52 | 66 | 36 |
| cpg_frozen | 9 / 1 / 40 | 6 | 98 | 95 | 100 | 0 | 22 | 0 |
| cpg_rm | 23 / 42 / 72 | 47 | 98 | 99 | 97 | 23 | 59 | 1 |

  rm makes the robot fall even standing still (stop 36 %). Its learned θ has wrecked the gait.

**What the rules learned** (`figures/fig_theta_weakRL0.6.png`, exploratory):
* rm's largest mean drift is the weak leg's (RL) amplitude: +0.13 by episode 20 (gain ≈ 1.14). This is the direction the
  oracle probe favoured, so there is *some* gradient in the reward.
* But the per-unit \|θ\| (≈ 0.2) is dominated by random-walk spread across all 12 parameters. That spread is what breaks
  the gait (no-shift falls 35.5 %).
* cpg_rm also pushes the weak leg's amplitude **up** (+0.14), while the oracle probe said lowering it (−0.3) reduces falls.
  The speed-tracking reward and fall risk point in opposite directions for the CPG walker.

### 3c. Adaptation curves

`figures/fig_curves_weakRL0.6.png` (above), `fig_curves_weakFR0.5.png`, `fig_curves_none.png`: task failure, falls and
drift by episode index, 120 units each.
* Frozen, noise controls, rstdp, DR and nomft are flat, as expected for fixed policies (a check on the command rotation).
* rm climbs from ≈ 45 % task failure (episode 1) to ≈ 70 % (episodes 11–20).
* cpg_rm climbs from ≈ 65 % to ≈ 70 %.
* There is no arm whose curve falls below its start.

![forest](figures/fig_forest.png)

### 3d. Secondary shift: weak FR × 0.5 (own Holm family, SECONDARY)

| contrast | Δ pts [95 % CI] | Holm p |
|---|---|---|
| rm − frozen | +36.7 [+32.3, +41.2] | < 1e-4 |
| rm − rm_noise | +30.8 [+25.8, +35.8] | < 1e-4 |
| cpg_rm − cpg_frozen | +7.0 [−1.5, +14.1] | 0.0023 (bootstrap CI crosses 0) |
| cpg_rm − cpg_noise | +1.3 [−6.8, +8.4] | 0.63 |
| rstdp − frozen | +1.0 [−2.0, +3.9] ≡ | 0.63 |
| dr − frozen | −4.2 [−7.7, −0.5] | 0.001 |
| dr − nomft | −3.9 [−7.6, −0.2] | 0.001 |
| rm − dr | +40.8 [+36.4, +45.2] | < 1e-4 |

* The same picture, with a much smaller DR gain on the front leg: falls dr − frozen +1.4 [−3.2, +5.8]. Here the gain is
  through tracking, not falls.
* ThreshAdapt (exploratory) falls *less* under FR × 0.5 (−7.3 [−10.4, −4.0]), but task failure is not lower
  (+1.7 [−7.3, +10.4]): it trades falls for speed loss.

### 3e. No shift (gait safety, all 20 episodes)

| arm | frozen | rm | rm_noise | rstdp | dr | nomft | ta | cpg_frozen | cpg_rm | cpg_noise |
|---|---|---|---|---|---|---|---|---|---|---|
| falls % | 0.3 | **35.5** | 1.1 | 0.5 | 0.5 | 0.6 | 0.1 | 5.8 | **25.7** | 8.4 |
| task fail % | 0.3 | 38.2 | 1.3 | 0.6 | 0.6 | 0.8 | 10.0 | 5.9 | 27.3 | 8.4 |
| planar err (survived, m/s) | 0.129 | 0.174 | 0.141 | 0.129 | 0.126 | 0.122 | 0.202 | 0.122 | 0.169 | 0.140 |

DR costs nothing on a healthy robot (0.5 % falls, tracking unchanged).

## 4. GIFs (look at them; strips checked frame by frame)

All three are weak RL × 0.6, walker seed 0, block 0, late-block episodes. Each panel re-runs its full evaluation job
through that episode; the replayed row equals the logged row in **12/12** panels (`gifs/*_replay.json`). Inset: trunk xy
path in the start-pose frame (red = actual, grey = what the command asks for; forward = up). GIFs were downsized to
< 400 KB (full-resolution copies in `data/lb_gifs_full/`, not committed); the strips are full resolution.

1. **`rl06_yawL_dr_helps_s0_b0_e14.gif`** (where training for the fault helps). Command: turn left in place, 0.8 rad/s.
   ![yawL](gifs/rl06_yawL_dr_helps_s0_b0_e14.gif)
   * **frozen** sinks onto its left/rear side and **falls at 3.8 s** after a short leftward slide.
   * **rm** stays up most of the episode with an irregular gait (path wanders in loops) and **falls at 18.4 s**.
   * **DR** turns in tight loops for the whole 20 s, upright (h 0.28–0.32 m), and survives.
   * **R-STDP** falls at 6.0 s, like frozen.
2. **`rl06_latL_all_fall_s0_b0_e16.gif`** (where every arm fails). Command: step left at 0.4 m/s, which loads the weak
   left-rear leg.
   * All four arms lean left and **roll over onto their left side between 2.6 and 4.6 s** (frozen 2.8 s, rm 3.2 s,
     DR 2.6 s, R-STDP 4.6 s).
   * Trunk height drops from 0.30 to 0.22–0.25 m just before the fall: the weak side gives way.
3. **`rl06_fwd06_drift_cpg_s0_b0_e11.gif`** (heading drift, and the CPG rule failing). Command: forward 0.6 m/s.
   * **frozen**, **DR** and **CPG frozen** all trot upright with all four feet stepping (2.2–2.7 Hz).
   * Their red paths **curve left** of the straight grey line over the 20 s (ω_z +0.12, +0.09, +0.10 rad/s). A weak
     rear-left leg turns the robot left, and DR does not fix this.
   * **CPG amp/phase RM** walks for 9 s and then **rolls over** (fell at step 464).

Is the weak leg really weak? Yes:
* the drift is leftward (towards the weak side) in every forward episode;
* in the lateral-left and yaw-left episodes the robot sinks and rolls over onto its left/rear side;
* frozen falls 0.3 % with no shift vs 29.8 % with the fault, and is slower (fwd 0.6: 0.36 vs 0.47 m/s in L9).

## 5. Bit-identity, determinism, hashes

* **No shared module was modified.** All new code is in new files: `src/nmc/locomotion/lb_adapt.py` and `scripts/lb_*`.
  Pre-registration code hashes cover `mujoco_walker.py`, `np_popsan.py`, `mujoco_cpg.py`, `l9_io.py`, `l9_protocol.py`,
  `l9_distill.py` and `l9_variants.py` unchanged.
* Archived re-runs with the current tree (`logs/bit_identity.log`):
  * L9 `lb_eval.json` t2c_sp_s0 frozen weak RL × 0.6 held-out: **140/140 rows identical** (every field except wall time).
  * L9b `gate_heldout.json` t2c_sp_s0 `tagpe` weak RL × 0.6: **140/140 identical**.
* Internal checks:
  * frozen screening rows from two independent runs (severity screen vs rule screen): 600/600 identical;
  * the 1,200 duplicated screen rows: identical;
  * wrappers at their identity settings: bit-identical actions (`tests/test_lb_adapt.py`, 6 tests pass);
  * every paired task-failure Δ equals the difference of pooled rates.
* Locks and timing:

| file | sha256 | written |
|---|---|---|
| `preregistration.json` | `c1900b34abddeea635085d456dfb2cd16c1391a707450b0fd4e4b865e9b1fe79` | 2026-12-03 23:15:48 |
| `choice.json` | `fd9e16b47343f304c8e5b83f681aeb95b8978935bfbbef4a4bd5591117fbc623` | 2026-12-04 00:42:42 |
| `dr_checkpoints.json` | `c50911762e4061a4f54e56713898dda59b9f0dca014df2a0a50ae79a38b75d84` | 2026-12-04 00:43:09 |
| `results/eval.jsonl` (first eval file, created by the launch) | `8f46bef4…d173308` (uncompressed) | created 00:43:16, last row 02:13:34 |

  The rule screen file was created 23:15:59, 11 s after the prereg. `choice.json`'s `source_sha256` refers to the
  uncompressed, deduplicated `results/screen_rules.jsonl` (gunzip to check).
* **Resources.**
  * ≤ 3 CPU workers at all times (2 + 1 trainer during the screen, 3 during evaluation).
  * `gc.collect()` after every episode in the workers.
  * Peak L-B RSS during the evaluation: 4.9 GB (`logs/rss_monitor.log`).
  * Budget exceeded twice, briefly: **5.9 GB for ~2 min** (23:18, the 2→1-worker restart overlapped with a 2.4-GB
    trainer) and **6.1 GB for ~3 min** (02:18, three parallel GIF renders at ~2 GB each). Available RAM stayed
    ≥ 11 GB.
  * GPU: 12 fine-tunes, ≈ 50 min in total.

## 6. Caveats and deviations (honest list)

* **The rule family may simply be badly matched to the fault.** The tracking reward (speed / yaw error) is only loosely
  tied to falls, and falls are what the weak leg mostly causes (yaw / lateral commands).
  * The oracle probe shows fixed settings exist that cut falls by 10–15 pts on t2c_sp.
  * A rule with a fall-related reward, much smaller σ, or per-leg credit assignment might do better.
  * That would be a new, post hoc design; this experiment tests the R4 design as written.
* **The screening said so in advance.** Every rule config was worse than frozen on screening. The pre-registered rule
  picked the least bad one, and the evaluation was run anyway as pre-registered. The choice rule has no "no config
  beats frozen → skip" clause.
* **The DR walker is not "online adaptation".** It is the R4 "just train for it" control.
  * It is trained on every leg at gains 0.4–1.0, so both test faults are inside its training distribution.
  * The FR result (small gain) shows that coverage alone is not enough.
  * Its gain is mostly on two commands (yaw-left, lateral-left), not on heading drift.
* **R-STDP:** batched port of L4's rule.
  * Time per tick is 10 ms (L4's code used dt = 1 ms per call).
  * The modulator is L4's 'rpe' mode, not its TD critic; this was chosen a priori to share the third factor with the
    rm rule.
  * Only η was tuned.
* **The weak-leg shift scales kp, kd and torque limit** (L9's definition), not torque alone.
* **Odometry.** The reward uses the simulator's IMU velocimeter (ideal odometry); on a real Go2 this would be a state
  estimate.
* **Deviations from the prereg:**
  1. DR checkpoint hashes are in `dr_checkpoints.json`, not in `choice.json`, locked 6 s before the evaluation.
  2. Screen restart and duplicate rows (identical; deduplicated).
* **Exploratory only:** the oracle probe, the θ analysis, per-command tables, ThreshAdapt, everything in §3b beyond
  the listed secondary metrics.
* **3 walker seeds.** The hierarchical bootstrap is coarse in the seed dimension; per-seed values are listed and agree
  in sign everywhere in the primary family except P5.
* **Session gap.** The session was paused 00:03–00:42 (API usage limit) after the screen had finished; nothing was
  interrupted mid-run or rerun.

## 7. Files

* **Locks:** `preregistration.json/.sha256`, `choice.json/.sha256`, `dr_checkpoints.json/.sha256`.
* **`results/`:**
  * `eval.jsonl.gz`: 72,000 per-episode rows, all arms and shifts, with θ / dW summaries;
  * `screen_rules.jsonl.gz` (deduplicated) and `screen_rules_raw_with_dups.jsonl.gz`;
  * `design/` (oracle probes, severity screen);
  * `analysis.json`: every contrast, verdict, secondary metric and per-command table.
* **`figures/`:** `fig_curves_{weakRL0.6, weakFR0.5, none}.png`, `fig_forest.png`, `fig_theta_{weakRL0.6, weakFR0.5}.png`.
* **`gifs/`:** 3 GIFs + full-resolution strips + replay checks.
* **`logs/`:** design, DR training (+ aborted v1), screen, eval, analysis, bit identity, RSS monitor.
* **Code (new):**
  * `src/nmc/locomotion/lb_adapt.py`;
  * scripts: `lb_run.py`, `lb_stats.py`, `lb_analysis.py`, `lb_choose.py`, `lb_prereg.py`, `lb_collect_dr.py`,
    `lb_dr_train.sh`, `lb_screen_rules.sh`, `lb_eval.sh`, `lb_probe_oracle.py`, `lb_render.py`, `lb_figures.py`,
    `lb_rss_monitor.py`;
  * `tests/test_lb_adapt.py`.
* **Debug log:** `docs/debug-log/2026-12-03_lb-dr-collector-rss.md`.
* **Not committed:**
  * `assets/lb_dr/` (12 checkpoints + training json);
  * `data/lb_data/` (12 DAgger rounds, ~1 GB);
  * `data/lb_gifs_full/`.

## 8. Reproduce

```bash
cd thesis; export OMP_NUM_THREADS=1; PY=.venv/bin/python
$PY -m pytest -q tests/test_lb_adapt.py
# design (exploratory)
$PY scripts/lb_probe_oracle.py --walker data/l9_final/t2c_sp_s0.pt --family t2c --out archive/LB_weak_leg/results/design/oracle_t2c_s0.json
$PY scripts/lb_probe_oracle.py --walker data/l9_final/cpg_t3c_sp_s0.pt --family cpg --out archive/LB_weak_leg/results/design/oracle_cpgt3_s0.json
$PY scripts/lb_run.py --set screen --arms frozen --blocks 10 --shift '{"weak_leg":"RL","weak_gain":0.6}' --shift '{"weak_leg":"FR","weak_gain":0.6}' \
   --shift '{"weak_leg":"FR","weak_gain":0.5}' --shift '{"weak_leg":"FR","weak_gain":0.4}' --shift '{"weak_leg":"FR","weak_gain":0.3}' --shift '{}' \
   --workers 1 --out archive/LB_weak_leg/results/design/severity_screen.jsonl
# DR / nominal-FT walkers (one at a time)
printf '%s\n' "dr 0" "nominal 0" "dr 1" "nominal 1" "dr 2" "nominal 2" | xargs -P 1 -L 1 bash scripts/lb_dr_train.sh
# locks, screen, choice, evaluation, analysis
$PY scripts/lb_prereg.py                       # refuses to overwrite
LB_WORKERS=1 bash scripts/lb_screen_rules.sh
$PY scripts/lb_choose.py archive/LB_weak_leg/results/screen_rules.jsonl
bash scripts/lb_eval.sh
gunzip -k archive/LB_weak_leg/results/eval.jsonl.gz
$PY scripts/lb_analysis.py archive/LB_weak_leg/results/eval.jsonl
$PY scripts/lb_figures.py archive/LB_weak_leg/results/eval.jsonl
MUJOCO_GL=egl $PY scripts/lb_render.py --arms frozen,rm,dr,rstdp --wseed 0 --block 0 --ep 14 --log archive/LB_weak_leg/results/eval.jsonl --out .../rl06_yawL_dr_helps_s0_b0_e14.gif
MUJOCO_GL=egl $PY scripts/lb_render.py --arms frozen,rm,dr,rstdp --wseed 0 --block 0 --ep 16 --log ... --out .../rl06_latL_all_fall_s0_b0_e16.gif
MUJOCO_GL=egl $PY scripts/lb_render.py --arms frozen,dr,cpg_frozen,cpg_rm --wseed 0 --block 0 --ep 11 --log ... --out .../rl06_fwd06_drift_cpg_s0_b0_e11.gif
```

## 9. Proposed text for the lead (not applied here)

**ROADMAP row (L-B):**

| L-B | Weak-leg adaptation as designed: per-leg / CPG amplitude-phase reward-modulated modulation, R-STDP, DR walker vs frozen (MuJoCo spiking walker) | adaptation curve beats frozen without destabilising the gait | **done, H not supported** (`archive/LB_weak_leg`, prereg `c1900b34…`, 72,000 eps): every online rule fails "adapts". Per-leg RM +29.4 pts late task failure (learning, not noise: +28.5 vs η = 0), CPG amp/phase RM +11.2, R-STDP +2.2 (≡ ±5). Learning curves go the wrong way, and the gait breaks even with no fault (35 % / 26 % falls). DR-trained walker −15.8 [−18.7, −13.3] (−13.8 vs a nominal-FT control): it fixes in-place-turn falls but not the forward heading drift. FR × 0.5: DR −4.2. |

**D31 amendment (proposed):**
* **Amendment 2026-12-04 (L-B, `archive/LB_weak_leg/`, prereg sha `c1900b34…`, choice `fd9e16b4…`; 120 units × 20-episode
  blocks per arm).**
* *No online adaptation on the walker.* Reward-modulated per-leg amplitude / phase / offset modulation (+29.4 pts task
  failure), CPG amplitude / phase modulation (+11.2) and L4-style R-STDP (+2.2, equivalent within ±5) all fail the R4
  "adapts" criterion. Both modulation rules also destabilise the healthy gait.
* *For actuator faults, train for them.* Leg-weakness DR fine-tuning of `t2c_sp` (2 DAgger rounds, ≈ 25 GPU-min per seed)
  cuts weak-RL task failure 40.8 → 25.0 % and falls 29.8 → 15.0 %, at no cost with no fault (0.5 % falls). The gain is
  due to the DR data (−13.8 vs the same training on nominal data). It does not remove forward heading drift, and is
  small for a weak front leg (−4.2).
* Optional variant: `assets/lb_dr/dr2_s*` (int8 / energy not re-measured).
* "No threshold homeostasis" stands: exploratory ThreshAdapt +41.8 pts task failure under weak RL.

**Other notes:**
* AU audit row L-B can now read "done".
* R4 phase 3 row: L-B done.
* Possible follow-up (exploratory, not run): a rule whose third factor is a fall-risk / posture signal (e.g. the L9b
  reafference servo error) with a much smaller step. The oracle probe shows headroom of ~10–15 pts on t2c_sp. Any such
  rule should be compared against DR plus the η = 0 noise control.
