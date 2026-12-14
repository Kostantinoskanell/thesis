# I3 stage 1: can anything keep the Go2 walking with a dead or near-dead leg? (exploratory feasibility check)

_2026-12-13 22:50 to 2026-12-14 (see `PROGRESS.md` for the timeline) · track I3 · PC 1 (Windows, MuJoCo 3.10.0, CPU only,
at most 8 worker processes, no GPU) · **exploratory: no hypothesis claims** · nothing committed_

## Verdict

**Stage 1: FAIL. The I3 premise (a learned cross-leg correction that makes the Go2 *walk* on a dead leg) is not
shown to be feasible for these walkers.** Per the brief, `PLAN.md` was **not** written.

* Faults at g <= 0.35 on one leg are hard for every per-leg method. Frozen, Heuristic-A and the privileged Oracle-A
  all fall in 73-100 % of episodes at RL g <= 0.35, and in 92-100 % at g <= 0.2.
* A privileged **cross-leg posture shift** (c1) prevents the falls. Falls drop from 83-100 % to 0-7 %, and the robot
  stands upright on three legs. It also meets conditions 1-3 of the pre-registered criterion at **RL 0.35** (success_up
  55.5 % [51.8, 59.1]) and **RL 0.2** (50.5 % [46.4, 55.2]).
* **The video gate voids both passes.** In the pre-specified episodes (fwd0.3, walker 0, block 0) the robot stands and
  steps in place: 0.78 m and -0.11 m of travel in 20 s against 6 m commanded. Condition 4 of `STAGE1_CRITERION.md` says
  "the pass is void if the video shows ... not making visible progress".
* The ~50 % success_up is a **metric artefact**. Under the L9b task-failure definition, a robot that never moves passes
  8 of the 16 commands (see "The stand-still loophole" below). Every optimiser we ran that targeted that metric found
  standing still.
* Optimising for progress did not change this. Three things were tried, all with ground-truth fault knowledge:
  * a progress-aware re-tune of the posture shift (c1w);
  * a privileged 12-joint residual MLP on top (c3);
  * a PPO fine-tune of the walker itself with the RL leg dead (c4).

  None produced walking: post-hoc walk_success stays at 3-8 % at g <= 0.35, against 75.5 % for the healthy robot.

**What this means for the thesis.** With these walkers and the budgets below, "keep the robot upright on 3 legs" is
achievable with a simple privileged posture rule. "Keep it walking" was not achieved by anything. The I3 claim, that
a learned adapter beats the best hand-designed cross-leg heuristic at walking on a dead leg, therefore has **no
demonstrated upper bound to aim at**. Stage 2 would compare adapters that can, at best, learn to stand.

The question is **unresolved, not closed**. A walker trained from scratch for three-legged gaits might walk (the
literature shows this is possible; see "What it would take"), but that was beyond the budget of a 1-day CPU check.

## Design (fixed before any oracle ran)

* **Criterion.** See `STAGE1_CRITERION.md`. The file was written before any fault-condition episode was simulated.
  * Its authoritative timestamp is the file mtime **2026-12-13 22:51:23** and the sha256 in `STAGE1_CRITERION.sha256`
    (`2a40cc72…968e`, recorded 22:51:27).
  * The header text says "22:55", which is a typo for 22:51. The first baseline episode ran after 22:52, and the first
    oracle (c1 tuning) ran at about 23:00.
  * The criterion was not edited afterwards.
* **Walkers.** `assets/lrtma/t2c_sp_s{0,1,2}.pt`, the D43 / F5 walkers (sha `65fa1064…`, `1094b7f8…`, `cc174f4b…`).
  The L9 walkers used by X2 are not on this PC. These walkers are weaker than L9 (D43 audit), so absolute rates are not
  comparable with X2.
* **Faults.** The D43 weak-leg implementation (`PerEnvBodyShiftBatch`): kp, kd and torque limit of the leg's three
  actuators are all multiplied by g. At g = 0 the leg is limp, held only by passive joint damping. The fault applies
  from step 0.
  * RL and FL at g in {0.6, 0.35, 0.2, 0.1, 0}.
  * RL {0.35, 0} + ice (mu = 0.15).
  * Nominal (`none`) for reference.
* **Commands.** The X2 / D43 16-command suite (10 canonical + 6 novel), 1000 steps (20 s) per episode.
* **Seeds**, all disjoint from every earlier archive (`results/seed_scan.json`):
  * 78000-78003: c1/c2 tuning;
  * 78200-78899: c3 training, 78900-78901 c3 validation;
  * 21,000,000+: c4 PPO collection;
  * **78100-78107: the confirmation set.** That is 8 blocks x 16 commands x 3 walkers = **384 episodes per cell**.
    Each controller was run on it once, with its parameters frozen beforehand.
* **Metrics** (per episode), in `src/nmc/locomotion/deadleg_core.py`:
  * fall: up_z < 0.5 or h < 0.15;
  * L9b task failure: fall OR mean planar velocity error > 0.35 m/s over steps 100..L;
  * **success_up**: no task failure, AND mean trunk height >= 0.20 m, AND trunk-floor contact <= 5 % of steps
    (the anti-crouch guard);
  * also: forward distance and vx, mechanical CoT, and saturation fraction (|tau| >= 0.99 limit) on the faulty and
    healthy legs.
* **Statistics.** Hierarchical bootstrap: walkers, then blocks, 10,000 reps.

## Controllers

| arm | what it is | privileged? |
|---|---|---|
| Frozen | the walker as is | no |
| Heuristic-A | X2's per-leg torque-restoration heuristic (k_w 1.5, k_i 0.6, unchanged) on Pathway A | no |
| Oracle-A | true g into Pathway A (= D43 L-Oracle-TM without the manifold) | yes |
| **Cross-c1** | Oracle-A plus a **cross-leg posture/command shift** scaled by severity s = 1 - g (details below), tuned by CMA-ES per fault on 78000-78003 with the `succ` objective | yes |
| Cross-c1w | the same parametrisation, re-tuned with the progress-aware `walk` objective (warm start = c1) | yes |
| Cross-c1-posture / Cross-c2-cmd | ablation of c1: only the joint offsets, or only the command change (vscale, wz_bias) | yes |
| Resid-c3 | a privileged residual MLP: 52 inputs (normalised obs + 4 true severities), 16 hidden units, 12 bounded joint offsets (+-0.6 rad), 1052 parameters. Trained on top of c1 by sep-CMA-ES with the `walk` objective on RL {0.35, 0.2, 0.1, 0} | yes |
| Retrain-c4 | each walker fine-tuned by PPO (CPU) with RL dead (g = 0): 400 iterations x 128 envs x 48 steps = 2.46 M steps per walker, plus a trunk-height penalty | yes (trained on the fault) |

**c1 details.** There are nine parameters (`deadleg_core.CROSS_KEYS`):
* lateral shift of the trunk away from the weak leg (`lat`);
* fore-aft shift (`fa`);
* thigh/calf offsets on the contralateral, ipsilateral and diagonal legs (`sh_*`), which raise or lower each corner;
* stance width (`width`);
* a tuck of the weak leg (`weak`);
* command changes: yaw bias `wz_bias` and speed scale `vscale`.

All offsets are scaled by s = 1 - g and added to the walker's joint targets. Tuning used CMA-ES (popsize 10, 25 generations, per fault, RL {0.35, 0.2, 0.1, 0} and FL {0.35, 0}), with
selection on the tuning seeds (`results/tune_cross*/selection.json`). The selected parameters are in
`results/specs/c1_best.json` and `c1w_best.json`.

## Results (confirmation set, 384 episodes per cell)

Cells show **success_up % / falls % / task failure %**. The full table, with CIs, per-walker rates, distance, vx, CoT,
height, belly contact and saturation, is in `results/table.md` and `results/summary.json`.

| controller | none | RL 0.6 | RL 0.35 | RL 0.2 | RL 0.1 | RL 0 | RL 0+ice | RL 0.35+ice |
|---|---|---|---|---|---|---|---|---|
| Frozen | 98.2 / 1.6 / 1.8 | 60.4 / 25.8 / 39.6 | 13.3 / 82.6 / 86.7 | 7.0 / 93.0 / 93.0 | 0.5 / 99.2 / 99.5 | 0.0 / 100 / 100 | 0.0 / 100 / 100 | 0.0 / 99.7 / 99.7 |
| Heuristic-A | 96.6 / 2.9 / 3.4 | 83.6 / 11.5 / 16.4 | 14.8 / 71.4 / 85.2 | 5.7 / 93.2 / 94.3 | 0.5 / 99.5 / 99.5 | 0.5 / 99.5 / 99.5 | 0.0 / 100 / 100 | 0.5 / 96.6 / 99.5 |
| Oracle-A | 98.2 / 1.6 / 1.8 | 84.6 / 12.2 / 15.4 | 14.3 / 72.9 / 85.7 | 2.9 / 96.9 / 97.1 | 0.0 / 100 / 100 | 0.0 / 100 / 100 | 0.0 / 100 / 100 | 1.6 / 84.9 / 98.2 |
| Cross-c1 | | | **55.5** / 6.8 / 44.5 | **50.5** / 0.0 / 49.5 | 49.7 / 0.3 / 50.3 | 38.5 / 0.8 / 50.8 | | |
| Cross-c1w | | | 48.2 / 7.3 / 51.8 | 50.5 / 0.0 / 49.5 | 49.0 / 2.3 / 51.0 | 49.0 / 3.1 / 51.0 | | |
| Cross-c1-posture | | | 53.9 / 1.8 / 46.1 | 50.3 / 0.0 / 49.7 | 45.8 / 3.9 / 52.6 | 31.5 / 10.9 / 56.8 | | |
| Cross-c2-cmd | | | 8.9 / 80.7 / 91.1 | 6.0 / 93.8 / 94.0 | 0.0 / 100 / 100 | 0.0 / 99.2 / 100 | | |
| Resid-c3 | | | 55.5 / 6.8 / 44.5 | 50.5 / 0.0 / 49.5 | 49.7 / 0.3 / 50.3 | 38.5 / 0.8 / 50.8 | | |
| Retrain-c4 | 46.6 / 6.0 / 53.4 | | 44.0 / 13.5 / 56.0 | 44.5 / 13.8 / 55.5 | 42.7 / 16.1 / 57.3 | 33.6 / 35.4 / 66.4 | 19.3 / 59.1 / 80.7 | |

**Front leg (FL)**, same format:

| controller | FL 0.6 | FL 0.35 | FL 0.2 | FL 0.1 | FL 0 |
|---|---|---|---|---|---|
| Frozen | 58.6 / 39.6 / 41.4 | 5.5 / 88.5 / 93.0 | 0.3 / 96.4 / 98.7 | 0.0 / 97.1 / 99.2 | 0.5 / 95.8 / 96.4 |
| Heuristic-A | 89.1 / 7.0 / 10.9 | 32.0 / 53.4 / 67.7 | 2.6 / 94.0 / 95.8 | 0.3 / 97.4 / 99.0 | 1.6 / 96.6 / 97.1 |
| Oracle-A | 91.9 / 5.7 / 8.1 | 25.8 / 63.5 / 74.2 | 1.6 / 91.7 / 96.9 | 0.0 / 96.6 / 100 | 0.3 / 97.1 / 97.4 |
| Cross-c1 (tuned separately for FL 0.35 and FL 0) | | 53.1 / 5.2 / 46.9 | | | 45.1 / 10.2 / 54.7 |

**Post-hoc walk_success %.** This metric is exploratory and was defined after seeing the stand-still loophole. It
requires success_up AND, for translational commands (|v| >= 0.29), xy error < 0.5|v|, AND, for yaw commands
(|wz| >= 0.4), wz error < 0.5|wz|.

| controller | none | RL 0.6 | RL 0.35 | RL 0.2 | RL 0.1 | RL 0 | FL 0.35 | FL 0 |
|---|---|---|---|---|---|---|---|---|
| Frozen | 75.5 | 19.3 | 3.6 | 1.3 | 0.0 | 0.0 | 5.5 | 0.3 |
| Heuristic-A | 74.5 | 40.1 | 6.2 | 0.0 | 0.0 | 0.0 | 8.6 | 0.3 |
| Oracle-A | 75.5 | 52.6 | 6.5 | 0.0 | 0.0 | 0.0 | 8.6 | 0.0 |
| Cross-c1 | | | 6.8 | 6.2 | 6.2 | 5.5 | 8.3 | 5.5 |
| Cross-c1w | | | 7.8 | 6.2 | 6.2 | 6.2 | | |
| Resid-c3 | | | 6.8 | 6.2 | 6.2 | 5.5 | | |
| Retrain-c4 | 6.0 | | 5.7 | 5.7 | 5.7 | 2.9 | | |

Figures: `figures/fig_success_vs_scale.png` (success_up vs g per controller, RL and FL panels),
`figures/fig_walk_success_vs_scale.png` and `figures/fig_falls_vs_scale.png`.

### Criterion check (`scripts/i3_analysis.py`, `results/summary.json`, `results/video_gate.json`)

| RL g | best privileged | success_up [95 % CI] | per walker | cond 1 | cond 2 | cond 3 (Frozen / Heur-A < 20 %) | cond 4 video |
|---|---|---|---|---|---|---|---|
| 0.35 | Cross-c1 | 55.5 [51.8, 59.1] | 59 / 52 / 55 | yes | yes | yes (13.3 / 14.8) | **FAIL**: 0.78 m in 20 s, no visible progress |
| 0.2 | Cross-c1 | 50.5 [46.4, 55.2] | 55 / 46 / 50 | yes | yes | yes (7.0 / 5.7) | **FAIL**: -0.11 m, standing in place |
| 0.1 | Cross-c1 | 49.7 [49.0, 50.0] | 50 / 50 / 49 | no (50 % not reached) | yes | yes | n/a |
| 0 | Cross-c1w | 49.0 [47.4, 50.0] | 49 / 48 / 49 | no | yes | yes | n/a |

Resid-c3: confirmed (1,536 episodes, 0 duplicate episode keys). Its validation best stayed at **generation 0** for all 100 generations (validation succ_up by gen: [(0, 0.065), (10, 0.052), (20, 0.06), (30, 0.052), (40, 0.055), (50, 0.049), (60, 0.049), (70, 0.06), (80, 0.06), (90, 0.057), (100, 0.055)]), so the frozen c3 spec is the c1 base with a zero residual and every c3 cell equals Cross-c1 exactly. Forward commands at RL 0.35: mean forward distance 1.90 m (vx 0.095 m/s) against 6-20 m commanded; at RL <= 0.2 it is ~0 m. Same stand-still behaviour as c1, so the video gate fails for the same reason and the verdict is unchanged.

**Verdict: FAIL** (neither PASS-dead nor PASS-saturated).

## Findings

1. **Per-leg correction cannot fix a saturated or dead leg.** This confirms the I3 premise for the per-leg pathway.
   * At RL 0.35, Oracle-A (the true g into the torque restoration) gives 14.3 % success_up, against Frozen 13.3 %.
     This reproduces D43's weak_RL_0.35 finding on a fresh seed set.
   * The faulty leg's saturation fraction rises from 16 % (Frozen) to 30 % (Oracle-A): the leg is asked for torque it
     does not have.
   * Heuristic-A and Oracle-A help only at g = 0.6 (success_up 60 -> 84 %) and FL 0.35 (6 -> 26-32 %).
2. **A cross-leg posture shift prevents the fall.**
   * Falls drop from 83 -> 7 % at RL 0.35, 93 -> 0 % at 0.2, 99 -> 0.3 % at 0.1 and 100 -> 1-3 % at 0.
   * The ablation shows the joint-offset part is responsible: Cross-c1-posture ≈ Cross-c1, while Cross-c2-cmd (only
     slowing or turning the command) ≈ Frozen.
   * The tuned shifts load the diagonal and contralateral legs, widen the stance and tuck the weak leg. The robot holds
     a three-legged stance at h ≈ 0.22-0.27 m with no trunk contact. At RL 0 with c1, trunk contact is 15.8 %; c1w
     removes it (0 %).
3. **Nothing walked on a leg at g <= 0.35.**
   * Forward commands under c1 cover 1.9 m (RL 0.35) and about 0 m (RL <= 0.2) in 20 s, against 8.9 m healthy. Mean
     forward vx is 0.09 m/s and about 0, against 0.46 healthy.
   * walk_success is 5-8 % for every privileged controller at g <= 0.35, the same as Frozen at 0.35 (3.6 %).
   * The few walk successes are mostly slow commands (0.3 m/s) and backward or arc commands at RL 0.35 (see the
     back0.5 GIF).
4. **The stand-still loophole.** A robot that does not move has a planar velocity error equal to |v_cmd|.
   * It therefore passes L9b's 0.35 m/s threshold on 8 of the 16 commands: stop, yawL, yawR (yaw is not part of task
     failure), fwd0.3, back0.3, arcR0.3, backarc and latyaw.
   * So **~50 % success_up is the "stand upright and don't fall" ceiling**.
   * Every optimiser driven by that metric converged there: c1 tuning, the first (aborted) c3 run, and c4's PPO, whose
     reward also gives standing a good tracking score. The fine-tuned c4 walkers do not move even on the healthy robot
     (vx ≈ 0; 46.6 % success_up on `none`, against 98.2 % for Frozen).
   * The pre-registered video gate caught this. Without it, Cross-c1 would have "passed" at RL 0.35 and 0.2.
   * **Recommendation for any future locomotion criterion:** require progress (for example walk_success or a minimum
     distance), not only L9b task failure.
5. **Optimising for progress did not unlock walking.**
   * c1w: the walk score on the tuning seeds was flat at 6-9 % across generations.
   * c3: validation walk score never beat the base (best = gen 0 over 100 generations); the confirmed c3 equals c1.
   * c4: PPO with RL dead learned to stand (see 4).
   * These are budget-limited negatives. CMA-ES over 9 parameters for 25 + 10 generations; a 1052-parameter residual
     for 100 generations; 2.46 M PPO steps per walker. They are not proofs of impossibility.
6. **Ice makes it worse.** With RL 0 + ice 0.15, all baselines fall in 99-100 % of episodes, and c4 in 59 %.

## The stand-still loophole and walk_success (what changed after the criterion)

* The criterion and success_up were fixed in advance and were not changed.
* After the c1 confirmation showed ~50 % success_up with vx ≈ 0, three things were added, all labelled post hoc and
  exploratory:
  * a **walk_success** column;
  * a progress-aware `walk` optimisation objective (`episode_fitness(mode="walk")`), used by c1w and c3;
  * a fixed-pick comparison GIF.
* None of these entered the verdict. The verdict rests on conditions 1-3 plus the pre-registered video gate.

## GIFs (all replay-checked: the render re-runs the full confirmation job and compares the logged row; all "match")

Each GIF has a `_strip.png` (8 frames over 20 s) and a `_replay.json`. Every GIF uses chase-cam panels, the faulty
leg tinted red, and an inset trunk path.

| file | selection rule | what it shows |
|---|---|---|
| `gifs/gate_c1_RL_0.35.gif` | **criterion video gate**: first episode (w0 -> 2, b0 -> 7) with success_up = 1 on fwd0.6, else fwd0.3 -> fwd0.3, w0 b0 (seed 78100). Panels: Frozen, Heuristic-A, Oracle-A, Cross-c1 | Frozen, Heuristic-A and Oracle-A fall. **Cross-c1 stands upright and steps but travels only 0.78 m in 20 s against 6 m commanded.** Gate FAIL |
| `gifs/gate_c1_RL_0.2.gif` | same rule -> fwd0.3, w0 b0 | Baselines fall. Cross-c1 stands low (0.21 m) and drifts 0.1 m backwards. Gate FAIL |
| `gifs/dead_RL0_fwd0.6_compare.gif` | fixed pick, chosen before rendering: w0 b0, fwd0.6, RL dead. Panels: Frozen, Heuristic-A, Cross-c1, Retrain-c4 | **Frozen falls at 1.5 s** and Heuristic-A at 1.3 s. Cross-c1 stands at h 0.22. c4 stands at h 0.28 with the dead leg dangling. Nobody walks |
| `gifs/dead_FL0_fwd0.6_compare.gif` | fixed pick: w0 b0, fwd0.6, FL dead | Frozen collapses onto the front (falls at 7.3 s, belly contact 81 %). Heuristic-A falls at 1.5 s. Cross-c1 stands |
| `gifs/best_oracle_c1_RL0.35_back0.5.gif` | **best oracle episode**: for Cross-c1@RL_0.35, the non-stop command with the highest walk_success, then the first episode (w0 -> 2, b0 -> 7) with walk = 1 -> back0.5, w2 b0 | The best case: Cross-c1 walks **backwards** 7.6 m (a curved path) on the 0.35 leg. Frozen also survives this episode, so it is not a cross-leg-only win |

## What it would take to resolve the feasibility question

* The literature shows that quadrupeds *can* walk on three legs or with a locked or weak joint:
  * Cully et al. 2015 (Nature) use trial-and-error map-based adaptation.
  * Several RL works train fault-tolerant policies with **joint-failure randomisation during training**: Kim et al.
    2024 (ICRA), Hou et al. 2024 (ICRA), and others; see `docs/references/locomotion.md`, section "Damaged / dead-leg
    locomotion".
* Those policies are **trained from scratch with the fault in the training distribution, and with a progress reward**,
  not bolted on to a healthy gait.
* A credible resolution would therefore need:
  * a PPO walker trained from scratch with leg-fault randomisation (one leg at g in [0, 1], 4 legs);
  * a reward on forward progress, with no reward for standing still under a non-zero command;
  * the trunk-height / anti-crouch terms;
  * roughly 100-500 M steps.
* On this PC that is GPU work: Isaac Lab, about 1-3 h on the RTX 4060. On 8 CPU cores in MuJoCo it is days. The GPU
  was reserved for T1, so it was out of scope here.
* If such a walker walks at g = 0 (by the video gate), the I3 question changes. It is no longer "can an adapter on a
  healthy walker fix a dead leg?". It becomes "does adaptation add anything beyond a fault-randomised walker?". That is
  the RMA framing, and it is a separate experiment.

## Deviations and incidents (all logged in `PROGRESS.md` and `logs/`)

* **Walkers.** The D43 walkers were used, not L9; see the criterion.
* **Header typo.** The criterion header says 22:55; the mtime / sha time is 22:51.
* **c1 tuning budget.**
  * The c1 tuning ran 25 generations as planned.
  * c1w was cut from 20 to 10 generations (flat walk score).
  * c3 was cut from 150 to 100 generations (validation flat; the best checkpoint at gen 60 was still gen 0).
* **Aborted c3 run.** The first c3 run (succ objective) was stopped at generation 0 and set aside in
  `results/_aborted_resid_RL_successup_fitness/`. Its objective rewards standing still.
* **Interruptions.**
  * 23:10-00:41: an API rate-limit pause. Background jobs kept running.
  * ~02:25: a session end killed all processes. c3 resumed from its pickled CMA state at gen 60.
  * No rows were duplicated in either case: one write per job, `load_rows` keeps the first complete copy, and there
    is one writer per JSONL.
* **c4 confirmation.** It was briefly started on the shared `confirm.jsonl`, then stopped before writing any row and
  re-run on `confirm_c4.jsonl`.
* **FL coverage.** c1w, c3, c4 and the ablation were run on RL only (the primary leg). Cross-c1 was tuned and confirmed
  on FL 0.35 and FL 0, with the same picture: it stands but does not walk.
* **No installs, no GPU, nothing committed.** No existing `src/` file was edited.

## Files

* `STAGE1_CRITERION.md`, `STAGE1_CRITERION.sha256`: the fixed criterion.
* `PROGRESS.md`: step table, exact resume commands and interruption log.
* `results/`:
  * `confirm.jsonl` (baselines + Cross-c1), `confirm_c1w.jsonl`, `confirm_abl.jsonl`, `confirm_c4.jsonl`,
    `confirm_c3.jsonl`: one row per episode;
  * `summary.json` and `table.md`: analysis output;
  * `video_gate.json`: video-gate inspection;
  * `seed_scan.json`: seed-disjointness scan;
  * `specs/`: frozen controller specs (`c1_best.json`, `c1w_best.json`, `c1_ablation.json`, `c3_RLw.json`,
    `c4_RL0.json`);
  * `tune_cross/` and `tune_cross_w/`: CMA state, per-candidate log, selection;
  * `resid_RLw/`: c3 CMA state, train log, theta checkpoints, `summary.json`;
  * `c4/`: fine-tuned walkers, PPO checkpoints and logs;
  * `_aborted_resid_RL_successup_fitness/`.
* `figures/`: `fig_success_vs_scale.png`, `fig_walk_success_vs_scale.png`, `fig_falls_vs_scale.png`.
* `gifs/`: five GIFs, each with its strip and replay check.
* `logs/`: per-step logs, chain scripts (`chain_c1.sh`, `chain_c4.sh`) and the heartbeat.
* Code (new files only):
  * `src/nmc/locomotion/deadleg_core.py`: fault batch, metrics, controllers, cell runner, resumable I/O;
  * `src/nmc/locomotion/deadleg_cma.py`: CMA-ES;
  * scripts: `i3_run.py`, `i3_tune_cross.py`, `i3_train_resid.py`, `i3_ppo_c4.py`, `i3_make_ablation.py`,
    `i3_analysis.py`, `i3_render.py`, `i3_seed_scan.py`, all under `scripts/`.
* References: 14 verified fault-tolerant locomotion references were appended to `docs/references/locomotion.md`.

## Reproduce

```bash
cd /c/Users/hapos/Desktop/thesis
export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src
PY=C:/Users/hapos/miniconda3/envs/nmc/python.exe
$PY scripts/i3_analysis.py            # tables, criterion check and figures from the JSONL files
$PY scripts/i3_render.py --help       # GIFs; see the *_replay.json files for the exact arguments used
```

The per-step commands are in `PROGRESS.md`.
