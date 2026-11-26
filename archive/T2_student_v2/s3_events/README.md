# T2 S3: event-style motion input for the spiking student (R3 plan S3, EfCo-LiDAR)

**Date:** 2026-11-26 · **Part of:** T2 (student v2), R3 plan S3 · **Builds on:** `../seeds_energy/`,
`../s5_dagger/`, `../../R3_snn_student_gap/README.md` §4–5 · **Status:** done. All five arms have
**3 training seeds** (no single-seed cells in the main table). Every closed-loop cell is n = 150
paired faulted seeds (30000–30149); rows are in `../eval_r3.csv`. Full generated tables:
`results.md`.

![raw change vs ego-motion-cancelled events vs LGMD on a held-out episode with a moving obstacle](s3_events.gif)

*Held-out training-distribution episode (seed 200025, not an evaluation seed), real Go2NavEnv
scans, 4 decisions per frame. Left: scene; rays coloured by ego-cancelled events (red = ON /
approaching, blue = OFF). Middle, per ray: the dense Δ channels of arm b (grey, ×3), raw
sigma-delta events of arm c (orange) and ego-cancelled events of arm d (red). Right: the 8 LGMD
sectors of arm e (spikes; outline = membrane). Generator: `scripts/s3_events_gif.py`.*

## TL;DR

1. **Every motion input helps on average, but only the simplest event code is clearly better than
   no motion input.** The arms are T = 5, reset, direct input + membrane readout (the S1 recipe),
   3 training seeds each:

   | arm (motion input) | per seed | mean ± SD | Δ vs no-motion control (a) | Δ vs MLP r9 (a) | dyn. coll. / 150 | Δ dyn. coll. | input events / decision |
   |---|---|---|---|---|---|---|---|
   | a) none (S1 control) | 65.3 / 71.3 / 84.0 | 73.6 ± 9.5% | — | −7.8 [−13.3, −2.2] | 31.7 | — | 0 |
   | b) dense ON/OFF Δ, direct analog (MLP's features) | 77.3 / 80.0 / 72.7 | 76.7 ± 3.7% | +3.1 [−0.9, +7.3] | −4.7 [−10.0, +0.7] | 30.7 | −3% [−19, +15] | 29.9 nonzero analog ch. |
   | **c) sigma-delta events of raw nearness change** | 74.0 / 81.3 / 79.3 | **78.2 ± 3.8%** | **+4.7 [+0.2, +8.9]** | −3.1 [−8.4, +2.4] | **26.0** | **−18% [−32, −1]** | 11.8 |
   | d) ego-motion-cancelled events | 71.3 / 74.7 / 77.3 | 74.4 ± 3.0% | +0.9 [−3.3, +5.1] | −6.9 [−12.0, −1.8] | 31.0 | −2% [−19, +18] | 7.1 |
   | e) d + 8 LGMD looming sectors | 66.7 / 71.3 / 79.3 | 72.4 ± 6.4% | −1.1 [−5.1, +2.9] | −8.9 [−14.4, −3.1] | 31.0 | −2% [−17, +15] | 7.1 + 0.8 |

   (a) = paired bootstrap over the 150 evaluation seeds of the seed-averaged success. Over the 3
   per-seed differences (training-seed noise, t-interval, df = 2) **no arm's CI excludes 0**
   (c: +4.7 [−15.5, +24.8]).
2. **Plan criteria (R3 §5, S3 row): not met.**
   * Dynamic collisions −25% relative: best is c with −18% [−32, −1]. b, d and e are at −2 to −3%.
   * Input spikes ≤ ½ of the rate-coded Δ: the rate-coded Δ costs 11.0 expected spikes per
     decision at T = 5 (44.0 at T = 20). d (7.1, 0.64×) and e (7.9, 0.72×) are below it but not
     below half; c (11.8) is equal to it. All event arms are far below the T = 20 rate-coded Δ
     (0.16–0.27×) and the dense Δ (29.9 nonzero analog channels).
3. **The efference-copy idea did not pay off on real 32-ray scans.**
   * At the same threshold, ego-cancellation removes ~70% of the static-world events (θ = 0.01:
     9.4 → 2.8 per decision; θ = 0.005: 15.8 → 4.8), but it also loses mover events. At equal
     moving-obstacle detection (detect@3 ≈ 0.81) it saves only ~30% (≈ 6.8 → 4.8, sd interpolated between θ = 0.01 and 0.02). The toy
     claimed 96%.
   * The measured (v, ω) is as good as ground-truth odometry (oracle) for the warp. The limit is
     the 11.25° ray spacing: a third of all static rays sit next to an occlusion edge, and an edge
     crossing a ray is a sampling event that no ego-motion model can predict at sub-ray accuracy.
   * Closed loop, d is −3.8 [−7.6, −0.0] pts **below** c and no better than the no-motion control
     on dynamic collisions. The raw stream also tells the net about its own approach to static
     obstacles (time-to-contact), and it detects movers more often (detect@3 0.91 vs 0.82).
   * **Ego-cancellation is fragile to sensor bias.** Under the bias fault the warp uses wrong ranges,
     and ego events triple (7.7 → 22.5 per decision after onset; sd: 13.3 → 14.0). d and e lose
     ~10 pts on the bias family vs the control.
4. **The LGMD sectors add nothing** (e − d: −2.0 [−6.0, +2.0]). On held-out episodes their spikes
   fall in a mover sector 44% of the time against a 33% base rate, so they are only weakly
   selective. Lateral inhibition did not improve that selectivity at any setting.
5. **Where motion input helps: compass drift and range faults** (+12 to +17 pts on drift for every
   arm, which is the family that S5 also helped). It costs sensor bias (−5 to −10 pts), the family
   that already regressed in S5.
6. **Optional S5 on the winner (c): 2 SNN-driven DAgger rounds take it to 80.9%** (82.0 / 79.3 /
   81.3).
   * Gap to the MLP r9: **−0.4 [−5.8, +5.1]**, the closest any spiking student has come.
   * vs the no-motion S5 student after the same 2 rounds (78.7%): +2.2 [−1.6, +6.0].
   * As in S5, the on-policy data itself adds little: +1.6 [−1.8, +4.9] over a same-epoch
     fine-tune without new data.
   * Dynamic collisions stay at 25.7 / 150 (MLP 21), so the dynamic −25% target is still unmet.

## 1. Design

**What ego-motion information the student has.** The observation is
`[lidar(32) in [0,1], goal_dx, goal_dy, heading_err, vx, yaw_rate]`.
* Ray i points at yaw − π + i·π/16: ray 16 is straight ahead, ray 0 straight behind, CCW.
* Decisions are 25 Hz (dt = 0.04 s).
* vx and yaw_rate are the robot's **measured** body-frame velocities. No fault family touches
  them: faults corrupt the LiDAR or heading_err only. The executed action (the commanded
  efference copy) is also known.
* The tuning compares three sources for the warp: measured (v, ω) (trapezoid of the previous and
  current observation), commanded (action → (v, ω)), and ground-truth pose differences (oracle,
  incl. lateral sway). Static events per decision: 6.84 / 7.18 / 6.84 (`tuning_ego.md`).
  Measured is used: it is as good as the oracle and needs nothing beyond the observation.

**Encoders** (`src/nmc/encoding/lidar_events.py`, one class `LidarEventEncoder`, spec strings such
as `ego:theta=0.005,edge_mode=interval,edge=0.05`).
* All arms work on nearness = 1 − range/8 m. The state persists across decisions and is reset per
  episode.
* **b) dense Δ** (no new code). The MLP r9's motion channels
  (`nmc.envs.faults.motion_channels`: ON/OFF of the nearness change over 4 decisions, ×25, clipped
  to [0, 1]) are fed as analog input (`--motion --encoding direct`, an existing trainer path).
  64 channels.
* **c) sigma-delta** (`sd`). Per ray, an accumulator integrates the per-decision change, so it
  equals nearness now − nearness at the last event.
  * When |A| ≥ θ the ray emits n = min(⌊|A|/θ⌋, 3) events of that sign (ON = approaching) and
    re-anchors its reference (A := 0). The reference only moves when an event fires
    (send-on-delta).
  * Output: [ON(32), OFF(32)] = n/3.
* **d) ego-motion-cancelled** (`ego`).
  * The previous scan's hit points are moved rigidly by the robot's own displacement over the step
    (forward d = mean(vx)·dt along the mid-step heading, yaw dθ = mean(ω)·dt). No-return rays only
    rotate.
  * The warped points are re-sampled at the 32 ray angles. This gives the scan a static world
    would produce now.
  * The same sigma-delta accumulator integrates only the residual (measured − predicted).
* **e) + LGMD** (`ego_lgmd`).
  * 8 sectors of 4 rays; sector 4 is rays 14–17, straight ahead.
  * Excitation: the sector's ON-event counts weighted by min(1, 1 m / range).
  * Inhibition, one decision delayed: 0.25 × each neighbour + 0.25 × self.
  * Looming membrane: leak 0.6, threshold 0.5, reset by subtraction, ≤ 3 spikes per decision,
    spike-frequency adaptation (leak 0.8, +0.5 per spike).
  * Output: 8 extra channels (spikes/3).
* The event outputs are constant across the T = 5 ticks, like the direct input. So the
  held-layer-1 energy trick (`../seeds_energy/energy.md`) still applies: layer 1 sees one 105-
  or 113-wide vector per decision, of which on average 41 analog + 7–12 event channels are
  nonzero.

**One code path offline and online.**
* `scripts/t2_data.py` builds the inputs offline: faults are applied to the clean observation
  first, then `encode_episode` (a loop over `LidarEventEncoder.step`) runs.
* The evaluator's `Student` (and therefore `t2_collect.py --student snn:` for DAgger) calls `step`
  on every corrupted observation. A fresh Student per episode resets the encoder.

## 2. Tuning the occlusion handling (held-out training episodes only)

`scripts/s3_record_heldout.py` recorded **60 held-out episodes** (seeds 200000–200059).
* Same distribution as the T2 rounds: 3 moving + 8 static obstacles, one sampled fault per
  episode, MLP r9 driving on corrupted input.
* For every ray and step it also stores MuJoCo ground truth: what the ray hits, and which mover.
* Never the evaluation seeds. Tuning used episodes 0–39; 40–59 were kept for confirmation.

Metrics (`scripts/s3_tune_events.py`):
* events per decision on static vs mover-related rays;
* **detect@W**: the fraction of decisions with a mover visible within 4 m in which that mover's
  rays carried ≥ 1 event during the last W decisions (1 − detect = "hidden"; the toy hid the mover
  in 36/63 frames);
* the same restricted to approaching movers within 3 m.

**Edge rules tried** (where the two warped neighbours of a ray differ by more than `edge` in
nearness, i.e. an occlusion edge in the *predicted* scan; full grid in `tuning_grid.md` /
`tuning_interval.md`):

| rule | best static events / decision with detect@3 ≥ 0.80 | detect@3 | approaching detect@3 | mover rays masked |
|---|---|---|---|---|
| sd (no ego model), θ = 0.01 | 9.38 | 0.904 | 0.948 | 0 |
| ego, linear interpolation everywhere, θ = 0.02 | 8.79 | 0.936 | 0.960 | 0 |
| ego, nearest neighbour at edges, θ = 0.02, edge 0.4 | 5.96 | 0.860 | 0.891 | 0 |
| ego, foreground at edges | ≥ 9.1 (fires on every edge) | 0.94+ | | 0 |
| ego, **mask edges** (the toy's rule), θ = 0.01, edge 0.4 | 7.96 | 0.906 | 0.925 | 20% |
| ego, mask edges, θ = 0.005, edge 0.1 (fails the rule) | 3.82 | **0.668** | 0.781 | **58%** |
| **ego, interval at edges, θ = 0.005, edge 0.05 (chosen)** | **4.78** | 0.808 | 0.870 | 0 |

* **Masking reproduces the toy's failure.** At the edge thresholds where masking actually cuts
  events (edge ≤ 0.1), 58–63% of the mover's ray-decisions are masked and the mover is hidden in
  33–53% of the visible decisions. With a loose edge (0.4) only 20% are masked, but then masking
  removes few events.
* **The interval rule.**
  * At an edge, the measurement counts as explained if it lies between the two warped neighbours.
    The residual is its distance to that interval.
  * It removes most edge-crossing artefacts (per-step residual > 0.01 on edge rays: 4.6 → 0.5 per
    decision) without masking anything.
  * A mover still fires when it comes nearer than both neighbours (approach), or appears in front
    of a smooth background.
* **Selection rule**, fixed before training: minimum static events subject to detect@3 ≥ 0.80 and
  approaching detect@3 ≥ 0.85.
  * Chosen for d: interval, θ = 0.005, edge 0.05.
  * The same rule picks θ = 0.01 for c (θ = 0.02 fails detection, 0.770).
* **LGMD** (`tuning_lgmd.md`). θ_L ∈ {0.5, 1, 2} × w_lat ∈ {0, 0.25, 0.5}.
  * Precision stays 0.40–0.50 at every setting (base rate 0.33).
  * Lateral inhibition only lowers recall.
  * Chosen: θ_L = 0.5, w_lat = 0.25. This keeps the inhibition of the LGMD design; recall is 0.62
    vs 0.66 without inhibition.
* **Confirmation split** (episodes 40–59, `tuning_confirm.md`): replicates.
  * sd: 12.5 events/decision, detect@3 0.91.
  * ego: 6.9 events/decision, detect@3 0.82.
  * LGMD: precision 0.44, recall 0.64.
* **Under faults** (all 60 episodes, `tuning_faults.md`, `family_events.md`): ego events per
  decision after fault onset are 7.7 (none), 3.3 (dropout), **22.5 (sensor bias)**, 3.3 (range),
  6.4 (drift). Sigma-delta: 13.3 / 6.2 / 14.0 / 6.9 / 12.6.

## 3. Closed-loop results (T = 5, reset, 3 seeds per arm)

Training: `scripts/wsl_t2_s3.sh` (exactly the S1 recipe: 12 epochs, Adam 5e-4 cosine, clip 1,
`--detach-reset`, best-val epoch, rounds 0–9; only the extra input differs). Each run takes ~3 min
alone on the RTX 4060. Validation accuracy is 0.70–0.72 for every arm (no offline signal).

Per seed (`results.md` has the CIs; Δ = paired vs the same-seed control):

| arm | seed 0 | seed 1 | seed 2 | dyn. coll. s0/s1/s2 | static coll. s0/s1/s2 | hidden rate |
|---|---|---|---|---|---|---|
| a) control (S1) | 65.3 | 71.3 | 84.0 | 38 / 36 / 21 | 13 / 6 / 2 | 0.047 |
| b) dense Δ | 77.3 (+12.0) | 80.0 (+8.7) | 72.7 (**−11.3**) | 28 / 28 / 36 | 4 / 1 / 4 | 0.040 |
| c) sigma-delta | 74.0 (+8.7) | **81.3** (+10.0) | 79.3 (−4.7) | 26 / 25 / 27 | 13 / 1 / 4 | 0.044 |
| d) ego-cancelled | 71.3 (+6.0) | 74.7 (+3.3) | 77.3 (−6.7) | 37 / 29 / 27 | 6 / 9 / 7 | 0.044 |
| e) d + LGMD | 66.7 (+1.3) | 71.3 (0.0) | 79.3 (−4.7) | 37 / 28 / 28 | 13 / 11 / 2 | 0.045 |

Seed-matched arm contrasts (bootstrap (a)):

| contrast | Δ success |
|---|---|
| c − b | +1.6 [−2.2, +5.3] |
| d − b | −2.2 [−6.2, +1.8] |
| d − c | **−3.8 [−7.6, −0.0]** |
| e − d | −2.0 [−6.0, +2.0] |

**By fault family** (%, seed-averaged; n per family in brackets):

| controller | none (34) | dropout (34) | bias (35) | range (19) | drift (28) | all |
|---|---|---|---|---|---|---|
| MLP r9 + motion | 85 | 76 | 80 | 68 | 93 | 81.3 |
| a) control (S1) | 77 | 75 | 80 | 68 | 63 | 73.6 |
| b) dense Δ | 75 | 76 | 75 | 81 | 79 | 76.7 |
| c) sigma-delta | 83 | 80 | 71 | 75 | 80 | 78.2 |
| d) ego-cancelled | 78 | 75 | 70 | 75 | 75 | 74.4 |
| e) d + LGMD | 78 | 68 | 70 | 70 | 75 | 72.4 |

Δ vs control: drift +15.5 (b), +16.7 (c), +11.9 (d, e), all CIs > 0. Bias −4.8 (b), −8.6 (c),
−10.5 [−20.0, −1.0] (d), −9.5 [−18.1, −1.9] (e). Range +12.3 [+5.3, +19.3] (b).

**Spike rates.** The mean hidden rate is 0.040–0.045 for every motion arm, against 0.047 for
the control. The extra input does not make the net fire more; it fires slightly less.

**Energy note** (estimate, not re-measured). Layer 1 is held per decision, so the motion input
adds (nonzero channels) × 512 synaptic operations once per decision:
* b: ≈ 30 × 512 dense MACs;
* c / d / e: ≈ 12 / 7 / 8 event-driven accumulates × 512 (an event with n > 1 is n accumulates,
  or one shift-add).

Against the 41 × 512 analog MAC of the base input, that is +73% (b) vs +17–29% (c–e) layer-1
input work, which is a small share of the 801 nJ / decision total at T = 5.

## 4. Honest reading

* **Motion input is worth having for the spiking student.**
  * All three richest arms (b, c, d) beat the no-motion control on the seed-averaged success.
  * Every arm shrinks the training-seed spread (SD 9.5 → 3.0–3.8 for b–d), as S5 did.
  * The R2/T2 claim that "motion channels help the MLP but not the SNN" was an encoder artefact:
    rate-coding a small Δ at ≤ 0.2 spikes/tick buried it. Fed deterministically (b) or as
    threshold events (c), it helps the SNN too.
* **But the evidence is thin.** Only c's episode-noise CI excludes 0 (+4.7 [+0.2, +8.9]). Its
  training-seed CI is ±20 pts with 3 seeds, and the lucky S1 seed 2 (84%) loses with every motion
  input. The ordering c ≥ b > d > e is consistent across the seed-averaged success and the
  dynamic collisions, but only d − c reaches the edge of significance.
* **The novel parts (ego-cancellation, LGMD) are not supported.** On a 32-ray LiDAR in a
  cluttered 10 m arena:
  * occlusion edges dominate the scan, so ego-cancellation buys only ~35–50% fewer static events;
  * the information it removes (ego-induced looming of static obstacles) is useful to the policy;
  * it makes the sensor-bias fault worse, because the warp trusts the biased ranges;
  * the LGMD stage is barely selective at 45° sectors.

  The toy's 96% came from a straight drive with masked edges. With turning and dense edges,
  masking hides the mover (as the toy already warned) and the interval rule leaves the event
  stream only moderately sparser.
* **Against the plan:**
  * dynamic −25%: not met (c −18%);
  * input ≤ ½ rate-coded Δ: not met at T = 5 (d 0.64×), met against the T = 20 rate code the SNN
    actually used before (0.16–0.27×).
  * The MLP gap closes to −3.1 [−8.4, +2.4] for c (n.s.), about the same as S5 alone (−4.0).
* **Recommendation for the navigator:** keep **c (sigma-delta events, θ = 0.01)** as the SNN's
  motion input. It is the best arm, the cheapest of the useful ones (11.8 events per decision,
  integer comparator logic, no warp), and it adds no stage that faults can mislead. Drop d / e from
  the main line and report them as a negative result.
* The remaining failures are still moving obstacles: 26 per 150 for c vs 21 for the MLP. They
  remain the main target. A finer LiDAR (64+ rays, where ego-cancellation should work better) or a
  learned motion pathway (delays, S2-style carry) are the next candidates.

## 5. Verification

* **Offline == online** (`verify_online.txt`, `scripts/s3_verify_online.py`):
  * Compared: the inputs that the evaluator's Student feeds its network (captured at the forward
    call) vs `t2_data.episode_inputs(clean obs, fault, events=spec)`.
  * Recorded episodes of rounds 0 (teacher), 3, 9 and 101 (student-driven), with faults none /
    dropout / bias / range / drift, all three event specs.
  * Live closed-loop episodes on held-out seeds 200100–200102, rebuilt offline from the recorded
    clean observations.
  * **Every event column is bitwise identical**, and the input is constant across the T ticks.
    The 41 direct columns differ by ≤ 6e-8 (1 float32 ulp: torch float32 in the trainer vs numpy
    float64 → float32 in the Student). That difference is pre-existing for every S1 student.
* **Default paths unchanged** (`bitcheck_s3.txt`; git-HEAD copies vs the working tree, 1 epoch on
  round 0):
  * Trainer, three configs: dm T = 5, dm + `--motion`, and the pure defaults (rate / vote /
    carry). All `state_dict` tensors are `torch.equal`, and the loss / val / lr histories are
    identical.
  * No `events` key is written unless `--events` is given.
  * `t2_data.build` (rounds 3 + 101, with and without motion) is identical.
  * The evaluator `Student` gives identical actions and spike rates for 1643 / 1643 decisions on
    4 students (S1, S5, the rate-coded motion SNN, MLP r9).
* **No leakage.** Tuning used held-out seeds 200000–200059 only. Evaluation uses 30000–30149.
  The optional S5 rounds use 161000–182099.
* **Eval CSV integrity.** 24 new specs: 12 arm nets, 6 no-new-data controls and 6 S5 nets (§6),
  each with exactly 150 rows (3600 rows appended). Evaluations were appended by one writer at a
  time.
* **CPU budget.**
  * The P1 job was not touched. It finished ("done in 91.9 min") during the S5 extension.
  * Before that, evaluations used ≤ 4 workers. For about 25 min this overlapped with one
    single-process tuning script, and for ~10 min with up to 4 single-thread WSL training
    processes building their datasets. So up to ~8 of my processes ran at peak.
  * After P1: 3 × 4 collection workers + 2 evaluation workers; the last evaluation used 12
    workers alone.

## 6. Optional: 2 rounds of SNN-driven DAgger on arm c

Arm c was the only arm whose episode-noise CI excluded 0, so it got the S5 treatment. This is not
a "clear win" over b (+1.6 [−2.2, +5.3]); the extension is labelled exploratory.

**Recipe.** Exactly `../s5_dagger/`, through `scripts/t2_s5_chain.sh` with
`S5_EXTRA="--events sd:theta=0.01"`:
* β = 0, 100 episodes per round, MPC labels;
* fine-tune 4 epochs, Adam 2e-4, best-val epoch, on rounds 0–9 + own rounds;
* 2 rounds (not 3), for time.

Round ids 141–142 / 151–152 / 161–162, i.e. episode seeds 161000–182099. These are disjoint from
evaluation (30000–30149), held-out tuning (200000+), and the earlier S5 rounds.

**No-new-data control.** `scripts/wsl_t2_s3_s5control.sh`: the same 2 fine-tunes on rounds 0–9
only.

| round | per seed | mean | Δ vs round 0 | Δ vs no-new-data control | Δ vs no-motion S5, same round | Δ vs MLP r9 | dyn. coll. |
|---|---|---|---|---|---|---|---|
| 0 (arm c) | 74.0 / 81.3 / 79.3 | 78.2% | — | — | +4.7 [+0.2, +8.9] (vs S1) | −3.1 [−8.4, +2.4] | 26.0 |
| 1 | 79.3 / 80.0 / 78.7 | 79.3% | +1.1 [−2.4, +4.7] | +0.7 [−3.1, +4.4] | +1.8 [−1.8, +5.3] | −2.0 [−7.8, +3.8] | 26.0 |
| 2 | 82.0 / 79.3 / 81.3 | **80.9%** | +2.7 [−1.1, +6.4] | +1.6 [−1.8, +4.9] | +2.2 [−1.6, +6.0] | **−0.4 [−5.8, +5.1]** | 25.7 |

* Round-2 families (%): none 87, dropout 81, bias 77, range 77, drift 80. The MLP has 85 / 76 / 80 /
  68 / 93. Drift is still −13 vs the MLP, bias is roughly back to the MLP, and range is above it.
* On-policy success while collecting: 66 / 81 / 89% (round 1) and 80 / 82 / 78% (round 2).
* Hidden rate: 0.045–0.050, unchanged.
* **Reading.** Sigma-delta events + 2 S5 rounds give the best spiking student so far (80.9 ± 1.4%,
  3 seeds), statistically indistinguishable from the MLP r9. As with S5 without motion input, most
  of the S5 increment is reproduced by the extra epochs (control +1.1); the motion input itself is
  worth ≈ +2 pts on top of S5. The remaining gap to the MLP's dynamic-collision count (25.7 vs 21)
  is not closed.

## 7. Code changes

| file | change |
|---|---|
| `src/nmc/encoding/lidar_events.py` (new) | `LidarEventEncoder` (modes `sd`, `ego`, `ego_lgmd`), `warp_predict`, `encode_episode`, spec parsing / canonical strings |
| `scripts/t2_data.py` | `episode_inputs(..., events=None)`, `build(..., events=None)`: event channels appended after the 37 obs columns, computed on the faulted observations. Default `None` = unchanged. |
| `scripts/t2_train_snn_seq.py` | `--events SPEC` (default empty = off). Needs `--encoding direct`; in_dim += channels; cache file name gets an `_ev…` suffix only when set; checkpoint key `events` only when set. |
| `scripts/t2_eval_students.py` | `Student` honours a checkpoint `events` key: an online encoder on every corrupted observation, channels appended to the direct input, per-episode event count (`n_events`). |
| `scripts/t2_s5_chain.sh` | optional env overrides `S5_EXTRA`, `S5_LOG`, `S5_ASSETS`, `S5_K`; defaults are the S5 behaviour. |
| `scripts/wsl_t2_s3.sh` (new) | training of the arms (`delta`, `sd`, `ego`, `lgmd`) per seed, with the tuned specs |
| `scripts/wsl_t2_s3_s5control.sh` (new) | no-new-data control for the S5 extension on arm c |
| `scripts/s3_record_heldout.py`, `s3_tune_events.py`, `s3_family_events.py` (new) | held-out recording with per-ray ground truth; tuning grids; events per fault family |
| `scripts/s3_verify_online.py` (new) | offline == online check |
| `scripts/s3_report.py`, `s3_events_gif.py` (new) | `results.md`, `fig_s3_events.png`, `events.json`; the GIF |

## 8. Commands

```bash
# Git Bash, repo root; Windows env /c/Users/hapos/miniconda3/envs/nmc/python.exe (= python)
python scripts/s3_record_heldout.py --episodes 60 --workers 4            # data/t2_s3/heldout.npz
python scripts/s3_tune_events.py --part grid                             # + --part interval / ego / lgmd / confirm / faults
sed -i 's/\r$//' scripts/wsl_t2_s3.sh scripts/wsl_t2_s3_s5control.sh
for s in 0 1 2; do MSYS_NO_PATHCONV=1 wsl.exe bash scripts/wsl_t2_s3.sh $s delta sd ego lgmd; done
python scripts/t2_eval_students.py --students snn:assets/t2/s3/seq_T5_reset_dm_sd.pt,... --episodes 150 --workers 4 --tag r3
python scripts/s3_verify_online.py --ckpt assets/t2/s3/seq_T5_reset_dm_lgmd.pt
# optional S5 on arm c (rid bases 140 / 150 / 160 -> rounds 141-142, 151-152, 161-162)
S5_EXTRA="--events sd:theta=0.01" S5_LOG=archive/T2_student_v2/s3_events/s5 S5_ASSETS=assets/t2/s3/s5 S5_K="1 2" \
  bash scripts/t2_s5_chain.sh seq_T5_reset_dm_sd 0 assets/t2/s3/seq_T5_reset_dm_sd.pt 140 4 reset
MSYS_NO_PATHCONV=1 wsl.exe bash scripts/wsl_t2_s3_s5control.sh
PYTHONIOENCODING=utf-8 python scripts/s3_report.py; python scripts/s3_family_events.py; python scripts/s3_events_gif.py
```

## 9. Files

| what | where |
|---|---|
| checkpoints (git-ignored) | `assets/t2/s3/seq_T5_reset_dm_{delta,sd,ego,lgmd}{,_seed1,_seed2}.pt`; S5 extension `assets/t2/s3/s5/` |
| held-out episodes (git-ignored) | `data/t2_s3/heldout.npz`; S5 rounds `data/t2/round{141,142,151,152,161,162}.npz` |
| results | `results.md`, `fig_s3_events.png`, `s3_events.gif`, `events.json`, `family_events.md`, `tuning_*.md` |
| verification | `verify_online.txt`, `bitcheck_s3.txt` |
| logs | `train_*.log`, `wsl_*.log`, `eval_s3_*.log`, `record_heldout.log`, `s5/` |

![results](fig_s3_events.png)
