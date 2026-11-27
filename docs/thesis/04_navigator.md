# Chapter 4 — The spiking navigator: closing the SNN–MLP gap (54 % → 80.9 %)

> Status: **draft (results prose)**. Every number is copied from the cited archive file and was
> rechecked against it on 2026-11-27. Source tags: `[src: <path> §<section>]`. Figure paths are
> relative to this file.

## 4.1 Why this chapter exists

Every navigator in this thesis is a *student*: a network trained by behaviour cloning and
DAgger to imitate a privileged teacher, and then evaluated closed loop on the MuJoCo Go2
(Chapter 3). The plasticity experiments of Chapter 5 only make sense on a navigator that is
worth adapting. A weak base network leaves room for any perturbation to "help", which is one of
the three design limits the R4 review identified in the first plasticity study
[src: archive/R4_experiment_design/README.md §1]. This chapter documents how the spiking
student went from 54 % to 80.9 % success under sensor faults, statistically indistinguishable
from (but not shown to be equivalent to) the matched MLP student, and which ideas failed on the
way.

The final network is called **SNN v2**. It is the frozen navigator used by every later
experiment (P2, P3, Chapter 5) [src: archive/P2_snn_v2/README.md §1].

## 4.2 Starting point: weak teachers make weak students

The first-generation navigators (M2, M3) imitated a privileged A\* teacher.

* The A\* teacher reached the goal in 62 % of 60 base episodes in the dynamic environment
  [src: archive/D3_go2_nav_env/README.md "Demo collection"]. A later like-for-like re-run on
  100 paired seeds gave 72/100 (Wilson 95 % CI 62.5–79.9 %); the two intervals overlap
  [src: archive/T1_teacher_v2/README.md §1].
* The frozen MLP student reached 37 % (Wilson 95 % [29, 45]) and the ALIF SNN student
  (73→512→512→64, T = 20, population-vote readout) 41 % (Wilson 95 % [32, 51]) on base episodes
  [src: ROADMAP.md rows M2, M3].
* Under the four sensor-fault families of the T2 evaluation set (150 paired seeds), the old
  MLP reached 43 % and the old SNN 40 % [src: archive/T2_student_v2/README.md "Paired
  closed-loop evaluation"].

**Teacher v2.** A privileged sampling-MPC teacher with a system-identified Go2 model and exact
obstacle prediction reached 98/100 vs 72/100 for A\* on the same seeds (discordant pairs 27 vs
1, exact McNemar p = 2.2 × 10⁻⁷) [src: archive/T1_teacher_v2/README.md §4]. Its design is
described in Chapter 3.

**Student v2 (MLP).** Fault-aware DAgger with clean soft labels from the MPC teacher (one
sampled fault per episode on the student's inputs, KL to softmax(−Q/0.5) + 0.1 CE, 10 rounds,
348k labelled steps) and ON/OFF LiDAR motion channels took the same MLP architecture from 43 %
to **81 %** under faults (MLP r9 + motion; Wilson 95 % 74–87) [src:
archive/T2_student_v2/README.md "Recipe", "Paired closed-loop evaluation"]. The P2 spec card
reports this reference as 81.3 % [src: archive/P2_snn_v2/README.md §1]; 81 % is the rounded
value of the same evaluation (`eval_r3.csv`).

![T2 summary](../../archive/T2_student_v2/fig_t2_summary.png)
*Figure 4.1 — T2 student comparison under faults. [src: archive/T2_student_v2/fig_t2_summary.png]*

## 4.3 The gap

With identical data, the spiking student (ALIF, T = 20, rate + TTFS input, spike-count vote
readout) reached only **54 %** (Wilson 95 % 46–62) against 81 % for the MLP [src:
archive/T2_student_v2/README.md "Paired closed-loop evaluation"]. Adding rate-coded ON/OFF
motion channels gave 51 %, i.e. no help, while the same channels helped the MLP (+5 pts at
round 3) [src: archive/R3_snn_student_gap/README.md §1]. Reducing T made it worse: in the M13
sweep on the old architecture, T = 10 lost 6.6 pts [−8.1, −5.1] and T = 5 lost 13.6 pts
[−14.8, −12.3] closed loop (P1 protocol, 120 paired units) although offline accuracy dropped by
only about 1 and 6 pts [src: archive/M13_tsweep/README.md "Closed loop"].

**Diagnosis** [src: archive/R3_snn_student_gap/README.md §2]. Two independent literature
reviews converged on four causes:

1. *Input quantisation noise.* Each ray's nearness was Bernoulli rate-coded at ≤ 0.2
   spikes/tick, i.e. at most ~4 spikes per decision at T = 20, and a relative SD of ≈ 0.67 at
   mid-range nearness. At T = 5 the expected count is below one spike per ray.
2. *The motion signal drowns in that noise.* A Δnearness of 0.01–0.05 per 0.16 s cannot be
   rate-coded above the Bernoulli noise of the absolute channels.
3. *Coarse readout.* Spike-count votes of 16 neurons × T ticks give integer logits; near-ties,
   exactly the cases that soft labels encode, are unresolvable. Strong control SNNs instead
   read the membrane of non-spiking output neurons (ILC-SAN; Proxy Target; Van den Berghe et
   al. 2025).
4. *Per-decision reset → positively correlated errors* that compound closed loop (CRPI,
   Xu et al., ICML 2026).

The plan adopted from this diagnosis (decision D23) had five pieces, S1–S5 [src:
archive/R3_snn_student_gap/README.md §4; docs/references/sota_decisions.md D23]. The rest of
this chapter reports them in the order they were run.

![EfCo-LiDAR toy illustration](../../archive/R3_snn_student_gap/efco_lidar.gif)
*Figure 4.2 — Toy illustration of the proposed event input stage (raw vs ego-motion-cancelled
events, LGMD sectors). [src: archive/R3_snn_student_gap/README.md]*

## 4.4 S1: direct analog input + membrane readout (54 % → ≈ 73 %)

S1 replaced the Bernoulli encoder by a direct analog current input and the spike-count vote by
four non-spiking leaky-integrator readout neurons. On the same data and the same 150 paired
faulted seeds [src: archive/T2_student_v2/README.md "Update: fixing the spiking student"]:

| T | success, mean ± SD over 3 training seeds | per seed | Δ vs MLP r9 [paired 95 % CI] |
|---|---|---|---|
| 20 | 73.6 ± 2.7 % | 74.0 / 76.0 / 70.7 | −7.8 [−13.8, −1.6] |
| 10 | 72.7 ± 7.3 % | 72.7 / 65.3 / 80.0 | −8.7 [−14.2, −2.9] |
| 5 | 73.6 ± 9.5 % | 65.3 / 71.3 / 84.0 | −7.8 [−13.3, −2.2] |
| 1 | 72.9 ± 5.4 % | 78.7 / 68.0 / 72.0 | −8.4 [−14.0, −2.7] |

*Table 4.1 — S1 seed replication [src: archive/T2_student_v2/README.md item 5].*

Findings:

* **The gap came from the encoder and readout, not from too little training.** Training the old
  recipe longer made it worse (34 %); its loss was barely below a uniform output (0.29 vs 0.33)
  and its votes were tied in 36–59 % of decisions [src: archive/T2_student_v2/README.md, item 1
  of the update].
* **T does not matter once the encoder is deterministic** (all contrasts within ±1 pt). Offline
  accuracy is 0.71 at every T from 20 to 1, so M13's "lower T costs 7–14 pts" was mostly
  Bernoulli encoder noise [src: same, items 2 and 5].
* **The seed spread (65–84 %) is as large as the remaining gap.** An early single-seed result
  ("T = 1 matches the MLP", 78.7 %, Δ −2.7 [−8.8, +3.5]) did not replicate over three seeds
  [src: same, item 5]. This is one of several cases in the project where one seed misled
  (Chapter 10).
* Compass drift was the weakest family for the SNN (61–82 % vs 93 % for the MLP) and accounted
  for about half of the remaining gap [src: same, items 4–5].

![success vs T](../../archive/T2_student_v2/carry/success_vs_T.gif)
*Figure 4.3 — Closed-loop success vs T, reset vs carried state. [src:
archive/T2_student_v2/carry/README.md]*

## 4.5 Negative results on the way

These are reported because each one was a plausible, literature-backed idea.

* **S2, carrying the neuron state across decisions (CRPI-style), failed closed loop.** Carrying
  the ALIF adaptation silenced the vote output in 62–84 % of decisions, and silence decodes to
  "forward" into walls (13 / 5 / 0 % at T = 20 / 10 / 5). Carrying the membrane only looked
  better offline but produced a copy-the-previous-action policy (copycat / causal confusion):
  53 / 49 / 46 / 35 % at T = 20 / 10 / 5 / 1 [src: archive/T2_student_v2/README.md "Update:
  fixing the spiking student", table and item 3]. A carry student that drove its own DAgger
  rounds later rose from 46 to 61 %, still 17 pts below the reset student [src:
  archive/T2_student_v2/README.md "Update: S5"].
* **Knowledge distillation from the MLP's hidden features (λ = 1) did not help** and made the
  network fire more; **TET** (per-timestep loss) did not help either [src:
  archive/T2_student_v2/README.md item 5; archive/R3_snn_student_gap/README.md "Outcome of
  S1/S2"].
* **Our ego-motion-cancelled ("efference-copy") event stream and the LiDAR LGMD looming sectors
  did not help on real 32-ray scans** (+0.9 and −1.1 pts vs no motion input). Occlusion edges
  cannot be predicted at sub-ray accuracy with 11.25° spacing; masking them hides the moving
  obstacle, and the cancelled stream is fragile to sensor bias [src:
  archive/T2_student_v2/README.md "Update: S3"; docs/debug-log/2026-11-26_ego-cancel-toy-vs-real-lidar.md].
  The toy check had already shown the trade-off: the mover was hidden by edge masking in 36 of
  63 frames [src: archive/R3_snn_student_gap/README.md §4 "Toy check of S3"].

## 4.6 S5: DAgger driven by the spiking student itself

Three DAgger rounds collected with the spiking student driving (T = 5, MPC labels, fine-tune
per round) raised the reset student from 73.6 ± 9.5 % to 77.3 ± 2.4 % (round 2: 78.7 ± 1.3 %)
[src: archive/T2_student_v2/README.md "Update: S5"]:

* gain after round 3: +3.8 [−0.2, +7.8] pts, short of the pre-set +5 criterion
  [src: archive/T2_student_v2/s5_dagger/README.md "Pass criterion"];
* about half of it is reproduced by the same extra epochs without new data: S5 − control =
  +2.0 [−1.6, +5.6];
* the gap to MLP r9 shrank to −4.0 [−9.6, +1.6] (no longer significant), and the seed SD
  shrank from 9.5 to 2.4 pts [src: archive/R3_snn_student_gap/README.md "Outcome of S5 / S3"].

![S5 DAgger](../../archive/T2_student_v2/s5_dagger/fig_s5_dagger.png)
*Figure 4.4 — S5 rounds and the no-new-data control. [src: archive/T2_student_v2/s5_dagger/]*

## 4.7 S3: event-style motion input

T = 5, 3 training seeds per arm, the same 150 paired faulted seeds [src:
archive/T2_student_v2/README.md "Update: S3"]:

| motion input | success (3 seeds) | Δ vs no motion |
|---|---|---|
| none (S1) | 73.6 ± 9.5 % | — |
| dense ON/OFF Δ, analog | 76.7 ± 3.7 % | +3.1 [−0.9, +7.3] |
| **sigma-delta events (θ = 0.01)** | **78.2 ± 3.8 %** | **+4.7 [+0.2, +8.9]**; dynamic collisions −18 % |
| ego-motion-cancelled events | 74.4 ± 3.0 % | +0.9 |
| + 8 LGMD looming sectors | 72.4 ± 6.4 % | −1.1 |
| **sigma-delta + 2 SNN-driven DAgger rounds** | **80.9 ± 1.4 %** | vs MLP r9: **−0.4 [−5.8, +5.1]** |

*Table 4.2 — S3 arms [src: archive/T2_student_v2/README.md "Update: S3"].*

**How strong is the +4.7?** Three caveats must accompany it:

1. The CI [+0.2, +8.9] reflects episode noise over 450 paired episodes. Over the three training
   seeds the same contrast is +4.7 [−15.5, +24.8], and "over training seeds no CI excludes 0"
   [src: archive/T2_student_v2/s3_events/README.md, results item c;
   archive/T2_student_v2/README.md "Update: S3", caveats].
2. Arm c was selected among four arms on the same evaluation seeds, so the +4.7 is optimistic;
   the comparison c − b is +1.6 [−2.2, +5.3] and the archive labels the extension **exploratory**
   [src: archive/T2_student_v2/s3_events/README.md].
3. As in S5, part of the DAgger gain is extra epochs: vs the no-new-data control, +1.6
   [−1.8, +4.9] [src: archive/T2_student_v2/README.md "Update: S3"].

![S3 events](../../archive/T2_student_v2/s3_events/fig_s3_events.png)
*Figure 4.5 — S3 motion-input arms. [src: archive/T2_student_v2/s3_events/]*

## 4.8 SNN v2: the frozen navigator

The sigma-delta + 2 S5 rounds network was frozen as **SNN v2** (3 nets, byte copies with a
sha256 manifest) [src: archive/P2_snn_v2/README.md TL;DR item 1, §1].

| item | value |
|---|---|
| input | 37-d observation (32 LiDAR ranges/8 m, goal dx/dy, heading error, vx, yaw rate) at 25 Hz → 41 direct analog features + 64 sigma-delta event channels (ON/OFF × 32 rays, θ = 0.01 nearness = 8 cm, ≤ 3 events per ray and polarity) = 105 inputs, constant over the ticks |
| network | 105 → ALIF 512 → ALIF 512 → 4 non-spiking leaky integrators; β = 0.95, ALIF ρ = 0.98, β_a = 1.5, v_th = 1, subtractive reset; 317,952 weights |
| time | T = 5 ticks per decision; all state reset at every decision |
| output | logits = time-averaged readout membrane; action = argmax over {forward, left, right, brake} |
| activity (closed loop) | L1 6.1–6.6 % per neuron-tick, L2 2.6–3.3 %; 69–72 % of L1 and 84–87 % of L2 neurons silent in a decision; 12.2 input events per decision |
| success (150 paired faulted seeds) | **80.9 ± 1.4 %** (82.0 / 79.3 / 81.3); MLP r9 81.3 %, paired Δ −0.4 [−5.8, +5.1] |
| energy (Chapter 8) | **881 ± 30 nJ/decision** |

*Table 4.3 — SNN v2 spec card [src: archive/P2_snn_v2/README.md §1].*

**Success by fault family** (%, n per family in brackets) [src: archive/P2_snn_v2/README.md §1]:

| net | none (34) | dropout (34) | bias (35) | range loss (19) | compass drift (28) | all | dyn. coll./150 |
|---|---|---|---|---|---|---|---|
| SNN v2 mean | 87.3 | 81.4 | 77.1 | 77.2 | 79.8 | 80.9 | 25.7 |
| MLP r9 + motion | 85.3 | 76.5 | 80.0 | 68.4 | 92.9 | 81.3 | 21 |

**Statistical reading.** The paired difference to the MLP, −0.4 pts with 95 % CI [−5.8, +5.1],
is not significant. Its CI extends slightly beyond ±5 pts on both sides, so equivalence within
the ±5-pt margin used elsewhere in the thesis is **not** demonstrated by this interval; the
correct wording is "no detectable difference", not "equivalent". The CI is an episode-level
interval on 3 training seeds per arm. *(TODO: if a formal TOST on this pair is wanted, run
`scripts/powered_analysis.py`-style TOST on `eval_r3.csv`; not in the archive.)*

**Reproducibility.** Re-driving the 450 evaluation episodes with the new controller code
reproduced every row (450/450) [src: archive/P2_snn_v2/README.md §1, "Reproduction check"].

**Known weaknesses** [src: archive/P2_snn_v2/README.md §1 "Known weaknesses"]:

1. Dynamic collisions are almost the only failure mode (25.7 of 28.7 failures per 150 episodes;
   MLP 21). The sigma-delta events cut them by 18 % vs no motion input, short of the −25 %
   target.
2. Sensor bias: 77.1 % vs 80.0 % for the MLP; the motion input costs about 8.6 pts on this family
   relative to the no-motion S1 student.
3. Compass drift remains below the MLP (79.8 vs 92.9 %); range loss has n = 19 per net and spans
   68–90 % across seeds.
4. Three training seeds only; every per-seed cell has a ±6–7 pt binomial CI.

## 4.9 Summary of the gap story

| step | SNN success under faults | key change | source |
|---|---|---|---|
| old SNN (A\* teacher) | 40 % | — | archive/T2_student_v2/README.md |
| T2 SNN, same data as the 81 % MLP | 54 % | MPC teacher + fault-aware DAgger | archive/T2_student_v2/README.md |
| S1 | 73.6 ± 2.7 % (T = 20) … 73.6 ± 9.5 % (T = 5) | direct input + membrane readout | archive/T2_student_v2/README.md |
| S5 | 77.3 ± 2.4 % | SNN-driven DAgger | archive/T2_student_v2/s5_dagger/README.md |
| S3 | 78.2 ± 3.8 % | sigma-delta LiDAR events | archive/T2_student_v2/s3_events/README.md |
| **SNN v2** | **80.9 ± 1.4 %** | S3 + 2 S5 rounds | archive/P2_snn_v2/README.md |

*Table 4.4 — From 54 % to 80.9 %.*

Two conclusions carry into the rest of the thesis:

* **The spiking navigator's earlier deficit was a coding problem, not a capacity problem.** The
  largest single gain (+20 pts) came from making the input deterministic and reading the output
  from the membrane — changes that also simplify the FPGA datapath (Chapter 9).
* **The strong, fault-aware SNN v2 changes the plasticity question.** Under the trained fault
  families it leaves little to fix: on SNN v2, e-prop under sensor dropout is equivalent to
  frozen (Chapter 5, §5.3).

## 4.10 Open items

* `TODO`: side-by-side episode render (old SNN vs new MLP vs SNN v2), listed as a to-do in
  [src: archive/T2_student_v2/README.md, last line].
* `TODO`: formal TOST for SNN v2 vs MLP r9 (see §4.8).
