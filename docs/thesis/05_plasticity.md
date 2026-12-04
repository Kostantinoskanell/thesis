# Chapter 5 — Online plasticity: what it does and does not do (P1 → P2 → P3 → DR / ceilings → gate, held-out shifts, dose-response)

> Status: **draft (results prose)** for §5.1–§5.4 and §5.6. §5.5.1–§5.5.3 (P4 DR-frozen / ceilings,
> S4′ gate) filled 2026-11-28; **§5.5.4 (S4b held-out shifts) and §5.5.5 (E5/E6) added 2026-12-03**
> from the verified archives. Numbers copied from the cited archive files and rechecked against
> their tables; for P1–P3 the unit means and paired Δ were also recomputed from the episode CSVs
> (2026-11-27). P1–P3 ran on PC 1 (Windows); P4, S4′, S4b and E5/E6 on PC 2 (Linux, MuJoCo 3.17.0).
> Rows from the two machines are never paired (§5.5.1, Chapter 10 §10.3). **§5.6 (added 2026-12-04)**
> reports the W2 studies (audit AU, deadlock controls BL, headroom HR, integral threshold S5, body shifts
> E2b, world shifts E4, held-out family E7/E7b); the former §5.6/§5.7 are now §5.7/§5.8. §5.6.8 holds a
> **proposed** W2 reframing that the student has not yet accepted; the existing framing is kept.

## 5.1 The question, and how it changed

The original hypothesis H1 was that a spiking navigator released to reward-modulated STDP
(R-STDP) recovers from a mid-episode shift faster than the same network frozen. Read honestly,
the evidence collected before November 2026 did not support it:

* The M4 pilot (n = 30) showed R-STDP rising from 7 % to 30 % under sensor dropout, flagged at
  the time as a signal with overlapping CIs [src: ROADMAP.md row M4].
* The M5 replication (10 seeds × 30 episodes, Holm-corrected) found R-STDP 8.7 % vs frozen SNN
  11.0 % at dropout 0.30 (p = 0.14) and 19.3 % vs 21.3 % at dropout 0.20 (p = 0.70) [src:
  archive/M5_full_comparison/README.md §2, §5].
* The terrain result (M4c) did not replicate either: on sand R-STDP was 14.7 pts *below* the
  frozen MLP (p = 0.019) [src: README.md "Terrain shift — UPDATE"; docs/references/sota_decisions.md D18].
* Across six shift types R-STDP had zero significant wins (D20), and a second rule, e-prop, gave
  +7.3 pts at dropout 0.20 that was not significant after Holm correction (D19) [src:
  docs/references/sota_decisions.md D19, D20].
* The one adaptation-related positive signal was the neuron model: frozen ALIF vs frozen LIF
  +10.0 pts, p = 0.051 (10 seeds × 10 episodes), i.e. underpowered [src:
  archive/M4b_extras/README.md; archive/R1_thesis_review/README.md §1].

The R1 review then audited the methodology and found flaws that could change these
conclusions [src: archive/R1_thesis_review/README.md §3]: one trained network for every
comparison (the "10 seeds" varied only the environment); a paired design analysed with
unpaired tests (re-analysis: e-prop vs frozen at 0.20, Welch p = 0.077 → paired p = 0.024,
still not significant after Holm); no stated MDE (per-row MDE 4–16 pts); no per-episode logs,
so learning over the block could not be tested; and a "recovery time" metric confounded with
success level. It also pointed to a literature that predicts the null: every 2024–2026
online-adaptation success it found used a meta-learned rule, a vector learning signal or
in-context adaptation through neuron dynamics [src: archive/R1_thesis_review/README.md §0, §4].

The question was therefore restated in two steps:

* **R1 (H1):** a *meta-learned* rule recovers a significant fraction of the offline-retrain
  ceiling on a held-out shift family, beyond a domain-randomised frozen network [src:
  archive/R1_thesis_review/README.md §2].
* **R4 (H1′, adaptation map):** synaptic three-factor plasticity should fix task/credit changes
  (repeated trap, dropout); low-dimensional homeostatic adaptation should fix calibration
  changes (bias, mount rotation); neither should fix world-level changes. Reported as a
  mechanism × shift matrix of paired effects [src: archive/R4_experiment_design/README.md §2].

This chapter reports the three powered studies that followed: P1 on the old networks, P2 on
SNN v2, and P3 (R4 phase 1) on new, unanticipated shifts; then the controls that closed R4 phase 1
(§5.5) and the W2 audit, controls and the first test of H1 in its R1 form (§5.6).

### 5.1.1 Statistical protocol (applies to every table below)

[src: archive/P1_powered_retest/README.md "Design"; archive/R4_experiment_design/README.md §5]

* **Unit** = (trained network, evaluation seed); 30 consecutive episodes per unit with the
  plastic state persisting; identical environment seeds (`seed·100 + ep`) for every arm, so
  the design is paired.
* Paired t-test on unit means with **Holm** correction across the arms of one experiment,
  Wilcoxon as a check, bootstrap 95 % CIs over units.
* **TOST equivalence at ±5 pts** for nulls ("≡" below means TOST p < 0.05).
* **Learning test:** difference-in-differences (DiD) of late − early success (last 10 − first 10
  episodes), plastic minus frozen, plus a GEE logistic slope interaction.
* **MDE** at 80 % power reported per experiment.
* Learning rates and severities were chosen on screening seeds that are never evaluated.
  Anything chosen after seeing results is labelled **exploratory**.

## 5.2 P1: powered paired re-test on the old navigators

### 5.2.1 Design

Three independently trained old ALIF navigators × 40 seeds = **120 units**, 30 episodes each,
10,800 episodes for the core arms. Fault: sensor dropout of 20 % of the LiDAR (beams 8–13, the
same in every episode) from **t = 0.5 s** of each episode. Arms: Frozen; R-STDP (η 0.05, TD
third factor, input + readout plastic, anchor 0.005); e-prop (η 0.005, same TD third factor,
input + readout, anchor 0.005) [src: archive/P1_powered_retest/README.md "Design"].

*Erratum carried into the thesis:* earlier versions of the P1 README stated the dropout began
at 8 s; `sensor_dropout_start=8` is the first beam index, and the onset is 0.5 s [src:
archive/P1_powered_retest/README.md "Design", erratum 2026-11-26].

### 5.2.2 Core result

| arm | success (unit mean) [95 % CI] | Δ vs Frozen [95 % CI] | Holm p | TOST ±5 |
|---|---|---|---|---|
| Frozen SNN | 17.5 % [16.1, 19.0] | — | — | — |
| R-STDP SNN | 18.0 % [16.8, 19.4] | +0.5 [−1.0, +1.9] | 0.51 | **equivalent** (p < 1e-4) |
| **e-prop SNN** | **27.6 %** [26.2, 29.1] | **+10.1 [+8.4, +11.9]** | < 1e-10 | — |

*Table 5.1 — P1 core, 120 paired units, MDE 2.8 pts [src: archive/P1_powered_retest/README.md
"Result"; analysis_sensor_0.2_P1core.md].*

* The e-prop gain holds on all three networks (+7.9, +13.2, +9.2 pts).
* Learning over the block is not established: DiD vs frozen +2.7 [−0.4, +6.0] (p = 0.09) for
  R-STDP and +3.5 [−0.7, +7.8] (p = 0.11) for e-prop; the GEE slope interactions are borderline
  (p = 0.04 and 0.05).
* The gain is present from the first adaptation episode (≈ 25 % vs 19 % at episode 0).
* Failure composition: e-prop mainly reduces timeouts (19.4 % → 12.0 %) and dynamic collisions
  (40.6 % → 36.0 %).
* Not an implementation artefact: on 400 dataset observations the numpy e-prop forward pass gave
  100 % the same actions and identical layer rates as the frozen PyTorch network.

[src: archive/P1_powered_retest/README.md "Result", "Interpretation" items 3–4]

![P1 learning curves](../../archive/P1_powered_retest/learning_curves_sensor_0.2_P1core.gif)
*Figure 5.1 — P1 success over the adaptation block. [src: archive/P1_powered_retest/]*

### 5.2.3 Mechanism controls (same 120 units)

| arm | what it removes | success | Δ vs Frozen [95 % CI] |
|---|---|---|---|
| e-prop (full) | nothing | 27.6 % | +10.1 [+8.3, +11.8] |
| **e-prop, shuffled TD** | the timing of the TD error (same magnitudes) | **17.7 %** | **+0.2 [−1.2, +1.5]**, ≡ (p < 1e-4) |
| **e-prop, per-episode reset** | memory across episodes | **24.0 %** | **+6.4 [+5.2, +7.7]** |

*Table 5.2 — P1 mechanism controls [src: archive/P1_powered_retest/README.md "Mechanism
controls"; analysis_sensor_0.2_mech.md].* (The bootstrap CI of the full e-prop arm differs in
the last digit between the core and mechanism analyses, [+8.4, +11.9] vs [+8.3, +11.8],
because the bootstrap was re-drawn; the point estimate +10.1 is identical. See README of this
folder, "Known archive discrepancies".)

What this establishes [src: same]:

1. **Not update noise.** Same-sized updates with scrambled credit give frozen performance,
   timeouts included (18.4 % vs 19.4 %). The gain needs correctly timed credit assignment.
2. **About two thirds is within-episode adaptation.** With all learning wiped at every episode
   end, +6.4 of the +10.1 pts remain. The remaining third accumulates across episodes but
   saturates quickly; the block-level DiD is still not significant (+3.5 [−0.8, +7.6]).
3. **Fault-specific.** Without a fault (60 units, 3,600 episodes): Frozen 49.6 %, e-prop
   51.6 %, Δ +2.0 [−0.9, +5.0], TOST-**equivalent** (p = 0.028). On the same 60 units the
   fault-minus-no-fault difference is **+7.6 [+4.0, +11.2]**. Without a fault e-prop adds
   between-unit variance (SD 14.1 vs 8.6 pts) and is slightly worse on network 0 (42.2 % vs
   46.3 %).
4. **Fault-type-specific.** Under sensor bias 3.0 (60 units, MDE 3.7 pts): R-STDP −0.2
   [−2.2, +1.9] (Holm p 0.88, ≡); e-prop **−2.8 [−5.1, −0.6]** (Holm p 0.053, ≡ with TOST
   p = 0.034). Under bias, episodes end in static collisions (48.5 %), not timeouts (3.6 %): a
   TD-driven weight update can help a policy act when part of the scan goes blank, but cannot
   recalibrate a distance offset within an episode.

### 5.2.4 The domain-randomisation control (M11)

The R1 review made a domain-randomised frozen network the control every plasticity claim must
beat [src: archive/M11_dr_alif/README.md "Why"]. M11 nets were trained on the other three fault
families with dropout held out. On the same 120 P1 units: DR SNN 19.5 % vs Frozen 17.5 %,
Δ +2.0 [−0.1, +4.1] (p = 0.064), TOST-equivalent; per net −8.7, +11.5 and +3.2 pts, i.e.
inconsistent [src: archive/M11_dr_alif/README.md "Closed-loop result"]. On these units, e-prop's
+10.1 pts is therefore about 5× what held-out-family randomisation buys. Note that this is
*held-out* DR; it is not the same control as the in-family DR-frozen arm planned for P3
(§5.5).

**P1 verdict.** On a weak network (17.5 % under dropout, ≈ 50 % without a fault), online e-prop
with a TD third factor gives a large, replicated, credit-dependent, mostly within-episode and
fault-specific gain. R-STDP is an equivalence-tested null. *(W2: the gain is not a deadlock-escape
effect — non-learning deadlock breakers on the identical PC-2 units reach only 8–14 % of it; e-prop −
escape reflex +8.8 [+7.1, +10.4], §5.6.2.)*

## 5.3 P2: the same question on SNN v2

P1's networks are not the ones the thesis proposes. The pilot repeated P1's fault and protocol on
**SNN v2** (Chapter 4): 3 nets × 10 seeds (7000–7009, the first 10 P1 seeds) × 30 episodes,
2,700 episodes, MDE 4.8 pts; **a pilot, not a pre-registered experiment** [src:
archive/P2_snn_v2/README.md §6].

Before the pilot, e-prop was re-derived for SNN v2's direct input, ALIF hidden layers and
non-spiking leaky readout, and checked against autograd: exact for the readout and the last
ALIF layer (cosine 1.000000), cosine median 0.959 for the input layer (the genuine e-prop
approximation). At learning rate 0, every ported controller is bit-identical to the evaluator
on 2,614 real observations and 9 closed-loop episodes [src: archive/P2_snn_v2/README.md §3.1, §4].

| arm | success (unit mean) [95 % CI] | Δ vs Frozen [95 % CI] | Holm p | TOST ±5 | DiD vs Frozen |
|---|---|---|---|---|---|
| Frozen SNN v2 | **73.7 %** [70.7, 76.7] | — | — | — | (Frozen gain −6.0) |
| e-prop, η 0.005 (P1's η, pre-specified) | 73.2 % [70.1, 76.3] | **−0.4 [−1.8, +0.9]** | 0.51 | **equivalent** (p < 1e-4) | +0.7 [−4.3, +5.7] |
| e-prop, η matched to P1's update size | 59.2 % [55.9, 62.3] | **−14.4 [−19.0, −10.1]** | < 1e-4 | — | **−11.3 [−18.3, −4.3]** |

*Table 5.3 — P2 pilot, sensor dropout 0.20, 30 units [src: archive/P2_snn_v2/README.md §6].*

Reading [src: same]:

1. **The P1 gain does not carry over.** At P1's η, e-prop is equivalent to frozen although it
   changes the trajectory in 69 % of episodes. The correct e-prop signal reaches the input layer
   through two pseudo-derivatives, both small when 70–85 % of neurons are far from threshold:
   SNN v2 input-layer updates are 3,700× smaller than P1's at the same η [src:
   archive/P2_snn_v2/README.md §4 "Learning-rate calibration"].
2. **Forcing P1-sized updates is harmful and gets worse over the block** (64 % → 47 % from
   the first to the last 10 episodes; static collisions 8 → 19 %).
3. **Why the headroom vanished.** Frozen SNN v2 already reaches 73.7 % under this fault
   (old nets: 17.5 %); its residual failures are mostly moving-obstacle collisions, which P1's
   dropout-specific gain (fewer timeouts) cannot address — SNN v2 has no timeouts. This is the
   R4 premise: plasticity must be tested on shifts the training did not anticipate.

![P2 pilot](../../archive/P2_snn_v2/p2_pilot_sensor_0.2_pilot.gif)
*Figure 5.2 — P2 pilot: success over the block and relative weight change. [src:
archive/P2_snn_v2/README.md]*

## 5.4 P3 (R4 phase 1): unanticipated shifts on SNN v2

### 5.4.1 Design

[src: archive/P3_adaptation/README.md §1]

* Arms: Frozen, e-prop, R-STDP, **ThreshAdapt** (per-neuron homeostatic threshold adaptation
  of both ALIF hidden layers, the M14 rule: each neuron's threshold is pushed so that its slow
  firing rate returns to its clean-data rate; weights are never written) [src:
  archive/M14_new_arms/README.md §A].
* **E1, repeated trap map:** 20 trap layouts (6 cul-de-sacs, 5 end-gap detours, 5 sliding
  doors, 2 zigzags, 2 V funnels) × 3 nets = 60 units; the same trap every episode, start jitter
  and door phase vary. Frozen SNN v2 screened at 12–46 % per layout; the MPC teacher solves
  98.3 % of 400 episodes, so every trap is solvable [src: archive/R4_shifts/README.md TL;DR
  item 3].
* **E2/E3:** `steer_bias` 0.7 rad/s, `cmd_latency` 25 steps (1 s), `lidar_yaw` 30°, onset 3 s;
  3 nets × 40 seeds = 120 units per shift, random maps. Severities chosen on screening seeds so
  frozen SNN v2 sits at 20–60 % [src: archive/R4_shifts/README.md TL;DR item 2].
* No-shift pair (Frozen vs ThreshAdapt), 60 units.
* Total **75,600 episodes**, including 10,800 for calibration.
* **Pre-registered criteria** (R4 §5, unchanged): E1 — an arm *learns* iff DiD vs Frozen > 0
  with Holm p < 0.05 **and** GEE slope interaction > 0. E2/E3 — an arm *adapts* iff Δ vs Frozen
  > 0 (Holm p < 0.05) **and** Δ vs DR-frozen ≥ 0 (the second half was missing at P3 time and was added by P4, §5.5).

### 5.4.2 Learning-rate calibration (pre-registration step)

The selection rule was written into `eta_choice.json` before any screening episode, and its
sha256 was taken before the main runs and still matched at the end [src:
archive/P3_adaptation/README.md §2]. Screening used 12 trap layouts not in E1 and no-shift seeds
50000–50003. Stage A dropped any η whose no-shift success fell more than 10 pts below Frozen and
picked the highest trap-task success among the rest.

* e-prop: input η 0.077, readout η 0.0027 (the P1-matched η cost −17.5 pts with no shift and was
  excluded).
* R-STDP: η 0.005 (P1's 0.05 cost −43.9 pts with no shift).
* ThreshAdapt: η 2⁻¹⁰ (the M14 default 2⁻⁸ cost −10.3 pts). **This value is at the edge of the
  grid**, and per protocol the grid was not extended after seeing the results.
* Even on screening, no synaptic η beat Frozen on the trap task.

### 5.4.3 E1 — repeated trap map

60 units × 4 arms × 30 episodes = 7,200 episodes; MDE 7.7 pts.

| arm | success [95 % CI] | Δ vs Frozen [95 % CI] | Holm p | DiD vs Frozen [95 % CI] | DiD Holm p | GEE slope interaction | verdict |
|---|---|---|---|---|---|---|---|
| Frozen | 28.3 % [23.7, 33.1] | — | — | — | — | — | — |
| e-prop | 30.4 % [25.2, 35.8] | +2.1 [+0.2, +4.1] | 0.095 | −0.5 [−5.2, +4.0] | 1.00 | −0.00, p 1.00 | does not learn |
| R-STDP | 32.2 % [27.0, 37.6] | +3.8 [−0.1, +7.4] | 0.095 | +0.3 [−5.7, +6.5] | 1.00 | +0.00, p 0.99 | does not learn |
| **ThreshAdapt** | **48.2 %** [39.7, 56.8] | **+19.9 [+12.4, +27.6]** | **< 1e-4** | +7.5 [−0.0, +15.3] | 0.16 | +0.46 [+0.04, +0.87], p 0.03 | **does not meet "learns"**; large Δ |

*Table 5.4 — E1 [src: archive/P3_adaptation/README.md §3; criteria_e1.md].*

* ThreshAdapt − Frozen per net: +23.3, +22.8, +13.5.
* Failure composition, Frozen → ThreshAdapt: timeouts 26.5 % → **4.2 %**; static collisions
  29.9 % → 31.9 %; dynamic 13.3 % → 14.2 %. ThreshAdapt breaks the oscillation at walls and
  end gaps that otherwise runs to the 60 s timeout.
* By layout: large gains on U cul-de-sacs (e.g. layout 114 +72), end gaps 121/120/17
  (+48/+46/+35) and V 134 (+38); about zero or negative on all 5 sliding doors (−7 … +6), the
  zigzags, end gaps 75/79 and V 132 — exactly the traps whose failure is a dynamic collision or a
  static collision in a narrow passage.

[src: archive/P3_adaptation/README.md §3]

*(W2: the frozen E1 timeouts are mostly standstill deadlocks, the sliding-door layouts are inert for
every arm including the ceiling, and a non-learning escape reflex reaches ≈ 60 % of the ThreshAdapt gain;
§5.6.1–§5.6.2.)*

![E1 replay](../../archive/P3_adaptation/gif_e1_ep1_vs_ep30_31003_net2.gif)
*Figure 5.3 — E1 layout 114, net 2: Frozen (0/30) vs ThreshAdapt (29/30), episode 1 vs 30.
**One of the best units, not a typical one.** [src: archive/P3_adaptation/README.md, figure
caption]*

### 5.4.4 E2/E3 — body and sensor shifts

120 units × 4 arms × 30 episodes per shift; MDE 2.3–2.5 pts.

| shift | Frozen | e-prop Δ [95 % CI] | R-STDP Δ | ThreshAdapt Δ | DiD (any arm) |
|---|---|---|---|---|---|
| E2a steer_bias 0.7 rad/s | 47.0 % | −0.1 [−1.2, +1.0], ≡ | **−4.3 [−5.9, −2.9]**, Holm p < 1e-4 | **−25.8 [−27.5, −24.2]**, Holm p < 1e-4 | all n.s. (−3.6 … +0.7) |
| E2c cmd_latency 1 s | 49.4 % | +0.6 [−0.6, +1.8], ≡ | +0.2 [−1.4, +1.8], ≡ | **+3.5 [+1.9, +5.2]**, Holm p 1e-4 (TOST p 0.04: < 5 pts) | all n.s. (−1.4 … −0.5) |
| E3a lidar_yaw 30° | 53.6 % | +1.0 [−0.1, +2.1], ≡ | +1.5 [−0.0, +3.0], ≡ | +0.4 [−1.1, +1.9], ≡ | all n.s. |

*Table 5.5 — E2/E3 [src: archive/P3_adaptation/README.md §4].*

* **cmd_latency, ThreshAdapt:** positive on all 3 nets (+5.1, +3.2, +2.3). It meets the first
  half of the "adapts" criterion; the DR half and the % of ceiling are pending.
* **steer_bias, ThreshAdapt:** static collisions 26 % → 50 %, present from the first episode,
  consistent across nets (−22, −32, −24). A suggested mechanism (the permanent rotation raises
  event-driven layer-1 activity, the rule raises thresholds, the net becomes less responsive to
  near obstacles) is a **hypothesis not tested here**.
* **No cross-episode learning** in any arm × shift (all DiD CIs include 0).

[src: archive/P3_adaptation/README.md §4]

![P3 learning curves](../../archive/P3_adaptation/learning_curves_p3.gif)
*Figure 5.4 — P3 learning curves, all experiments. [src: archive/P3_adaptation/README.md]*

### 5.4.5 Mechanism controls and the no-shift pair

The cmd_latency per-episode reset and the no-shift pair were **pre-registered**; the
neuron-shuffle control everywhere and both controls on E1 are **exploratory** (chosen after the
main results, `followup.json`) [src: archive/P3_adaptation/README.md §5, §7].

| | E1 Δ vs Frozen | E1 timeouts | cmd_latency Δ vs Frozen |
|---|---|---|---|
| ThreshAdapt (full) | +19.9 [+12.2, +27.8] | 4.2 % | +3.5 [+1.9, +5.2] |
| ThreshAdapt, per-episode reset | +7.0 [+2.2, +12.2] (full − reset **+12.9 [+6.4, +19.9]**, p 4e-4) | 4.9 % (static coll. 44.7 %) | +4.2 [+2.9, +5.7] (full − reset −0.7 [−2.2, +0.8]) |
| ThreshAdapt, neuron-shuffled shifts | +2.9 [−0.1, +6.0] (full − shuffle **+17.0 [+9.6, +24.6]**) | 22.9 % | +0.9 [−0.4, +2.2], ≡ (full − shuffle +2.6 [+1.1, +4.2], p 0.001) |

*Table 5.6 — Mechanism controls [src: archive/P3_adaptation/README.md §5]. The E1 CI of the full
arm here, [+12.2, +27.8], differs in the last digit from Table 5.4's [+12.4, +27.6] (different
bootstrap draw order); the primary E1 numbers are those of `criteria_e1.md` [src: same §7].*

**No-shift pair** (60 units): Frozen 80.4 %, ThreshAdapt 81.9 %, Δ +1.5 [−0.2, +3.1],
**equivalent** (TOST p 1e-4). On the same 60 units the cmd_latency gain is +4.5, so shift minus
no shift = **+3.0 [+0.3, +5.7]**, p 0.036 [src: archive/P3_adaptation/README.md §5].

What this establishes [src: same]:

1. **Not perturbation.** Shifts of the same size on the wrong neurons give (almost) nothing, and
   the E1 timeouts stay at 23 %. The gain needs the neuron-specific homeostatic mapping — the
   threshold analogue of P1's TD-shuffle control.
2. **E1 is a memory effect, but a fast one** (exploratory). Episode 0 is identical for the full
   and the reset arm (equal steps in 60/60 units), so the full arm's extra +12.9 pts comes from
   thresholds carried over from earlier episodes on the same map. The carried state reaches
   ~90 % of its plateau within the first episode (mean |Δθ| of layer 1: 0.026 after episode 0,
   0.030 by episode 4). The pre-registered last-10 vs first-10 DiD is therefore a correct null
   for *slow learning* but not a null for *adaptation*.
3. **The cmd_latency gain is within-episode, neuron-specific, shift-specific and small**
   (< 5 pts by TOST).

### 5.4.6 Mechanism × shift matrix (vs Frozen; DR-frozen and ceilings from §5.5)

| mechanism ↓ / shift → | E1 repeated trap | E2a steer bias | E2c cmd latency | E3a mount yaw | P2 pilot: dropout 0.20 |
|---|---|---|---|---|---|
| e-prop (synaptic, TD) | +2.1 n.s.; no learning | −0.1 ≡ | +0.6 ≡ | +1.0 ≡ | −0.4 ≡ (P1 η) / −14.4 (matched η) |
| R-STDP (synaptic, TD) | +3.8 n.s.; no learning | **−4.3** | +0.2 ≡ | +1.5 ≡ | — |
| ThreshAdapt (homeostatic) | **+19.9**; "learns" criterion not met | **−25.8** | **+3.5** | +0.4 ≡ | — |
| DR-frozen (PC 2, §5.5) | +8.3 | +0.4 ≡ | +1.4 ≡ | −0.6 ≡ | — |
| offline-retrain ceiling (PC 2) | +50.4 | +23.5 | +7.2 | +13.6 | — |

*Table 5.7 — Rows 1–3 from P3 on PC 1 [src: archive/P3_adaptation/README.md §6]; rows 4–5 from P4 on
PC 2 [src: archive/P4_dr_ceiling/README.md §4.2]. The PC-2 re-run of ThreshAdapt gives +18.6 / −25.1 /
+3.6 / −0.4 for the same four cells (§5.5.1); the PC-1 and PC-2 rows are not paired with each other.*

**Against H1′.** H1′ predicted that synaptic plasticity would fix the trap and homeostasis would
fix the calibration shifts. The data show the opposite on both counts: on SNN v2, at learning
rates that do not damage the net, TD-driven synaptic plasticity neither learns the trap nor
compensates any shift (e-prop ≡ frozen in 4/4 settings; R-STDP mildly harmful under steer bias),
while threshold adaptation is the only mechanism with effects, and its sign depends on the shift
[src: archive/P3_adaptation/README.md §6]. **H1′ is not supported as stated.** Any positive claim
about threshold adaptation must be shift-specific and must be reported together with the
steer-bias harm. *(W2: H1′'s third clause — no plasticity fixes a world-level change — was tested in E4
and is supported; the body shifts were run with every arm in E2b and nothing helped; §5.6.5–§5.6.6.)*

### 5.4.7 Caveats

[src: archive/P3_adaptation/README.md §7; archive/R4_shifts/README.md §5]

* *(Resolved in §5.5.)* At the time of P3 the DR-frozen and ceiling arms were missing, so no E2/E3
  result could be called "adapts" in the R4 sense. P4 added both.
* **E1 walls are out of distribution.** Walls are chains of discs, a geometry absent from
  training (isolated discs). Part of the ThreshAdapt E1 gain may be "adapt to unfamiliar input
  statistics" rather than "learn the trap". The per-layout pattern (U and end gaps yes, doors
  no) and the stall → progress failure shift fit that reading. *(Partly answered in §5.5.2: the E1
  deficit is mostly a training-distribution gap, and ThreshAdapt breaks stalls rather than learning
  the trap.)*
* The ThreshAdapt η is at the edge of its grid.
* E1 has MDE 7.7 pts; a slow-learning DiD of a few points could be missed. ThreshAdapt's
  DiD (+7.5, Holm p 0.16) is borderline.
* E2/E3 frozen success on evaluation seeds (47–54 %) is above the screen (43–47 %) — regression
  to the mean; the paired design is unaffected.

## 5.5 Closing R4 phase 1: DR-frozen and offline-retrain ceilings

> Weekend Track B (27 Nov 2026, PC 2), verified by the lead: DR-distribution hash recorded before
> any training data; every contrast below recomputed from the raw CSVs
> [src: archive/P4_dr_ceiling/README.md; archive/P4_dr_ceiling/analysis/criteria_p4.md].

### 5.5.1 Controls

* **DR-frozen SNN v2** (3 training seeds): the SNN v2 recipe with a hash-locked randomised
  distribution — clean 15 %, original fault mix 15 %, steer_bias 20 % (|b| ≤ 0.84 rad/s, random
  sign), cmd_latency 20 % (0–30 steps), lidar_yaw 20 % (|θ| ≤ 36°), training trap layouts 10 %
  (154 new layouts disjoint from E1 and screening under all 8 symmetries), onsets 0–10 s. Labels
  from a new shift-aware MPC teacher (the nominal teacher solves only 65 % of steer_bias/latency
  episodes; the shift-aware one 95–100 %). On the 150-seed fault protocol DR costs −4.7 [−8.4, −0.9]
  vs SNN v2 (81.8 % on PC 2); with no shift it is TOST-equivalent (−1.7).
* **Offline-retrain ceilings:** SNN v2 warm-started plus two SNN-driven DAgger rounds on the fixed
  evaluation shift; for traps, on the disjoint training layouts.
* **References re-run on PC 2** (PC-1 rows are not bit-reproducible). They replicate P3
  distributionally: all 10 arm × experiment cells within ±2.2 pts; ThreshAdapt − Frozen +18.6 /
  −25.1 / +3.6 / −0.4 vs P3's +19.9 / −25.8 / +3.5 / +0.4.

### 5.5.2 Results (PC 2, identical P3 units; E1 and no-shift 60 units, others 120)

| shift | Frozen | DR-frozen | ceiling | ThreshAdapt | ThreshAdapt − DR [95 % CI] | ThreshAdapt % of ceiling | "adapts"? |
|---|---|---|---|---|---|---|---|
| E1 trap | 27.4 % | 35.8 % | 77.8 % | 46.0 % | +10.2 [−0.4, +21.3], p 0.075 | 37 % [22, 53] | n/a ("learns" DiD +6.0 [−2.3, +14.0], not met) |
| E2a steer_bias | 46.4 % | 46.8 % | 69.9 % | 21.3 % | −25.5 [−27.9, −23.1] | −107 % | **no** (harmful) |
| E2c cmd_latency | 49.7 % | 51.2 % | 56.9 % | 53.3 % | **+2.2 [+0.7, +3.7]**, p 0.006 | **50 % [33, 66]** | **yes** |
| E3a lidar_yaw | 53.9 % | 53.4 % | 67.6 % | 53.5 % | +0.1 [−1.3, +1.6] | −3 % [−14, 6] | **no** (≡ Frozen) |
| no shift | 81.7 % | 80.0 % | — | 81.4 % | +1.4 (≡) | — | — |

*Table 5.8 — P4 on PC 2 [src: archive/P4_dr_ceiling/README.md §4.1–§4.3]. MDE (80 % power, vs Frozen):
E1 14.2 pts, E2/E3 2.5–3.1, no shift 2.6.*

DR-frozen − Frozen: E1 +8.3 [+0.7, +16.3] (Holm p 0.039), steer_bias +0.4, latency +1.4, yaw −0.6
(all three TOST-equivalent). Per net (nets 0 / 1 / 2; *recomputed* from the episode CSVs on
2026-12-03, not tabulated in the archive), DR-frozen − Frozen is +11.3 / +4.5 / +9.2 on E1 but mixed
in sign under steer_bias (−1.4 / +7.3 / −4.8), latency (+3.1 / +2.2 / −1.1) and yaw (−1.4 / −1.8 /
+1.5); the ThreshAdapt − DR contrasts are positive on 3/3 nets for latency (+0.5 / +2.1 / +3.9) and
E1 (+9.5 / +19.3 / +1.8) [src: archive/P4_dr_ceiling/README.md §4.2]. *Exploratory (planned
before the runs):* ThreshAdapt on top of DR adds +5.3 [−0.5, +11.2] on E1 and +1.8 [+0.5, +3.2] on
cmd_latency.

**Reading.**
* Under the pre-registered R4 criterion, threshold adaptation **adapts under command latency only**,
  recovering half of what offline retraining achieves. It is harmful under steer_bias (§5.5.3 gives
  the mechanism and a gate) and null under LiDAR yaw. *(W2 caveat: 10 % random actions reproduce this
  latency gain — noise − Frozen +3.1, ThreshAdapt − noise +0.5 [−1.0, +2.1], TOST-equivalent but with a
  ±5 bound wider than the whole effect — so the verdict needs a noise control before it is called
  adaptation; §5.6.2.)*
* **The DR control is weak** under E2/E3 (within ±1.4 pts of Frozen while the ceilings gain 7–24),
  so "≥ DR-frozen" is an easy bar. Likely causes, untested: dilution (each shift class ≈ 7 % of a DR
  net's training episodes) and a navigator that resets its state every decision, so it cannot
  identify a shift that only shows over time.
* **E1 is mostly a training-distribution gap:** a net trained on disjoint trap layouts reaches
  77.8 % (+50.4; MPC teacher 98.3 %). DR exposure to walls (50–57 trap episodes per net) gives
  +8.3, not ThreshAdapt's +18.6; ThreshAdapt − DR = +10.2 [−0.4, +21.3] (p 0.075, 3/3 nets
  positive) is suggestive, not significant (E1 MDE 14.2 pts with the ceiling in the Holm family).
  The two partly help on *different* traps: DR gains most on the end gaps where ThreshAdapt does
  nothing (layouts 79: +72 vs +4; 75: +34 vs −1) and is *worse* than Frozen on most U cul-de-sacs
  where ThreshAdapt gains most (115: −15 vs +45; 11: −6 vs +42); on end gaps 121 and 17 both help
  [src: archive/P4_dr_ceiling/analysis/criteria_p4.md "E1 per layout"]. ThreshAdapt turns timeouts
  into successes (27 → 5 %). Accurate wording: *homeostatic thresholds break stalls in unfamiliar
  wall geometry*; they do not learn the trap (DiD criterion still not met). *(W2 refinement: ≈ 60 % of
  the gain is reproduced by a non-learning escape reflex, but ThreshAdapt adds +14.3 on top of it —
  "part deadlock escape, part within-unit adaptation"; §5.6.2.)*
* **A pre-stated prediction failed.** Before any P4 result, D25 predicted that DR-frozen would
  absorb *most* of the cmd_latency ThreshAdapt gain and less of the trap gain [src:
  docs/references/sota_decisions.md D25]. Observed: DR-frozen reaches +1.4 of ThreshAdapt's +3.6
  under latency (≈ 39 %, *derived*) and +8.3 of +18.6 on E1 (≈ 45 %, *derived*), so DR absorbed
  neither gain and, if anything, a larger share of the trap gain. The headroom regression that D25
  also proposed (per-unit Δ vs per-unit frozen success, P1 + P2 + P3 pooled) was run in W2 (HR,
  §5.6.3): it is flat once regression to the mean is removed, so the nulls are not explained by
  headroom.

### 5.5.3 Making threshold adaptation safe (S4′)

**Mechanism of the steer_bias harm.** P3 had guessed that rotation raises event activity and so
raises all thresholds. Diagnosis on screening units refutes the global form: the layer-0 firing rate
is unchanged (0.0600 under steer_bias vs 0.0597 with no shift) and the mean signed threshold offset
stays near 0, but the mean |Δθ| doubles (0.031 vs 0.017). The drift is neuron-specific: Δθ_j
correlates with the neuron's input weight from the heading-error-OFF channel (r = +0.55, ≤ 0.2 in
the other conditions). Homeostasis therefore desensitises exactly the neurons that carry the
persistent right-turn correction the bias demands. On identical inputs the adapted network goes
forward where the unadapted one would turn right in 15.1 % of decisions (1.2 % with no shift), and
static collisions rise from 35 % to 60 % [src: archive/S4_homeostatic_gate/diagnosis/diagnosis.md].
The same diagnosis rejected the looming gate proposed beforehand (D24): steer_bias collisions are
slow (0.13 m/s closing speed in the last second) and looming is rarer under steer_bias than on traps.

**Gate.** A third factor from the controller's own efference copy: s = EMA₂⁻⁶ of the steering
command (+1 left, −1 right, 0 otherwise), reset each episode; closure c = clip((|s| − 0.2)/0.2, 0, 1);
the M14 update is scaled by 1 − c and, while closed, the offset leaks back, Δθ ← Δθ(1 − 2⁻⁵c). It
costs one register and one compare per decision (three-factor form, Frémaux & Gerstner 2016;
behavioural-state gating of homeostasis, Bottorff et al. 2024) [src: docs/references/sota_decisions.md D30].
lo/hi were chosen on screening units by a pre-registered rule; the evaluation protocol was hashed
before any episode [src: archive/S4_homeostatic_gate/preregistration.json, sha 2e0b8972…].

**Result** (PC 2; Frozen and ungated rows are Track B's PC-2 re-runs on the identical episodes;
paired Δ in points, bootstrap 95 % CI) [src: archive/S4_homeostatic_gate/results_gate.md]:

| shift | units | Frozen | ThreshAdapt | gated | Δ TA − Frozen | **Δ gated − Frozen** | test |
|---|---|---|---|---|---|---|---|
| E1 traps | 60 | 27.4 % | 46.0 % | 47.3 % | +18.6 [+10.9, +26.7] | **+19.8 [+13.1, +27.0]** | Holm p 1e-6 |
| cmd_latency | 120 | 49.7 % | 53.3 % | 51.2 % | +3.6 [+2.1, +5.1] | **+1.4 [+0.1, +2.7]** | Holm p 0.02 |
| steer_bias | 120 | 46.4 % | 21.3 % | 47.2 % | −25.1 [−26.9, −23.3] | **+0.9 [−0.3, +2.0]** | TOST ±5 p 1e-10 |
| lidar_yaw (secondary) | 120 | 53.9 % | 53.5 % | 55.0 % | −0.4 | +1.1 [−0.2, +2.4] | TOST p 1e-8 |
| no shift | 60 | 81.7 % | 81.4 % | 81.8 % | −0.3 | +0.1 [−1.2, +1.4] | TOST p 2e-10 |

*Table 5.9 — S4′ gate, pre-registered evaluation [src: archive/S4_homeostatic_gate/results_gate.md].*

All four pre-registered criteria are met. Per net, gated − Frozen has the same sign on all three nets
for E1 (+22.2 / +27.3 / +10.0), latency (+1.3 / +2.4 / +0.5), steer_bias and yaw, but not with no
shift (+2.0 / −0.3 / −1.3, where the criterion is equivalence) [src: results_gate.md "Per net"]. The PC-2 reference
rows also replicate P3 on new hardware (+18.6 vs +19.9, +3.6 vs +3.5, −25.1 vs −25.8).

**What this does and does not show.** (1) Under steer_bias the gate is closed 70 % of the time: it
prevents harm by switching adaptation *off*, not by adapting correctly. (2) Under latency it is
closed 28 % of the time, so only 40 % of the latency gain survives (gated − ungated −2.2 [−3.4, −0.9]).
(3) The gate signal was chosen after the steer_bias mechanism was known; the test is pre-registered
but the design is post-hoc-motivated, and it may be tailored to this one harmful shift. §5.5.4 tests
it on held-out shifts, and §5.5.5 shows that criterion C2 (the latency gain) did **not** replicate on
fresh units.

**Adaptive sigma-delta encoder.** A TAE-style threshold (multiplicative rise per event, passive
decay to the trained θ₀) is equivalent to the fixed encoder on lidar_yaw (+1.3 [−0.0, +2.7]) and
sensor bias (−0.4 [−2.2, +1.3]), inconclusive on the trained faults (−2.2 [−5.8, +1.3], TOST p
0.068), +4.5 [+3.0, +6.0] on range noise (secondary), and emits 28–40 % fewer input events per
decision — an energy, not an accuracy, result, as pre-stated (D27)
[src: archive/S4_homeostatic_gate/results_asd.md].

### 5.5.4 Does the gate generalise? Held-out shifts (S4b)

> PC 2, 28 Nov 2026; pre-registration sha `edbac133…` frozen before any S4b episode; gate parameters
> locked from S4′ (`gate_choice.json`), no retuning; every Δ, Holm and TOST p recomputed from the raw
> CSVs by the lead [src: archive/S4b_gate_heldout/README.md; results.md].

**Design.** Five shifts never used in S4′ or P3, 60 units each (3 nets × seeds 9200–9219 × 30
episodes, thresholds and gate carried), three arms (Frozen, ThreshAdapt, gated) = 27,000 episodes.
Primary: actuator_asym (left legs × 0.6), torque_loss (× 0.57), payload (+9 kg); secondary: terrain
(μ 0.2) and lidar_stale (1.2 s). Pre-registered rule: "generalises" = gated − Frozen non-harmful
(TOST ±5, Holm over the 3 primary shifts) on every primary shift, and gain kept (R ≥ 0.5) wherever
ThreshAdapt helps.

| shift | Frozen | ThreshAdapt | gated | Δ TA − Frozen (Holm p) | **Δ gated − Frozen** | TOST ±5 p (Holm) | gate closed |
|---|---|---|---|---|---|---|---|
| actuator_asym | 48.6 % | 44.2 % | 46.8 % | **−4.4 [−6.8, −1.9]** (0.003) | −1.8 [−4.7, +1.0] | 0.016 | 0.21 |
| torque_loss | 43.3 % | 42.7 % | 43.7 % | −0.6 [−3.8, +2.6] (0.71) | +0.4 [−2.2, +3.1] | 0.002 | 0.19 |
| payload | 44.6 % | 46.1 % | 44.8 % | +1.5 [−1.6, +4.5] (0.70) | +0.2 [−2.7, +3.0] | 0.002 | 0.18 |
| terrain (sec.) | 50.1 % | 51.4 % | 50.3 % | +1.3 [−1.2, +3.8] (0.59) | +0.2 [−2.6, +2.9] | 6e-4 | 0.16 |
| lidar_stale (sec.) | 60.9 % | 61.1 % | 60.2 % | +0.2 [−1.7, +2.1] (0.86) | −0.7 [−2.5, +1.1] | 2e-5 | 0.18 |

*Table 5.10 — [src: archive/S4b_gate_heldout/README.md §2]. Under S4′ the gate was closed 0.14 of the
time with no shift and 0.70 under steer_bias.*

**Reading.** The pre-registered verdict is **"generalises"**, but it is a weak pass and should be
reported as such:

* Ungated ThreshAdapt moved success on **one** of five held-out shifts (actuator_asym, −4.4, all
  three nets negative), with the steer_bias signature at about ⅙ of its size: static collisions
  8.8 → 12.4 %. On the other four shifts ThreshAdapt was itself harmless, so the gate's "non-harm"
  there says nothing about the gate.
* On actuator_asym the gated arm sits between the two: −1.8 [−4.7, +1.0] vs Frozen, TOST-equivalent
  only because the lower bound (−4.7) is just inside the −5 margin (it would fail at ±3, an
  exploratory margin), and gated − ThreshAdapt = +2.6 [−0.1, +5.2] (Holm p 0.068, n.s.). The ratio
  R = 0.42 [−0.34, 1.04] is compatible with anything from full to no harm removal. Read: *the harm is
  reduced to within the margin*, not removed.
* The gate is not a pure steer_bias detector — it fires more on actuator_asym than on the other
  held-out shifts (0.21 vs 0.16–0.19) — but its thresholds (screened at steer_bias 0.7) under-close
  on a milder one-sided pull (exploratory interpretation).
* No held-out shift produced a ThreshAdapt **gain**, so whether the gate keeps gains on unseen shifts
  is untested. The body shifts fail mainly by falls (19–35 % of episodes), on which a navigator-level
  rule has no lever.

### 5.5.5 Dose-response and onset → offset → second shift (E6, E5)

> PC 2, 28 Nov 2026; pre-registration sha `290f2278…` frozen before any episode; fresh units
> (3 nets × seeds 9500–9539 for E6, 9600–9639 for E5); 115,200 episodes; every cell mean and paired Δ
> recomputed from the raw CSVs by the lead [src: archive/E56_dose_onset/README.md; results.md].

**E6 — dose-response** (120 units per cell; Δ in pts, paired, bootstrap 95 % CI):

| shift | severity | Frozen | Δ TA − Frozen | Δ gated − Frozen | Δ gated − TA | gate closed |
|---|---|---|---|---|---|---|
| steer_bias | 0.3 rad/s | 75.7 % | −8.2 [−9.9, −6.6] | −1.6 [−2.8, −0.5] ≡ | +6.6 | 0.43 |
| steer_bias | 0.5 | 65.1 % | −16.4 [−18.6, −14.2] | −0.5 [−1.7, +0.8] ≡ | +15.9 | 0.64 |
| steer_bias | 0.7 | 50.4 % | **−29.6** [−31.2, −28.0] | −1.0 [−2.3, +0.2] ≡ | +28.6 | 0.71 |
| steer_bias | 0.9 | 10.4 % | −10.2 [−11.5, −9.0] | −0.1 [−1.0, +0.7] ≡ | +10.1 | 0.73 |
| cmd_latency | 10 steps (0.4 s) | 76.9 % | −1.0 [−2.3, +0.2] | −0.4 [−1.5, +0.7] | +0.6 | 0.16 |
| cmd_latency | 15 | 70.5 % | +0.8 [−0.7, +2.2] | +0.7 [−0.6, +2.0] | −0.1 | 0.18 |
| cmd_latency | 25 | 52.0 % | **+4.2** [+2.7, +5.8] | +0.8 [−0.8, +2.3] | **−3.5** [−5.0, −1.9] | 0.28 |
| cmd_latency | 35 | 29.2 % | **+6.9** [+5.5, +8.4] | +1.0 [−0.3, +2.3] | **−5.9** [−7.4, −4.4] | 0.36 |

*Table 5.11 — [src: archive/E56_dose_onset/README.md §2]. ≡ = TOST ±5 equivalent (Holm over the 4
steer severities, p ≤ 2e-8).*

* **Both effects of ThreshAdapt scale with severity** (pre-registered slopes, Holm over 4): harm
  under steer_bias −1.0 [−1.4, −0.5] pts per 0.1 rad/s (p 4e-5), gain under latency +3.2 [+2.5,
  +3.9] pts per 10 steps (p 1e-13). The steer curve is not linear in points — Frozen is at the floor
  at 0.9 rad/s (10.4 %), so the loss there is capped; relative harm 1 − TA/F grows monotonically
  0.11 → 0.25 → 0.59 → 0.98. The linear slope is the pre-registered summary, not a model of the curve.
  Below ≈ 0.6 s latency Frozen has no deficit and ThreshAdapt does nothing.
* **The gate is a severity-tracking safety switch, not an adaptive mechanism.** Its closure rises
  with severity on both shifts (Holm p < 1e-90). It holds gated ≡ Frozen at every steer severity,
  with a small residual leak at the mildest bias (−1.6 [−2.8, −0.5], per-cell Holm-8 p 0.039; R 0.20
  [0.07, 0.32]) — the same partial-block pattern as actuator_asym in §5.5.4. But under latency it
  keeps only 15–18 % of the gain, and gated − Frozen is not significant at any latency.
* **Non-replication.** S4′ criterion C2 (gated beats Frozen under latency 25, +1.4 [+0.1, +2.7] on
  seeds 8000–8039) gives +0.8 [−0.8, +2.3] here on fresh units. The estimates are compatible, but
  the S4′ pass was marginal; the gate's practical latency benefit is ≈ 0 to +1.5 pts.

**E5 — onset → offset → second shift.** Sequence A: no shift ×10 → steer_bias 0.7 ×10 → no shift
×10 → cmd_latency 25 ×10 episodes, against control B (no shift ×30 → latency ×10) on the same units
and environment seeds. All four pre-registered predictions hold (Holm over 4, TOST ±5):

| question | Δ = (arm − F)_A − (arm − F)_B [95 % CI] | TOST Holm p | verdict |
|---|---|---|---|
| drift cost after offset, ThreshAdapt (episodes 21–30) | −0.9 [−2.8, +1.1] | 1e-4 | ≡, none |
| drift cost after offset, gated | +0.2 [−1.0, +1.5] | 3e-11 | ≡, none |
| transfer to the second shift, ThreshAdapt (31–40) | −1.0 [−3.5, +1.5] | 0.001 | ≡, none |
| transfer to the second shift, gated | +0.1 [−0.2, +0.4] | 4e-51 | ≡, none |

*Table 5.12 — [src: archive/E56_dose_onset/README.md §3].*

ThreshAdapt's threshold drift under steer_bias (mean |Δθ| 0.033) returns to its no-shift level
(0.019) within the first offset episode, so homeostatic thresholds here have a memory of seconds
(the M14 leak λ = 2⁻⁸ per decision is a ≈ 10 s time constant). "No transfer" is therefore
**structural** — nothing is left to transfer — not a learning result. Secondary (pre-stated,
descriptive): in the first steer_bias episode the gated arm loses −9.2 [−16.7, −2.5] vs Frozen before
protecting fully (−1.2 [−3.3, +0.9] in episodes 12–20); the gate's EMA lag (≈ 2.6 s) is a plausible,
untested cause. E5 tests one sequence with 10-episode windows; a mechanism with longer memory (e.g.
the cross-episode E1 carry) could behave differently.

**Summary of §5.5.3–§5.5.5.** Homeostatic threshold adaptation is a double-edged, severity-dependent
mechanism: its benefit under actuation delay and its harm under a steering bias both grow with
severity, and it leaves no lasting trace once the shift ends. The efference-copy gate makes it safe
on every shift tested so far (with small leaks on mild one-sided pulls), but it does so by switching
adaptation off, and it gives up most of the one gain that met the R4 "adapts" criterion.

## 5.6 W2: audit, deadlock controls, headroom, new arms and the H1 test

> Added 2026-12-04 from the verified, committed W2 archives (3–4 Dec 2026, all on PC 2, MuJoCo 3.17.0).
> For each study the lead re-checked the locks and their timing against the first result, recomputed
> the headline contrasts from the raw episode files and looked at the replay GIFs [src:
> archive/W2_session_2026-12-03/README.md log]. Earlier sections are left as they were reported; where
> W2 changes their reading, a pointer to this section has been added.

### 5.6.1 Audit of the listed experiments (AU)

On the student's request, every listed experiment was checked for implementation and design problems,
and failure cases were replayed as GIFs [src: archive/AU_experiment_audit/README.md].

**No implementation bug was found.** All 12 navigation-env shifts act at the documented onset
(t = 3.0 s) with the documented sign and size; the terrain shift really changes the foot–floor friction
in the navigation env (0.6 → 0.2); frozen arms make no writes; the S4′ gate really gates; there are no
seed overlaps; all 27 replays of PC-2 rows reproduce their logged rows [src: same TL;DR 1, 5, §3.1].
**But five interpretation problems were found** (the numbers stand; their meaning changes):

* **A — the largest plasticity "gains" are mostly timeouts turned into successes, and frozen timeouts
  are standstill deadlocks.** E1 (PC-2 rows), Frozen → ThreshAdapt: success 27.4 → 46.0 %, timeouts
  27.3 → 4.6 %, static collisions 29.9 → 34.7 %, dynamic 13.7 → 13.4 %. P1 dropout (PC-2 float rows of
  the D-A grid), Frozen → e-prop: +10.2 success, of which −7.0 timeouts. In 9 of 16 replayed frozen E1
  timeouts the robot brakes and stands motionless for 40–57 s, including every U- and V-trap timeout:
  SNN v2 resets its state every decision and its event channels go silent when nothing moves, so a
  braking robot in a static scene sees the same input every step — a fixed point that any slow drift
  (threshold homeostasis, weight updates, device programming error) can break. No arm had controlled for
  "just escape the deadlock" [src: same §3 problem A]. → BL, §5.6.2.
* **B — moving obstacles set a failure floor that no controller moves.** With no shift, ≈ 90 % of all
  failures are moving-obstacle collisions (16–20 % of episodes), in every L-C/L-C2 arm including the
  kinematic robot with perfect tracking. They are avoidable in principle — in all 150 replayed kinematic
  collisions some 4-action escape sequence existed, and 0/3000 spawns are unavoidable within 2 s — but
  hard for a reactive LiDAR net: 127/150 are side hits, in 75/150 the robot was not moving towards the
  obstacle, movers pass *through* static obstacles (so they can emerge from behind cover), and the
  navigator has no obstacle-velocity input [src: same problem B]. → E4, §5.6.6.
* **C — the 5 sliding-door E1 layouts are insensitive to every arm**, including the retrained ceiling
  (Frozen 32–46 %, ceiling 30–50 %, ThreshAdapt 28–46 %, e-prop 31–50 %). They add noise to E1 contrasts
  and shrink "% of ceiling recovered" (exploratory) [src: same problem C].
* **D — the D-A noiseless-device rows have n_eff = 3 programmed nets, not 120 units** (Chapter 6 §6.5.3).
* **E — the fall detector misses collapsed robots.** Under actuator_asym 0.6 one replayed robot sat at
  0.175 m trunk height for 35 s while the fall flag (height < 0.15 m or tilt > 60°) fired only at
  59.6 s. Success is unaffected; the fall/timeout split is [src: same problem E]. → E2b, §5.6.5.

### 5.6.2 Do trivial deadlock breakers match the plasticity gains? (BL)

> Pre-registered (sha `d295e9cc…`, 15:57; mechanical screening choice `e17ea4fe…`); evaluation on the
> **identical** archived PC-2 units, so new arms pair with the existing Frozen and plastic rows (19,800 /
> 19,800 re-run reference rows bit-identical); 55,980 episodes. *Timing caveat:* the screening run was
> launched ≈ 80 s before the pre-registration file was written, but no screening result existed until
> 16:10 — "pre-registered before results", not "before launch" [src: archive/BL_deadlock_baselines/README.md
> §1 and lead timing check].

Two non-learning breakers were added to the frozen net: an **escape reflex** (if the robot moved
< 0.10 m in 2 s, turn left or right at random for 1 s) and **ε-noise** (10 % uniformly random actions),
both chosen on fresh screening seeds.

| contrast | units | Δ success [95 % CI] | Holm p | verdict |
|---|---|---|---|---|
| E1 escape − Frozen | 60 | **+11.5 [+6.2, +17.6]** | 0.002 | breaker helps (62 % [34, 109] of ThreshAdapt's +18.6) |
| E1 ThreshAdapt − escape | 60 | +7.1 [−1.0, +15.4] | 0.21 (TOST p 1) | **inconclusive** (MDE80 ≈ 12) |
| E1 ThreshAdapt − ε-noise | 60 | +12.2 [+4.6, +20.1] | 0.018 | plastic better |
| E1 ThreshAdapt + escape − escape (secondary S1) | 60 | **+14.3 [+7.7, +21.3]** | 3e-4 | ThreshAdapt adds on top of the reflex |
| dropout escape − Frozen (old nets) | 120 | +1.4 [+0.1, +2.8] | 0.15 | n.s. (deadlocks removed, robots crash instead: static +11.3) |
| dropout e-prop − escape | 120 | **+8.8 [+7.1, +10.4]** | 1e-17 | plastic better |
| dropout e-prop − ε-noise | 120 | **+9.3 [+7.7, +11.0]** | 2e-18 | plastic better |

*Table 5.13 — BL primary contrasts and S1 [src: archive/BL_deadlock_baselines/README.md TL;DR, §3]. MDE80:
E1 7–12 pts, dropout 2–2.4 pts.*

* **The P1 e-prop gain is not a deadlock effect.** The breakers reproduce only 14 % [0, 27] (escape) and
  8 % [−6, 20] (noise) of it; e-prop also lowers moving-obstacle collisions, which no breaker does, and
  its gain is present in episodes 0–4. Of e-prop's −7.0 timeouts, −5.6 are deadlocks and −1.4
  wandering loops (deadlock = ≥ 5 s within 0.10 m of one point).
* **E1 ThreshAdapt is about 60 % deadlock escape, but not only that.** Once the reflex breaks deadlocks
  for both arms, ThreshAdapt still adds +14.3, and ThreshAdapt + escape is the only E1 arm with a positive
  learning-curve slope (+0.42 pts/episode vs Frozen, p 0.023). Without the sliding-door layouts the picture
  is the same. Restated: **"part deadlock escape, part within-unit adaptation"** [src: same §4;
  docs/references/sota_decisions.md D32 BL amendment].
* **cmd_latency (secondary): ε-noise reproduces ThreshAdapt's "adapts" gain.** noise − Frozen = +3.1
  [+1.5, +4.6]; ThreshAdapt − noise = +0.5 [−1.0, +2.1], TOST-equivalent — but the ±5 bound is wider than
  ThreshAdapt's whole +3.6, so the equivalence is weak; noise reaches 86 % of the gain. In the GIF
  ThreshAdapt drives a damped, almost straight path where noise still zig-zags, so the behaviours differ
  even though the rates match. The latency verdict of §5.5.2 should no longer be called adaptation
  without a further control [src: same TL;DR 3, §5, §8; D30 BL amendment].
* Under steer_bias the escape reflex is inert ("brake" becomes a 0.7 rad/s spin) and noise costs −11.4;
  with no shift escape is inert and noise costs −2.6.

### 5.6.3 Is the null a headroom effect? (HR)

> Analysis of existing episode CSVs plus 120 clean episodes; D25's question was fixed before P4 but the
> estimator, the regression-to-the-mean correction and every slope bound were chosen on 3 Dec with all
> data known, so **everything beyond "is the pooled slope flat?" is exploratory**; the lead re-ran
> `scripts/hr_headroom.py` with identical output [src: archive/HR_headroom/README.md §1 "Post-hoc
> status"; D25 outcome 2].

* **The D25 regression is flat once regression to the mean is removed.** With a split-half frozen
  regressor and net as a random effect, the pooled slope of Δ(plastic − frozen) on frozen success is
  e-prop **+0.00 [−0.05, +0.05]** (690 units, 8 conditions), R-STDP −0.03 [−0.10, +0.04] (600 units),
  ThreshAdapt −0.06 [−0.16, +0.04] (PC 1, 480 units) / −0.10 [−0.18, −0.02] (PC 2). The naive slopes are
  all clearly negative, but in a simulation with a true slope of 0 the naive estimator gives −0.77.
* The between-condition e-prop slope (−0.07 [−0.23, +0.10]) cannot be told apart from 0 or from the
  −0.19 implied by the P1 → P2 contrast; within the P1 nets, the condition with the *most* headroom
  (sensor bias, frozen 16 %) gives e-prop −2.8.
* **Headroom exists, and the local rules do not reach it.** Share of P4's offline ceiling gap captured:

| rule | E1 | cmd_latency | lidar_yaw | steer_bias |
|---|---|---|---|---|
| e-prop | 4 % [0, 9] | 9 % [−10, 29] | 7 % [−3, 18] | −0 % [−5, 4] |
| R-STDP | 8 % [−2, 17] | 3 % [−23, 29] | 11 % [−3, 26] | −18 % [−27, −11] |
| ThreshAdapt | 37 % [19, 55] | 50 % [28, 67] | −3 % [−15, 7] | −107 % [−127, −90] |

*Table 5.14 — [src: archive/HR_headroom/README.md TL;DR 3]. Caveat: the e-prop and R-STDP fractions divide
a PC-1 Δ by a PC-2 ceiling gap (not row-paired).*

* **Trainability (descriptive):** no global low-surrogate-derivative signature, but **41 % [39–45 %
  across nets] of SNN v2's second hidden layer never fires** on 16.6 k clean decisions (P1 nets 7 %, 9 %
  at matched exposure); those units carry zero readout eligibility.
* **Verdict, following D25's own fallback: the nulls are not explained by headroom.** Credit assignment
  (P2: input e-prop updates 3,700× smaller on SNN v2) and dormant-unit plasticity loss remain the
  candidate explanations [src: same TL;DR 4–5, §5].

### 5.6.4 A task-signed integral threshold term (S5, D34)

> Pre-registered (sha `d1ca8d9a…`, frozen before any loading, screening or evaluation episode; clamp
> choice `6b3f11d3…` locked before evaluation); all-new screening and evaluation seeds; 63,000 evaluation
> episodes (420 units × 5 arms × 30). The design was motivated post hoc (after E5/E6, from R7's IWTA
> reference) [src: archive/S5_integral_threshold/README.md §3, §8].

On top of the D30-gated update, each neuron gets an integral term I_j ← clip((1 − 2⁻⁸)I_j +
2⁻⁹·sign(s)·c·k_j, ±2⁻⁴), driven by the D30 steering-asymmetry signal s and closure c, where k_j is the
frozen net's surrogate-gradient loading on the left − right vote (one MAC and one int8 loading per neuron).
A sign-shuffled control keeps magnitudes and timing but destroys the task sign.

| experiment (units) | Frozen | ThreshAdapt Δ | D30-gated Δ | **Integral Δ** | sign-shuffled Δ | Integral % of P4 gap |
|---|---|---|---|---|---|---|
| steer_bias 0.7 (120) | 48.1 % | −26.4 [−28.3, −24.5] | −0.0 [−1.2, +1.1] | **+12.9 [+10.9, +14.9]** | −1.4 [−2.7, −0.1] | +55 % [46, 63] |
| cmd_latency 25 (120) | 51.7 % | +3.1 [+1.8, +4.5] | +0.8 [−0.6, +2.2] | **−3.1 [−4.7, −1.6]** | +1.4 [+0.1, +2.8] | −44 % [−64, −22] |
| E1 traps (60) | 27.8 % | +21.6 [+13.7, +29.8] | +18.6 [+11.2, +26.1] | +15.4 [+6.7, +23.9] | +20.8 [+13.7, +28.1] | +31 % [14, 47] |
| lidar_yaw 30° (60) | 53.6 % | +3.6 [+1.6, +5.6] | +1.3 [−0.5, +3.1] | +2.1 [+0.2, +4.1] | +1.3 [−0.4, +3.1] | +16 % [1, 31] |
| no shift (60) | 80.5 % | +0.9 | +0.6 | +0.6 [−1.2, +2.3] | +1.2 | — |

*Table 5.15 — S5, fresh units [src: archive/S5_integral_threshold/README.md §6]. Frozen on steer_bias here
(48.1 %) is on new seeds and is not the P4/S4′ value (46.4 %); see the README of this folder, item 23.*

* The pre-registered verdict is **"protective and adaptive"** (C1–C6 pass): steer_bias turns from
  "≡ Frozen" into +12.9 (Holm p 2e-22), and the sign carries it (Integral − control +14.2 [+12.2, +16.3]),
  via −11.9 pts static collisions.
* **It is a trade, not a free gain.** Under latency the arm is significantly *worse* than Frozen
  (−3.1, Holm p 3e-4) and passes C4 only because its lower bound clears the −5 non-inferiority margin;
  in the GIF, weaving under delay trips the gate and the trim alternates. On E1 it converts +9.4 pts
  fewer timeouts than gated (≈ gated without the sliding-door layouts, −0.6 [−6.9, +5.3]).
* **Within-episode control, not learning:** the steer_bias gain is present from episode 1 (DiD −1.7,
  n.s.) [src: same TL;DR, §8].

### 5.6.5 All arms on the body shifts (E2b)

> Pre-registered (sha `99eadb02…`, frozen 19:54, before any evaluation episode); 8 arms × 4 shifts ×
> 120 units (the 60 S4b units + 60 fresh) × 30 episodes = 115,200 episodes; the 21,600 re-run S4b rows
> are identical to the archive. Shifts: actuator_asym × 0.6, torque_loss × 0.57, payload +9 kg, ice
> (μ 0.2), onset 3 s. No body-shift ceiling nets exist, so no "% of ceiling" [src:
> archive/E2b_body_shifts/README.md TL;DR, §1–§2].

* **Nothing helps on body shifts (0/28 "helps"; realised MDE 3.1–4.5 pts), and three arms hurt:**
  ThreshAdapt on actuator_asym **−3.7 [−5.6, −1.8]** (Holm p 0.004; fresh units alone −3.0 [−5.7, −0.2],
  replicating S4b), R-STDP on actuator_asym **−3.1 [−5.0, −1.2]** (Holm p 0.04), and the BL escape
  reflex on torque_loss (−1.8 [−2.6, −1.0]) and payload (−1.7 [−2.3, −1.1]). DR-frozen and e-prop are
  ≡ Frozen.
* **D30 gated and D34 integral are PROTECTIVE** (pre-registered: TOST ±5 on all 4 shifts, Holm-8
  p ≤ 8e-5): D30 actuator_asym −1.2 [−3.2, +0.7] (fresh units −0.6), D34 +0.6 [−1.2, +2.3]. **D34 is not
  adaptive here**: R7 predicted a gain on actuator_asym, and +0.6 is n.s.; its integral trim is about ¼
  of its steer_bias size. D34 beats ungated ThreshAdapt (+4.3 [+2.3, +6.2]) but not D30 (+1.8, n.s.).
* **Why nothing helps: the body shifts make the walker collapse.** Falls are 20–35 % of episodes; the
  audit's collapse rule (trunk < 0.20 m for > 1 s) moves Frozen's actuator_asym falls from 20.1 to
  25.4 %, 17 % of its "moving-obstacle collisions" are collapsed robots that a mover ran into (146/842),
  and after relabelling every body-shift timeout is a collapse-stall (≤ 0.1 % timeouts left). The escape
  reflex fires on sagging robots and tips them over (falls 52 → 69 % in those actuator_asym episodes;
  *exploratory*). Body shifts are a locomotion problem; navigator plasticity has no lever on them
  [src: same §3–§5].

### 5.6.6 World shifts and the moving-obstacle floor (E4)

> Implemented additively (defaults bit-identical: 14/14 golden digests, 270/270 archived rows);
> pre-registered (sha `c5b478af…`, 21:59:07; mechanical severity choice `43c38c05…`, 22:27:31; evaluation
> from 22:28:02); 100,800 evaluation episodes; SNN v2 arms 120 units, old P1 nets 60 units; MDE80 1.9–2.9
> pts on SNN v2 [src: archive/E4_world_shifts/README.md §1–§2].

E4 tests the third clause of H1′ — no plasticity should fix a purely world-level change — and measures
audit problem B directly. Shifts at 3 s: every mover × 5 faster (0.75–2.0 m/s against a ≈ 0.5 m/s robot),
one pursuer at 0.45 m/s, or a crowd of +9 movers.

* **H1′ (third clause) is strongly supported (pre-registered verdict).** No plastic arm adapts on any
  world shift; 10 of 12 plastic cells are TOST-equivalent to Frozen (every |Δ| ≤ 1.7 pts). The two
  harmful cells: old-net e-prop on crowd **−5.9 [−8.0, −3.8]**, and DR-frozen on crowd −3.2 [−4.6, −1.7]
  (a training control, not a plastic arm). The escape reflex is inert (no standstill deadlocks occur).
  *Exploratory:* D34 integral is slightly negative on all three shifts and all three nets (−0.6 to
  −1.7, n.s. after Holm).
* **Problem B grows with the world (HB1 supported).** Frozen SNN v2 moving-obstacle collisions rise from
  15.5 % (no shift) to **55.9 % / 43.2 % / 37.3 %** (fast / pursuer / crowd; +40.4 [+38.7, +42.2],
  +27.7 [+26.4, +29.0], +21.8 [+20.3, +23.5], all Holm p < 1e-4); moving collisions are 88 % (no shift)
  to 98 % (fast) of all SNN v2 failures.
* **No SNN v2 arm moves the floor** (Δ moving-collision rate TOST-equivalent in 20/20 cells). Old-net
  e-prop lowers moving collisions by 5.4–9.0 pts but swaps them for static collisions (+8.1 to +10.1),
  so success does not improve.
* **Anatomy, the same in every arm:** 76–87 % of moving collisions are side hits, and in 80–94 % the
  mover ran into a robot that was not moving towards it; in the GIFs no arm shows evasion of a mover
  approaching from the side. The lever is the navigator's input (an obstacle-velocity / looming channel,
  M12) or the mover dynamics, not online plasticity [src: same TL;DR, §4–§5; D32 E4 amendment].
* **Caveats.** The ×5 severity was **escalated mechanically** by the pre-registered rule because ×1.5 and
  ×2 barely hurt Frozen (77.5 / 72.9 % vs 80.1 % on screening); at ×2 there was little to adapt to.
  Avoidability of these collisions under ×5 or the pursuer was **not** measured, so part of this floor
  may be physically unavoidable for a 0.5 m/s robot. The old nets have only 60 units [src: same §6].

### 5.6.7 H1 on a held-out shift family (E7, E7b)

> E7: pre-registered (sha `9e73b3b4…`, 16:40), meta-learned θ frozen at 19:53, held-out evaluation after
> that; 32,400 held-out evaluation episodes (25,200 pre-registered); 120 units on the P4 units (3 nets ×
> seeds 8000–8039); archived arms re-run bit-identically. E7b: pilot stop rule `9f0017aa…` fixed before
> the ES, pre-registration `1104245d…` written before the held-out evaluation; 7,200 new held-out episodes
> [src: archive/E7_heldout_family/README.md; archive/E7_heldout_family/e7b/README.md;
> docs/references/sota_decisions.md D39].

**Design (E7).** The four families are P4's DR shift families (steer_bias, cmd_latency, lidar_yaw, trap
layouts), because SNN v2 trained on the old fault families. **steer_bias 0.7 rad/s is held out**
(largest ceiling gap, +23.5; the frozen net spins rather than brakes, so no deadlock confound). DR3 = the
P4 DR recipe minus steer_bias (3 seeds). The M10 ABCD rule (21 parameters) was ported to SNN v2 and
meta-trained by OpenAI-ES on the DR3 nets, on training families only. Pre-registered criterion: rule on
DR3 > DR3 frozen (Holm p < 0.05), with the % of the offline ceiling reported.

| arm (held-out steer_bias, 120 units) | success [95 % CI] | contrast | Δ [95 % CI] |
|---|---|---|---|
| A Frozen SNN v2 | 46.4 % [44.6, 48.2] | | |
| B DR3-frozen (steer_bias held out) | 40.5 % [38.6, 42.3] | B − A | −5.9 [−7.5, −4.4] |
| C M10 rule on DR3 (E7) | 43.9 % [42.1, 45.6] | **C − B (H1)** | **+3.4 [+2.1, +4.8]**, Holm p 6e-6 |
| H C with time-shuffled reward | 43.7 % [41.9, 45.4] | H − C | −0.2 [−1.3, +0.9], ≡ |
| | | C − A | −2.5 [−4.1, −0.9] |
| R E7b rule (reward-dependence-constrained ES) | 37.8 % [36.0, 39.5] | R − shuffled-reward twin | +0.1 [−1.0, +1.2], ≡ |
| | | R − A / R − B | −8.6 [−10.2, −7.1] / −2.7 [−4.0, −1.4] |
| F offline ceiling (P4) | 69.9 % [68.2, 71.4] | | |

*Table 5.16 — [src: archive/E7_heldout_family/README.md §3; archive/E7_heldout_family/e7b/README.md §3].*

* **E7: the pre-registered criterion is met formally (+3.4 over DR3, 3/3 nets), but H1 is not
  supported.** The gain is reward-independent (the shuffled-reward control keeps all of it), present in
  episode 1 with no cross-episode learning (DiD −1.6 [−5.0, +1.8]), itself TOST-equivalent to zero
  within ±5, measured against a control that holding out the family made **worse** than plain SNN v2
  (DR3 − Frozen −5.9, all static collisions — negative transfer; DR3 ≡ Frozen with no shift and on
  cmd_latency), and the rule stays **below Frozen** (−2.5), recovering −11 % [−18, −4] of the ceiling.
  The ES had turned the rule down (learning rates fell, the anchor rose, weights drift ≈ 1 %): a small,
  reward-free perturbation that flips borderline turns, not credit assignment. *Exploratory:* the same θ
  on plain SNN v2 gives +3.6 [+2.3, +5.0] vs Frozen, probably the same reward-free effect; it would need
  replication [src: archive/E7_heldout_family/README.md TL;DR].
* **E7b: forbidding reward-free gains leaves nothing.** With the fitness F = R − max(R_shuffled,
  R_frozen), the ES found no reward-dependent rule even on the training families (rule − shuffled
  −0.02 ± 0.10 return); the SNN v2 run stopped at the pre-registered 15-generation pilot (no signal) and
  the DR3 run passed it only on the population-slope criterion, by shrinking the rule. On the held-out
  family the rule is equivalent to its shuffled-reward twin, below Frozen and below DR3, at −37 %
  [−45, −29] of the ceiling [src: archive/E7_heldout_family/e7b/README.md TL;DR].
* **Recommended wording** (from the archive): *meta-learned on-line plasticity did not recover any of the
  offline-retrain ceiling on a held-out family; a small reward-independent perturbation effect was
  found.* Scope: one held-out family, one 21-parameter rule family, a small ES budget; a different rule
  family (node perturbation, a learned critic as the third factor) or a much larger ES is untested.
  Moving-obstacle collisions (≈ 25 %) are the same in every arm, including the ceiling.

### 5.6.8 What W2 changes in this chapter

**Unchanged by W2:** every pre-registered verdict of §5.2–§5.5 stands as reported; the BL, E2b, E4 and
E7 reference rows reproduce the archived rows bit-identically.

**Readings that change:**
1. P1's e-prop gain survives the deadlock controls (§5.6.2); it remains the one synaptic-plasticity gain,
   on weak networks, fast and mostly within-episode.
2. E1 ThreshAdapt is "part deadlock escape, part within-unit adaptation" (≈ 60 % / +14.3), not
   "breaks stalls" alone and not learning.
3. The one R4 "adapts" cell (cmd_latency, +3.6, 50 % of a small ceiling gap) is matched by 10 % random
   actions (secondary, weak equivalence); it should be reported with that control.
4. The headroom regression has been run: flat (§5.6.3). The P1 → P2 contrast is **not** a headroom
   effect; headroom exists but the local rules reach little of it.
5. H1 in its R1 form has now been tested once: **not supported under this protocol** (§5.6.7).
6. H1′'s third clause (world shifts) is supported; body shifts are a locomotion problem with no
   navigator-plasticity lever (§5.6.5–§5.6.6).
7. The D30 gate and the D34 integral term are protective on every held-out body and world shift tested;
   D34's steer_bias gain stays specific to the shift that motivated it and costs the latency gain.

<!-- PROPOSED FRAMING (W2), student to confirm -->
> **Proposed framing (W2), pending the student's decision.** The lead's return brief proposes reading
> the plasticity results as follows [src: archive/W2_session_2026-12-03/README.md "Return brief"]:
> *online plasticity is protective at best, not adaptive* — no local rule produced a reward-dependent,
> held-out adaptation gain (E7/E7b, E2b 0/28, E4 10/12 ≡, L-B, and the E1 gain is ≈ 60 % deadlock
> escape); the survivors are the P1 e-prop dropout gain (fast, within-episode, not a deadlock effect),
> D30/D34 as safety layers, and D34's steer_bias gain with its latency trade-off. *Headroom exists but
> these rules do not reach it* (offline ceilings +7.2 to +50.4 pts; e-prop captures 0–9 %). *The
> moving-obstacle collision floor is the main failure mode* (15.5 % with no shift, 37–56 % under E4),
> and no arm moves it. This would replace the "adaptation map" framing of §5.4.6 and the summary
> (§5.8) with "plasticity = safety layer, not adaptation". **Not adopted yet:** the existing framing text
> of this chapter is kept as written until the student decides (decision listed in the brief; related
> decision entries D30/D32/D34 amendments and D39 are themselves PROPOSED).

## 5.7 Interpretation in the light of the literature

*(Draft paragraphs; citations limited to works in `docs/references/`.)*

**Why a scalar-TD synaptic rule finds little to do on a strong network.** Frémaux & Gerstner
(2016) show that a scalar third factor carries no per-synapse direction and that its variance
grows with the number of plastic synapses [src: docs/references/sota_review_2026-11.md §3]. P1
nevertheless found a real, credit-dependent e-prop gain — but on weak networks, where
timeouts under a blanked sector of the scan left a clear, learnable gap. On SNN v2 the same rule,
correctly derived, produces input-layer updates three orders of magnitude smaller (§5.3), and
at learning rates that do not damage the network it is equivalent to frozen. The P1 → P2
contrast is itself a result: **the benefit of online synaptic plasticity depends on how much
the base network leaves unsolved**, and a strong fault-aware network leaves little that a scalar
TD signal can find. The test-time-adaptation literature reports the same pattern — gains shrink or
turn negative as the source model gets stronger and more robust (TTAB, ICML 2023) — and argues that
a domain-randomised policy *with memory* already adapts implicitly (Chen et al., ICLR 2022)
[src: archive/R6_literature_2026-11-28/README.md Topic 2; docs/references/sota_decisions.md D25].
Two cautions, both now resolved against the headroom reading: the one prediction derived from it
before P4 (DR-frozen absorbs the latency gain) failed (§5.5.2), and the per-unit headroom regression,
run in W2, is flat (e-prop +0.00 [−0.05, +0.05] after the regression-to-the-mean correction) while the
offline ceilings leave +7.2 to +50.4 pts that e-prop reaches 0–9 % of (§5.6.3). The P1 → P2 contrast is
therefore an observation, not a headroom mechanism; credit assignment (input-layer updates 3,700× smaller
on SNN v2) and dormant units (41 % of SNN v2's second hidden layer never fires on clean data) are the
remaining candidate explanations (exploratory). *(The first sentence of this paragraph is the student's
original framing and is kept; see the proposed W2 framing in §5.6.8.)*

**Adaptation through neuron state, not weights.** The only mechanism with effects on SNN v2
adapts per-neuron thresholds, not synapses. This is consistent with work showing that
ALIF/spike-frequency-adaptation networks adapt through their state (Subramoney et al. 2024),
with threshold-modulation test-time adaptation for SNNs (Zhao et al. 2025), and with the
earlier ALIF-vs-LIF result (+10.0 pts, p = 0.051) [src: docs/references/sota_review_2026-11.md
§2; archive/M4b_extras/README.md]. Its shift-dependent sign is the cautionary half: homeostasis
restores a reference firing rate whether or not that is the right thing to do, which is exactly
what hurt under steer bias.

**What the literature says works.** Every 2024–2026 online-adaptation success found in the R1
review used a meta-learned rule (FireFly-P; Hebbian Attractor Networks on a Go1; Najarro & Risi
2020), a vector learning signal (Synaptic Motor Adaptation), or in-context adaptation [src:
archive/R1_thesis_review/README.md §0, §4]. Hand-designed R-STDP and e-prop are therefore the
motivating baselines for the meta-learned rule of H1 (Chapter 11), not the end of the story.
*(W2: that meta-learned rule was tested on one held-out family in E7/E7b — the M10 ABCD rule, OpenAI-ES —
and found only a reward-independent perturbation effect; §5.6.7. A different rule family remains
untested.)*

**Plastic networks and stability.** Loss of plasticity (Dohare et al. 2024) and the
destabilisation of plastic locomotion controllers past their training horizon (Schmidgall &
Hays 2021) frame the harmful arms (matched-η e-prop on SNN v2, R-STDP on the gait in Chapter 7)
[src: docs/references/sota_review_2026-11.md §3].

## 5.8 Summary

| study | network | shift | what the powered data say | source |
|---|---|---|---|---|
| P1 | old ALIF ×3 | dropout 0.20 | e-prop +10.1 [+8.4, +11.9]; credit-dependent; ⅔ within-episode; fault- and fault-type-specific. R-STDP ≡ frozen. | archive/P1_powered_retest/README.md |
| P1 | old ALIF ×3 | sensor bias 3.0 | e-prop −2.8 ≡; R-STDP −0.2 ≡ | same |
| M11 | DR (held-out dropout) ×3 | dropout 0.20 | +2.0 [−0.1, +4.1], ≡, inconsistent across nets | archive/M11_dr_alif/README.md |
| P2 pilot | SNN v2 ×3 | dropout 0.20 | e-prop −0.4 ≡ (P1 η); −14.4 (matched η) | archive/P2_snn_v2/README.md §6 |
| P3 | SNN v2 ×3 | E1, steer bias, latency, yaw | synaptic rules never learn or adapt; ThreshAdapt +19.9 (E1), +3.5 (latency), ≡ (yaw), −25.8 (steer bias) | archive/P3_adaptation/README.md |
| P4 | SNN v2 ×3, DR ×3, ceilings ×3 per shift | same (PC 2) | ThreshAdapt "adapts" (R4 criterion) under cmd_latency only: +3.6 vs Frozen, +2.2 [+0.7, +3.7] vs DR, 50 % [33, 66] of a +7.2 ceiling gap; steer_bias harmful, lidar_yaw ≡. DR-frozen weak (≤ +1.4 under E2/E3). E1 trap ceiling 77.8 % (+50.4) → deficit mostly OOD | archive/P4_dr_ceiling/README.md |
| S4′ | SNN v2 ×3 | E1, steer bias, latency, yaw, none (PC 2) | efference-copy gate: E1 +19.8, steer_bias ≡ Frozen, latency +1.4 [+0.1, +2.7] (did not replicate in E6), no shift ≡; closed 70 % under steer_bias | archive/S4_homeostatic_gate/README.md |
| S4b | SNN v2 ×3 | 5 held-out shifts (PC 2) | gate non-harmful on all 5 (pre-registered "generalises", weak: ThreshAdapt moved only actuator_asym, −4.4; gated −1.8 [−4.7, +1.0]) | archive/S4b_gate_heldout/README.md |
| E6 / E5 | SNN v2 ×3 | steer bias 0.3–0.9, latency 10–35; onset/offset (PC 2) | ThreshAdapt harm and gain both scale with severity; gate ≡ Frozen on steer at all severities (leak −1.6 at 0.3) but keeps only 15–18 % of the latency gain; no drift cost, no transfer (memory of seconds) | archive/E56_dose_onset/README.md |
| AU (W2) | all | all listed experiments | no implementation bugs; gains mostly timeouts → successes, frozen timeouts are standstill deadlocks; moving obstacles ≈ 90 % of no-shift failures; sliding doors inert; D-A noiseless n_eff = 3; fall detector misses collapse | archive/AU_experiment_audit/README.md |
| BL (W2) | SNN v2 ×3, old ×3 | E1, dropout, latency, steer, none (PC 2) | escape reflex E1 +11.5 (≈ 60 % of ThreshAdapt's gain), ThreshAdapt + escape − escape +14.3; e-prop − escape +8.8 on dropout (not deadlock); latency ThreshAdapt ≈ ε-noise (secondary) | archive/BL_deadlock_baselines/README.md |
| HR (W2, post hoc) | P1 + P2 + P3 pooled | all | headroom slope flat after RTM correction (e-prop +0.00 [−0.05, +0.05]); e-prop reaches 0–9 % of the ceiling gaps, ThreshAdapt 37–50 % on E1/latency; 41 % of SNN v2 layer 2 dormant | archive/HR_headroom/README.md |
| S5 (W2) | SNN v2 ×3 | steer, latency, E1, yaw, none (fresh units) | D34 integral: steer_bias +12.9 [+10.9, +14.9] (sign control −1.4) but latency −3.1 [−4.7, −1.6]; within-episode control, not learning | archive/S5_integral_threshold/README.md |
| E2b (W2) | SNN v2 ×3, 8 arms | 4 body shifts | 0/28 gains; ThreshAdapt −3.7, R-STDP −3.1 (actuator_asym); D30 and D34 PROTECTIVE on all 4; failures are walker collapses | archive/E2b_body_shifts/README.md |
| E4 (W2) | SNN v2 ×3, old ×3 | fast ×5, pursuer, crowd | no plastic arm adapts (10/12 ≡); moving collisions 15.5 % → 37–56 %, unchanged by every SNN v2 arm; ×5 escalated mechanically | archive/E4_world_shifts/README.md |
| E7 / E7b (W2) | DR3 ×3 + M10 rule | held-out steer_bias | criterion met formally (rule − DR3 +3.4 [+2.1, +4.8]) but **H1 not supported**: reward-free (shuffle ≡), below Frozen (−2.5), DR3 negatively transferred; E7b reward-constrained ES finds no reward-dependent rule (rule − shuffled +0.1) | archive/E7_heldout_family/README.md; e7b/README.md |
