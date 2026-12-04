# P1 — Powered paired re-test of online plasticity (sensor dropout 0.20)

> **Audit caveat 2026-12-03 (W2, `../AU_experiment_audit/`).** 7.0 of e-prop's +10.2-pt dropout gain (PC-2 re-run, D-A grid_t1) comes from fewer timeouts; frozen-net timeouts are largely standstill deadlocks that any slow drift can break (device programming error alone lifts a frozen 8-level net from 17.5 to 31 %). The TD-shuffle control (+0.2) still argues the gain needs the TD credit signal, but an escape/noise baseline has not been run. Numbers unchanged.

> **Deadlock control 2026-12-03 (W2, `../BL_deadlock_baselines/`, pre-registered): the e-prop dropout gain survives.** Frozen + escape reflex +1.4, Frozen + ε-noise +0.9, vs e-prop +10.2; e-prop − escape **+8.8 [+7.1, +10.4]**. Of e-prop's −7.0 timeouts, −5.6 are deadlocks and −1.4 wandering. The escape reflex trades timeouts for static collisions (+11.3); e-prop does not. The gain is already present in episodes 0–4 (29.5 vs 18.3 %) and the learning-curve slope is flat, so it is a fast within-episode effect, not learning across episodes.

**Date:** 2026-11-18 → 2026-11-25 · **Part of:** R1 review, Phase A · **Status:** core result done;
mechanism controls done (TD-shuffle, per-episode reset, no-fault); sensor bias 3.0 done (**no e-prop gain**)

![learning curves](learning_curves_sensor_0.2_P1core.gif)

## Why

The original M5/D19 comparisons evaluated **one** trained network on 10 seeds, unpaired. That
could only detect effects of ~13–20 points. The R1 review asked for a powered, paired design
before any plasticity claim (positive or null) goes into the thesis.

## Design

| item | setting |
|---|---|
| controllers | Frozen SNN · R-STDP SNN (η 0.05, TD third factor, input + readout plastic, anchor 0.005) · e-prop SNN (η 0.005, same TD third factor, input + readout plastic, anchor 0.005) |
| networks | 3 independently trained ALIF navigators (`assets/snn_seeds/snn_seed{0,1,2}.pt`) |
| units | 3 nets × 40 evaluation seeds = **120 units** |
| episodes | 30 consecutive adaptation episodes per unit; weights persist across episodes |
| fault | sensor dropout, 20% of the LiDAR (6 of 32 beams), contiguous block **beams 8–13** (the same beams in every episode), injected at **t = 0.5 s** of each episode (`sensor_dropout_start=8` is the first beam index, `shift_time_s=0.5`). *Erratum 2026-11-26: earlier versions of this README said "starting at 8 s".* |
| pairing | `env.reset(seed = seed·100 + ep)` identical for every controller → same layouts, same fault |
| total | 10,800 episodes |

**Analysis** (`scripts/powered_analysis.py`):
* paired t-test on unit means with Holm correction, plus Wilcoxon;
* TOST equivalence test at ±5 pts;
* early-vs-late difference-in-differences (DiD) learning test;
* GEE logistic `reached ~ controller × episode`, exchangeable within unit;
* failure composition;
* minimum detectable effect (MDE).

## Result

| controller | success (unit mean) | 95% CI |
|---|---|---|
| Frozen SNN | 17.5% | [16.1, 19.0] |
| R-STDP SNN | 18.0% | [16.8, 19.4] |
| **e-prop SNN** | **27.6%** | [26.2, 29.1] |

| paired comparison | Δ | 95% CI | Holm p | TOST ±5 |
|---|---|---|---|---|
| R-STDP − Frozen | +0.5 pts | [−1.0, +1.9] | 0.51 | **equivalent** (p < 1e-4) |
| e-prop − Frozen | **+10.1 pts** | [+8.4, +11.9] | < 1e-10 | — |
| e-prop − R-STDP | +9.6 pts | [+7.8, +11.5] | < 1e-10 | — |

* **Consistency:** the e-prop gain holds on all three networks (+7.9, +13.2, +9.2 pts).
* **Sensitivity:** MDE at 80% power is **2.8 pts**, against ~13–20 pts for the old design.
* **Learning over the block** (DiD vs frozen):
  * R-STDP: +2.7 pts [−0.4, +6.0], p = 0.09;
  * e-prop: +3.5 pts [−0.7, +7.8], p = 0.11.
  * The GEE interaction slopes are borderline (R-STDP p = 0.04, e-prop p = 0.05).

**Failure composition:**

| controller | reached | static coll. | dynamic coll. | fell | timeout |
|---|---|---|---|---|---|
| Frozen | 17.5% | 17.6% | 40.6% | 4.9% | 19.4% |
| R-STDP | 18.0% | 17.8% | 40.5% | 5.0% | 18.7% |
| e-prop | 27.6% | 20.5% | 36.0% | 3.9% | **12.0%** |

## Interpretation — what we can and cannot claim yet

1. **R-STDP is now a powered, equivalence-tested null.** Under this fault it is within ±5 pts
   of frozen (TOST). The earlier "no effect" conclusion is confirmed with real power.
2. **e-prop gives a large, highly significant, replicated gain.** This reverses the earlier
   underpowered verdict: D19 had seen +7.3 pts with MDE 8.5 and called it inconclusive.
3. **But the gain is present from the first adaptation episode** (≈25% vs 19% at episode 0)
   and does not clearly grow over the block. So it is **not** slow learning across episodes.
   Candidate mechanisms:
   * (a) fast adaptation within the episode after the fault;
   * (b) generic online fine-tuning unrelated to the fault;
   * (c) weight updates acting as perturbation noise that breaks stalls (timeouts drop
     19.4% → 12.0%).
4. **Ruled out: an implementation artefact.** The e-prop controller computes its own forward
   pass in numpy. On 400 dataset observations with the same seed it gives **100% the same
   actions and identical layer rates** as the frozen PyTorch network, so the difference comes
   from the weight updates.

## Mechanism controls (sensor dropout 0.20, same 120 paired units)

Analysis: `analysis_sensor_0.2_mech.md`, figures `*_mech.*`. Snapshot CSV: `episodes_sensor_0.2_mech.csv` (5 arms, 18,000 episodes).

| arm | what it removes | success | Δ vs Frozen [95% CI] | Δ vs full e-prop |
|---|---|---|---|---|
| Frozen SNN | everything | 17.5% | — | −10.1 |
| e-prop SNN (full) | nothing | 27.6% | +10.1 [+8.3, +11.8] | — |
| **e-prop shufTD SNN** | the *timing* of the TD error (each update uses a random TD from the last 512; same magnitudes, same weight-change statistics) | **17.7%** | **+0.2 [−1.2, +1.5]**, TOST ±5 equivalent (p < 1e-4) | −9.9 [−11.6, −8.3] |
| **e-prop epreset SNN** | memory across episodes (weights, traces and critic reset at every episode end) | **24.0%** | **+6.4 [+5.2, +7.7]** | −3.7 [−1.9 … −5.5] |

**What this establishes.**

1. **Not noise.** Candidate (c), weight updates acting as stall-breaking perturbations, is ruled
   out. Same-sized updates with scrambled credit give exactly frozen performance, timeouts
   included (18.4% vs 19.4%). The gain requires TD-timed credit assignment.
2. **About two thirds is within-episode adaptation.**
   * With all learning wiped at every episode end, e-prop still gains +6.4 of the +10.1 pts.
   * The fault is present from 0.5 s, i.e. for practically the whole episode, so this
     measures adaptation to the faulted input within one episode.
   * *Erratum 2026-11-26:* an earlier version split outcomes at "8 s" (steps < 200) and
     called that "pre-fault". The onset is 0.5 s, so that split was meaningless and has been
     removed.
3. **The remaining third (+3.7 pts) accumulates across episodes** but saturates quickly. The
   block-level DiD is still not significant (e-prop +3.5 [−0.8, +7.6]).
   * Full e-prop has slightly more episodes ending within the first 8 s (13.1% vs 11.4%
     frozen). This is early failure under the fault, not "pre-fault" drift (see the erratum
     above).
   * Because the dead beams are the same in every episode, a persistent remapping *was*
     learnable across episodes. The cross-episode part is still small.
4. **The gain is fault-specific** (no-fault arm: `episodes_none_0.csv`, `analysis_none_0.md`;
   3 nets × 20 seeds = 60 units, 3,600 episodes).

   | | Frozen | e-prop | Δ [95% CI] |
   |---|---|---|---|
   | no fault | 49.6% | 51.6% | +2.0 [−0.9, +5.0], TOST ±5 **equivalent** (p = 0.028) |
   | dropout 0.20, same 60 units | 18.2% | 27.8% | +9.6 |
   | **difference (fault − no fault)** | | | **+7.6 [+4.0, +11.2]** |

   * Without a fault, e-prop does not help on average. It does add variance between units
     (SD 14.1 vs 8.6 pts), and on network 0 it is slightly worse (42.2% vs 46.3%).
   * So the gain is not generic online fine-tuning: it appears when the sensor fails.
   * The gain is also specific to the fault *type*: see the sensor-bias result below.

## Second fault type: sensor bias 3.0 (`episodes_sensor_bias_3.csv`, `analysis_sensor_bias_3.md`)

3 nets × 20 seeds = 60 units × 30 episodes (5,400 episodes); MDE 3.7 pts.

| controller | success | Δ vs Frozen [95% CI] | Holm p | TOST ±5 |
|---|---|---|---|---|
| Frozen SNN | 16.3% | — | — | — |
| R-STDP SNN | 16.1% | −0.2 [−2.2, +1.9] | 0.88 | equivalent |
| e-prop SNN | 13.4% | **−2.8 [−5.1, −0.6]** | 0.053 | equivalent (p = 0.034) |

* **e-prop does not help under sensor bias; if anything it slightly hurts.** It is worse on
  2 of 3 nets, with no learning over the block (DiD −1.0 [−7.2, +4.8]).
* **The failure modes differ by fault.**
  * Under bias, obstacles read farther than they are and episodes end in static collisions
    (48.5%). Timeouts are rare (3.6%).
  * Under dropout, e-prop's gain came largely from fewer timeouts (19.4 → 12.0%), and the
    TD-shuffle control showed that this needs correctly timed credit.
  * A TD-driven weight update can help the policy act when part of the scan goes blank. It
    cannot recalibrate a distance offset within an episode.
* **Implication.** A sensor *offset* is the case a per-ray homeostatic gain/offset adaptation
  (R3 S4; threshold adaptation, M14) should handle. That arm is the natural test.

**Thesis wording.** *"Online e-prop with a TD third
factor improves a frozen spiking navigator under LiDAR dropout by +10 pts (paired, 3 networks ×
40 seeds). A TD-shuffle control shows that the gain depends on correctly timed credit
assignment rather than on update noise. About two thirds of it is retained even when all
learning is reset after every episode (within-episode adaptation), and without a fault the rule is equivalent to no learning (±5 pts). The benefit is,
however, fault-type specific: under a LiDAR range bias, e-prop gives no gain (−2.8 pts,
equivalent to frozen within ±5)."*

Readout-only e-prop (M14) remains queued.

## Files

* `episodes_sensor_0.2_P1core.csv`: frozen snapshot of the 3-controller core (10,800 rows).
* `episodes_sensor_0.2.csv`: the live file; new arms are appended here (it also holds the M13 T5/T10 and M11 DR arms).
* `episodes_sensor_0.2_mech.csv`, `analysis_sensor_0.2_mech.md`, `fig_*_mech.png`, `learning_curves_sensor_0.2_mech.gif`: mechanism controls.
* `run_sensor_eprop_controls.log`, `run_none.log`: control runs.
* `episodes_sensor_bias_3.csv`, `analysis_sensor_bias_3.md`, `fig_*_sensor_bias_3.png`, `learning_curves_sensor_bias_3.gif`, `run_sensor_bias.log`: sensor-bias arm.
* `episodes_none_0.csv`, `analysis_none_0.md`, `fig_*_none_0.png`, `learning_curves_none_0.gif`: no-fault arm.
* `analysis_sensor_0.2_P1core.md`: full statistics.
* `fig_forest_sensor_0.2_P1core.png`, `fig_learning_curves_sensor_0.2_P1core.png`,
  `learning_curves_sensor_0.2_P1core.gif`.
* `run_sensor_part1.log`, `run_sensor.log`: the run was interrupted at 157/360 tasks when the
  session closed on 2026-11-18, and resumed on 2026-11-25. The runner skips completed
  (controller, net, seed) tasks, so no episode was run twice.
* Code: `scripts/powered_retest.py`, `scripts/powered_analysis.py`,
  `src/nmc/controllers/eprop_controls.py`.
