# P3 — R4 phase 1: first adaptation experiments on the frozen SNN v2 navigator

> **Audit caveat 2026-12-03 (W2, `../AU_experiment_audit/`).** ThreshAdapt's E1 trap-map gain (+18.6 pts success on the PC-2 re-run) is almost entirely timeouts turned into outcomes (timeouts −22.8 pts, collisions +4.5). Replays show the frozen net's trap timeouts are mostly a **standstill deadlock** (brakes at the trap mouth for 40–57 s, identical input every step); anything that drifts can break it. No "escape when stuck" / small-noise baseline was run, so the trap result shows ThreshAdapt breaks deadlocks, not that it learns the map. The 5 sliding-door layouts respond to no arm (incl. the ceiling). Numbers unchanged; interpretation pending the baseline track (W2).

**Date:** 2026-11-26 → 27 · **Part of:** R4 phase 1 (`../R4_experiment_design/README.md`) ·
**Builds on:** `../P2_snn_v2/` (SNN v2, ported controllers, runner), `../R4_shifts/` (E1 layouts,
E2 / E3 shifts), `../P1_powered_retest/` (protocol, statistics) · **Status:** η calibration,
E1, E2 (steer_bias, cmd_latency), E3 (lidar_yaw), mechanism controls and the no-shift pair done.
**Pending:** the DR-frozen and offline-retrain-ceiling arms (they need training), so every result
is "vs frozen", and the "adapts" half "Δ vs DR-frozen ≥ 0" is open. Nothing here is committed.

![learning curves](learning_curves_p3.gif)

*Success per adaptation episode (5-episode rolling mean over units). Weights and thresholds persist
across the 30 episodes of a unit. Static version with bootstrap bands: `fig_learning_curves_p3.png`.
Generator: `scripts/p3_figures.py curves`.*

| E1 layout 114, net 2: Frozen vs threshold adaptation, episode 1 vs episode 30 |
|---|
| ![E1](gif_e1_ep1_vs_ep30_31003_net2.gif) |

*A real replay of one E1 unit (layout 114 = U cul-de-sac, unit seed 31003, env seeds seed·100 + ep).
Frozen: 0 / 30 successes. ThreshAdapt: 29 / 30, failing only in episode 1. The replay reproduces the
CSV rows exactly (checked). **This is one of the best units, not a typical one**: the per-layout
table in §3 shows ThreshAdapt helps the U-traps, end gaps and one V funnel, but not the sliding
doors or zigzags. Generator: `scripts/p3_figures.py trap "ThreshAdapt SNNv2" 2 31003`.*

## TL;DR

1. **η calibration, screening data only, frozen before any evaluation episode.** The choice is in
   `eta_choice.json`, with its sha256 taken before the main runs and still matching at the end.
   * e-prop: input η 0.077, readout η 0.0027 (one third of the way, in log space, from P1's
     η 0.005 to the P1-matched η).
   * R-STDP: η 0.005 (10× below P1's 0.05; P1's value destroys no-shift performance on SNN v2,
     −44 pts).
   * Threshold adaptation: η 2⁻¹⁰ (4× below the M14 default; the default costs −10 pts with no
     shift). This is the edge of the grid (see the caveats).
   * Anchor 0.005 kept: the weaker anchor 0.0005 was worse on screening.
   * The same parameters are used for every shift.
2. **No arm meets the pre-registered E1 "learns" criterion**, which is about slow learning across
   episodes. e-prop and R-STDP are flat (DiD −0.5 and +0.3 pts).
3. **Threshold adaptation still solves many more traps.** E1 success goes from 28.3% to 48.2%
   (**+19.9 pts [+12.4, +27.6]**, Holm p < 1e-4, consistent on all 3 nets). Its DiD is +7.5
   [−0.0, +15.3], Holm p 0.16, so the criterion is not met. Its GEE slope interaction is +0.46
   (p 0.03).
   * Mechanism (exploratory controls, §5): the gain turns timeouts (26.5 → 4.2%) into successes.
   * It needs neuron-specific homeostasis: shuffling the threshold shifts across neurons leaves
     +2.9.
   * About two thirds of it needs threshold state carried across episodes: with a reset at every
     episode it is +7.0. That carry-over saturates within a few episodes, so a last-10 vs first-10
     DiD cannot see it.
4. **E2 / E3: one arm × shift beats frozen, and it is small.** Threshold adaptation under command
   latency gives **+3.5 pts [+1.9, +5.2]** (Holm p 1e-4; 3 / 3 nets positive).
   * Within an episode: the per-episode reset keeps it all, +4.2.
   * Neuron-specific: the shuffle leaves +0.9.
   * Shift-specific: with no shift ThreshAdapt is equivalent to frozen (+1.5, TOST p 1e-4). The
     difference, shift minus no shift, is +3.0 [+0.3, +5.7], p 0.036.
   * Whether it beats a DR-frozen net is **pending**.
5. **Everything else is null or harmful.**
   * e-prop is equivalent to frozen (TOST ±5) under all three shifts.
   * R-STDP is equivalent under latency and yaw, and **−4.3** under steer bias.
   * Threshold adaptation is **−25.8 pts** under steer bias: static collisions rise from 26% to 50%,
     from the first episode on.
   * LiDAR mount yaw: all three arms are within ±2 pts of frozen.
   * H1′ predicted the reverse pattern for the calibration-type shifts (homeostasis should fix yaw
     and bias). It does not.

## 1. Design

| item | setting |
|---|---|
| network | frozen SNN v2, 3 training seeds (`assets/snn_v2/snn_v2_seed{0,1,2}.pt`, `../P2_snn_v2/`) |
| arms | Frozen SNNv2 · e-prop SNNv2 · R-STDP SNNv2 · ThreshAdapt SNNv2 (classes in `src/nmc/controllers/snn_v2.py`; parameters from `eta_choice.json`) |
| E1 | 20 layouts (`trap_layouts.E1_LAYOUTS`) × 3 nets = **60 units**. Unit seed 31000 + layout index, env seed seed·100 + ep: the same trap every episode, start jitter and door phase vary. |
| E2 / E3 | `steer_bias` 0.7 rad/s, `cmd_latency` 25 steps (1 s), `lidar_yaw` 30° (`p2_shifts.R4_CHOSEN`), onset 3 s. 3 nets × seeds 8000–8039 = **120 units** per shift, random maps (seed·100 + ep). |
| no-shift pair | Frozen vs ThreshAdapt, 3 nets × seeds 8000–8019 = 60 units (the same units as the first 20 seeds of each shift) |
| episodes | 30 per unit, plastic state persisting across them. Env seeds identical for every arm, so the design is **paired**. |
| total | 50,400 main episodes (E1 7,200 + 3 × 14,400) + 14,400 control / no-shift + 10,800 calibration = **75,600 episodes** |
| analysis | `scripts/p2_analysis.py` (P1 statistics) → `analysis_<exp>.md`. `scripts/p3_analysis.py` → `criteria_<exp>.md`: the pre-registered criteria, with Holm across this experiment's 3 plastic arms for Δ **and** for DiD, a GEE {Frozen, arm} slope interaction, TOST ±5, per net and per layout. |
| seeds never overlap | screening: trap env seeds 6,000,000+, no shift 5,000,000+, R4 screen 50000–50019 / 60000–60029. Evaluation: 3,100,000+ (E1), 800,000+ (E2 / E3). |

**Pre-registered criteria** (R4 §5, unchanged):
* E1: an arm *learns* iff DiD vs Frozen > 0 with Holm p < 0.05 **and** the GEE slope interaction
  > 0.
* E2 / E3: an arm *adapts* iff Δ vs Frozen > 0 (Holm p < 0.05) **and** Δ vs DR-frozen ≥ 0. The
  second half is pending.
* Controls for any arm that wins.

## 2. η calibration (pre-registration step; `eta_calibration.md`, `eta_choice.json`)

**Protocol.** The rule was written into `eta_choice.json` before any screening episode.
* **Screening units:**
  * E1-type task: 12 trap layouts **not** in E1_LAYOUTS, with no signature duplicate of an E1
    layout (ids 12, 119, 122, 128 on net 0; 118, 80, 39, 82 on net 1; 123, 124, 55, 102 on net 2).
    These cover U, end gap, sliding door, zigzag and V. Unit seeds 60000–60011.
  * No shift: 3 nets × seeds 50000–50003.
  * 30 episodes per unit, so 360 episodes per arm and task.
  * I used 12 units over all 3 nets instead of "1 net × 10 units", so the choice is not tied to
    one net. The cost is the same.
* **Stage A.** Drop grid values whose no-shift success is more than 10 pts below Frozen. Among the
  rest, pick the one with the highest E1-type success; ties go to the smaller η.
* **Stage B** (e-prop, R-STDP): at the stage-A η, replace the elastic anchor 0.005 by 0.0005 only
  if E1-type success is strictly higher and no shift is not destroyed. Why: the anchor erases
  weight changes within about 200 decisions (8 s), which would rule out cross-episode memory by
  construction.

| rule | grid (screening E1-type success / no-shift Δ vs Frozen) | chosen |
|---|---|---|
| Frozen | 50.6% / (87.2%) | — |
| e-prop (input η, readout η) | P1 (0.005, 0.005): 46.7% / −1.1 · **t1 (0.077, 0.0027): 48.1% / +0.8** · t2 (1.19, 0.0015): 45.0% / −1.4 · P1-matched (18.4, 7.8e−4): 28.1% / **−17.5** (excluded) | t1 |
| R-STDP η | 0.0005: 44.4% / −0.8 · **0.005: 46.1% / −1.4** · 0.05 (P1): 23.3% / **−43.9** (excl.) · 0.5: 0.3% / **−85.0** (excl.) | 0.005 |
| ThreshAdapt η (λ = 2⁻⁸ fixed) | **2⁻¹⁰: 63.6% / −0.6** · 2⁻⁸ (M14): 58.6% / **−10.3** (excl.) · 2⁻⁶: 49.2% / −42.2 (excl.) · 2⁻⁴: 21.1% / −54.2 (excl.) | 2⁻¹⁰ |
| stage B, anchor 0.0005 | e-prop t1: 43.3% (vs 48.1%) → kept 0.005 · R-STDP 0.005: 40.6% (vs 46.1%), no shift −9.7 → kept 0.005 | — |

**Frozen parameters** (all shifts, controls and the no-shift pair):
* e-prop: `eta_layers {0: 0.07719, -1: 0.002694}`, anchor 0.005, layers input + readout.
* R-STDP: `eta 0.005`, anchor 0.005, layers input + readout.
* ThreshAdapt: `eta 2^-10`, the other M14 defaults unchanged.

Even on screening, no synaptic η beat Frozen on the trap task. The one rule with a screening gain
was threshold adaptation at the smallest η (+13 [−0.6, +28]).

## 3. E1 — repeated trap map (`criteria_e1.md`, `analysis_e1.md`)

60 units × 4 arms × 30 episodes = 7,200 episodes; MDE 7.7 pts (per-unit success is very
heterogeneous).

| arm | success [95% CI] | Δ vs Frozen [95% CI] | Holm p | first 10 → last 10 | DiD vs Frozen [95% CI] | DiD Holm p | GEE slope interaction, p | verdict |
|---|---|---|---|---|---|---|---|---|
| Frozen | 28.3% [23.7, 33.1] | — | — | 30.0 → 28.3% | — | — | (Frozen slope −0.17) | — |
| e-prop | 30.4% [25.2, 35.8] | +2.1 [+0.2, +4.1] | 0.095 | 31.3 → 29.2% | −0.5 [−5.2, +4.0] | 1.00 | −0.00, p 1.00 | does not learn |
| R-STDP | 32.2% [27.0, 37.6] | +3.8 [−0.1, +7.4] | 0.095 | 32.7 → 31.3% | +0.3 [−5.7, +6.5] | 1.00 | +0.00, p 0.99 | does not learn |
| **ThreshAdapt** | **48.2%** [39.7, 56.8] | **+19.9 [+12.4, +27.6]** | **< 1e-4** | 45.7 → 51.5% | +7.5 [−0.0, +15.3] | 0.16 | +0.46 [+0.04, +0.87], p 0.03 | **does not learn** (criterion), large Δ |

* Per net, ThreshAdapt − Frozen: +23.3, +22.8, +13.5. e-prop: +0.8, +5.5, +0.0. R-STDP: −0.5,
  +7.0, +5.0.
* Failure composition, Frozen → ThreshAdapt:
  * timeouts 26.5 → **4.2%**;
  * static collisions 29.9 → 31.9%;
  * dynamic collisions 13.3 → 14.2%.
  * ThreshAdapt breaks the oscillation at walls and end gaps that otherwise runs to the 60 s
    timeout. e-prop leaves the failure mix unchanged (timeouts 24.8%). *Erratum 2026-11-27 (W1):
    this line previously said R-STDP does too; from `episodes_e1.csv`, R-STDP timeouts are 20.3% vs
    Frozen 26.5% (static collisions 33.2 vs 29.9%), a partial shift that its n.s. +3.8 pts reflects.*
* By layout, ThreshAdapt − Frozen success:
  * Large on the U cul-de-sacs (115 +41, 64 +45, 114 +72, 11 +38, 116 +19, 67 +19), the end gaps
    121 / 120 / 17 (+48 / +46 / +35) and V 134 (+38).
  * About zero or negative on all 5 sliding doors (−7 … +6), the zigzags (−3, +2), end gaps 75 / 79
    (+5, 0) and V 132 (+4).
  * Those are exactly the traps whose failure is a dynamic collision (door) or a static collision
    in a narrow passage. Homeostatic thresholds cannot fix those, and no arm does.

## 4. E2 / E3 — body and sensor shifts (`criteria_<shift>.md`, `analysis_<shift>.md`)

120 units × 4 arms × 30 episodes per shift; MDE 2.3–2.5 pts.

| shift | Frozen | e-prop Δ [95% CI] | R-STDP Δ | ThreshAdapt Δ | DiD (any arm) |
|---|---|---|---|---|---|
| E2a steer_bias 0.7 rad/s | 47.0% | −0.1 [−1.2, +1.0], **≡** (TOST p < 1e-4) | **−4.3 [−5.9, −2.9]**, Holm p < 1e-4 | **−25.8 [−27.5, −24.2]**, Holm p < 1e-4 | all n.s. (−3.6 … +0.7) |
| E2c cmd_latency 1 s | 49.4% | +0.6 [−0.6, +1.8], **≡** | +0.2 [−1.4, +1.8], **≡** | **+3.5 [+1.9, +5.2]**, Holm p 1e-4 (also TOST p 0.04: the gain is < 5 pts) | all n.s. (−1.4 … −0.5) |
| E3a lidar_yaw 30° | 53.6% | +1.0 [−0.1, +2.1], **≡** | +1.5 [−0.0, +3.0], **≡** | +0.4 [−1.1, +1.9], **≡** | all n.s. |

≡ = equivalent to frozen within ±5 pts (TOST p < 0.05).

* **cmd_latency, ThreshAdapt:**
  * Positive on all 3 nets (+5.1, +3.2, +2.3).
  * Failures, Frozen → ThreshAdapt: static collisions 22.2 → 20.5%, dynamic 26.5 → 25.5%.
  * It meets the first half of the "adapts" criterion. The DR half and % of ceiling are pending.
* **steer_bias, ThreshAdapt:**
  * Static collisions 26 → 50%.
  * The deficit is present from the first episode (curve above), i.e. it builds within an episode
    after the 3 s onset. It is consistent across nets (−22, −32, −24).
  * Likely cause, a hypothesis not tested here: the permanent rotation raises event-driven layer-1
    activity, the rule raises thresholds, and the net becomes less responsive to near obstacles.
    Under steer bias homeostasis is harmful, not neutral.
* **No cross-episode learning** in any arm × shift (DiD CIs all include 0).

## 5. Mechanism controls and the no-shift pair (`criteria_mech_*.md`, `criteria_none.md`)

Controls run on the same units as the full arm, paired. Per protocol, ThreshAdapt wins only under
cmd_latency, so its per-episode reset is the pre-registered control there. The neuron-shuffle
control everywhere, and both controls on E1, are **exploratory**. They were chosen after seeing
the results (`followup.json`).
* **epreset** = thresholds and rate estimates reset at the end of every episode.
* **shufneuron** = the M14 rule runs unchanged, but the shift computed for neuron j is applied to
  neuron perm(j). Same magnitudes and timing, neuron-specific homeostasis destroyed; the threshold
  analogue of e-prop's TD-shuffle.
* New classes in `snn_v2.py`; shufneuron at η 0 is bit-identical to Frozen (checked).

| | E1 Δ vs Frozen | E1 timeouts | cmd_latency Δ vs Frozen |
|---|---|---|---|
| ThreshAdapt (full) | **+19.9 [+12.2, +27.8]** | 4.2% | **+3.5 [+1.9, +5.2]** |
| ThreshAdapt epreset (no memory across episodes) | +7.0 [+2.2, +12.2] (full − epreset: **+12.9 [+6.4, +19.9]**, p 4e-4) | 4.9% (static coll. 44.7%) | **+4.2 [+2.9, +5.7]** (full − epreset: −0.7 [−2.2, +0.8]) |
| ThreshAdapt shufneuron (same-size, wrong-neuron shifts) | +2.9 [−0.1, +6.0] (full − shuf: **+17.0 [+9.6, +24.6]**) | 22.9% | +0.9 [−0.4, +2.2], ≡ (full − shuf: **+2.6 [+1.1, +4.2]**, p 0.001) |

**No-shift pair** (60 units): Frozen 80.4%, ThreshAdapt 81.9%, Δ +1.5 [−0.2, +3.1], **equivalent**
(TOST p 1e-4). The cmd_latency gain on the same 60 units is +4.5, so shift minus no shift =
**+3.0 [+0.3, +5.7]**, p 0.036. The gain is shift-specific, not a generic improvement.

**What this establishes.**
1. **Not perturbation.** In both settings the gain needs the neuron-specific homeostatic mapping.
   Shifts of the same size on the wrong neurons give (almost) nothing, and the E1 timeouts stay at
   23%. This rules out the "stall-breaking noise" explanation (P1's candidate (c)) for ThreshAdapt.
2. **E1 is a memory effect, but a fast one.**
   * Episode 0 is identical for the full and the reset arm (same initial state; checked: equal
     steps in 60 / 60 units).
   * The full arm's extra +12.9 pts therefore comes from thresholds carried over from earlier
     episodes on the same map. The reset arm escapes the stall too (timeouts 4.9%), but then hits
     the wall (static collisions 45%).
   * The carried state reaches ~90% of its plateau within the first episode (mean |Δθ|, layer 1:
     0.026 after episode 0, 0.030 by episode 4; weightlog), so the gain is in place from about
     episode 2.
   * That is why the pre-registered last-10 vs first-10 DiD misses most of it. It is a correct
     *null for slow learning*, but not a null for adaptation.
3. **The cmd_latency gain is within-episode** (reset ≥ full), shift-specific, and small (< 5 pts by
   TOST).

## 6. Mechanism × shift matrix so far (Δ success vs Frozen, pts, paired 95% CI)

| mechanism ↓ / shift → | E1 repeated trap | E2a steer bias | E2c cmd latency | E3a mount yaw | P2 pilot: dropout 0.20 (30 units) |
|---|---|---|---|---|---|
| e-prop (synaptic, TD) | +2.1 [+0.2, +4.1] n.s.; no learning | −0.1 ≡ | +0.6 ≡ | +1.0 ≡ | −0.4 ≡ (η P1) / −14.4 (matched η) |
| R-STDP (synaptic, TD) | +3.8 [−0.1, +7.4] n.s.; no learning | **−4.3** | +0.2 ≡ | +1.5 ≡ | — |
| ThreshAdapt (homeostatic) | **+19.9** (fast cross-episode carry-over + within-episode; neuron-specific); DiD criterion not met | **−25.8** | **+3.5** (within-episode, neuron-specific, shift-specific) | +0.4 ≡ | — |
| DR-frozen / offline retrain | pending (training) | pending | pending | pending | — |

**Reading against H1′.**
* H1′ predicted:
  * synaptic three-factor plasticity fixes task / credit changes (the repeated trap);
  * homeostatic adaptation fixes calibration changes (mount yaw, bias).
* The data show the opposite on both counts:
  * On SNN v2, at learning rates that do not damage the net, TD-driven synaptic plasticity
    (e-prop, R-STDP) does not learn the trap and does not compensate any shift. It is equivalent
    to frozen in 4 / 4 settings for e-prop, and R-STDP is mildly harmful under steer bias.
  * Homeostatic threshold adaptation is the only mechanism with effects, both large and
    sign-dependent on the shift:
    * strongly helpful on wall traps (it turns stalls into progress);
    * slightly helpful under latency;
    * neutral under mount yaw (a per-neuron threshold cannot rotate the input);
    * strongly harmful under steer bias.
* A thesis claim has to be shift-specific, and it must come with the steer-bias harm.

## 7. Caveats

* **DR-frozen and ceiling arms are pending.** No E2 / E3 result can be called "adapts" in the R4
  sense yet. For E1, a DR-style control would be a net trained with wall layouts. The R4 shift
  README already warns that disc-chain walls are out of the training distribution, so part of the
  ThreshAdapt E1 gain may be "adapt to unfamiliar input statistics (dense walls)" rather than "learn
  the trap". The per-layout pattern (U and end gaps yes, doors no) and the stall → progress failure
  shift fit that reading.
* **ThreshAdapt η sits at the edge of its grid (2⁻¹⁰).** The M14 default (2⁻⁸) already costs
  10 pts with no shift. A smaller η might be better or worse. Per protocol the grid was not
  extended after seeing the results.
* E1 has an MDE of 7.7 pts, so a slow-learning DiD of a few pts could be missed. The DiD of
  ThreshAdapt (+7.5, Holm p 0.16) is borderline.
* The exploratory E1 controls and the neuron-shuffle controls were chosen after the main results
  (`followup.json`). The cmd_latency per-episode reset and the no-shift pair were pre-registered.
* The E2 / E3 Frozen success on evaluation seeds (47–54%) is a bit above the R4 screen (43–47%,
  20 seeds) for the same severities. That is regression to the mean; the paired design is
  unaffected.
* Bootstrap CIs differ in the last digit between `criteria_e1.md` and `criteria_mech_e1.md` (a
  different RNG draw order). The primary E1 numbers are those in `criteria_e1.md`.

## 8. Files

| file | content |
|---|---|
| `eta_choice.json`, `eta_choice.sha256` | protocol, grids, stage A / B results, **frozen parameters**; sha256 taken 2026-11-26 20:15 before any evaluation episode (still matching) |
| `eta_calibration.md` | screening tables (13 arms + stage B) |
| `followup.json` | post-hoc choices: no-shift arm, mechanism arms (exploratory flags) |
| `episodes_<exp>.csv` | one row per episode (P2 runner columns): `calib_trap`, `calib_none`, `calib_anchor_{trap,none}`, `e1`, `steer_bias`, `cmd_latency`, `lidar_yaw`, `mech_e1`, `mech_cmd_latency`, `none`. `*_merged.csv` = control rows + the main arms' rows on the same units (derived, analysis input). |
| `criteria_<exp>.md`, `summary_<exp>.json` | pre-registered criteria, per net, per layout (E1), control − full contrasts, shift-specificity (`none`) |
| `analysis_<exp>.md`, `fig_forest_*.png`, `fig_learning_curves_*.png`, `learning_curves_*.gif` | the standard P1 statistics (`scripts/p2_analysis.py`) |
| `fig_learning_curves_p3.png`, `learning_curves_p3.gif` (68 KB) | combined learning curves |
| `gif_e1_ep1_vs_ep30_31003_net2.gif` (281 KB) | E1 replay: Frozen vs ThreshAdapt, episode 1 vs 30 |
| `weightlog/<exp>/` | per episode: ‖W − W0‖ / ‖W0‖ per plastic layer, TD magnitude, or threshold-shift statistics |
| `run_*.json`, `run_*.log` | exact arms / units / parameters per experiment; run logs |
| `scripts/p3_runner.py` | resumable queue over experiments (episode loop = `p2_runner.run_task`, unchanged); a task = (arm, net, seed), written atomically on completion |
| `scripts/p3_eta_choose.py` | applies the pre-declared selection rule (stage a / b) |
| `scripts/p3_analysis.py` | criteria analysis (+ calls `p2_analysis.py`) |
| `scripts/p3_figures.py` | combined curves GIF; E1 replay GIF (re-drives the controller, checks it against the CSV) |
| `src/nmc/controllers/snn_v2.py` | **additive only**: `ThreshAdaptSNNv2EpReset`, `ThreshAdaptSNNv2ShufNeuron` + 2 registry entries (`git diff` shows 0 deleted lines; existing classes and defaults untouched) |

Reproduce:
1. `python scripts/p3_runner.py --exp calib_trap,calib_none`, then `p3_eta_choose.py --stage a`.
2. `--exp calib_anchor_trap,calib_anchor_none`, then `--stage b`.
3. `--exp e1,steer_bias,cmd_latency,lidar_yaw`.
4. `--exp mech_e1,mech_cmd_latency,none`.
5. `python scripts/p3_analysis.py --exp <exp>` (`--exp none --shift cmd_latency`), then
   `python scripts/p3_figures.py curves`.

All runs were 14 workers, 1 thread each, `KMP_DUPLICATE_LIB_OK=TRUE`. Wall time: calibration 72 min,
main 222 min, follow-up 40 min.
