# P4 — R4 phase 1 closed: DR-frozen and offline-retrain-ceiling arms (Track B)

> **Audit caveat 2026-12-03 (W2, `../AU_experiment_audit/`).** (1) E1 "adapts"/"% of ceiling" for ThreshAdapt is mostly timeouts → outcomes; frozen trap timeouts are standstill deadlocks (see P3 caveat) — an escape/noise baseline is missing. (2) The 5 sliding-door layouts respond to no arm, incl. the trap ceiling (door disc side-swipes the robot), so they add noise to E1 and to the ceiling fraction. (3) ~90 % of no-shift failures are moving-obstacle collisions in every arm (avoidable in counterfactual replays), a floor that dilutes all contrasts. Numbers unchanged.

**Date:** 2026-11-27 · **Part of:** R4 phase 1 (`../R4_experiment_design/README.md` §4–§6) ·
**Builds on:** `../P3_adaptation/` (phase-1 units, hash-locked η), `../P2_snn_v2/` (SNN v2),
`../T2_student_v2/` (recipe), `../R4_shifts/` (shifts, E1 layouts) · **Machine:** PC 2 (Linux,
Python 3.11, torch 2.11 CUDA, **MuJoCo 3.17.0**, recorded in every `run_*.json`) · **Status:**
done (training, 61,200 evaluation episodes = 28,800 PC-2 reference re-runs + 32,400 new-arm episodes, plus 2,700 sanity episodes; analysis, figures). Committed in 00dd841. *(Erratum 2026-12-03, W2: the header said "103,200 evaluation episodes", which no file supports; recounted from the per-run CSVs — `analysis/*_merged.csv` are concatenations of the same rows.)*

![success](fig_p4_success.png)

| E1 layout 11 (U cul-de-sac), net 0, episode 30 | E1 layout 79 (end gap), net 2, episode 30 |
|---|---|
| ![l11](gif_e1_layout11_net0_ep30.gif) | ![l79](gif_e1_layout79_net2_ep30.gif) |

*Real replays (each arm re-driven through episodes 1–30 of the unit with its plastic state carried; every
replay reproduces its CSV rows, checked by `scripts/p4_figures.py replay`). The two units were **picked
after seeing the per-layout table** to illustrate the complementary pattern (§4.1); they are not typical
units. Left: ThreshAdapt escapes the U, DR-frozen does not. Right: DR-frozen finds the far gap,
ThreshAdapt does not. The ceiling (offline-retrained on disjoint trap layouts) solves both.*

## TL;DR

1. **Training done as pre-registered** (`dr_distribution.md`, sha256 `d98bd0b9…` recorded at 17:50,
   before any training data). DR-frozen SNN v2 (3 seeds) = the SNN v2 recipe with 1,000 extra
   episodes from a written DR distribution (steer_bias / cmd_latency / lidar_yaw at 0–1.2× the
   evaluation severity, random sign and onset, 154 disjoint training trap layouts, the original
   fault mix, clean): 600 DR episodes per net (400 shared + 200 own DAgger). Ceilings (3 seeds × 4) = SNN v2 warm-started and fine-tuned with 2 SNN-driven
   DAgger rounds on the fixed evaluation shift (or on the disjoint training traps). Labels come from
   a **shift-aware MPC teacher** (the nominal teacher drops to 65% under steer_bias and latency; the
   aware one reaches 95–100%).
2. **Replication on PC 2.** The Frozen / ThreshAdapt re-runs reproduce the archived P3 aggregates
   within ±2.2 pts in all 10 arm × experiment cells (TOST ±5 equivalent in 9 / 10; E1 ThreshAdapt
   −2.2 [−8.0, +2.7], TOST p 0.16), and the ThreshAdapt − Frozen effects within ±1.8 pts. Only
   2–23% of episodes are identical, so cross-platform equality is distributional, not bitwise.
3. **Pre-registered "adapts" (R4 §5), ThreshAdapt:**
   * **cmd_latency: adapts.** Δ vs Frozen +3.6 [+2.1, +5.0] (Holm p < 1e-4), Δ vs DR-frozen
     **+2.2 [+0.7, +3.7]** (p 0.006, positive on 3 / 3 nets). It recovers **50% [33, 66]** of the
     ceiling gap (ceiling − Frozen = +7.2 [+5.6, +8.8]).
   * steer_bias: does not adapt (−25.1 vs Frozen, −25.5 vs DR; −107% of the ceiling gap).
   * lidar_yaw: does not adapt (−0.4, equivalent to Frozen and to DR-frozen by TOST ±5; −3% of the
     ceiling gap of +13.6).
4. **The DR-frozen control is weak under the E2 / E3 shifts**: +0.4 (steer_bias), +1.4 (latency),
   −0.6 (yaw) vs Frozen, all within ±2 pts and TOST-equivalent, while the offline ceilings gain
   +23.5 / +7.2 / +13.6. So "≥ DR-frozen" is an easy bar here (§6 caveat 1). DR costs −1.7 with no
   shift (TOST-equivalent) and −4.7 [−8.4, −0.9] on the trained fault mix (not a collapse).
5. **E1 out-of-distribution caveat, answered:** walls are learnable offline from disjoint layouts —
   the trap ceiling reaches **77.8% (+50.4 vs Frozen)**, so most of SNN v2's E1 deficit is a
   training-distribution gap. A DR net that saw some walls (50–57 trap-layout episodes per net) gains only
   **+8.3 [+0.7, +16.3]**, i.e. 17% of the ceiling gap, **not** ThreshAdapt's +18.6 (37% of it);
   ThreshAdapt − DR = +10.2 [−0.4, +21.3] (p 0.075, positive on 3 / 3 nets). The two help on
   **different layouts**: DR on the end gaps, ThreshAdapt on the U cul-de-sacs. Exploratory:
   ThreshAdapt on top of DR adds +5.3 [−0.5, +11.2] (n.s.) on E1 and +1.8 [+0.5, +3.2] on latency.

## 1. Question and design

R4 §5 pre-registered that an arm *adapts* (E2 / E3) iff **Δ vs Frozen > 0 (Holm p < 0.05) and Δ vs
DR-frozen ≥ 0**, and that the **% of the offline-retrain ceiling recovered** = (arm − Frozen) /
(ceiling − Frozen) is reported. P3 could only evaluate the first half. P4 trains the two missing arms
and evaluates everything on the identical phase-1 units.

| item | setting |
|---|---|
| units | exactly P3's (`scripts/p3_runner.py`): E1 20 layouts × 3 nets = 60 units (seeds 31000+, env seeds 3,100,000+); steer_bias 0.7 rad/s, cmd_latency 25 steps, lidar_yaw 30° (onset 3 s) × 3 nets × seeds 8000–8039 = 120 units each (env 800,000+); no shift 3 nets × 8000–8019 = 60 units; 30 episodes per unit, plastic state carried |
| reference arms (re-run on PC 2) | Frozen SNNv2, ThreshAdapt SNNv2 (η 2⁻¹⁰ from the hash-locked `eta_choice.json`, not modified) |
| new arms | **DR-frozen** `Frozen SNNv2@DR` (net n = DR training seed n); **ceiling** `Frozen SNNv2@ceil` (per shift; E1: trap ceiling); exploratory `ThreshAdapt SNNv2@DR` (E1, cmd_latency), with clean-rate statistics recomputed for the DR nets by the identical calibration procedure |
| pairing | net n of every arm uses training seed n; arms share units, env seeds and onsets. Archived PC-1 rows are **never** paired with PC-2 rows (debug-log 2026-11-27 cross-platform) |
| episodes | reference 28,800 + new 32,400 = **61,200** main episodes; + 2,700 sanity (fault protocol); + training collection 4,200 (+ 120 teacher check) |
| statistics | `scripts/p4_analysis.py` → `analysis/criteria_p4.md`: `p3_analysis.analyse` (paired t on unit means, Holm across {ThreshAdapt, DR, ceiling} per experiment, Wilcoxon, bootstrap 95% CI, TOST ±5, DiD, GEE slope interaction), the same with DR-frozen as reference, % of ceiling with a paired bootstrap of the ratio of means; plus `p2_analysis.py` (P1 outputs) per experiment in `analysis/<exp>/` |

## 2. Training (pre-registered in `dr_distribution.md`)

### 2.1 DR distribution (summary; the hashed file is authoritative)

Per DR episode one condition: clean 0.15 · original SNN v2 fault mix 0.15 · steer_bias 0.20
(|b| ~ U(0, 0.84) rad/s, random sign) · cmd_latency 0.20 (U(0, 30) decisions) · lidar_yaw 0.20 (|θ| ~ U(0, 36)°,
random sign) · training trap layout 0.10 (uniform over 154). Shift onsets U(0, 10) s. DR-frozen = SNN v2
recipe (base from scratch 12 epochs on rounds 0–9 + 400 shared teacher-driven DR episodes, then 2
SNN-driven DAgger rounds of 100 DR episodes, fine-tune 4 epochs each). Realised over the 1,000 DR
episodes (all DR rounds, 3 nets): clean 143, faults 158, steer_bias 192, cmd_latency 218, lidar_yaw 207, trap 82.
Per DR net: 600 DR episodes (400 shared + 200 own) of 1,775 training episodes (34%; the other 1,175 are
rounds 0–9 incl. the re-corrupted copies of round 0); trap-layout episodes per net 57 / 55 / 50.

**Training trap layouts** (`train_layouts.md`): 154 layouts, ids 1000–1153; no template instance of an
E1 or screening layout **under any of the 8 symmetries** (14 instances excluded), no signature
duplicates, geometric checks pass.

**Seeds**: collection env seeds 9,400,000–9,822,099 (+ teacher check 9,980,000–9,983,019); disjoint from
E1 3.1 M, E2/E3 0.8 M, screening 50,000–60,029 / 5 M / 6 M, fault eval 30,000–30,149, T2 20,000–182,099.

### 2.2 Labels: shift-aware MPC teacher (`teacher_check.md`)

| condition (20 teacher-driven episodes) | nominal T1 MPC | shift-aware MPC |
|---|---|---|
| steer_bias 0.7 | 65% | **95%** |
| cmd_latency 25 | 65% | **100%** |
| lidar_yaw 30° | (teacher unaffected) | 100% |
| training trap layouts | — | 95% |

Steer bias: per-action yaw rates W(a, b) identified (`sysid_steer.json`; W shifts ≈ 1.13 b, speeds
unchanged). Latency: every candidate is prefixed with the walker's already-queued actions
(privileged), so the label is the best action to issue now.

### 2.3 Outcome per net

| net | offline best-val acc | on-policy success while collecting (round 1 → round 2) | fault protocol (150 seeds) | no-shift units (Δ vs Frozen) |
|---|---|---|---|---|
| SNN v2 seeds 0 / 1 / 2 (reference, re-run on PC 2) | — | — | 80.7 / 80.0 / 84.7% (81.8) | — |
| DR seeds 0 / 1 / 2 | 0.710 / 0.737 / 0.715 | DR mix: 63→72 / 68→78 / 59→69% | 80.0 / 74.7 / 76.7% (77.1; Δ −4.7 [−8.4, −0.9]) | −2.3 / −1.2 / −1.7 (pooled −1.7 [−3.4, −0.0], TOST p 0.0002) |
| ceiling steer_bias | 0.692 / 0.680 / 0.690 | 50→66 / 41→59 / 56→65% | 75.3 (Δ −6.4) | — |
| ceiling cmd_latency | 0.685 / 0.690 / 0.694 | 39→53 / 53→49 / 56→54% | 76.9 (Δ −4.9) | — |
| ceiling lidar_yaw | 0.703 / 0.707 / 0.710 | 50→61 / 41→60 / 61→60% | 78.0 (Δ −3.8) | — |
| ceiling trap | 0.681 / 0.685 / 0.697 | 27→64 / 43→36 / 38→60% | 78.9 (Δ −2.9) | — |

(on-policy round 1 is driven by the base / SNN v2 net, round 2 by the first fine-tune; 100 episodes each.)
Full fault-family table: `sanity/sanity_faults.md`. **No collapse**: the DR nets lose ~5 pts on the
trained fault mix (mostly range loss, 68% vs 83%, n = 19 per net) and are equivalent with no shift.

**Watched episodes** (`scripts/p4_figures.py stills` / `replay`, each replay matches its CSV rows):
DR net 1 on end gap 121 (wall-following to the far gap, goal at 58.5 s); ceiling nets: steer_bias net 0
(seed 8000 ep 1), cmd_latency net 0, lidar_yaw net 1, trap net 1 (layout 115) — §4.4; plus the two GIFs.

## 3. Replication check: PC 2 re-run vs archived P3 (PC 1, Windows)

Same units, same seeds, same code; different platform. Not paired with anything (distributional only).
Source: `analysis/criteria_p4.md`, `analysis/replication.json`.

| exp | arm | PC 1 (P3) | PC 2 | PC2 − PC1 [95% CI] | TOST ±5 p | identical episodes |
|---|---|---|---|---|---|---|
| E1 | Frozen | 28.3% | 27.4% | −0.9 [−2.6, +0.8] | < 1e-4 | 22.7% |
| E1 | ThreshAdapt | 48.2% | 46.0% | −2.2 [−8.0, +2.7] | 0.16 | 2.1% |
| steer_bias | Frozen | 47.0% | 46.4% | −0.6 [−1.9, +0.6] | < 1e-4 | 9.5% |
| steer_bias | ThreshAdapt | 21.2% | 21.3% | +0.1 [−1.0, +1.1] | < 1e-4 | 3.4% |
| cmd_latency | Frozen | 49.4% | 49.7% | +0.4 [−0.7, +1.5] | < 1e-4 | 10.4% |
| cmd_latency | ThreshAdapt | 52.9% | 53.3% | +0.4 [−1.1, +1.9] | < 1e-4 | 3.4% |
| lidar_yaw | Frozen | 53.6% | 53.9% | +0.3 [−0.9, +1.5] | < 1e-4 | 12.8% |
| lidar_yaw | ThreshAdapt | 54.0% | 53.5% | −0.6 [−2.0, +0.9] | < 1e-4 | 4.5% |
| none | Frozen | 80.4% | 81.7% | **+1.3 [+0.1, +2.4]** | < 1e-4 | 10.1% |
| none | ThreshAdapt | 81.9% | 81.4% | −0.6 [−1.9, +0.8] | < 1e-4 | 4.4% |

ThreshAdapt − Frozen, PC 1 → PC 2: E1 +19.9 → **+18.6** (difference −1.3 [−7.3, +4.1]); steer_bias −25.8 →
−25.1; cmd_latency +3.5 → **+3.6**; lidar_yaw +0.4 → −0.4; no shift +1.5 → −0.3 (difference −1.8
[−3.7, +0.2]). SNN v2 on its own fault protocol: 80.9% (PC 1) → 81.8% (PC 2).

**Reading.** Every P3 conclusion replicates on PC 2. Episode trajectories diverge (only 2–23% of episodes
are identical; plastic arms diverge more because one different episode changes the carried state), but
unit-mean correlations are 0.57–0.93 and all aggregates agree within ±2.2 pts. The one nominally
significant difference (no-shift Frozen +1.3) is within the TOST margin and is one of 10 uncorrected tests.

## 4. Results (all PC 2, paired over units; `analysis/criteria_p4.md`)

### 4.1 Success per arm [95% bootstrap CI]

| exp (units) | Frozen | ThreshAdapt | DR-frozen | ceiling | ThreshAdapt on DR (expl.) |
|---|---|---|---|---|---|
| E1 repeated trap (60) | 27.4% [22.7, 32.3] | 46.0% [37.1, 54.8] | 35.8% [29.7, 42.1] | 77.8% [71.3, 83.8] (trap ceiling) | 41.1% [34.5, 47.8] |
| E2a steer_bias 0.7 (120) | 46.4% [44.6, 48.2] | 21.3% [19.3, 23.2] | 46.8% [45.1, 48.4] | 69.9% [68.3, 71.4] | — |
| E2c cmd_latency 1 s (120) | 49.7% [48.1, 51.4] | 53.3% [51.6, 55.0] | 51.2% [49.6, 52.7] | 56.9% [55.3, 58.5] | 53.0% [51.4, 54.6] |
| E3a lidar_yaw 30° (120) | 53.9% [52.1, 55.8] | 53.5% [51.7, 55.2] | 53.4% [51.7, 55.0] | 67.6% [65.8, 69.3] | — |
| no shift (60) | 81.7% [80.1, 83.3] | 81.4% [79.8, 83.0] | 80.0% [78.3, 81.7] | — | — |

MPC teacher on the E1 layouts (absolute reference, `../R4_shifts`): 98.3%.

### 4.2 Arm × shift: Δ vs Frozen, Δ vs DR-frozen, % of the ceiling (pts, 95% CI)

Holm across {ThreshAdapt, DR-frozen, ceiling} within each experiment (P3 used Holm across its 3 plastic
arms; every verdict below is the same under either family). MDE (80% power, vs Frozen): E1 14.2 pts
(inflated by the ceiling's huge Δ variance; P3's was 7.7), E2/E3 2.5–3.1, no shift 2.6.

| exp | arm | Δ vs Frozen | Holm p | TOST ±5 p | Δ vs DR-frozen | p | % of ceiling gap |
|---|---|---|---|---|---|---|---|
| E1 | ThreshAdapt | **+18.6 [+10.9, +26.6]** | 1e-4 | — | +10.2 [−0.4, +21.3] | 0.075 | **37% [22, 53]** |
| E1 | DR-frozen | +8.3 [+0.7, +16.3] | 0.039 | — | — | — | 17% [1, 31] |
| E1 | ceiling (trap) | +50.4 [+41.1, +59.4] | < 1e-4 | — | +42.1 [+32.9, +51.3] | < 1e-4 | 100% |
| E1 | ThreshAdapt on DR (expl.) | +13.7 | — | — | +5.3 [−0.5, +11.2] | 0.084 | 27% [12, 41] |
| steer_bias | ThreshAdapt | **−25.1 [−26.9, −23.3]** | < 1e-4 | — | −25.5 [−27.9, −23.1] | < 1e-4 | −107% [−121, −94] |
| steer_bias | DR-frozen | +0.4 [−1.3, +2.1] | 0.69 | **≡** (< 1e-4) | — | — | 2% [−6, 9] |
| steer_bias | ceiling | +23.5 [+21.5, +25.5] | < 1e-4 | — | +23.1 [+20.9, +25.3] | < 1e-4 | 100% |
| cmd_latency | ThreshAdapt | **+3.6 [+2.1, +5.0]** | < 1e-4 | (0.03) | **+2.2 [+0.7, +3.7]** | 0.006 | **50% [33, 66]** |
| cmd_latency | DR-frozen | +1.4 [−0.1, +2.9] | 0.076 | **≡** (< 1e-4) | — | — | 20% [−3, 37] |
| cmd_latency | ceiling | +7.2 [+5.6, +8.8] | < 1e-4 | — | +5.8 [+4.4, +7.1] | < 1e-4 | 100% |
| cmd_latency | ThreshAdapt on DR (expl.) | +3.3 | — | — | +1.8 [+0.5, +3.2] | 0.009 | 45% [25, 63] |
| lidar_yaw | ThreshAdapt | −0.4 [−1.8, +0.9] | 0.84 | **≡** (< 1e-4) | +0.1 [−1.3, +1.6] | 0.88 (≡) | −3% [−14, 6] |
| lidar_yaw | DR-frozen | −0.6 [−1.9, +0.8] | 0.84 | **≡** (< 1e-4) | — | — | −4% [−15, 5] |
| lidar_yaw | ceiling | +13.6 [+11.8, +15.4] | < 1e-4 | — | +14.2 [+12.6, +15.8] | < 1e-4 | 100% |
| none | ThreshAdapt | −0.3 [−1.7, +1.2] | 0.66 | **≡** (< 1e-4) | +1.4 [−0.3, +3.1] | 0.12 (≡) | — |
| none | DR-frozen | −1.7 [−3.4, −0.0] | 0.11 | **≡** (2e-4) | — | — | — |

≡ = equivalent within ±5 pts (TOST p < 0.05). Per net (Δ vs Frozen, nets 0 / 1 / 2): ceilings E1 +52.8 /
+44.5 / +53.8, steer +21.2 / +28.7 / +20.6, latency +9.4 / +6.5 / +5.6, yaw +15.9 / +10.2 / +14.8;
ThreshAdapt − DR on latency +0.5 / +2.1 / +3.9, on E1 +9.5 / +19.3 / +1.8. No arm × shift shows
cross-episode learning (all DiD CIs include 0; GEE slope interactions n.s. except DR on
latency −0.22, p 0.04 — a small negative trend, uncorrected).

Outcome composition (% of episodes; full table in `analysis/criteria_p4.md`):

| | E1 timeouts | E1 static coll. | steer static coll. | yaw static coll. | latency static / dynamic |
|---|---|---|---|---|---|
| Frozen | 27.3 | 29.9 | 26.9 | 27.6 | 21.9 / 26.5 |
| ThreshAdapt | 4.6 | 34.7 | 50.2 | 27.8 | 20.2 / 25.3 |
| DR-frozen | 14.3 | 37.1 | 27.6 | 28.4 | 23.2 / 24.4 |
| ceiling | 3.1 | **4.8** | **5.5** | **14.7** | 18.4 / 23.8 |

The ceilings remove the shift-specific static collisions (steer 27 → 6%, yaw 28 → 15%, E1 30 → 5%); none
of them reduces dynamic collisions (the SNN v2 weakness that no shift training targets).

### 4.3 Verdicts against the pre-registered criteria (R4 §5)

| arm × shift | half 1: Δ vs Frozen > 0, Holm p < 0.05 | half 2: Δ vs DR-frozen ≥ 0 | **adapts?** | % of ceiling |
|---|---|---|---|---|
| ThreshAdapt × cmd_latency | yes (+3.6, p < 1e-4) | yes (+2.2 [+0.7, +3.7]) | **yes** | 50% [33, 66] |
| ThreshAdapt × steer_bias | no (−25.1) | no (−25.5) | **no (harmful)** | −107% |
| ThreshAdapt × lidar_yaw | no (−0.4, ≡) | yes (+0.1, ≡) | **no (null, equivalent)** | −3% [−14, 6] |
| e-prop, R-STDP × all (from P3, PC 1) | no in every cell | (not re-run) | **no** (half 1 already fails) | — |
| E1 "learns" (DiD + GEE), re-run | ThreshAdapt DiD +6.0 [−2.3, +14.0], GEE +0.39 p 0.13 | — | **does not learn** (as P3) | — |

So H1′ in its R4 form is supported for exactly **one** mechanism × shift cell: homeostatic threshold
adaptation under 1-s command latency, a small effect (+3.6 pts; half of a small ceiling gap of 7.2 pts),
within-episode (P3 §5: per-episode reset keeps it all), neuron-specific and shift-specific (P3).

### 4.4 The E1 out-of-distribution caveat

P3's caveat: SNN v2 never saw walls, so ThreshAdapt's E1 gain might be "adapting to unfamiliar input
statistics" rather than "solving the trap". What P4 adds:

1. **The deficit is mostly a training-distribution gap.** SNN v2 retrained offline on *disjoint* trap
   layouts (no E1 / screening template instance under any symmetry) reaches 77.8% on E1 (+50.4; MPC 98.3%).
   It nearly solves all U, end-gap, zigzag and V layouts (69–100% per layout) but not the sliding doors
   (30–50%, the failure there is the moving door, i.e. the dynamic-obstacle weakness).
2. **A DR net that saw some walls does not get ThreshAdapt's gain.** DR-frozen (50–57 training-trap
   episodes per net, diluted among 1,775) gains +8.3 (17% of the ceiling gap), ThreshAdapt +18.6 (37%).
   ThreshAdapt − DR = +10.2 [−0.4, +21.3], p 0.075 (3 / 3 nets positive): suggestive, not significant.
3. **They fix different traps** (per-layout table in `analysis/criteria_p4.md`): DR-frozen gains on the end
   gaps (121 +56, 79 +72, 75 +34, 17 +28 pts vs Frozen) where ThreshAdapt does little (75 −1, 79 +4), and
   it is *worse* than Frozen on most U cul-de-sacs (115 −15, 64 −27, 11 −6) where ThreshAdapt helps most
   (+45, +12, +42). Failure modes agree: ThreshAdapt turns timeouts into successes (27 → 5%); DR halves
   timeouts (27 → 14%) but adds static collisions (30 → 37%).
4. **Exploratory: ThreshAdapt on top of DR-frozen** adds +5.3 [−0.5, +11.2] (n.s.) on E1 and
   +1.8 [+0.5, +3.2] on latency: the homeostatic effect is roughly additive to (not replaced by) the
   small DR robustness, but smaller on E1 than on SNN v2 (+18.6).

**Answer.** Partly OOD, but not only: the E1 gap *is* mostly "walls never seen in training" (offline
retraining on other walls closes 50 of the 71 pts to the MPC). A small amount of wall exposure (DR) does
not reproduce ThreshAdapt's E1 gain, and ThreshAdapt's gain comes on a different subset of traps (U
cul-de-sacs; breaking the stall at a dead end) than the one DR exposure helps (finding a far gap). The
E1 result should be described as "homeostatic thresholds break stalls in unfamiliar wall geometry", not
as "learning the trap" (the DiD criterion is still not met).

## 5. Exact commands (repo root, `. .venv/bin/activate`, `OMP_NUM_THREADS=1`)

```bash
# 0. checks / inputs
python scripts/p4_sysid_steer.py 4                       # -> sysid_steer.json
python scripts/p4_train_layouts_check.py                 # -> train_layouts.md (exit 0 = disjoint)
bash scripts/p4_teacher_check.sh                         # -> data/p4/teacher_check/, logs/teacher_check*.log
# 1. reference re-runs on PC 2 (stable paths used by Track C)
python scripts/p3_runner.py --exp e1,cmd_latency,steer_bias,lidar_yaw,none \
    --arms "Frozen SNNv2,ThreshAdapt SNNv2" --out archive/P4_dr_ceiling/ref_pc2 --per-exp-dir --workers 3
# 2. data + training (data/p4/round{0..9}.npz are symlinks to data/t2/)
python scripts/p4_collect.py --rid 400 --mode dr --beta 1 --episodes 400 --workers 3
bash scripts/p4_collect_shared.sh                        # rounds 500 / 600 / 700 / 800 (200 teacher episodes each)
bash scripts/p4_orchestrate.sh                           # 15 x scripts/p4_train_chain.sh <dr|steer_bias|cmd_latency|lidar_yaw|trap> <seed>
python scripts/p4_calib.py assets/snn_v2_dr/snn_v2_dr_seed{0,1,2}.pt
# 3. evaluation of the new arms (p3_runner p4_<exp> experiments)
W=2 bash scripts/p4_eval_new.sh dr ; W=3 bash scripts/p4_eval_new.sh ceil
python scripts/p4_sanity_eval.py --nets <18 checkpoints, see logs/sanity_eval.log> --workers 8
# 4. analysis + figures
python scripts/p4_analysis.py
python scripts/p4_figures.py summary ; python scripts/p4_figures.py curves
python scripts/p4_figures.py replay e1 0 31005 29 "Frozen SNNv2,ThreshAdapt SNNv2,Frozen SNNv2@DR,Frozen SNNv2@ceil" gif_e1_layout11_net0_ep30
python scripts/p4_figures.py replay e1 2 31010 29 "Frozen SNNv2,ThreshAdapt SNNv2,Frozen SNNv2@DR,Frozen SNNv2@ceil" gif_e1_layout79_net2_ep30
```

Wall time on PC 2 (8 worker processes, RTX 5060 Ti): collection + training 2 h 25 min (17:52–20:15;
GPU training ≈ 1–2 min per run), evaluation 3 h 35 min (17:43–21:26, overlapping), sanity 4 min.

## 6. Caveats

1. **The DR-frozen control is weak.** Under the three E2/E3 shifts it is within ±1.4 pts of Frozen, while
   offline training on the fixed shift gains 7–24 pts. Plausible reasons: the shift episodes are diluted
   (each shift class ≈ 120 of a DR net's 1,775 training episodes, ≈ 7%, magnitudes spread over 0–1.2× so the evaluation
   severity is a small slice), and a reset-per-decision net cannot *identify* a shift that is not visible in
   one observation (steer bias and latency are only visible in the history; mount yaw is visible only
   relative to the map). So "Δ vs DR-frozen ≥ 0" is close to "Δ vs Frozen ≥ 0" here. A stronger DR control
   (more DR data, or a recurrent / history-input DR net) was not run; it would be an exploratory follow-up,
   not a change of the pre-registered arm.
2. **Ceilings are recipe-limited, not true upper bounds**: 2 DAgger rounds × 100 episodes, 4 epochs, warm
   start (documented choice). They cost 3–6 pts on the trained fault mix (`sanity/sanity_faults.md`). The
   cmd_latency ceiling is small (+7.2), so "50% of the ceiling" is 50% of a small gap.
3. **Trap ceiling is family-level** (disjoint layouts, no symmetry copies of the E1 / screening layouts). A
   per-layout ceiling (training on the E1 layouts) would measure memorisation and was not run; the MPC's
   98.3% is the absolute reference.
4. **Labels for steer_bias / latency come from a modified (shift-aware) teacher**; the nominal teacher
   would have given systematically wrong labels (65% success). The DR net therefore saw *correct* labels
   for those shifts; its weakness is not a labelling artefact.
5. **Unit selection for the GIFs** was done after seeing results (illustration only). The exploratory
   ThreshAdapt-on-DR arm was planned before the runs but is exploratory by the task definition.
6. E1 has 60 units (MDE 14 pts with the ceiling in the Holm family); the ThreshAdapt − DR contrast on E1
   (+10.2, p 0.075) is underpowered.
7. All PC-2 numbers are internally paired; PC-1 rows are only compared in aggregate (§3).
8. `eta_choice.json` hashes differently on Linux (LF) than recorded on Windows (CRLF); the content is
   identical (debug-log `2026-11-27_eta-choice-hash-crlf.md`).

## 7. Proposed decision entry (for `docs/references/sota_decisions.md`; not edited here)

**D-P4 — Closing R4 phase 1 with DR-frozen and offline-retrain ceilings (2026-11-27, Track B, autonomous).**
* *Context.* The R4 "adapts" criterion needs Δ vs a DR-frozen net and the % of an offline-retrain ceiling;
  P3 had neither. Archived PC-1 rows are not bit-reproducible on PC 2.
* *Options.* (a) DR-frozen = SNN v2 recipe with a randomised shift distribution, labels from the nominal
  MPC; (b) the same with a shift-aware privileged teacher (bias-identified yaw model, latency-queue
  prefix); (c) domain randomisation with history input / recurrent memory (stronger, but a different
  architecture). Ceilings: (i) fresh training on the shift; (ii) warm start from SNN v2 + SNN-driven DAgger
  on the fixed shift. References: re-use PC-1 rows vs re-run on PC 2.
* *Choice.* (b) + (ii), references re-run on PC 2, DR distribution hash-locked before any data.
* *Why.* (b) keeps the SNN v2 architecture and recipe identical (the arm must differ from Frozen only in
  training data) while making the labels correct (nominal teacher 65% vs 95–100%); (ii) matches "what
  plasticity could ideally reach from the same net"; re-running references is the only valid pairing
  across platforms.
* *Fallback / revisit.* If a stronger DR control is wanted, (c) or more DR data, labelled exploratory. Revisit
  if a history-input navigator is adopted.
* *Outcome.* ThreshAdapt adapts under cmd_latency (+3.6 vs Frozen, +2.2 vs DR, 50% of the ceiling); not under
  steer_bias (harmful) or lidar_yaw (null). DR-frozen is a weak control (≤ +1.4 under E2/E3). E1 deficit is
  mostly OOD (trap ceiling +50), and ThreshAdapt's E1 gain is not reproduced by DR exposure (+8.3).

## 8. Proposed ROADMAP / R4 phases row (not edited here)

| phase | content | status |
|---|---|---|
| 1b | DR-frozen + offline-retrain ceilings; phase-1 references re-run on PC 2 | **done 2026-11-27** (`archive/P4_dr_ceiling/`): replication on PC 2 within ±2.2 pts everywhere. Pre-registered "adapts": **ThreshAdapt × cmd_latency only** (+3.6 vs Frozen, +2.2 [+0.7, +3.7] vs DR-frozen, 50% [33, 66] of a +7.2 ceiling gap); steer_bias harmful (−25), lidar_yaw null (≡). DR-frozen ≈ Frozen under E2/E3 (weak control; ceilings +7…+24). E1: trap ceiling (disjoint layouts) 77.8% (+50) → the E1 deficit is mostly OOD; DR +8.3, ThreshAdapt +18.6, ThreshAdapt − DR +10.2 (p 0.075), on different traps (DR: end gaps; ThreshAdapt: U cul-de-sacs) |

## 9. Files and deviations

| file | content |
|---|---|
| `dr_distribution.md`, `dr_distribution.sha256` | the pre-registered training distribution and recipe (sha256 `d98bd0b960416efac2c305ec3a87b919dfed4b4374aeeb003709b9c472a6aa75`, 17:50, before any training data) |
| `train_layouts.md` | 154 training trap layouts + disjointness checks |
| `sysid_steer.json`, `teacher_check.md` | steer-bias walker identification; label-source check |
| `nets_manifest.json` | the 15 nets (sha256, rounds, init, val acc) and every collected round (sha256, mode, β, driver, episodes, steps, success, condition counts) |
| `ref_pc2/<exp>/episodes_<exp>.csv`, `run_<exp>.json`, `weightlog/` | **reference re-runs on PC 2** (Frozen SNNv2, ThreshAdapt SNNv2; 28,800 episodes; stable paths) |
| `new/p4_<exp>/episodes_p4_<exp>.csv`, `run_p4_<exp>.json`, `weightlog/` | DR-frozen, ceiling, exploratory ThreshAdapt-on-DR (32,400 episodes) |
| `analysis/criteria_p4.md`, `analysis/summary_all.json`, `analysis/replication.json` | criteria tables, % ceiling, verdicts, outcome composition, E1 per layout, replication check |
| `analysis/<exp>/` | merged CSV + standard P1 outputs (`analysis_*_merged.md`, forest / learning-curve figures and GIFs) |
| `sanity/eval_faults.csv`, `sanity/sanity_faults.md` | SNN v2 / DR / ceilings on the 150-seed fault protocol |
| `fig_p4_success.png`, `fig_p4_delta.png`, `fig_p4_curves.png` | success per arm; Δ vs Frozen and vs DR; learning curves |
| `gif_e1_layout11_net0_ep30.gif`, `gif_e1_layout79_net2_ep30.gif` | E1 replays, 4 arms, episode 30 (< 400 KB each) |
| `logs/` | every run, collection, training and chain log; `analysis.log` |
| scripts | `p4_collect.py`, `p4_collect_shared.sh`, `p4_train_chain.sh`, `p4_orchestrate.sh`, `p4_calib.py`, `p4_eval_new.sh`, `p4_sanity_eval.py`, `p4_analysis.py`, `p4_figures.py`, `p4_sysid_steer.py`, `p4_teacher_check.sh`, `p4_train_layouts_check.py` (new) |
| code (additive; defaults unchanged) | `src/nmc/controllers/mpc_teacher_shift.py` (new), `src/nmc/envs/trap_layouts_train.py` (new), `trap_layouts.get_layout` (branch for ids ≥ 1000), `p2_runner.run_task(ckpt_path=None)`, `p3_runner` (`--out`, `--per-exp-dir`, `--arms`, `p4_<exp>`, env metadata in run json), `t2_data.build` (`no_resample` npz key) |
| assets (git-ignored) | `assets/snn_v2_dr/` (DR nets + intermediate checkpoints + `_calib.npz`), `assets/snn_v2_ceil/`; data `data/p4/` |

**Bit-identity of the code changes.** Before editing, one Frozen unit (steer_bias, net 0, seed 8000) and one
ThreshAdapt unit (cmd_latency, net 1, seed 8001) were run with the unmodified `p3_runner` / `p2_runner`;
the same units through the modified path give identical rows. `trap_layouts.get_layout(i)` returns the same
object for all 136 candidate ids (checked in `train_layouts.md`). `t2_data.build` only changes behaviour for
npz files carrying `no_resample` (none of rounds 0–9 do). `MPCTeacher` itself is unchanged.

**Deviations from `dr_distribution.md`.** None in the recipe or the distribution. Operational only: the
reference re-runs were restarted once (6 → 3 workers; resumable, finished tasks kept, in-flight tasks re-run
from scratch — rows are deterministic per task), and the shared-round launcher's wait loop was replaced
(it matched its own launching shell; no data affected).
## 10. Progress log (timestamped; for resuming)

| time (EET) | event |
|---|---|
| 2026-11-27 17:38 | started; read the design docs. `eta_choice.json` sha256 on this PC is `41c216c7…` vs the recorded `242f37b4…`: **the content is identical** — the recorded hash is of the Windows CRLF version (re-encoding LF→CRLF gives exactly `242f37b4482f6acac1fb1769527ed79c473839565aaee1dbe08bc7d9eff09aed`). File not modified. |
| 17:40 | `p2_runner.run_task(..., ckpt_path=None)` and `p3_runner` flags `--out`, `--per-exp-dir`, `--arms` + `p4_<exp>` experiments added (additive). **Bit check on this PC**: one Frozen unit (steer_bias, net 0, seed 8000) and one ThreshAdapt unit (cmd_latency, net 1, seed 8001), 30 episodes each, run with the unmodified scripts and again through the modified path: rows identical (14/30 and 16/30 reached). |
| 17:43 | **Reference re-runs started** (Frozen SNNv2 + ThreshAdapt SNNv2, η from `eta_choice.json`, all phase-1 units): `python scripts/p3_runner.py --exp e1,cmd_latency,steer_bias,lidar_yaw,none --arms "Frozen SNNv2,ThreshAdapt SNNv2" --out archive/P4_dr_ceiling/ref_pc2 --per-exp-dir --workers 6` → **`archive/P4_dr_ceiling/ref_pc2/<exp>/episodes_<exp>.csv`** (stable paths, one folder per experiment incl. its `weightlog/`; log `logs/ref_pc2.log`). Resumable: re-issue the same command. |
| 17:45 | steer_bias sysid (`scripts/p4_sysid_steer.py` → `sysid_steer.json`); training trap layouts (`src/nmc/envs/trap_layouts_train.py`, 154 layouts, disjointness check passes → `train_layouts.md`); shift-aware MPC teacher (`src/nmc/controllers/mpc_teacher_shift.py`); collector `scripts/p4_collect.py`; chain `scripts/p4_train_chain.sh`. |
| 17:48 | teacher check (`scripts/p4_teacher_check.sh`, 20 teacher-driven episodes per condition, env seeds 9,980,000+): steer_bias 0.7 shift-aware **95%** vs nominal T1 MPC 65%; cmd_latency 25 shift-aware **100%** vs nominal 65%. |
| **17:50** | **DR distribution frozen before any training data: `dr_distribution.md` sha256 `d98bd0b960416efac2c305ec3a87b919dfed4b4374aeeb003709b9c472a6aa75`** (`dr_distribution.sha256`). |
| 17:52 | reference re-runs restarted with 3 workers (same command, `--workers 3`; resumed: 48 E1 tasks kept) to free CPU for collection. Collection started: DR round 400 (`scripts/p4_collect.py --rid 400 --mode dr --beta 1 --episodes 400 --workers 3`), then the shared ceiling teacher rounds 500/600/700/800 (`scripts/p4_collect_shared.sh`, 2 workers). CPU: 3 + 3 + 2 = 8 worker processes. |
| 18:01 | teacher check complete (`teacher_check.md`): lidar_yaw 100%, training traps 95%. **DR round 400 done**: 400 teacher-driven episodes, 154,211 steps, teacher success 98.8% (clean 55, fault 62, steer_bias 78, cmd_latency 84, lidar_yaw 81, trap 40 episodes). Training orchestrator started: `scripts/p4_orchestrate.sh` (3 streams; 3 DR chains first, then the 12 ceiling chains; `scripts/p4_train_chain.sh <kind> <seed>`, collection W = 1 each); log `logs/orchestrate.log`, per chain `logs/chain_<kind>_seed<s>.log`. Shared ceiling teacher rounds 500/600/700/800 collecting (`scripts/p4_collect_shared.sh`, 2 workers). |
| 18:28 | **DR-frozen nets trained** (3 seeds): `assets/snn_v2_dr/snn_v2_dr_seed{0,1,2}.pt` sha256 `e926b613…`, `7c5046f6…`, `720ff909…` (full hashes in §8). Offline best-val acc 0.710 / 0.737 / 0.715 (DAgger 2). On-policy success while collecting (DR distribution, 100 episodes per round): round 1 63 / 68 / 59%, round 2 72 / 78 / 69%. ThreshAdapt calibration for the DR nets (`scripts/p4_calib.py`, procedure verified to reproduce the archived SNN v2 calib bit-exactly): r* L1 0.056–0.062, L2 0.027–0.029 (SNN v2: 0.061–0.067 / 0.027–0.034). Ceiling chains running. Shared teacher rounds: 500 steer_bias 96%, 600 cmd_latency 96%, 700 lidar_yaw 99.5%. |
| 18:30 | DR-arm evaluation queued (`WAIT_FILE=data/p4/round800.npz W=2 bash scripts/p4_eval_new.sh dr` → `new/p4_<exp>/`; log `logs/eval_new_dr.log`): Frozen SNNv2@DR on all 5 experiments + **exploratory** ThreshAdapt SNNv2@DR on E1 and cmd_latency. |
| 20:15 | **All 15 nets trained** (3 DR + 4 ceilings × 3 seeds; hashes, rounds, init and val acc in `nets_manifest.json`). Realised DR episodes over all DR rounds (400 + 6 × 100): clean 143, fault mix 158, steer_bias 192, cmd_latency 218, lidar_yaw 207, trap 82 (expected 150/150/200/200/200/100). Ceiling on-policy success, SNN v2-driven round → first-fine-tune-driven round: steer_bias 50→66 / 41→59 / 56→65%, cmd_latency 39→53 / 53→49 / 56→54%, lidar_yaw 50→61 / 41→60 / 61→60%, training traps 27→64 / 43→36 / 38→60%. Ceiling evaluation started (`W=3 bash scripts/p4_eval_new.sh ceil`, log `logs/eval_new_ceil.log`). Behaviour check: DR net 1 on E1 layout 121 (end gap), unit 31006 episode 1 — follows the wall, finds the gap, reaches the goal at 58.5 s; replay reproduces the CSV row. |
| 21:26 | all evaluations complete: reference 28,800 + new 32,400 episodes, every (arm, unit) has exactly 30 episodes (no duplicates after the restart). |
| 21:31 | fault-protocol sanity (`sanity/sanity_faults.md`, 2,700 episodes); analysis (`scripts/p4_analysis.py`); figures. **Figure bug caught by eye and fixed**: in `fig_p4_delta.png` the two panels shared the y axis although they have different rows, so the left panel's labels were overwritten by the right panel's (labels next to the wrong points); now independent axes, labels re-checked against the table. |
| 21:38 | GIFs (both replays reproduce all 30 CSV rows of every arm; 234 / 250 KB); ceiling nets watched (stills of steer_bias, cmd_latency, lidar_yaw, trap: sensible paths, steer ceiling holds a straight course under the bias). README written. **Done.** Nothing left running. |
