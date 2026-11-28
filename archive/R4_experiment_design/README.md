# R4 — Experiment design: testing the thesis claim beyond sensor faults

**Date:** 2026-11-26 · **Status:** adopted by the user 2026-11-26; Phase 0 + L-A started ·
**Follows:** P1 (`archive/P1_powered_retest/`), R3 (`archive/R3_snn_student_gap/`), D23

## 1. Why a new design

P1 gave a powered, honest answer for **one** setting, and it was narrow.
* e-prop gives +10 pts under LiDAR dropout. The gain is credit-assigned, about two thirds of it
  within the episode, and it is fault-specific.
* Under sensor bias e-prop gives nothing (−2.8), and R-STDP is null everywhere.

Three design limits of P1:

1. **Nothing consistent to learn across episodes.**
   * Every episode has a new random map (`seed·100 + ep`). Apart from the fault, cross-episode
     plasticity has nothing persistent to exploit.
   * That explains "the gain is present from episode 0 and does not grow".
2. **Weak base network.**
   * P1 used the old A*-teacher navigators: 17.5% success under dropout, ≈ 50% with no fault.
   * A weak network leaves room for any perturbation to "help".
   * SNN v2 (≈ 81% under faults, R3) is the network the thesis will actually propose.
3. **Shifts the student was trained for.**
   * SNN v2 was trained with fault-aware DAgger on all four sensor-fault families.
   * Plasticity must be tested on changes that training did **not** anticipate.

A shift is a fair test of online adaptation if it is
**(a) persistent** (it lasts long enough to learn),
**(b) not anticipated by training** (a robust frozen net cannot already handle it), and
**(c) learnable from the available signal** (reward / TD, or input statistics for the
homeostatic mechanisms).

## 2. Hypotheses

* **H1′ (adaptation map).** Different neuromorphic adaptation mechanisms fix different classes of
  change:
  * synaptic three-factor plasticity (e-prop, R-STDP, meta-learned) should fix task / credit
    changes: a repeated trap, dropout;
  * low-dimensional homeostatic / neuromodulatory adaptation (threshold adaptation M14, the
    per-ray input gate S4) should fix calibration changes: bias, mount rotation, gain;
  * neither should fix purely world-level changes, such as faster obstacles.
  * Reported as a mechanism × shift matrix of paired effects with CIs.
* **H1 (original, R1).** A meta-learned rule recovers a significant fraction of the
  offline-retrain ceiling on a **held-out** shift family, beyond a domain-randomised frozen
  network.
* **HL (locomotion).** A rhythm prior (CPG) plus a spiking residual policy makes the spiking walker
  (i) sparse enough to beat the int8 MLP on compute energy at T ≥ 2, and (ii) not worse in
  mechanical cost of transport. Low-dimensional per-leg modulation adapted online compensates a
  weak leg, where weight plasticity broke the gait (L4).

## 3. Experiments

All navigation experiments run on **SNN v2**:
* direct input + sigma-delta motion events + membrane readout, T = 5, reset per decision;
* 2 SNN-driven DAgger rounds;
* 3 training seeds (`assets/t2/s3/s5/seq_T5_reset_dm_sd*_s5r2.pt`).

| # | experiment | shift | persistent / unanticipated / learnable | main metric |
|---|---|---|---|---|
| **E1** | **Repeated trap map**: one fixed layout per unit, repeated for 30 episodes, containing a trap that the frozen SNN v2 fails on (dead end on the greedy path, narrow gap, a doorway that a periodic obstacle blocks) | none (task structure) | yes / yes / yes | cross-episode learning: DiD (last 10 − first 10, plastic − frozen), GEE slope |
| **E2** | **Body shifts**: (a) actuator asymmetry, one leg's torque scaled → the robot pulls to one side; (b) payload / torque loss → slower; (c) command latency; (d) ice / sand (exists) | dynamics | yes / yes (never in training) / yes | success + % of ceiling recovered |
| **E3** | **Sensor miscalibration**: (a) LiDAR mount yaw rotation (5–15°); (b) Gaussian range noise; (c) stale scans (k-step delay); (d) halved scan rate | sensing (not the four trained fault families) | yes / yes / yes | as E2 |
| **E4** | **World shifts**: faster obstacles, pursuer obstacles, denser crowds | world | yes / yes / partly | as E2 + dynamic-collision rate |
| **E5** | **Onset → offset → second shift** within a block | sequence | — | recovery after offset (forgetting / drift), transfer to the second shift |
| **E6** | **Severity sweep** (dose-response) for the shifts where an effect is found | — | — | effect vs severity slope |
| **E7** | **Held-out family** (H1): students trained on 3 of 4 fault families, tested on the 4th; plus the meta-learned rule (M10) | held-out | yes / yes / yes | % of the offline-retrain ceiling recovered vs the DR-frozen control |

Locomotion (Isaac Lab, WSL GPU):

| # | experiment | metric |
|---|---|---|
| **L-A** | **CPG + spiking residual walker**: a phase oscillator per leg gives the nominal trot. The spiking policy (L8 recipe: T = 2–3, carry) outputs residual joint targets and CPG frequency / amplitude modulation. Distilled / fine-tuned from the MLP teacher. | walks on the 5-command set (video-verified); firing rate; E1-v2 compute energy vs int8 MLP (127 nJ) and the L8 sparse T = 1 carry walker (79 nJ); mechanical CoT vs MLP (0.15) and L8 walkers (0.18–0.22) |
| **L-B** | **Weak-leg adaptation**: one leg's torque scaled (e.g. 60%). Online adaptation of a few per-leg CPG amplitude / phase / threshold parameters with a reward-modulated rule, vs frozen, vs a DR-trained walker, vs weight plasticity (L4) | heading drift, forward speed, falls, adaptation curve |
| **L-C** | **Full-stack demo**: SNN v2 navigator commanding the spiking walker | video + energy per metre |

Added 2026-11-26 (after R5, `archive/R5_prodromakis_link/`):

| # | experiment | metric |
|---|---|---|
| **S4 / E3 arm** | **Adaptive-threshold sigma-delta encoder** per LiDAR ray. The threshold rises with recent event activity and decays back with a volatile-memristor-like time constant (Guo, Prodromakis, Wang 2025), vs the fixed θ = 0.01 of SNN v2. Run alongside the homeostatic per-ray gain gate (S4). | success under sensor bias, mount rotation and noise (E3) and the trained faults; input events per decision |
| **D-A** | **Device-aware plasticity.** Plastic weights stored as memristive conductances, each with: N levels (8 / 16 / 32 / 64); nonlinear, asymmetric potentiation / depression (state-dependent step size); cycle-to-cycle write noise (σ 1–5% of the range); optional device-to-device variability and read noise. Applied to the e-prop arm on (i) the P1 dropout setting (old nets, where e-prop gives +10.1) and (ii) the strongest R4 shift on SNN v2. | fraction of the ideal e-prop gain retained per device configuration; the minimum levels / maximum noise that keep the gain significant |
| **CIM framing** | Discussion paragraph in the energy chapter: E1 shows weight fetches dominate SNN energy, and in-memory computing (RRAM crossbars) removes that cost. No quantitative scenario unless measured per-MAC figures are adopted from a cited source. | — |

## 4. Contenders and controls (every navigation experiment)

| arm | role |
|---|---|
| Frozen SNN v2 | baseline |
| DR-frozen SNN v2 (trained with the shift class randomised; E7 uses the held-out version) | "just train for it" control: in-context robustness, no learning |
| e-prop SNN v2 (TD third factor, ported to direct input + membrane readout) | synaptic plasticity |
| R-STDP SNN v2 | synaptic plasticity (P1 null; kept for completeness) |
| Threshold adaptation (M14) | low-dimensional neuromodulation |
| Homeostatic per-ray input gate (R3 S4) | gradient-free input adaptation |
| Meta-learned ABCD rule (M10) | H1 |
| Offline retrain on the shift | ceiling |
| Controls for any arm that wins: TD-shuffle, per-episode reset, no-shift | mechanism (as in P1) |

## 5. Protocol and pre-registered criteria

* **Pairing.** Same units (3 training seeds × N evaluation seeds), same layouts, same shift
  onset for every arm. P1 analysis (`scripts/powered_analysis.py`): paired t + Holm, Wilcoxon,
  TOST ±5, DiD, GEE, MDE.
* **Severity selection.** Chosen on screening seeds that are never used for evaluation, so that
  frozen SNN v2 sits at 20–60% success (headroom both ways). It is fixed before any plastic arm
  is run.
* **Power.** N chosen so the MDE is ≤ 4 pts (P1: 120 units → 2.8 pts).
* **Success criteria** (fixed now, before running):
  * E1: a plastic arm "learns" if its DiD vs frozen > 0 with Holm p < 0.05 and the GEE slope
    interaction > 0.
  * E2–E4: an arm "adapts" if Δ vs frozen > 0 (Holm p < 0.05) **and** Δ vs DR-frozen ≥ 0.
    Report the % of the ceiling recovered = (arm − frozen) / (ceiling − frozen).
  * E7 / H1: meta-learned rule > DR-frozen on the held-out family (Holm p < 0.05), with the
    % of the ceiling reported.
  * L-A: walks 5/5 commands, compute energy < int8 MLP at T ≥ 2, CoT ≤ 0.18.
  * L-B: an adaptation curve beating frozen on heading drift / falls without destabilising the
    gait.
* Negative results are reported with equivalence bounds, as in P1.

## 6. Phases

| phase | content | status |
|---|---|---|
| 0 | Freeze SNN v2 + final energy. Port e-prop / R-STDP / threshold adaptation to the SNN v2 architecture (verified forward equivalence). Generic P2 runner on SNN v2. | **done 2026-11-26** (`archive/P2_snn_v2/`): SNN v2 80.9%, 881 nJ/decision (2.7× below the dense and 1.37× below the sparse MLP r9; its own sparse 3-bit twin is 0.83×). Ports bit-identical at η = 0. **Pilot: e-prop on SNN v2 under dropout = frozen (−0.4, TOST) at P1's η, −14.4 with P1-matched update size** |
| 0′ | Environment: E1 trap layouts, E2 body shifts, E3 miscalibration shifts, implemented and severity-screened with frozen SNN v2 | **done 2026-11-26** (`archive/R4_shifts/`) |
| L-A | CPG + spiking residual walker | **done 2026-11-26, HL not supported** (1 seed): no arm meets all 3 criteria. CPG + spiking T3 λ0.3 walks 17/17 but costs 152.9 nJ (0.83× the int8 MLP); the no-CPG control on the same data walks 17/17 at 80.0 nJ (1.59× cheaper), so the energy win comes from data + sparsity penalty, not the CPG. CPG lowers jitter/CoT (0.179 single-env vs MLP 0.154) but CoT ≤ 0.18 is not met batched. `archive/LA_cpg_residual/` |
| 1 | E1 + E2 with all arms (+ E3 lidar_yaw pulled forward) | **done 2026-11-27, H1′ not supported** (`archive/P3_adaptation/`; η fixed on screening data, hash-locked). e-prop / R-STDP never learn or adapt: E1 +2.1 / +3.8 (n.s.), steer_bias −0.1 ≡ / −4.3, cmd_latency +0.6 ≡ / +0.2 ≡, lidar_yaw +1.0 ≡ / +1.5 ≡. Threshold adaptation is the only mechanism with effects, sign depends on the shift: E1 **+19.9 [+12.4, +27.6]** but fails the pre-registered "learns" DiD (p 0.16); exploratory controls: neuron-shuffle removes it (+17.0), per-episode reset removes ⅔ (fast cross-episode carry, saturates in 1–2 episodes); cmd_latency +3.5 [+1.9, +5.2] (within-episode, neuron-specific, shift-specific vs no-shift +3.0); lidar_yaw +0.4 ≡; steer_bias **−25.8**. DR-frozen / ceiling arms pending, so "adapts" is only half-evaluated. Caveat: E1 walls are out of distribution |
| 1b | DR-frozen + offline-retrain ceilings; phase-1 references re-run on PC 2 | **done 2026-11-27** (`archive/P4_dr_ceiling/`): replication on PC 2 within ±2.2 pts everywhere. Pre-registered "adapts": **ThreshAdapt × cmd_latency only** (+3.6 vs Frozen, +2.2 [+0.7, +3.7] vs DR-frozen, 50% [33, 66] of a +7.2 ceiling gap); steer_bias harmful (−25), lidar_yaw null (≡). DR-frozen ≈ Frozen under E2/E3 (weak control; ceilings +7…+24). E1: trap ceiling (disjoint layouts) 77.8% (+50) → the E1 deficit is mostly OOD; DR +8.3, ThreshAdapt +18.6, ThreshAdapt − DR +10.2 (p 0.075), on different traps (DR: end gaps; ThreshAdapt: U cul-de-sacs) |
| 2 | E3, then E7 (+ M10 meta-ES) | |
| 3 | L-B, E4–E6, L-C | **E5 + E6 done (W1, 2026-11-28, `archive/E56_dose_onset/`, prereg 290f2278…, 115,200 eps)**: ThreshAdapt harm under steer_bias and gain under cmd_latency both scale with severity (−1.0 pts / 0.1 rad/s; +3.2 / 10 steps); the D30 gate tracks severity, holds gated ≡ Frozen on steer_bias at every severity but keeps only 15–18 % of the latency gain (protective, not adaptive; S4′ C2 latency pass not replicated). E5: no drift cost after offset and no transfer (TOST, both arms); thresholds relax in 1–2 episodes. L9 walker done (`archive/L9_mujoco_spiking_walker/`, D31); L-B/L-C, E4 open |
| D-A | device-aware plasticity: implementation + P1-dropout run (old nets); SNN v2 run after phase 1 | **tier-1 powered grid done (W1, 2026-11-28, 120 units, PC 2)** (`archive/DA_device_plasticity/`): gain retained L32 linear 101 % / realistic 91 %, L16 23–24 % (Holm p 0.028, small), L8 breaks; anchor ≈ 0 (TOST). Pilot's L16 +8.8 corrected to +2.4. Tier 2 + D26 accumulate-then-write arm recommended, not run. SNN v2 part needs re-scoping (no e-prop gain on SNN v2) |
| S4′ | homeostatic gate + adaptive-threshold sigma-delta arms | **done (W1, 2026-11-28)**: `archive/S4_homeostatic_gate/` + held-out `archive/S4b_gate_heldout/` (D30) |
| — | FPGA M7′ starts once SNN v2 is frozen (phase 0) | |
