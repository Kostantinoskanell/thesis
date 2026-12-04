# Chapter 1 — Introduction

> Status: **outline + key paragraphs**. Citations restricted to works in `docs/references/*.md`.
> Contribution list updated 2026-12-03 from Chapters 5, 6, 7, 9 (all verified W1 results) and on
> 2026-12-04 with the verified W2 results. A **proposed** W2 reframing of contribution 2 is marked below;
> the existing text is kept until the student decides.

## 1.1 Motivation

*Key paragraph.* Legged robots carry their own compute and their own battery, and they meet
conditions their controllers were not trained for: a sensor fails, a leg weakens, the map turns out
to contain a dead end. Neuromorphic computing promises two things that fit this setting:
controllers that compute only when something changes (sparse, event-driven spiking networks), and
learning rules that are local enough to run on the chip while the robot operates (three-factor
plasticity such as R-STDP and e-prop; Bellec et al. 2020) [snn_learning.md]. Both promises are
usually demonstrated on small or reactive tasks. This thesis tests them on a full-dynamics
simulation of a Unitree Go2 quadruped performing goal-directed navigation among moving obstacles,
with the same statistical standard one would demand of any other controller comparison.

*Key paragraph.* The gap this addresses is concrete. No spiking locomotion policy has been
reported on a real Go2/A1/ANYmal; spiking legged-robot work is in simulation (Jiang et al. 2023)
[sota_review_2026-11.md §4]; the only other spiking hierarchy on a legged robot is qualitative
(Steffen et al. 2026) [sota_review_2026-11.md §4]; and the closest on-chip-plasticity hardware
precedent, FireFly-P (2026), reports no frozen baseline and no numeric recovery metric
[sota_review_2026-11.md §1]. What is missing is a powered, paired answer to "does on-line
plasticity in a spiking controller recover from a shift better than the same controller frozen?",
together with an energy accounting that would survive a hardware reviewer.

## 1.2 The system in one paragraph

A Go2 in MuJoCo is walked by a pretrained RL locomotion policy that tracks velocity commands. On
top of it, a navigator reads 32 LiDAR rays plus goal and velocity and chooses a velocity command
every 40 ms. The navigator is either an MLP or a spiking network (ALIF neurons), trained by
imitation of a privileged MPC teacher with fault-aware DAgger. Plasticity rules (R-STDP, e-prop,
homeostatic threshold adaptation) can be switched on at test time. A second track replaces the
locomotion MLP itself with a spiking policy. A planned FPGA implementation runs the spiking
navigator and its plasticity engine in programmable logic, and a device-aware study asks how much
of the on-chip learning survives memristive synapses (Chapter 3 details the platform).

## 1.3 Research questions and hypotheses

[src: WEEKEND_PROMPT_2026-11-28.md §1; archive/R1_thesis_review/README.md §2;
archive/R4_experiment_design/README.md §2]

* **H1 — adaptation.** Does on-line plasticity let the robot recover from mid-episode shifts
  better than a frozen network?
  * *History:* originally stated for R-STDP and recovery speed. After the R1 review it was
    restated as: a **meta-learned** rule recovers a significant fraction of the offline-retrain
    ceiling on a **held-out** shift family, beyond a domain-randomised frozen network.
  * *H1′ (adaptation map, R4):* different mechanisms fix different classes of change —
    synaptic three-factor plasticity for task/credit changes, low-dimensional homeostatic
    adaptation for calibration changes, neither for world-level changes.
* **H2 — energy.** Is the spiking navigator cheaper per decision than an equivalent ANN under
  fair, memory-aware, quantised accounting?
* **HL — locomotion.** Can the walking policy itself be spiking, and cheaper than the int8 MLP
  without a worse cost of transport?
* **H3 — hardware.** Can the SNN and its plasticity engine run in FPGA logic with measured dynamic
  energy and latency that justify the design (H3a–H3e, Chapter 9)?
* **D-A — devices.** How much of an on-chip learning gain survives realistic memristive synapses
  (levels, nonlinearity, write noise)?
* **H4 (original, refuted).** The SNN degrades more gracefully under sensor noise. Kept as an
  honest negative (Chapter 10).

## 1.4 Contributions (draft; status as of 4 Dec 2026)

1. **A spiking navigator that matches its MLP counterpart under sensor faults** — 80.9 ± 1.4 %
   vs 81.3 %, paired Δ −0.4 [−5.8, +5.1] (no detectable difference; equivalence within ±5 not
   shown) — obtained by diagnosing and removing a coding bottleneck (direct input, membrane
   readout, sigma-delta LiDAR events, spiking-student DAgger) (Chapter 4) [src:
   archive/P2_snn_v2/README.md §1].
2. **A powered, paired map of what online plasticity does on a spiking navigator**: e-prop's
   +10.1-pt gain on weak networks is credit-dependent, mostly within-episode and fault-specific;
   it vanishes on the strong network; synaptic rules never learn the trap or compensate the new
   shifts; homeostatic threshold adaptation is the only mechanism with effects, and its sign
   depends on the shift (+19.9 trap, +3.5 latency, −25.8 steer bias) (Chapter 5) [src:
   archive/P1_powered_retest/README.md; archive/P3_adaptation/README.md]. Against DR-frozen and
   offline-retrain controls it "adapts" under latency only (half of a small ceiling gap); its harm
   and its gain both grow with shift severity, and it leaves no lasting trace once a shift ends. An
   efference-copy gate keeps it TOST-equivalent to frozen on all nine shifts tested (five held out;
   on the one held-out shift where ungated adaptation hurt, the harm was only partly removed) but
   also removes most of the latency gain — protective, not adaptive (Chapter 5 §5.5) [src:
   archive/P4_dr_ceiling/README.md; archive/S4_homeostatic_gate/README.md;
   archive/S4b_gate_heldout/README.md; archive/E56_dose_onset/README.md].
   *W2 additions (Chapter 5 §5.6):* an audit and non-learning deadlock controls show the e-prop gain is
   not deadlock escape (e-prop − escape reflex +8.8), while ≈ 60 % of the trap gain is (ThreshAdapt still
   adds +14.3 on top of the reflex) and the latency gain is matched by 10 % random actions; the
   headroom regression is flat; the first test of H1 in its R1 form (a meta-learned rule on a held-out
   family, E7/E7b) finds only a reward-independent effect; no arm helps on body (0/28) or world shifts
   (10/12 ≡), where the gate and an integral threshold term are protective.
   <!-- PROPOSED FRAMING (W2), student to confirm -->
   *Proposed W2 restatement (not yet adopted):* "a powered, controlled map showing that online
   plasticity on a spiking navigator is protective at best, not adaptive: headroom exists but these
   rules do not reach it, and the dominant failure — moving-obstacle collisions — is untouched by
   every arm" (Chapter 10 §10.2(d)).
3. **A device-aware e-prop model** and a powered grid (120 units) showing that realistic
   32-level memristive devices keep essentially all of the learning gain (91 % [68, 118]), 16-level
   devices about a quarter, and harsh 8-level devices break it; update resolution, not static
   programming error, appears to be the limit (exploratory) (Chapter 6) [src:
   archive/DA_device_plasticity/README.md "Powered grid tier 1 — result"]. A pre-registered
   accumulate-then-write arm confirms it: a 12-bit per-synapse buffer restores 95 % [70, 125] of the
   gain on realistic 16-level devices, at the cost of 12 bits per synapse and write ping-pong (Chapter 6
   §6.5.5) [src: archive/DA2_accumulate_write/README.md].
4. **A spiking Go2 walker** distilled from an MLP teacher, with a documented account of why direct
   PPO fails; re-built in the navigator's own simulator (MuJoCo, 3 seeds, held-out test) where it
   walks without falls at 26 nJ per step (int8), at worse velocity tracking; device-aware
   fine-tuning makes it usable on 16-level memristive weights (7.4 % vs 69 % held-out falls),
   though not float-equivalent, and PPO with simulated noisy chips in the loop brings noisy 16-level
   falls to 3.0 % (Chapter 7) [src: archive/L9_mujoco_spiking_walker/README.md;
   archive/L9b_walker_followups/README.md; archive/L9c_device_walker/README.md]. In the full
   neuromorphic stack (SNN v2 driving the spiking walker, 12,000 pre-registered episodes) it uses 59
   instead of 170 µJ/m but reaches the goal 5.9 pts less often than the MLP teacher walker; equivalence
   was not shown (Chapter 7 §7.10.2) [src: archive/LC_full_stack/README.md].
5. **An energy accounting** that moves the navigator's claim from "10.4× cheaper" to "2.7× below a
   dense and 1.37× below a sparse int8 MLP, and 0.83× of its own sparse 3-bit twin" — i.e. the
   saving is sparse event-driven computation, not spiking per se (Chapter 8).
6. **An FPGA design and fixed-point golden model** for the navigator and its plasticity engine:
   int8 TOST-equivalent to float in closed loop, HLS forward core and a separate plasticity engine
   (ThreshAdapt int24 + rank-1 stochastic-rounding e-prop) bit-exact in C-simulation, the engine over
   12,781 decisions including closed-loop replays, with a resource estimate that fits a Zynq-7020; no
   synthesis (Chapter 9) [src: archive/F1_fixed_point/README.md; archive/F2_plasticity_engine/README.md].
7. **Methodological lessons** with documented errata (Chapter 10).

## 1.5 What this thesis does not claim

* No "first" claim for spiking legged locomotion (Jiang et al. 2023 did A1, Cassie and MIT Humanoid
  in simulation) [sota_review_2026-11.md correction]; "spiking Go2" is a platform statement only.
* No claim that hand-designed R-STDP or e-prop adapts a strong pretrained navigator, and no claim that
  a meta-learned local rule does: on the one held-out family tested (E7/E7b) it did not (Chapter 5
  §5.6.7).
* No measured energy yet; all energies are analytical, and no FPGA design is synthesised.
* No real-robot result, and no result checked in a second physics engine for the same controller
  (limitations in Chapter 10 §10.3).
* No claim that homeostatic threshold adaptation "learns": its effects are within-episode or
  seconds-long, the trap-map gain does not meet the pre-registered learning criterion and is ≈ 60 %
  reproduced by a non-learning escape reflex, and its latency gain is matched by random actions.
* No claim that the spiking walker is equivalent to the MLP walker inside the navigation stack (L-C H1
  failed).

## 1.6 Structure of the thesis

| chapter | content |
|---|---|
| 2 | Background: spiking neurons, training, encodings, plasticity, spiking locomotion, energy accounting, hardware, statistics |
| 3 | Platform: Go2 in MuJoCo, navigation environment and shifts, teachers, evaluation protocol |
| 4 | The spiking navigator: closing the gap from 54 % to 80.9 % |
| 5 | Online plasticity: P1 → P2 → P3 → DR / ceilings → W2 audit, controls and the H1 test |
| 6 | Device-aware learning on memristive synapses |
| 7 | Spiking locomotion |
| 8 | Energy per decision |
| 9 | FPGA implementation |
| 10 | Discussion |
| 11 | Future work |
