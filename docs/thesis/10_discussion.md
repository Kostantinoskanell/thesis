# Chapter 10 — Discussion

> Status: **outline + draft paragraphs**. W1 results merged 2026-11-28; revise further once the
> (DR-frozen/ceilings, D-A grid, FPGA golden model) are in.

## 10.1 Answers to the research questions (current state)

| question | answer so far | strength | where |
|---|---|---|---|
| H1 original (R-STDP recovers faster than frozen) | **No.** R-STDP is a powered, TOST-equivalent null under dropout (P1) and never helps on SNN v2 (P3) | strong (120 paired units, MDE 2.8 pts in P1) | Ch. 5 |
| e-prop on weak networks | +10.1 [+8.4, +11.9] under dropout; credit-dependent, ⅔ within-episode, fault- and fault-type-specific | strong | Ch. 5 §5.2 |
| e-prop on SNN v2 | ≡ frozen under dropout (pilot) and under all P3 shifts | moderate (pilot) / strong (P3) | Ch. 5 §5.3–5.4 |
| H1′ adaptation map | **Not supported as stated**: synaptic rules do nothing on SNN v2; homeostatic threshold adaptation has large, shift-dependent effects | strong vs Frozen; vs DR-frozen: adapts under latency only (§5.5) | Ch. 5 §5.4 |
| H1 restated (meta-learned rule, held-out family) | not yet tested (M10) | — | Ch. 11 |
| H2 energy | SNN v2 881 nJ: 2.70× below dense, 1.37× below sparse int8 MLP; 0.83× of its own sparse 3-bit twin | analytical only | Ch. 8 |
| HL locomotion | not supported for the CPG; a no-CPG sparse walker beats the int8 MLP on compute (80.0 nJ, 1.59×) at higher CoT | single seed | Ch. 7 |
| H3 hardware | not started | — | Ch. 9 |
| D-A devices | L32 realistic keeps 91 % [68, 118] of the gain; L16 ≈ 24 % (significant but small); L8 breaks learning; anchor ≈ 0 | powered (120 units) | Ch. 6 |
| H4 noise robustness | **refuted**: at σ = 0.8 frozen MLP 38 % vs frozen (rate-coded) SNN 18 % | 5 seeds × 10 episodes per point | archive/M6_energy/README.md "Result 6" |

**H4 in one paragraph (draft).** The original proposal expected the SNN to degrade more
gracefully under LiDAR noise. On the rate-coded navigator the opposite happened: the frozen MLP was
essentially noise-immune (42 % → 38 % from σ = 0 to 0.8, fitted slope −1.3 pts per 0.1 σ) while the
frozen SNN fell from ≈ 45 % to 18 % (slope −4.2), because a Bernoulli rate code samples the
sensor and additive noise compounds with sampling noise [src: archive/M6_energy/README.md "Result
6"]. This was an early pointer to the coding bottleneck that Chapter 4 later removed. `TODO`: H4 has
not been re-run on SNN v2 (deterministic input); a short noise sweep would close it.

## 10.2 Synthesis: three threads

**(a) The network's coding mattered more than its learning rule.** The largest effects in the
project came from how information enters and leaves the spiking network: direct input + membrane
readout (+20 pts), sigma-delta events, spiking-student DAgger (Chapter 4). Once the base network was
strong and fault-aware, synaptic plasticity had almost nothing left to do (Chapter 5). *Paragraph to
write:* the P1 → P2 contrast as a general statement about online adaptation of strong pretrained
policies (headroom, effective update size through pseudo-derivatives, the role of DR training).

**(b) Adaptation through neuron state.** ALIF > LIF (early, underpowered), the vanishing of
synaptic plasticity, and threshold adaptation being the only mechanism with effects all point to
the neuron's operating point as the cheap adaptation variable. Its danger is equally clear: a
homeostatic rule restores a reference statistic whether or not that helps (−25.8 under steer
bias). *Paragraph to write once S4′ is in:* whether a gate makes it safe.

**(c) Sparsity, not spikes.** Every energy advantage in the project — navigation and locomotion —
comes from activation sparsity in an event-driven datapath, and an equally sparse quantised ANN
captures most or all of it (Chapter 8). The hardware argument for a spiking controller is
therefore about the datapath (event-driven, state in registers, held currents, local plasticity),
which an FPGA can test directly (Chapter 9).

## 10.3 Threats to validity

* **Simulation only.** MuJoCo for navigation, Isaac Lab/PhysX for locomotion; no sim-to-real.
* **Privileged, clairvoyant teacher** with exact obstacle prediction; students cannot observe
  everything the teacher uses (imitation gap).
* **Dynamic obstacles dominate failures** of the strong navigator (25.7 of 28.7 failures per 150
  episodes are dynamic collisions) [src: archive/P2_snn_v2/README.md §1], so adaptation to a sensor
  or body shift is measured through a floor set by an unrelated failure mode [src:
  archive/R1_thesis_review/README.md §3 item 7].
* **Three training seeds** per navigator arm; per-seed CIs are wide (±6–7 pts per cell).
* **Out-of-distribution E1 walls** (Chapter 5 §5.4.7).
* **DR-frozen control is weak** under E2/E3 (≈ Frozen, ceilings +7…+24), so "≥ DR-frozen" is an easy bar (Chapter 5 §5.5).
* **Locomotion results are single-seed** with test-set arm selection.
* **Analytical energy** (45 nm + SRAM model), not measured.
* **Episode-level vs seed-level CIs** (Chapter 4 §4.7): an episode-noise CI can exclude zero while
  the training-seed CI does not.

## 10.4 Process lessons (with the errata they produced)

Each of these changed a conclusion at some point and is documented in the archive or debug log:

1. **One seed lied repeatedly**: M4's "30 %", M4c's sand/ice, "T = 1 matches the MLP" (78.7 %)
   [src: WEEKEND_PROMPT_2026-11-28.md §8; archive/T2_student_v2/README.md item 5].
2. **Read the code, not the variable name**: the P1 dropout onset was documented as 8 s; it is
   0.5 s (`sensor_dropout_start` is a beam index) [src: archive/P1_powered_retest/README.md erratum].
3. **Type-check flags**: a string `"Frozen"` passed as `learn=` made "frozen" device arms learn
   [src: archive/DA_device_plasticity/README.md "Pilot incident"].
4. **Offline loss ≠ closed-loop behaviour; good reward ≠ walking**: the belly-flop walker, the
   copycat carry student, the T = 5 upright walker that fell late despite equal val-MSE [src:
   archive/L4_gait_check/README.md; archive/T2_student_v2/README.md; archive/L5_energy/README.md].
5. **Paired designs need paired tests**, and nulls need MDE and TOST [src:
   archive/R1_thesis_review/README.md §3].
6. **Check every figure and derived metric by eye**: L4/L5 path lengths were double-counted [src:
   archive/L8_temporal_shrink/README.md TL;DR].
7. **Never write outputs into input paths**: a path bug overwrote L-A DAgger files; they were
   re-collected and the termination counts reproduced exactly [src:
   archive/LA_cpg_residual/README.md §7].

## 10.5 Relation to the literature (draft points)

* Consistent with Frémaux & Gerstner (2016) on scalar third factors, and with the R1 survey finding
  that published online-adaptation successes use meta-learned rules or neuron-state adaptation.
* Consistent with Subramoney et al. (2024) on adaptation through neuron state.
* Consistent with Dampfhoffer et al. (2023), Yan et al. (2026) and STEP (2025) that memory-aware
  accounting erases most per-op SNN advantages.
* Consistent with Jiang et al. (2023), ES-Parkour and Van den Berghe et al. (2025) that teacher
  guidance is the practical route to spiking locomotion.
* *Contrast to write:* FireFly-P and Hebbian Attractor Networks report adaptation without a frozen
  or DR baseline; this thesis's protocol (paired, DR-frozen, ceiling) is the missing comparison.
