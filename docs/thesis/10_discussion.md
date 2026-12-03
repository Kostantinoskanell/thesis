# Chapter 10 — Discussion

> Status: **draft**. Rewritten 2026-12-03 with all verified W1 results (P4, S4′, S4b, E5/E6, D-A grid,
> F1, L9, L9b). New: §10.3 Limitations (replaces the earlier "threats to validity" list) and §10.4
> Compute-in-memory. Pending W2 runs (L-C, L9c, F2, D-A2) are marked `TODO(W2)` in Chapters 6, 7 and 9
> and may change the H3/HL rows of Table 10.1. Every number below is copied from a results chapter,
> which carries the archive source tag; only new numbers carry a tag here.

## 10.1 Answers to the research questions (current state)

| question | answer so far | strength | where |
|---|---|---|---|
| H1 original (R-STDP recovers faster than frozen) | **No.** R-STDP is a powered, TOST-equivalent null under dropout (P1) and never helps on SNN v2 (P3) | strong (120 paired units, MDE 2.8 pts in P1) | Ch. 5 §5.2, §5.4 |
| e-prop on weak networks | +10.1 [+8.4, +11.9] under dropout; credit-dependent, ⅔ within-episode, fault- and fault-type-specific; replicated on PC 2 (+10.2 [+8.6, +11.8]) | strong | Ch. 5 §5.2; Ch. 6 §6.5.3 |
| e-prop on SNN v2 | ≡ frozen under dropout (pilot) and under all P3 shifts | moderate (pilot) / strong (P3) | Ch. 5 §5.3–5.4 |
| H1′ adaptation map | **Not supported as stated**: synaptic rules do nothing on SNN v2; homeostatic threshold adaptation (ThreshAdapt) is the only mechanism with effects, and their sign depends on the shift. Under the full R4 criterion (vs Frozen **and** vs DR-frozen) it "adapts" in exactly one cell: cmd_latency, +3.6 vs Frozen, +2.2 [+0.7, +3.7] vs DR, 50 % [33, 66] of a small (+7.2) ceiling gap. Its harm (steer bias) and its gain (latency) both scale with severity; it leaves no trace after the shift (no drift cost, no transfer) | strong (pre-registered, 120 units per cell, replicated across PCs); DR control is weak | Ch. 5 §5.4–§5.5 |
| E1 trap maps | ThreshAdapt +18.6 (PC 2) breaks stalls in unfamiliar wall geometry; it does **not** learn the trap (DiD not met). The deficit is mostly out-of-distribution: a net trained on disjoint trap layouts reaches 77.8 % (+50.4) | moderate (60 units; MDE 14.2 pts) | Ch. 5 §5.5.2 |
| Safe homeostasis (S4′ gate) | An efference-copy gate removes the steer-bias harm at every severity and is non-harmful on 5 held-out shifts, with small leaks on mild one-sided pulls. It is **protective, not adaptive**: it keeps only 15–18 % of the latency gain, and its latency pass (S4′ C2) did not replicate on fresh units | strong for non-harm; weak for generality (only one held-out shift moved ThreshAdapt) | Ch. 5 §5.5.3–§5.5.5 |
| H1 restated (meta-learned rule, held-out family) | not tested (M10) | — | Ch. 11 |
| H2 energy | SNN v2 881 nJ: 2.70× below dense, 1.37× below sparse int8 MLP; 0.83× of its own sparse 3-bit twin | analytical only, conditional on the SRAM model (§10.4) | Ch. 8 |
| HL locomotion | In MuJoCo, a sparse distilled spiking walker (no CPG) walks the held-out set without falls at 26.3 nJ/step int8, 4.8× below an int8 MLP of the student's size, **at worse velocity tracking** (+0.046 m/s, not equivalent). A CPG prior gives a cheaper gait (lower CoT) but more falls and no energy win — the same pattern as the single-seed Isaac study | 3 seeds, pre-registered selection, held-out set; MuJoCo only; analytical energy | Ch. 7 §7.6, §7.8 |
| H3 hardware | Simulation-level groundwork only: int8 fixed-point SNN v2 is TOST-equivalent to float in closed loop (int4 loses 10.3 pts); plasticity state needs 24-bit or stochastically rounded storage; an HLS core is bit-exact with the golden model in C-simulation. **Nothing synthesised, no measured power or latency**, so H3a–H3e are untested | — for H3a–e; strong for H3c in simulation (120 units) | Ch. 9; F2 `TODO(W2)` |
| D-A devices | Realistic 32-level devices keep 91 % [68, 118] of the e-prop gain (linear L32: 101 %); 16 levels keep about a quarter (significant **and** TOST-equivalent to 0 within ±5 pts); 8-level devices break learning; anchor-only ≈ 0. The pilot's 16-level +8.8 was ≈ 4× too high (erratum) | powered (120 units); device-cost contrasts rest on 3 programmed nets | Ch. 6 §6.5 |
| H4 noise robustness | **refuted**: at σ = 0.8 frozen MLP 38 % vs frozen (rate-coded) SNN 18 % | 5 seeds × 10 episodes per point; old rate-coded net only | archive/M6_energy/README.md "Result 6" |

*Table 10.1 — State of the answers, 3 Dec 2026.*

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
strong and fault-aware, synaptic plasticity had almost nothing left to do (Chapter 5). The same
TD-driven e-prop rule that adds +10.1 pts to the weak first-generation nets under dropout is
equivalent to frozen on SNN v2 under the same fault, and at a learning rate matched to its update
size it damages the net (−14.4). This matches the test-time-adaptation literature, where gains
shrink or turn negative as the source model becomes stronger and more robust, and where a
domain-randomised policy with memory already adapts implicitly (Chapter 5 §5.6). Two things keep
this from being more than a plausible reading. First, it rests on two points (weak vs strong
network), not on a dose-response over headroom: the per-unit headroom regression proposed in D25
has not been run. Second, the one falsifiable prediction derived from it before P4 — that a
domain-randomised frozen net would absorb most of the latency gain of threshold adaptation —
failed (DR-frozen +1.4 vs ThreshAdapt +3.6). The thesis should therefore state the P1 → P2 contrast
as an observation consistent with a headroom effect, not as a demonstrated mechanism.

**(b) Adaptation through neuron state — and its price.** ALIF > LIF (early, underpowered), the
vanishing of synaptic plasticity, and threshold adaptation being the only mechanism with effects
all point to the neuron's operating point as the cheap adaptation variable: 1,024 threshold offsets,
not 318k synapses. Its danger is just as clear and is now quantified. A homeostatic rule restores
a reference firing statistic whether or not that helps; under a steering bias it desensitises
exactly the neurons that carry the compensating turn (Chapter 5 §5.5.3), and the harm grows with
the bias (−8 → −30 pts over 0.3–0.7 rad/s). The same rule helps more the longer the actuation delay
(+4.2 at 1 s, +6.9 at 1.4 s). A gate driven by the controller's own steering asymmetry makes the rule
non-harmful on every shift tested (nine: the four phase-1 shifts and five held-out ones, plus four
severities each of steer bias and latency), with small leaks on mild one-sided pulls,
but it does so by switching adaptation off whenever the controller steers persistently — which
also happens under latency, so most of the latency gain is lost. On the walker, homeostasis is
harmful under a weak leg, a command-based (efference) gate never sees the fault, and a reafference
gate (servo tracking error) reduces but does not remove the harm. The general lesson is that
"safe" and "adaptive" pulled in opposite directions for every gate tried: a gate needs a signal
that tells *helpful* from *harmful* drift, and none of the signals tested so far (steering
asymmetry, fore-aft and leg-deviation asymmetry, servo error) does that; they detect that *a* shift
is present. Finding such a signal, or meta-learning one (M10), is the open problem this thread
leaves.

**(c) Sparsity, not spikes.** Every energy advantage in the project — navigation and locomotion —
comes from activation sparsity in an event-driven datapath, and an equally sparse quantised ANN
captures most or all of it (Chapter 8). The MuJoCo walker sharpens the point: its 4.8× margin over
the int8 MLP comes with worse tracking, and the non-spiking MLP student of the same size matches the
teacher exactly, so part of the margin is bought with control quality. The hardware argument for a
spiking controller is therefore about the datapath (event-driven, state in registers, held
currents, local plasticity), which an FPGA can test directly (Chapter 9), and about the memory
system it is built on (§10.4).

## 10.3 Limitations

The limitations below bound every claim in Chapters 4–9. Each is stated with what it does and does
not affect.

1. **One simulator per layer, no hardware in the loop, no real robot.** All navigation results come
   from MuJoCo (Go2 model from MuJoCo Menagerie) driving a Playground-trained MLP walker. The
   locomotion results come from Isaac Lab/PhysX (single-seed L-track, Chapter 7 §7.2–§7.6) and from
   MuJoCo (L9/L9b, 3 seeds). No result has been checked in a second physics engine for the *same*
   controller, and nothing has been run on the robot. Effects that depend on contact dynamics
   (falls, collisions at walls, CoT) are the most exposed. What partly mitigates this: the L-A
   findings (CPG gives a cheaper gait but no energy win) reappeared qualitatively in MuJoCo with a
   different teacher (Chapter 7 §7.8).
2. **Locomotion in the integrated system is MuJoCo-only, and CoT is not comparable across
   simulators.** The walker that the navigator could actually drive (`t2c_sp`) exists only in
   MuJoCo, where the XML joint damping absorbs ≈ 105 of 110 W of actuator power, so mechanical CoT
   is ~2 rather than Isaac's ~0.15 [src: archive/L9_mujoco_spiking_walker/README.md §0]. CoT is
   compared only within one simulator. Every navigation experiment in Chapters 4–6 used the MLP
   walker, not the spiking one; the only navigator-on-spiking-walker evidence so far is a
   20-episode exploratory demo (16/20 vs 17/20 goals). The pre-registered full-stack run (L-C) is
   pending (`TODO(W2)`, Chapter 7 §7.10).
3. **Two machines, not bit-reproducible across them.** P1, P2, P3, the D-A pilot and all network
   training ran on PC 1 (Windows); P4, S4′, S4b, E5/E6, the D-A grid, F1, L9 and L9b ran on PC 2
   (Linux, MuJoCo pinned to 3.17.0). The same unit gives different episodes on the two machines
   (e.g. 4/30 matching episodes for a frozen SNN v2 unit, 1/30 for a P1 unit), because platform
   floating point (MSVC vs glibc libm) is amplified by contact dynamics; each machine is
   deterministic on its own (30/30 on re-run) and the MuJoCo version (3.11–3.17) and torch build
   do not matter [src: archive/W1_weekend_2026-11-28/README.md "Step 0 verification";
   docs/debug-log/2026-11-27_cross-platform-nonreproducibility.md]. Consequences: (i) no PC-1 row is
   ever paired with a PC-2 row — every PC-2 study re-ran its own reference arms; (ii) cross-machine
   agreement is distributional only: the ten P3 arm × experiment cells re-run on PC 2 agree within
   ±2.2 pts (TOST-equivalent in 9/10; E1 ThreshAdapt −2.2 [−8.0, +2.7], TOST p 0.16) while only 2–23 %
   of episodes are identical, and the e-prop gain replicates (+10.2 vs +10.1) [src:
   archive/P4_dr_ceiling/README.md §3; archive/DA_device_plasticity/README.md "Powered grid tier 1 —
   result"]; (iii) tables that mix PC-1 and PC-2 numbers (e.g. Table 5.7) must say so, and P3's PC-1
   effects (+19.9 / −25.8 / +3.5) and P4's PC-2 re-runs (+18.6 / −25.1 / +3.6) are two estimates, not
   one. Single replays and GIFs are platform-specific illustrations.
4. **The trap maps (E1) are out of distribution.** Walls made of disc chains were absent from
   training, and a net trained on other walls closes 50 of the 71 pts to the MPC teacher. ThreshAdapt's
   E1 gain is therefore a statement about breaking stalls in unfamiliar geometry, not about learning
   a map; the pre-registered "learns" criterion (DiD + GEE) was never met. E1 has 60 units and an
   MDE of 14.2 pts with the ceiling in the Holm family, so the ThreshAdapt − DR contrast (+10.2,
   p 0.075) is underpowered, and the per-layout complementarity of DR and ThreshAdapt is descriptive.
5. **Weak domain-randomisation control, recipe-limited ceilings.** DR-frozen is within ±1.4 pts of
   Frozen under every E2/E3 shift (shift episodes ≈ 7 % of its training data; a reset-per-decision
   net cannot identify a shift that shows only over time), so the second half of the "adapts"
   criterion (Δ vs DR ≥ 0) is close to the first. A stronger DR control (more DR data, history input)
   was not run. The ceilings (two DAgger rounds, warm start) are lower bounds on what offline
   retraining can reach, so "% of ceiling recovered" is an upper bound on the true fraction.
6. **Few training seeds; some contrasts rest on even fewer independent objects.** Navigator arms
   have 3 training seeds (per-seed CIs ±6–7 pts per cell); unit-level CIs over 120 units describe
   evaluation noise around those 3 networks, not variability over training runs. In the D-A grid
   the device programming is deterministic per net, so every device-cost contrast rests on 3
   programmed networks (the "+13.8" of Frozen dev L8 is one network). The Isaac L-track is single-seed
   with test-set arm selection (L-A); only L9/L9b have 3 seeds and a held-out test.
7. **Multiplicity is controlled within experiments, not across the thesis.** Holm correction is
   applied within each pre-registered family; across the dozens of families in Chapters 4–9 no
   global correction is made. Marginal single results should be read with that in mind: S4′'s latency
   criterion (Holm p 0.02) did not replicate on fresh units (+0.8 [−0.8, +2.3]); the L16 device gain
   (Holm p 0.028) is also TOST-equivalent to zero; P4's one "significant" replication difference
   (no-shift Frozen +1.3 [+0.1, +2.4]) is one of 10 uncorrected tests.
8. **Post-hoc designs with pre-registered tests.** Several mechanisms were designed after seeing the
   result that motivated them: the S4′ gate signal (after the steer-bias diagnosis), the L9b
   reafference gate (after the efference screen failed), the second device-DAgger round, and the D30
   leak/threshold form. Their tests were hash-locked before the evaluating runs, but the *choice to
   run them* is post hoc, and L9b reused a held-out set that had already been looked at (hence the
   fresh replication set). GIF units chosen after the results (P4) are illustrations, not evidence.
9. **The navigator's failure floor is set by an unrelated failure mode, and the teacher is
   privileged.** Dynamic-obstacle collisions dominate SNN v2's failures (25.7 of 28.7 failures per
   150 episodes) [src: archive/P2_snn_v2/README.md §1]; no shift training or plasticity rule reduces
   them, so adaptation is measured on top of a floor it cannot touch [src:
   archive/R1_thesis_review/README.md §3 item 7]. The MPC teacher uses exact obstacle prediction the
   students cannot observe, and the P4 labels under steer bias and latency came from a *shift-aware*
   teacher variant.
10. **Energy is analytical, and the hardware is unsynthesised.** All energies come from a 45 nm
    arithmetic + SRAM model with measured activity; none is measured. The FPGA golden model and HLS
    core are C-simulated only (no Xilinx toolchain installed); latency figures are estimates and the
    board BRAM counts were taken from memory, to be checked against datasheets. The SNN's advantage
    depends on where state lives and what a weight fetch costs (§10.4).
11. **The device model is behavioural and covers one network and one fault.** NeuroSim-style levels,
    nonlinearity, c2c/d2d and programming error; no read noise in the grid, no IR drop, drift,
    retention or endurance; an exact mid-scale reference conductance; only the old networks under
    dropout 0.20. The tier-1 grid does not isolate the c2c limit (tier 2 not run). The walker device
    results use frozen weights only.
12. **Limited mechanism and parameter coverage.** ThreshAdapt's η sits at the edge of its screening
    grid; the gate's thresholds were screened on steer bias only and under-close on milder one-sided
    pulls; E5 tested one shift sequence with 10-episode windows. The meta-learned rule that the
    restated H1 asks for (M10) was never run, so H1 in its R1 form is untested, not refuted.

## 10.4 Compute-in-memory: what the results do and do not say

This thesis has no measured compute-in-memory (CIM) numbers, and it reports no quantitative CIM
energy scenario; that was a deliberate decision [src: archive/R4_experiment_design/README.md §3 "CIM
framing"; archive/R5_prodromakis_link/README.md "Verdict"]. Three results nevertheless bear directly
on CIM, and together they say more than the one-line framing of Chapter 8 §8.8.

**Where the energy goes, and why that cuts both ways.** Under memory-aware accounting the dominant
cost is moving weights out of on-chip SRAM: 97 % of the energy of the int8 QNN twin is weight
fetches (≈ 6.8 pJ each from a 278 KB SRAM, against 0.2 pJ for an int8 multiply), and the
SNN-vs-QNN break-even firing rate is set by the memory system rather than by the network — our
15.6 % at T = 5 becomes Yan et al.'s 5.7 % under their network-on-chip costs, and their equations
give our 15.5 % once our weight-fetch energy is plugged in [src: archive/E1_energy_v2/README.md "E1c
Findings"]. CIM removes exactly this term, which is the argument for it. But it removes it for the
ANN as well, and the SNN v2 advantage (2.70× over a dense, 1.37× over a sparse int8 MLP) is
essentially an advantage in *how many weights are fetched*. Inside a crossbar the cost structure
changes to row activations, peripheral converters and writes, which this model does not contain.
Whether event-driven sparsity keeps, gains or loses its margin there is therefore open; the honest
statement is that the 2.7× figure is conditional on an SRAM-based digital accelerator. (This is an
interpretation of the accounting, not a computed result.)

**Learning inside the array.** If plastic weights are conductances, the D-A grid gives a concrete
design target: ≥ 32 conductance levels (≈ 5 bits) keep the full e-prop gain even with ν = 2
nonlinearity, 2 % cycle-to-cycle and 5 % device-to-device variation, while 16 levels keep about a
quarter and 8 levels break learning (Chapter 6 §6.5). The exploratory observation that matters most
for a device engineer is that the limit is **update resolution, not static programming error**:
realistic L32 and linear L16 have about the same programming error (0.31 vs 0.28 relative) but keep
91 % vs 23 % of the gain. One e-prop update is far below one device level (median 7.5×10⁻⁵ of an L16
step in the input layer), so learning on a coarse device becomes rare, full-level, stochastically
rounded jumps. This points to the standard fix in the literature — accumulate updates digitally and
write one pulse only above half a device step (Demirag et al. 2021, e-prop on PCM) — which is being
tested now (D-A2, `TODO(W2)`, Chapter 6 §6.5.5). Two further device-level points follow from the
data and the literature: a unit issues ≈ 2×10⁷ write pulses per 30 episodes on each plastic layer,
so endurance and per-pulse write energy, not read energy, would decide the cost of on-chip learning;
and our model, like Renaudineau et al. (2026), keeps program-and-verify out of the learning loop
(they report ≈ 460× lower update energy without it), but it assumes an exact reference conductance,
which Rasch et al. (2024) identify as a first-order problem in real arrays [src:
docs/references/memristors_hardware.md "R6 sweep"]. Device-aware fine-tuning of the walker (Chapter 7
§7.9) shows the inference-side counterpart: frozen weights programmed into 16-level devices destroy
a distilled walker (69 % falls) unless the network is trained with the device in its forward pass
(7.4 %), and then it is tied to that level grid.

**The same lesson in digital fixed point.** F1 found the analogous asymmetry on the FPGA path. int8
(and int6) storage of SNN v2's weights is TOST-equivalent to float in closed loop, but 8-bit
round-to-nearest *plasticity state* silently freezes both rules at the P3 learning rates: no
ThreshAdapt offset moves at η = 2⁻¹⁰, and every e-prop update is below one int8 LSB. The fix is the
same as on the devices — more update resolution (24-bit offsets) or stochastic rounding (16-bit + SR)
— not more storage precision (Chapter 9 §9.5). Across both substrates, then, *a memory that is good
enough to hold a trained network is not automatically good enough to learn in*, because learning
increments are orders of magnitude smaller than a storage step. Stochastic rounding (used in both
the device model and the golden model) and a higher-precision accumulator (D26, D29) are the two
remedies; their costs in a real array or on the FPGA are not yet measured. The required numbers are
network-specific (old navigator, SNN v2, walker) and should not be pooled into one "bits needed".

**Neuron state and sensors rather than synapses.** The one mechanism with effects on SNN v2 adapts
1,024 threshold offsets, not synapses, so it does not need a plastic crossbar at all; ALIF-type
adaptive thresholds have a published nanodevice realisation (DEXAT, Shaban et al. 2021) [src:
docs/references/memristors_hardware.md "R6 sweep"]. At the sensor end, the adaptive-threshold
sigma-delta encoder of S4′ — the software analogue of the Prodromakis group's volatile-memristor
adaptive delta-modulation encoder (Guo et al. 2025) — was equivalent in accuracy on lidar_yaw and
sensor bias and emitted 28–40 % fewer input events (Chapter 5 §5.5.3) [src:
archive/R5_prodromakis_link/README.md; docs/references/neuromorphic_robotics.md]. That is the
strongest concrete link between this work and memristive hardware: an in-sensor encoder that saves
events without a detectable accuracy cost on the shifts tested (its trained-fault result is
inconclusive, −2.2 [−5.8, +1.3], TOST p 0.068), and a plastic-synapse resolution target (≥ 32 levels, or
accumulate-then-write) for on-chip e-prop. Multi-state metal-oxide synapses with the modelled
behaviour exist (Serb et al. 2016 `[cite-TODO]`).

**What would make this quantitative.** Measured per-read and per-pulse energies for a specific
device from a cited source, a crossbar periphery model, and the D-A model run on real device
statistics — for example on the Patras group's FPGA in-memory-computing emulator (Bougioukou et al.
2025, IEEE I2MTC) [src: docs/references/memristors_hardware.md] — would turn this section into a
scenario. Until then CIM stays a direction supported by the accounting and the device study, not a
claim.

## 10.5 Process lessons (with the errata they produced)

Each of these changed a conclusion at some point and is documented in the archive or debug log:

1. **One seed lied repeatedly**: M4's "30 %", M4c's sand/ice, "T = 1 matches the MLP" (78.7 %)
   [src: WEEKEND_PROMPT_2026-11-28.md §8; archive/T2_student_v2/README.md item 5].
2. **A pilot is not a result**: the D-A pilot's "16-level e-prop +8.8 [+0.5, +17.0]" (8 units)
   became +2.4 [+0.4, +4.5] at 120 units; an erratum was issued in the archive and in every chapter
   that quoted it [src: archive/DA_device_plasticity/README.md "Erratum"].
3. **Marginal passes need replication**: S4′'s latency criterion did not replicate on fresh units
   (Chapter 5 §5.5.5).
4. **Read the code, not the variable name**: the P1 dropout onset was documented as 8 s; it is
   0.5 s (`sensor_dropout_start` is a beam index) [src: archive/P1_powered_retest/README.md erratum].
5. **Type-check flags**: a string `"Frozen"` passed as `learn=` made "frozen" device arms learn
   [src: archive/DA_device_plasticity/README.md "Pilot incident"]. The fixed-point analogue — 8-bit
   plasticity state that silently freezes learning — was caught by design in F1 (Chapter 9 §9.5).
6. **Offline loss ≠ closed-loop behaviour; good reward ≠ walking; no falls ≠ walking**: the
   belly-flop walker, the copycat carry student, the T = 5 upright walker that fell late despite
   equal val-MSE, and the 9-level device walker that "never fell" because it stood still [src:
   archive/L4_gait_check/README.md; archive/T2_student_v2/README.md; archive/L5_energy/README.md;
   archive/L9_mujoco_spiking_walker/README.md §5b].
7. **Paired designs need paired tests**, and nulls need MDE and TOST [src:
   archive/R1_thesis_review/README.md §3].
8. **Check every figure and derived metric by eye**: L4/L5 path lengths were double-counted [src:
   archive/L8_temporal_shrink/README.md TL;DR]; a shared y-axis put the labels of P4's Δ figure next
   to the wrong points [src: archive/P4_dr_ceiling/README.md §10].
9. **Never write outputs into input paths**: a path bug overwrote L-A DAgger files; they were
   re-collected and the termination counts reproduced exactly [src:
   archive/LA_cpg_residual/README.md §7]; the D-A grid's first launch overwrote three committed
   pilot weight logs (restored from git) [src: archive/W1_weekend_2026-11-28/README.md "Track A
   incident"].
10. **A shift that does nothing may be a bug**: the L9 friction shift was inert (contact priority),
    found because the friction family equalled "no shift" [src:
    docs/debug-log/2026-11-28_l9-friction-shift-inert.md].
11. **Reproducibility is per machine**: archived PC-1 rows could not be reproduced on PC 2
    (§10.3 item 3); every reference arm was re-run.
12. **Check diffs of curated documents before committing**: one weekend commit replaced the whole
    decision log with its newest entry (D1–D31 deleted), restored from history; log timestamps that
    had been estimated instead of read were corrected [src: archive/W1_weekend_2026-11-28/README.md
    "ERRATUM" entries].

## 10.6 Relation to the literature (draft points)

* Consistent with Frémaux & Gerstner (2016) on scalar third factors, and with the R1 survey finding
  that published online-adaptation successes use meta-learned rules or neuron-state adaptation.
* Consistent with Subramoney et al. (2024) on adaptation through neuron state.
* Consistent with the test-time-adaptation literature (TTAB 2023; RDumb, SAR, PeTTA) that
  adaptation gains shrink on strong sources and that long-horizon adaptation needs filtering,
  anchoring or resets — the S4′ gate is a filter of this kind, and E5 shows the homeostatic state
  resets itself within seconds [src: archive/R6_literature_2026-11-28/README.md Topic 2].
* Consistent with Dampfhoffer et al. (2023), Yan et al. (2026) and STEP (2025) that memory-aware
  accounting erases most per-op SNN advantages.
* Consistent with Jiang et al. (2023), ES-Parkour and Van den Berghe et al. (2025) that teacher
  guidance is the practical route to spiking locomotion.
* Consistent with Demirag et al. (2021) that per-step writes of small e-prop updates fail on coarse
  devices (Chapter 6).
* *Contrast to write:* FireFly-P and Hebbian Attractor Networks report adaptation without a frozen
  or DR baseline; this thesis's protocol (paired, DR-frozen, ceiling, held-out shifts) is the missing
  comparison. TEMPO (2026), the nearest legged-robot test-time-adaptation comparator, also needed
  explicit stabilisers [src: archive/R6_literature_2026-11-28/README.md Topic 2].
