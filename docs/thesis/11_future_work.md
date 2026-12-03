# Chapter 11 — Future work

> Status: **outline**, updated 2026-12-03. Ordered by how directly each item answers an open thesis
> question. Items completed in W1 (E5/E6, S4′ and its held-out test, the adaptive encoder, the
> L7-style PPO, the walker device study) moved to Chapters 5–7. Items running in W2 (L-C, L9c, F2,
> D-A2) have `TODO(W2)` slots in Chapters 6, 7 and 9.

## 11.1 Adaptation

1. **Meta-learned three-factor rule (M10, H1 restated).** OpenAI-ES over a small shared rule
   (Δw = η·m·(A·e_pre·e_post + B·e_pre + C·e_post + D), learned modulator mix, decay toward W0;
   ~20–50 parameters), meta-trained across a shift distribution and tested on a **held-out** family
   against DR-frozen and the ceiling [src: archive/R1_thesis_review/README.md §6 Phase B;
   ROADMAP.md row M10]. Lower priority now that both hand-designed rules are null on SNN v2, but it
   remains the field's working recipe (FireFly-P; Hebbian Attractor Networks on Go1)
   [sota_review_2026-11.md §1].
2. **E7 held-out family** with students trained on 3 of 4 fault families [src:
   archive/R4_experiment_design/README.md §3].
3. *(Done: E5/E6, Chapter 5 §5.5.5.)* A transfer test only makes sense for a mechanism with longer
   memory than the homeostatic thresholds (seconds) — e.g. a slower leak or the E1 cross-episode
   carry [src: archive/E56_dose_onset/README.md §4].
4. **A gate that is adaptive, not only protective.** The S4′ gate closes whenever the controller
   steers persistently, which also removes most of the latency gain. Open options: a selective gate
   (slower β or higher lo, closing only on sustained one-sided steering), a lower lo for mild pulls,
   neuromodulated / TD-gated adaptation (the M14 rule has an optional "surprise" gate); each needs
   fresh screening units and a new held-out shift, because the actuator_asym units are spent [src:
   archive/S4b_gate_heldout/README.md §6; archive/E56_dose_onset/README.md §7;
   archive/M14_new_arms/README.md §A].
5. **A stronger DR control** (more DR data or a history-input / recurrent DR navigator), labelled
   exploratory, to make the second half of the "adapts" criterion a real bar [src:
   archive/P4_dr_ceiling/README.md §6 caveat 1].
6. **Headroom regression** (per-unit plastic − frozen vs per-unit frozen success, P1 + P2 + P3
   pooled) and the SNN v2 trainability check proposed in D25 [src: docs/references/sota_decisions.md D25].
7. **H4 on SNN v2**: a LiDAR noise sweep on the deterministic-input navigator.

## 11.2 Navigator

1. **Dynamic obstacles** dominate the remaining failures; an RL fine-tune with a decaying BC term
   or a teacher with better yielding (M12) [src: archive/R1_thesis_review/README.md §6].
2. **Learned membrane carry inside SNN-driven DAgger** (S2 retried properly; the carry student
   rose from 46 % to 61 % with its own rounds) [src: archive/T2_student_v2/README.md "Update: S5"].
3. **Per-ray homeostatic input gate (S4).** The adaptive-threshold sigma-delta encoder was tested in
   S4′ (TOST-equivalent on lidar_yaw and sensor bias, 28–40 % fewer events; Chapter 5 §5.5.3); its trained-fault result was
   inconclusive (−2.2 [−5.8, +1.3], TOST p 0.068) and needs a powered re-test before adoption [src:
   archive/S4_homeostatic_gate/results_asd.md].

## 11.3 Locomotion

1. *(Done in MuJoCo: L9b pre-registered PPO, Chapter 7 §7.9.)* Remaining: remove the ~1 % top-speed
   falls that PPO adds (they fail non-inferiority on the replication set), and scheduled surrogate
   slopes (Van den Berghe et al. 2025) [src: archive/L9b_walker_followups/README.md §2].
2. **L-B weak-leg adaptation** without threshold homeostasis (which is harmful there): the CPG's
   per-leg amplitude/frequency handles (4–5 numbers instead of weights) [src:
   archive/LA_cpg_residual/README.md §5 item 3], driven by a reafference signal such as servo
   tracking error, the only signal that saw the fault [src: archive/L9b_walker_followups/README.md §4].
3. **L-C full stack** and **L9c device walker**: running in W2 (`TODO(W2)`, Chapter 7 §7.10).
4. A better fix for coarse device programming than extra device-DAgger rounds: a learned per-layer
   range, or write-verify-retry on the worst devices (the latter is part of L9c) [src:
   archive/L9b_walker_followups/README.md §3b].
5. A cheaper CPG input path (phase as bias current) [src: archive/LA_cpg_residual/README.md §6].

## 11.4 Hardware

1. FPGA phases D3–D5: UDP HIL with MuJoCo, INA228 power rig (H3a–H3e), memristor-style synapse
   unit with LFSR stochastic rounding and a device-fitted update curve [src:
   archive/R1_thesis_review/README.md §5–§6].
2. Tier-2 device sweeps (nonlinearity, c2c, range, read noise) at L32 — needed to answer the
   pre-registered "maximum c2c" read-out — plus a reference-conductance offset sensitivity (D26 (d))
   [src: archive/DA_device_plasticity/README.md "Powered grid design"; docs/references/sota_decisions.md
   D26]. The accumulate-then-write arm (D26 (b)) is running in W2 (D-A2, `TODO(W2)`, Chapter 6 §6.5.5).
3. A device-aware run on SNN v2 needs a re-scope (e.g. device-aware ThreshAdapt), since synaptic e-prop
   has no gain there to retain (Chapter 6 §6.5.4).
4. Device characterisation with real memristors (Knowm devices + SMU) to fit the update curve
   [memristors_hardware.md].
5. Collaboration with the Antonakopoulos group (Patras) on device-fitted FPGA synapse models
   [sota_review_2026-11.md §5].

## 11.5 Real robot

Deployment on the lab Go2 via sport-mode velocity commands (navigator only), bridging through the
Go2 EDU Jetson because `unitree_sdk2` has no ARMv7 build; low-level custom gait deployment is a
stretch goal needing a state estimator and safety watchdogs [locomotion.md; src:
archive/R1_thesis_review/README.md §5].
