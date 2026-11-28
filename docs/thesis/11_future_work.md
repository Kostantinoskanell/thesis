# Chapter 11 — Future work

> Status: **outline**. Ordered by how directly each item answers an open thesis question. Items
> that are running this weekend are in Chapters 5, 6, 9 (filled 2026-11-28), not here.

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
3. **E5 onset → offset → second shift** (forgetting and drift of the threshold state) and **E6
   dose-response** for the shifts with effects (cmd_latency, steer_bias) [src: same].
4. **Safe homeostasis** beyond S4′: neuromodulated / TD-gated threshold adaptation (the M14 rule
   already has an optional "surprise" gate) [src: archive/M14_new_arms/README.md §A].
5. **H4 on SNN v2**: a LiDAR noise sweep on the deterministic-input navigator.

## 11.2 Navigator

1. **Dynamic obstacles** dominate the remaining failures; an RL fine-tune with a decaying BC term
   or a teacher with better yielding (M12) [src: archive/R1_thesis_review/README.md §6].
2. **Learned membrane carry inside SNN-driven DAgger** (S2 retried properly; the carry student
   rose from 46 % to 61 % with its own rounds) [src: archive/T2_student_v2/README.md "Update: S5"].
3. **Per-ray homeostatic input gate (S4)** and the adaptive-threshold sigma-delta encoder
   (volatile-memristor analogue) for sensor bias, SNN v2's weakest trained family [src:
   archive/R3_snn_student_gap/README.md §4; archive/R5_prodromakis_link/README.md].

## 11.3 Locomotion

1. **L7 PPO fine-tune** of the sparse walker with decaying BC, an asymmetric privileged critic and
   scheduled surrogate slopes (Van den Berghe et al. 2025) to bring CoT down to the MLP's
   [src: archive/L8_temporal_shrink/README.md §6].
2. **L-B weak-leg adaptation** via the CPG's per-leg amplitude/frequency handles (4–5 numbers
   instead of weights) [src: archive/LA_cpg_residual/README.md §5 item 3].
3. **L-C full stack**: SNN v2 navigator commanding the spiking walker; energy per metre [src:
   archive/R4_experiment_design/README.md §3].
4. A cheaper CPG input path (phase as bias current) [src: archive/LA_cpg_residual/README.md §6].

## 11.4 Hardware

1. FPGA phases D3–D5: UDP HIL with MuJoCo, INA228 power rig (H3a–H3e), memristor-style synapse
   unit with LFSR stochastic rounding and a device-fitted update curve [src:
   archive/R1_thesis_review/README.md §5–§6].
2. Tier-2 device sweeps (nonlinearity, c2c, range, read noise) if the tier-1 retention curve
   warrants them [src: archive/DA_device_plasticity/README.md "Proposed powered grid"].
3. Device characterisation with real memristors (Knowm devices + SMU) to fit the update curve
   [memristors_hardware.md].
4. Collaboration with the Antonakopoulos group (Patras) on device-fitted FPGA synapse models
   [sota_review_2026-11.md §5].

## 11.5 Real robot

Deployment on the lab Go2 via sport-mode velocity commands (navigator only), bridging through the
Go2 EDU Jetson because `unitree_sdk2` has no ARMv7 build; low-level custom gait deployment is a
stretch goal needing a state estimator and safety watchdogs [locomotion.md; src:
archive/R1_thesis_review/README.md §5].
