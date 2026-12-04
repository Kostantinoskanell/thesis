# Chapter 11 — Future work

> Status: **outline**, updated 2026-12-04. Ordered by how directly each item answers an open thesis
> question. Items completed in W1 (E5/E6, S4′ and its held-out test, the adaptive encoder, the
> L7-style PPO, the walker device study) moved to Chapters 5–7. Items completed in W2 (L-C, L-C2, L9c,
> F2, D-A2, HR, BL, S5, E2b, E4, E7/E7b, L-B) moved to Chapters 5, 6, 7 and 9; the D-A2 θ = 1 amendment
> and the AV avoidability study were verified on 2026-12-04 and shape item 1 (M12). If the proposed W2 reframing
> (Chapter 10 §10.2(d)) is adopted, §11.2 item 1 (M12) becomes the first item of this chapter.

## 11.1 Adaptation

1. *(Done in W2 for one family: E7/E7b, Chapter 5 §5.6.7 — the 21-parameter M10 ABCD rule,
   meta-trained by OpenAI-ES with steer_bias held out, gives only a reward-independent perturbation
   effect, and a reward-dependence-constrained ES finds no reward-dependent rule.)* Remaining, before
   any H1 claim: a **different rule family** (node perturbation, or a learned critic as the third
   factor) or a much larger ES, with the reward-shuffle penalty inside the fitness; other held-out
   families (leave-one-out), since E7 tested one [src: archive/E7_heldout_family/e7b/README.md §5;
   docs/references/sota_decisions.md D39].
2. *(Done: the E7 held-out family, with a 3-family DR control "DR3".)* Exploratory follow-up: the E7 θ
   on plain SNN v2 gave +3.6 [+2.3, +5.0] vs Frozen (post hoc) and needs replication on new units
   before it is claimed [src: archive/E7_heldout_family/README.md §6 caveat 4].
3. *(Done: E5/E6, Chapter 5 §5.5.5.)* A transfer test only makes sense for a mechanism with longer
   memory than the homeostatic thresholds (seconds) — e.g. a slower leak or the E1 cross-episode
   carry [src: archive/E56_dose_onset/README.md §4].
4. **A gate that is adaptive, not only protective.** The S4′ gate closes whenever the controller
   steers persistently, which also removes most of the latency gain. Open options: a selective gate
   (slower β or higher lo, closing only on sustained one-sided steering), a lower lo for mild pulls,
   neuromodulated / TD-gated adaptation (the M14 rule has an optional "surprise" gate); each needs
   fresh screening units and a new held-out shift, because the actuator_asym units are spent [src:
   archive/S4b_gate_heldout/README.md §6; archive/E56_dose_onset/README.md §7;
   archive/M14_new_arms/README.md §A]. The W2 integral term (D34) is one such attempt: it gains on
   steer_bias but loses the latency gain and is only protective on held-out body shifts; its candidate
   fix is a latency-aware drive (integrate only while the steering sign is stable longer than the EMA
   window), which needs new screening [src: docs/references/sota_decisions.md D34].
   * **Noise control for the latency gain.** BL found 10 % random actions equivalent to ThreshAdapt
     under cmd_latency (secondary, ±5 bound wider than the effect); a pre-registered, tighter-margin
     test is needed before the one R4 "adapts" cell is called adaptation [src:
     archive/BL_deadlock_baselines/README.md §8].
5. **A stronger DR control** (more DR data or a history-input / recurrent DR navigator), labelled
   exploratory, to make the second half of the "adapts" criterion a real bar [src:
   archive/P4_dr_ceiling/README.md §6 caveat 1].
6. *(Done in W2: HR, Chapter 5 §5.6.3 — flat after the regression-to-the-mean correction; 41 % of
   SNN v2's second hidden layer dormant.)* Remaining (exploratory): whether reviving dormant units, or
   a learning signal that reaches them, changes the e-prop null [src: archive/HR_headroom/README.md §5].
7. **H4 on SNN v2**: a LiDAR noise sweep on the deterministic-input navigator.

## 11.2 Navigator

1. **Dynamic obstacles (M12) — the main open lever.** Moving-obstacle collisions are ≈ 90 % of
   no-shift failures in every arm (15.5 % of episodes; 37–56 % under the E4 world shifts), mostly side
   hits by movers the robot was not moving towards, and no plasticity arm moves them [src:
   archive/AU_experiment_audit/README.md §3 B; archive/E4_world_shifts/README.md TL;DR]. Proposed:
   an **obstacle-velocity / looming input channel** for the navigator (it currently sees only
   one-step sigma-delta events), plus the earlier options (an RL fine-tune with a decaying BC term, a
   teacher with better yielding) [src: archive/R1_thesis_review/README.md §6; ROADMAP.md row M12;
   docs/references/sota_decisions.md D32 E4 amendment]. **AV (2026-12-04) re-scopes M12** [src: archive/AV_avoidability/README.md]:
   * On E4's units, a clairvoyant MPC with mover velocities, which is the T1 teacher SNN v2 was distilled from (except under the pursuer), avoids 95.7 / 78.1 / 71.8 / 90.2 % of Frozen SNN v2's moving collisions (no shift / fast ×5 / pursuer / crowd).
   * So the floor is mainly a **student–teacher imitation gap** (+15 / +44 / +34 pts of moving collisions above its own teacher), not a world property or a missing teacher.
   * Velocity information carries 83–96 % of it: a position-only planner gets 4–12 %.
   * A geometric test on 465 Frozen collisions: 75 % are unavoidable from 1 s before impact, but only 13 % from 2 s. The robot commits too late.
   * A LiDAR-only looming reflex removes 1.9–2.4 pts (exploratory). The warning is in the scan; the escape policy is missing.

   M12 therefore becomes (i) give the student motion information (scan history / velocity estimate / recurrent memory), DAgger-trained in mover-shift worlds and measured against T1; and (ii) for the pursuer only, a pursuit-aware teacher with a wall-avoidance cost. Do not build a new teacher for constant-velocity movers.
   **M12 pilot (2026-12-04, negative)** [src: archive/M12p_motion_input/README.md; sota_decisions D40]: the pilot added a slow synaptic trace on the sigma-delta events (τ 0.38 s) and ran 3 mover-world DAgger rounds. The result was ≡ the same-recipe control ≡ Frozen. Gap to T1 closed −9 / +4 / −0 % (none / fast / crowd); no-shift success −2.4 pts. Every net agrees with T1 on only 59–60 % of unseen mover decisions. **So the next step is imitation fidelity on near-collision states** (stronger or mover-weighted training, sharper labels when time to collision is under 2 s, a fixed validation set). Re-test motion inputs only once a student fits T1 better than Frozen offline. **M12f (offline)** measured the gap directly [src: archive/M12f_imitation_fidelity/README.md]. Near collisions (TTC < 2 s), Frozen agrees with T1 in only 45 % of states, against T1's own re-plan ceiling of 89 %. A pre-registered grid of 48 fine-tuning recipes did not beat Frozen. **M12g** confirmed the DAgger label inconsistency (13 % of labels). Fixing it gives +3.8 pts, but the best student reaches only +4.0 pts over Frozen near collisions, short of the +10 target [src: archive/M12g_label_consistency/README.md]. The remaining levers are student capacity, DART-style teacher-driven noisy data and q-regression distillation. Until one of them works, the moving-obstacle floor is best framed as an imitation-capacity limit of the SNN student.
   Also proposed by the audit: make movers bounce off static obstacles (as a new registry flag that
   keeps defaults bit-identical) and report the moving-collision rate per 100 s of exposure.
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
2. *(Done in W2: L-B as designed, Chapter 7 §7.10.4 — no reward-modulated rule adapts the walker; a
   leg-weakness DR walker helps.)* Remaining (exploratory): a rule whose third factor is a fall-risk /
   posture signal (e.g. the L9b servo-tracking error) with a much smaller step, compared against DR and
   an η = 0 noise control; and a DR walker that also removes the forward heading drift [src:
   archive/LB_weak_leg/README.md §9].
3. **Close the full-stack gap** (L-C −5.9 pts vs the teacher walker; L-C2 closed-loop DAgger did not
   close it). The exploratory L-C2 reading is that the spiking walker is slower and so exposed to
   movers longer; the proposed next lever is **forward-speed tracking at navigator commands** (e.g.
   PPO-fp or speed-weighted distillation), tested against a speed-matched teacher control [src:
   archive/LC2_closed_loop_dagger/README.md "Caveats" 3; docs/references/sota_decisions.md D33
   amendment].
4. *(Done in W2: L9c write-verify and device-in-the-loop PPO, Chapter 7 §7.10.1.)* Remaining: close
   the planar-tracking gap to float (+0.02–0.05 m/s), write-verify with a noisy read or tighter
   tolerance, and evaluating the 250/500/750 PPO checkpoints (not evaluated by design) [src:
   archive/L9c_device_walker/README.md §6].
5. A cheaper CPG input path (phase as bias current) [src: archive/LA_cpg_residual/README.md §6].

## 11.4 Hardware

1. FPGA phases D3–D5: UDP HIL with MuJoCo, INA228 power rig (H3a–H3e), memristor-style synapse
   unit with LFSR stochastic rounding and a device-fitted update curve [src:
   archive/R1_thesis_review/README.md §5–§6]. F2 (W2) designed and C-simulated the plasticity engine
   bit-exactly; its next steps are synthesis, co-simulation and the HIL plan (`fpga/README.md` §5b),
   which **need a licensed Xilinx toolchain — a decision for the student** [src:
   archive/F2_plasticity_engine/README.md §7; ROADMAP.md row F2].
2. Tier-2 device sweeps (nonlinearity, c2c, range, read noise) at L32 — needed to answer the
   pre-registered "maximum c2c" read-out — plus a reference-conductance offset sensitivity (D26 (d))
   [src: archive/DA_device_plasticity/README.md "Powered grid design"; docs/references/sota_decisions.md
   D26]. The accumulate-then-write arm (D26 (b)) was run in W2 (D-A2, Chapter 6 §6.5.5: 95 % at
   realistic L16); its θ = 1-step hysteresis arm loses most of the gain (38 %; amendment 2), and a direct dither test
   (amendment 3) found that random dither hurts while a 50-decision cancel window saves 37 % of writes at no detectable cost. So prompt credited writes matter, not dither. Open: θ ≈ 0.75 with traffic matched. Sharing or sparsifying the 12-bit buffer is open [src:
   archive/DA2_accumulate_write/README.md "Write traffic and buffer cost"].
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
