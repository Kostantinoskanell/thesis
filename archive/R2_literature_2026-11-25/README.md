# R2 — Literature update and paper review (2026-11-25)

**Part of:** R1 thesis-review follow-up · **Status:** done (literature); the plan changes are tracked in D22 and ROADMAP

![plan changes](plan_changes.gif)

What this session covered:

* A close read of **Wang et al., Nat Commun 2026** (the plateau-neuron CPG on a Go2), sent by the user, plus an audit of its code repository.
* Two literature searches run in parallel:
  1. privileged teachers, the imitation gap, dynamic-obstacle navigation and fault-robust LiDAR students;
  2. 2025–2026 updates on spiking control, plasticity, neuromorphic/FPGA hardware and energy methodology.

How references were checked:

* Each one was verified by the searching agent on arXiv, the venue page or the publisher's site.
* **[U]** marks a detail that could not be verified.
* **★** marks a 2025–2026 paper.

---

## 1. Wang et al., Nat Commun 2026 — artificial plateau neurons for rhythmic quadruped locomotion

**Citation:** H. Wang, Y. Zhang, Q. Chai, …, H. Tang, Y. Xu, B. Yu. "Artificial plateau neurons with in-situ spike-malleability for rhythmic quadrupedal locomotion." *Nature Communications* (2026), article in press. doi:10.1038/s41467-026-72428-2. Received 20 Aug 2025, accepted 30 Mar 2026. Code: github.com/chaiqingao/go2_control. Data: Figshare doi:10.6084/m9.figshare.31746325.

### 1.1 What they built

**Device (PG-TS).** A plateau gate (PG) sits in series with a threshold switch (TS).

* The PG is a single-layer CVD MoS₂ channel with a single-layer CVD graphene floating gate (MoS₂/Al₂O₃/graphene/Al₂O₃ stack).
* The TS is a volatile Ag/Al₂O₃/Au integrate-and-fire switch.
* A non-volatile gate pulse sets the neuron's state:
  * V_PG = −10 V for 10 ms: "depolarised" (active). It then fires sustained spike bursts while an upstream pulse train is present.
  * V_PG = +10 V for 100 ms: "hyperpolarised" (quiescent). It stays silent even under input.
* This is bistable, plateau-like behaviour with a self-decaying burst amplitude. Changing the depolarisation strength makes burst amplitude and firing rate programmable ("spike malleability").
* Devices were fabricated on a 2-inch wafer.

**Circuits.**

* **2(PG-TS):** two PG-TS cells form an antagonistic extensor/flexor oscillator. Complementary gate programming gives 180° anti-phase bursts, with three encoding modes (EE, EF, EF2) whose phase relation is programmable.
* **4PG-TS:** four parallel gates sum currents by Kirchhoff's law into one TS. The authors call this a "neuromorphic MAC"; it widens the range of output spike amplitudes.

**Headline numbers.**

* **141.37 pJ/spike at 500 Hz.** It is derived from an average active transient power of 141.37 nW over 1200 spikes, with quiescent power neglected (Supplementary Note 1). It is a device-level figure.
* **5.62 µs latency.** The authors compare this with VO₂ oscillators (ms) and software SNN controllers (~10 ms).
* Table 1 compares against CMOS ASIC, insulator-metal-transition (IMT), organic and coupled-oscillator CPG circuits:
  * transistor count 2;
  * frequency 0–500 Hz;
  * 141.37 pJ/spike vs 2.67 µJ to 69 µJ/spike for the CMOS/IMT designs;
  * 100 pJ/spike for biology.

**Robot.** A Unitree Go2, in simulation (Isaac Gym) and on real hardware.

* **All hip joints immobilised.** Only 8 joints are driven (thigh and calf).
* Four 2(PG-TS) oscillators drive the left-front thigh/calf and right-front thigh/calf.
* The differential spike signal (extensor minus flexor) is Gaussian-filtered into a sinusoidal joint offset Δθ, so θ = θ_init + Δθ.
* That offset goes to the robot's PD controllers.
* "Diagonal synchronisation": LF and RH share a profile, and RF and LH mirror it. So 4 signal pairs drive 8 joints.

**Results.**

* Steady trotting at 0.15 m/s.
* A three-phase "adaptive" sequence (stepping in place → 0.15 m/s → 0.4 m/s), switched by changing the input voltage to the circuits (optical bias).
* 200 ms left/right phase offset.
* **13.64% lower total motor-drive power** at 0.4 m/s than "a conventional MCU-based PD controller" (Supplementary Fig. 19).

### 1.2 Code audit: github.com/chaiqingao/go2_control (read 2026-11-25)

**Repository facts.**

* Python, 13 files, 14 KB, 3 commits, last push 2026-02-02.
* **No licence**, no data files, and no spiking-neuron model anywhere in the code.

**How the controller works.**

* The control signal is **open-loop playback of a precomputed table**.
  * An `.xlsx` of recorded extensor/flexor traces (not included) is converted to `.npz` as ex − fx for four channels.
  * It is resampled to 1 ms over 10 s.
* Revised version:
  * Gaussian smoothing with σ = 2400 samples;
  * per-speed-stage affine maps (w, b) for thigh and calf;
  * fixed phase offsets;
  * a 1 s crossfade between the "stride / small / high" stage tables.
* Original version: σ = 100, phase rolls [37, 72, 237, 372], scales ×40 / ×32, action_scale 0.25.

**Robot interface.**

* `unitree_sdk2py` over DDS in low-level mode (`rt/lowcmd`, `rt/lowstate`, level_flag 0xFF, motor mode 0x01, CRC).
* Commands are sent at **500 Hz** with Kp 60 (original) / 80 (revision), Kd 5, dq = 0, tau = 0.
* The script releases the built-in sport mode first: StandDown, then a ReleaseMode loop.
* Hip targets are forced to 0.0 in the revision.

**Feedback.** **None.** The only sensor read is the joint angles at the first tick, used for the stand-up and ramp-down. No IMU, foot-contact or velocity command is used. The simulation policy ignores its observation.

**Isaac Gym.** The environment is not included. The README says to drop the files into `unitree_rl_gym` / `legged_gym`, and `play.py` expects `16types_10s_ExtensorandFlex.npz`, which is not in the repo. **The repo cannot be run as published.**

### 1.3 Critical assessment: useful for us?

**What is genuinely useful.**

1. **CPG as a structural prior for our locomotion layer.**
   * The paper is another data point that a rhythm generator plus PD control produces a stable Go2 trot with very little computation.
   * That supports a **"CPG + residual spiking policy"** option for L7. A spiking network would modulate the amplitude, frequency and phase of an oscillator (and add a residual) instead of outputting 12 joint targets directly.
   * This is the architecture of CPG-RL / AllGaits (Bellegarda & Ijspeert) and of Han & Sengupta 2026 (A1 in MuJoCo), in §3.1 below.
   * It is a credible fallback, given that direct spiking PPO failed for us (L-series).
2. **A clean contrast for our thesis framing.**
   * Their system is **open-loop**: fixed rhythms, switched by an external voltage, with no sensing.
   * Ours is **closed-loop**: perception (LiDAR) → spiking navigation → spiking locomotion with proprioception, and we test it under sensor faults.
   * We can cite them as the state of the art in *device-level* neuromorphic rhythm generation, and position our work as *system-level* closed-loop control with adaptation.
3. **Energy-reporting lesson: what NOT to compare against directly.**
   * 141 pJ/spike is a device figure. It excludes quiescent power, peripheral circuits (the inverted transimpedance amplifier, filtering, ADCs) and the PD loop itself, and it says nothing about per-decision energy.
   * Our E1 energy model v2 deliberately counts memory and state traffic per decision. Putting their pJ/spike next to our nJ/decision would be apples to oranges.
   * We should cite them only with this caveat, and our FPGA numbers must be system-level (INA228 at the DC input).
4. **Hardware track.**
   * A floating-gate 2D-material neuron with non-volatile state is in the same family as the PCM/memristor work of the Patras group (Antonakopoulos).
   * It is relevant context for our planned FPGA "memristor-style synapse unit" (D5: bounded, stochastic, device-fitted update curve).
   * Their 4PG-TS Kirchhoff MAC is the textbook analogue in-memory MAC that D5 would emulate digitally.
5. **Deployment recipe.**
   * The repo is a compact, working example of Go2 **low-level DDS control at 500 Hz with `unitree_sdk2py`**: releasing sport mode, CRC, Kp/Kd, and stand-up/ramp-down segments.
   * If we ever put the spiking walker on a real Go2 (EDU, via the onboard Jetson; `unitree_sdk2` is aarch64/x86 only), this is a useful template.
   * It has **no licence**, so we can't copy it; we can re-implement the same pattern from Unitree's own examples.

**What is weak.** Both for citing it fairly and for not over-weighting it:

* **Open loop and no perturbation tests.** Nothing shows the gait surviving pushes, slopes or terrain changes, and nothing closes a loop on sensing. "Adaptive" means switching speed by an external command.
* **Reduced robot.** Hips are fixed, the gait is a diagonal-pair trot, and the speed is slow (0.15–0.4 m/s).
* **The code does not contain the neuron.** The robot is driven by replayed, heavily smoothed recorded traces (σ = 2.4 s at a 1 ms sample period in the revision). The smoothing and per-stage affine maps shape the final trajectory far more than the spike timing does.
* **Energy comparison not like-for-like.**
  * Table 1 sets device pJ/spike against whole-circuit µJ/spike for other designs.
  * The 13.64% motor-power saving compares two *trajectories*, not two *controllers*. Motor power depends on the trajectory and the PD gains, not on whether a plateau neuron or an MCU generated the target. The saving cannot be attributed to the neuron.
* **Reproducibility.** There is no data, no environment and no licence.

**Verdict.**

* **Cite it in two places:**
  * the related-work chapter, under neuromorphic CPG hardware, with the caveats above;
  * the locomotion chapter, as motivation for the CPG + residual option.
* **Adopt the CPG idea as an optional L7 variant**, but not the open-loop approach or the energy comparison.
* **It does not change the core thesis plan.**

---

## 2. Literature report A — teachers, imitation gap, dynamic navigation, fault robustness

### 2.1 Better privileged teachers among moving obstacles

* ★ **Trevisan, Mustafa, Notten, Wang, Alonso-Mora. "Dynamic Risk-Aware MPPI for Mobile Robots in Crowds via Efficient Monte Carlo Approximations." IROS 2025. arXiv:2506.21205.**
  * MPPI with Monte Carlo joint collision probability. It beats vanilla MPPI, scenario MPC and a Frenet planner, and reduces freezing.
  * → This is the direct upgrade of our A* + constant-velocity sweep. Our obstacles are exactly predictable (constant velocity + wall bounce), an easier case than theirs.
* **Samavi et al. "SICNav: Safe and Interactive Crowd Navigation using MPC and Bilevel Optimization." T-RO 2024 [venue U]. arXiv:2310.10982.**
  * MPC with ORCA-modelled humans. Success with 3 humans: ORCA 1.00 vs DWA 0.68 [U: numbers from a snippet]. The ORCA baseline is holonomic.
* **Xie & Dames. "DRL-VO." IEEE T-RO 39(4):2700–2719, 2023. arXiv:2301.06512.**
  * RL with a velocity-obstacle reward and LiDAR history. Success 0.84–0.87 with 25 pedestrians; a tuned DWA reached 0.94 in one world [U: table garbled].
  * → A velocity-obstacle / time-to-collision (TTC) cost is cheap and proven. Tuned classical planners remain strong baselines.
* ★ **Qiu, Ciftci, Bansal. "MPC-SafeGIL." arXiv:2508.03129 (Aug 2025).**
  * A sampling-MPC expert with worst-case disturbance injection during demonstrations, including quadruped navigation with a LiDAR-only student.
  * → Supports perturbed teacher rollouts (DART-like), so the student sees recovery states.
* **Han, Thomas, Zhang, Rhinehart, Barfoot. "DR-MPC: Deep Residual MPC for Real-world Social Navigation." RA-L 2025. arXiv:2410.10646.** An MPC backbone plus a learned residual; real crowds after less than 4 h of data.
* **Ghani, Wang, Stone, Xiao. "Dyna-LfLH." arXiv:2403.17231 [venue U].** Expert labels from hallucinated moving obstacles; up to +25% success.
* **Gap:** no 2024–2026 paper distils a prediction-aware MPPI teacher into a LiDAR-only legged navigation student and reports success rates.

### 2.2 The imitation gap: an asymmetric teacher and student

* **Warrington, Lavington, Ścibior, Schmidt, Wood. "Robust Asymmetric Learning in POMDPs (A2D)." ICML 2021, PMLR 139:11013–11023. arXiv:2012.15566.**
  * A fully observing expert can be unsafe to imitate. A2D adapts the expert to maximise the *student's* reward.
  * → This explains why a clairvoyant teacher can hurt a LiDAR-only student.
* **Weihs et al. "ADVISOR." NeurIPS 2021. arXiv:2007.12173.** Per-state weighting between imitation and RL.
* **Swamy, Choudhury, Bagnell, Wu. "Sequence Model Imitation Learning with Unobserved Contexts." NeurIPS 2022. arXiv:2208.02225.**
  * On-policy imitation (DAgger) recovers from hidden context. Off-policy behaviour cloning with history gets worse, because it copies its own past actions.
  * → Keep DAgger; add memory only together with on-policy data.
* **Shenfeld, Hong, Tamar, Agrawal. "TGRL." ICML 2023, PMLR 202:31077–31093. arXiv:2307.03186.** RL with an adaptive teacher-imitation weight.
* **Hu, Springer, Rybkin, Jayaraman. "Privileged Sensing Scaffolds RL (Scaffolder)." ICLR 2024. arXiv:2405.14853.**
  * Privileged information is used only in training-time components. It closes ~79% of the gap [U: secondary source].
* ★ **Messikommer, Xing, Aljalbout, Scaramuzza. "Student-Informed Teacher Training." ICLR 2025. arXiv:2412.09149.** The teacher is penalised by its estimated divergence from the student. This is the 2025 state of the art.
* ★ **Kim, Chin, Vasudev, Choudhury. "Distilling Realizable Students from Unrealizable Teachers." arXiv:2505.09546.** "State aliasing" gives conflicting DAgger labels; the student queries the teacher adaptively.
* ★ **Li, Xie, Lu. "Guided Policy Optimization under Partial Observability (GPO)." arXiv:2505.15418 (v2 Mar 2026).** A guider co-trained to stay close to the learner.
* **Wang, Luo, Zhang, Chen. "CTS: Concurrent Teacher-Student RL for Legged Locomotion." arXiv:2405.10830 [RA-L venue U].** Up to 20% lower tracking error than two-stage training.
* **Rusu et al. "Policy Distillation." ICLR 2016; Czarnecki et al. "Distilling Policy Distillation." AISTATS 2019, PMLR 89:1331–1340, arXiv:1902.02186.**
  * Distil on the teacher's *soft* action distribution with a KL loss.
  * → Our MPC teacher produces Q(a) for all 4 actions, so the soft labels are free.
* **State of the art in 2025–2026:**
  * an on-policy DAgger student with memory;
  * a teacher constrained toward what the student can realise;
  * optionally, an RL fine-tune with an adaptive imitation weight.

### 2.3 Fault-robust learned navigation

* **Liu, Ziebart et al. "Sensor Dropout." CoRL 2017, PMLR 78. arXiv:1705.10422.** Dropping whole sensors during training cut the performance drop under noise from about 50% to about 10%. The canonical citation for fault augmentation.
* ★ **Mahzarnia & Jamshidi. "Fly Whiskers Meet LiDAR: Robust Navigation under Sensor Failure." arXiv:2611.03897 (Nov 2026).**
  * A connectome-derived recurrent network with a 32-ray 2D LiDAR, trained with 4 DAgger iterations against an analytic VFH* planner.
  * 96.6% success with full vision. Under total vision loss, success was 45.2% without LiDAR vs 64.6% with it.
  * No LiDAR ray dropout and no moving obstacles.
  * → The closest bio-inspired analogue to our setup (32 rays, DAgger, analytic expert).
* **Clean relabelling under noise:** arXiv:2610.07745 [U: snippet only]. A student trained on clean privileged relabels plus one DAgger round stays robust while the teacher collapses under noise.
  * → During DAgger, corrupt only the student's input and label from clean ground truth.
* **Gap:** no 2024–2026 work on contiguous LiDAR-sector dropout in learned navigation. Our fault study is original.

### 2.4 Motion cues for a reactive LiDAR-only student

* **Hart, Waltz, Okhrin. "Missing Velocity in Dynamic Obstacle Avoidance based on Deep RL." arXiv:2112.12465.**
  * Missing velocity information significantly hurts. Frame stacking and recurrence don't fully replace it in multi-obstacle scenes.
  * → The likely root cause of our moving-obstacle collisions, and the motivation for an explicit motion channel.
* ★ **Gong, Hu, Qiu, Liang. "Falcon: From Cognition to Precognition." ICRA 2025. arXiv:2409.13244.** Auxiliary trajectory-prediction tasks with privileged information; 55% success, about 90% personal-space compliance.
* **Wang, Dong et al. "EEM-SAN: Event-Enhanced Multi-Modal Spiking Neural Network for Dynamic Obstacle Avoidance." ACM MM 2023. arXiv:2310.02361.** A spiking actor fusing laser range with event-camera motion cues. The closest spiking precedent for ON/OFF motion channels.
* **Tang, Kumar, Michmizos. "SDDPG." IROS 2020. arXiv:2003.01157.** A spiking actor on Loihi: about 75× lower energy than DDPG on a Jetson TX2, with 1–4.2% higher success. Static obstacles only.
* **Gap:** no published temporal-difference (ON/OFF) LiDAR encoding for an SNN navigator.

### 2.5 Recent teacher-student legged navigation

* ★ **Zhang et al. "TAME-Nav." arXiv:2610.12877 (Oct 2026).**
  * The teacher sees clean observations plus dynamic-obstacle tracks. The student gets a corrupted observation history (41-dim LiDAR) and is trained by latent distillation.
  * 20/20 real quadruped trials with sudden dynamic obstacles.
  * → The closest recent match to our whole recipe.
* ★ **Wang, Liang et al. "Omni-Perception." CoRL 2025, PMLR 305. arXiv:2505.19214.** End-to-end RL from LiDAR point clouds on a Go2.
* ★ **Yuan, Cao, Cao, Li. "REASAN." arXiv:2512.09537.** A modular locomotion / safety / navigation stack on a Go2. Its navigation-over-locomotion split mirrors ours.
* ★ **Fan, Zhou et al. "E2DRL." arXiv:2610.19627.** A differentiable-RL teacher distilled by DAgger into a recurrent depth-camera student on a Go2.
* ★ **Cai et al. "NavDP." arXiv:2505.08712.** A diffusion policy with a critic supervised by privileged information.
* ★ **He, Zhang et al. "Agile But Safe (ABS)." RSS 2024. arXiv:2401.17583.** A reach-avoid value network switches between agile and recovery policies; Go1 at up to 3.1 m/s.
* ★ **Chen et al. "SEA-Nav." arXiv:2603.09460.** Safe RL with a CBF shield; Go2 with a pedestrian crossing [U: success table not seen].

---

## 3. Literature report B — spiking control, plasticity, hardware, energy (2025–2026)

**Headline finding:** no 2025–2026 paper shows a learned spiking *locomotion* policy on a physical quadruped. ES-Parkour comes closest, but its abstract doesn't say it ran on hardware. Any "first" claim needs a final arXiv check, and the thesis already removed its "first walker" claim (commit 6cf375b).

### 3.1 Spiking CPGs and CPG-modulated RL

* ★ **Han, Z. & Sengupta, A. "Neuromorphic RL for Quadruped Locomotion Control on Uneven Terrain." arXiv:2605.09595 (May 2026).**
  * Equilibrium-propagation PPO driving a CPG plus a residual posture policy, on an A1 in MuJoCo.
  * Comparable to backprop PPO, with 4.3× less GPU memory.
  * → The closest analogue to our locomotion layer.
* ★ **Bellegarda, Shafiee, Ijspeert. "AllGaits." arXiv:2411.04787 [ICRA 2025 venue U].** Nine gaits and transitions on hardware; trot is not the lowest-CoT gait.
* **Bellegarda et al. "Visual CPG-RL." ICRA 2024. arXiv:2212.14400.** Real Go1, more than 250 runs, robust to 90 ms delay.
* **Zhang, Bellegarda, Shafiee, Ijspeert. "Online Optimization of CPGs." arXiv:2410.16417.** Bayesian-optimisation CPG tuning on a real Go1 in under 3 minutes. A low-dimensional online-adaptation baseline.
* ★ **Cao, Ju, Zhong, Chen, Gu. GLSVLSI 2025, doi:10.1145/3716368.3735250 [partly U].** A 65 nm mixed-signal CPG plus spiking joint control on a real quadruped, with more than 10× power saving [609×/10.9× U].
* **Spiking RL + CPG (Beihang), *Control and Decision* 2025 [U].** Webots simulation.

### 3.2 Spiking RL and SNN control

* ★ **Xu, Bu, …, Yu. "Proxy Target." NeurIPS 2025. arXiv:2505.24161.**
  * T = 5 LIF TD3 actors: +5.84% vs the ANN on average, vs −10.5% for vanilla LIF (Ant 5383 vs 4770).
  * → T = 5 is enough at MuJoCo scale.
* ★ **Xu, Huang, Dong, Chen, Liu, Yu. "Error Amplification Limits ANN-to-SNN Conversion in Continuous Control (CRPI)." ICML 2026. openreview goVeG3ui1Y.**
  * Fix: carry residual membrane potential across decision steps instead of resetting.
  * → A zero-cost test for our T = 5 / 10 networks.
* ★ **Xiao, …, Tang, Lv. "OT-SAN." IEEE TIP, Sept 2026 (Xplore 11664313).** T = 1 actor with dynamic thresholds.
* ★ **Zhang, Cao, …, Xu. "ES-Parkour." arXiv:2503.09985.** ANN-to-SNN parkour; "11.7% of ANN energy" is a computed estimate, an op-count claim to critique.
* ★ **Huebotter, Lanillos, van Gerven, Thill. arXiv:2509.05356 (v3 Feb 2026).** A spiking world model plus policy; learnable time constants and adaptive thresholds are key. → Supports ALIF.
* ★ **Stewart et al. "Autonomous RL Robot Control with Intel's Loihi 2." arXiv:2512.03911.**
  * Measured: 0.013 J vs 0.217 J per inference, latency 4.26 vs 4.94 ms.
  * Position error grows from 0.06 m to 0.40 m.
  * → Our reporting template.
* ★ **Steffen, …, Eliasmith. arXiv:2606.11034.** NEF arm + locomotion; related work only.

### 3.3 Meta-learned plasticity and online adaptation

* ★ **Ambrosini, …, Indiveri, De Luca, Bartolozzi. arXiv:2601.21548 (Jan 2026).** DYNAP-SE in the loop, fixed recurrent weights, **e-prop on the readout only**; 96–98% success on simulated air hockey.
* ★ **"Plastic Transformers." arXiv:2510.21908 [authors U].** Freezing the modulation signal drops accuracy to the non-plastic level (0.296 vs 0.289). → Use a freeze-modulation control.
* ★ **Maoutsa. "Discovering neo-Hebbian plasticity rules…" NeurIPS 2025 (WiML).** Meta-learned three-factor rules with polynomial traces.
* **Najarro & Risi 2020 NeurIPS reviews.** Reviewers asked whether the evolved weights simply relax to a fixed state. → Plot weight trajectories per fault family.
* ★ **SPACE: Spike-Aware Consistency Enhancement. NeurIPS 2025. arXiv:2504.02298**; ★ **Threshold Modulation for Online Test-Time Adaptation (TTA). IJCNN 2025. arXiv:2505.05375.** Threshold/gain adaptation as a cheap alternative to synaptic plasticity.
* ★ **Hammami et al. ALIFE 2025. arXiv:2508.03600**; ★ **Nallani & Shah. arXiv:2509.14447** (dual-timescale Hebbian consolidation); ★ **EvoPlaSNN. GECCO '26, doi:10.1145/3795101.3805324 [U]**; ★ **Three-factor learning survey, *Patterns* 2025, arXiv:2504.05341.**

### 3.4 Neuromorphic and FPGA hardware for closed-loop control

* ★ **Caviglia, Marostica, Savino, Di Carlo. "Spiker-LL." arXiv:2605.18003.** Open-source FPGA SNN with local learning; DSP-free, sub-ms, less than 0.1 mJ per inference. → An FPGA baseline alongside FireFly-P.
* ★ **Nesbit, …, Sornborger. arXiv:2609.32317.** Q-learning and the environment both on Loihi 2; toy task.
* ★ **Arfa, Vogginger, Mayr. ICONS 2025. arXiv:2507.23562.** SpiNNaker2 closed loop; 32× vs a GTX 1650 (a weak baseline).
* ★ **Hines, Milford, Fischer. "LENS." *Science Robotics* 10(103):eads3968, 2025.** Speck chip on a hexapod, about 3 mW vs 536 mW for a Jetson Nano.
* ★ **Portner, Zellweger, Martinelli et al. *Nature Machine Intelligence* 2025, doi:10.1038/s42256-025-01149-w.** Actor-critic with on-chip memristor updates. → The memristor reference for D5.
* **Linares-Barranco / Prono. ReckOn on MPSoC. arXiv:2405.12849 [venue U].**
* **Go2 + KV260 SNN hackathon repos (Nov 2026) [U].** Show Go2 ↔ KV260 integration over ROS 2. Not citable.

### 3.5 Energy methodology

* ★ **Yan, Bai, Tang, Wong. "Reconsidering the Energy Efficiency of SNN Inference from Analytical Perspectives." arXiv:2409.08290 v6, IEEE TCAD 2026.**
  * Compares SNNs against QNN "twins" with ⌈log₂(T+1)⌉-bit activations.
  * At T = 5 the SNN must average below 5.7% spike rate.
  * → The int8 MLP is not the strongest fair baseline.
* ★ **Kranzlmüller, Esser, Kutyniok. arXiv:2608.29869.** Expressivity-normalised comparison.
* ★ **Loihi 2 measurement practice (arXiv:2503.18002, 2608.18341, 2606.08584).** Report static vs dynamic power, with and without I/O.
* **Bhattacharjee et al. arXiv:2309.03388; same-FPGA SNN vs CNN arXiv:2306.12742; STEP arXiv:2505.11151.** The standing counter-arguments.
* **Gap:** no 2025–2026 end-to-end measurement of an SNN against a matched QNN on the same FPGA for control. This is an opening for our thesis.

---

## 4. What changes in our plan

| recommendation (source) | milestone | concrete change |
|---|---|---|
| Prediction-aware sampling-MPC teacher (DRA-MPPI, SICNav, DRL-VO, MPC-SafeGIL) | **T1 teacher v2** | `src/nmc/controllers/mpc_teacher.py`: identified Go2 model (`scripts/t1_sysid.py`, 3 s error 0.12 m), exact obstacle futures with wall bounce, 256-sequence tree, Dijkstra cost-to-go. Paired eval vs A* running (`scripts/t1_eval_teacher.py`). Exit criterion: teacher ≥ 85% (A* 62%). |
| Soft labels (Rusu 2016; Czarnecki 2019) | **T2 student v2** | KL loss on softmax(−Q/T) from the MPC teacher instead of one-hot labels. |
| Explicit motion channel (Hart 2021; EEM-SAN) | **T2** | Δlidar ON/OFF spike channel (event-camera-like); ablation vs the current 73-dim input. |
| Auxiliary prediction head (Falcon; Scaffolder) | **T2** | Training-only head predicting per-ray obstacle radial velocity / time-to-collision (TTC). |
| On-policy, fault-aware DAgger with clean labels (Swamy 2022; Sensor Dropout; TAME-Nav) | **T2** | Student rollouts with random fault families and onsets; the teacher always labels from clean ground truth. |
| Imitability of the teacher (A2D; Student-Informed; GPO) | **T1 ablation** | Teacher restricted to obstacles within LiDAR range / line of sight. A cheap A2D approximation. |
| QNN twin (Yan TCAD 2026) | **E1c** | Add a ⌈log₂(T+1)⌉-bit activation QNN (3-bit at T = 5, 4-bit at T = 10) to energy v2; report measured rates vs the 5.7% break-even. |
| T = 5 is enough (Proxy Target; OT-SAN) + CRPI | **M13** | Extend the sweep to T ∈ {1, 2, 5, 10, 20}; test membrane carry-over (no reset between decisions) vs reset; closed-loop success vs measured energy. |
| Freeze-modulation / weights-relax critique (Plastic Transformers; Najarro & Risi reviews) | **M10 controls** | Arms: η = 0 at test (meta-learned init only); zeroed and shuffled third factor; M11 domain-randomised net. Plot weight trajectories per fault family. |
| Threshold/gain test-time adaptation (SPACE; threshold modulation) | **M14 (new)** | A neuromodulated ALIF threshold/gain adaptation arm: low-dimensional and trivial in int8 FPGA logic. |
| Readout-only e-prop (Ambrosini 2026) | **M4'/D19 follow-up** | Re-run e-prop with only the readout plastic, on the P1 protocol. |
| CPG + residual (Wang Nat Commun 2026; Han & Sengupta 2026; CPG-RL) | **L7 option** | CPG-modulating spiking policy as an alternative to direct joint targets; report cost of transport (CoT) next to compute energy. |
| Loihi 2 reporting template + measurement practice | **M7' / D4** | INA228: idle/static vs dynamic power, with and without host I/O; energy per inference, latency, energy-delay product (EDP), and the task-quality cost of int8. |
| FPGA baselines (Spiker-LL, FireFly-P) | **M7' / D2** | Compare LUT/BRAM/DSP use and mJ per inference against both. |

**Novelty gaps both searches found:**

* a prediction-aware MPC teacher distilled into a spiking LiDAR-only legged navigator;
* contiguous LiDAR-sector fault robustness in learned navigation;
* temporal-difference (ON/OFF) LiDAR encoding for an SNN;
* a same-FPGA SNN vs matched-QNN measurement for closed-loop control;
* a learned spiking locomotion policy on a physical quadruped.

The last one is not a claim we make; the thesis is simulation-only.

## Files

* `README.md`: this record.
* `plan_changes.gif`, `plan_changes.png`: pipeline map with the new papers and changes per box (`scripts/r2_plan_figure.py`).
* References appended to `docs/references/sota_review_2026-11.md` (§ Update 2026-11-25); decision D22 in `docs/references/sota_decisions.md`.
