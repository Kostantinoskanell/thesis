# SOTA update, November 2026 (thesis review R1)

Literature collected for the R1 thesis review (`archive/R1_thesis_review/README.md`).
Four parallel searches, 2026-11-18: online adaptation in SNNs, spiking locomotion and
navigation, FPGA on-chip learning, and energy/statistics methodology. Authors and IDs
were checked on the arXiv abs / publisher pages by the search agents; anything marked
**[U]** could not be fully verified and must be checked before it is cited in the thesis.

## Correction to earlier docs
- **arXiv 2310.05022, "Fully Spiking Neural Network for Legged Robots"** is by
  **Xiaoyang Jiang**, Qiang Zhang, Jingkai Sun, Jiahang Cao, Jingtong Ma, Renjing Xu
  (v1 Oct 2023, v3 Sep 2024). There is no Wang or Wu author. Earlier docs, slides and the
  competition report call it "Wang/Wu et al."; that attribution is wrong. Robots: A1,
  Cassie, MIT Humanoid (simulation, Isaac Gym), PPO + surrogate gradients, with RMA and AMP.

## 1. Online adaptation that works: meta-learned plasticity
The common pattern: every rule that adapts well was **meta-trained across a distribution
of perturbations** (ES or BPTT), usually ABCD-form with weight normalisation, on small
networks (16-128 hidden). No 2024-2026 paper shows a hand-designed rule beating e-prop or
R-STDP on closed-loop continuous control.
- **FireFly-P** -- Li T., Li J., Shen, Zhao, Zhang, Zeng (2026), arXiv 2601.21222, ISCAS 2026.
  3-layer LIF, 128 hidden; Δw = α·S_pre·S_post + β·S_pre + γ·S_post + δ with per-synapse
  meta-learned coefficients (ES/PEPG -- the paper uses both names), weights start at 0.
  Brax Ant / HalfCheetah (8 train goals, 72 unseen), UR5e. Cmod A7-35T: 8 µs, 0.713 W,
  10.9k LUT, FP16, all in PL. Weakness: no frozen baseline, no numeric recovery metric.
  https://arxiv.org/abs/2601.21222
- **Hebbian Attractor Networks for Robot Locomotion** -- Dittrich, van Diggelen, Floreano
  (2026), arXiv 2603.22512. ηABCD rule, OpenAI-ES on a **Unitree Go1 in MuJoCo-MJX /
  Playground** (pop 512, 500 gens); recovers after perturbations; beats PPO on unseen Ant
  damage. Most direct template for a plastic Go2 controller. https://arxiv.org/abs/2603.22512
- **Najarro & Risi (2020)**, NeurIPS, arXiv 2007.02686 -- evolved Hebbian rules, quadruped
  adapts to unseen leg damage in <100 steps without reward. https://arxiv.org/abs/2007.02686
- **Pedersen & Risi (2021)**, arXiv 2104.07959 -- shared rules (61k → 1.9k params) generalise
  better OOD. Keep the rule parameterisation small. https://arxiv.org/abs/2104.07959
- **Leung, Haomachai, Pedersen, Risi, Manoonpong (2025)**, arXiv 2503.12406 -- plastic nets,
  zero-shot sim-to-real on real 16/18-DOF legged robots. https://arxiv.org/abs/2503.12406
- **SpikePropamine** -- Schmidgall, Ashkanazy, Lawson, Hays (2021), Front. Neurorobot.,
  doi:10.3389/fnbot.2021.629210 -- differentiable neuromodulated plasticity in SNNs.
  https://arxiv.org/abs/2106.02681
- **Meta-SpikePropamine** -- Schmidgall & Hays (2023), Front. Neurosci.,
  doi:10.3389/fnins.2023.1183321.
- **Confavreux, Agnes, Zenke, Sprekeler, Vogels (2025)**, PLoS Comput. Biol. 21(4),
  doi:10.1371/journal.pcbi.1012910 -- meta-learned rules are degenerate; complexity hurts.
- **Jordan, Schmidt, Senn, Petrovici (2021)**, eLife, doi:10.7554/eLife.66273 -- evolving
  interpretable reward-driven rules.
- **Lu, Hagenaars, de Croon (2022)**, arXiv 2202.12322 -- evolved R-STDP-like rules beat
  literature rules (toy tasks).
- **Shen et al. (2023/24)**, arXiv 2308.12063 -- "Learning the Plasticity", FireFly-P's group. [U: method details]

## 2. Adaptation without weight change (in-context / neuron dynamics / TTA)
- **RMA** -- Kumar, Fu, Pathak, Malik (2021), RSS, arXiv 2107.04034.
- **Subramoney, Bellec, Scherr, Legenstein, Maass (2024)**, Sci. Rep. 14:8557,
  doi:10.1038/s41598-024-55769-0 -- *fast learning without synaptic plasticity*: ALIF/SFA
  networks adapt through state. **Directly explains our ALIF > LIF result (D17).** [U: task details]
- **Bellec et al. (2018)**, NeurIPS, arXiv 1803.09574 -- LSNN, learning-to-learn with ALIF.
- **Synaptic Motor Adaptation (SMA)** -- Schmidgall & Hays (2023), ICONS, arXiv 2306.01906 --
  meta-optimised three-factor SNN rule that learns RMA's latent online on a quadruped. The
  only spiking-plasticity RMA analogue found.
- **Zhao et al. (2025)**, IJCNN, arXiv 2505.05375 -- threshold-modulation TTA (classification).
- **SPACE** -- Luo et al. (2025), NeurIPS, arXiv 2504.02298 -- SNN TTA (vision).
- **Tang G. (2026)**, ICANN, arXiv 2606.14866 -- SNN TTA via membrane-potential alignment, LoRA.
- **Mason, Akbari, Gruber, Nicola (2026)**, bioRxiv doi:10.64898/2026.01.01.697291 --
  learning only per-neuron biases (low-dimensional adaptation target).

## 3. Why hand-designed three-factor rules fail
- **Frémaux & Gerstner (2016)**, Front. Neural Circuits, doi:10.3389/fncir.2015.00085 --
  R-STDP needs a centred reward and matched trace timescale; a scalar carries no per-synapse direction.
- **Dohare et al. (2024)**, Nature 632:768, doi:10.1038/s41586-024-07711-7 -- loss of plasticity.
- **Schmidgall & Hays (2021)**, arXiv 2111.04113 -- plastic nets destabilise quadruped
  locomotion past their training horizon (matches our L4/D13).
- **Mazurek et al. (2025)**, arXiv 2504.05341 -- three-factor learning survey.
- **Ambrosini, …, Indiveri, Bartolozzi (2026)**, arXiv 2601.21548 -- mixed-signal chip in the
  loop, air hockey; only the readout learns (e-prop). Few-trial learning.
- **Espino, Bain, Krichmar (2024)**, arXiv 2404.15524 -- e-prop online on a real robot (~12 h).

## 4. Spiking locomotion and navigation
- **Jiang et al. (2023)**, arXiv 2310.05022 -- see correction above. Direct PPO works with
  multi-stage *temporal shrinking* (T → 1-3) + auxiliary losses, ~1.5M iterations. Energy
  saving 96% at T=1, 59% at T=3.
- **ES-Parkour** -- Zhang Q. et al. (2025), arXiv 2503.09985 -- privileged ANN teacher
  distilled into an SNN student, then on-policy training. Closest to our L-track pipeline.
- **Van den Berghe, Stroobants, Janapa Reddi, de Croon (2025)**, NeurIPS, arXiv 2510.24461 --
  adaptive/scheduled surrogate slopes (~2.1×); pure RL fails because early crashes stop the
  SNN warming up; fix = privileged guide jump-start + decaying BC + asymmetric critic. Real
  Crazyflie. **Best evidence that teacher-guided spiking RL is mainstream.**
- **Steffen et al. (2026)**, arXiv 2606.11034 -- NEF-converted spiking H1 walker + spiking path
  follower: the only other spiking hierarchy on a legged robot (qualitative).
- **ILC-SAN** -- Chen D. et al. (2024), arXiv 2401.05444 -- membrane-voltage readout.
- **NoisySAN** -- Chen D. et al. (2024), arXiv 2403.04162.
- **Proxy Target** -- Xu Z. et al. (2025), NeurIPS, arXiv 2505.24161 (TD3).
- **CaRe-BN** -- Xu Z. et al. (2025), ICLR 2026, arXiv 2509.23791.
- **Huebotter et al. (2025)**, arXiv 2509.05356 -- learnable τ + adaptive thresholds are key.
- **SpikingNav** -- Zhang J. et al. (2026), arXiv 2608.05078 -- spiking embodied nav, more
  robust to corruptions (13.7% vs 8.5%).
- **Ali Z. et al. (2025)**, arXiv 2507.09538 -- membrane leak for LiDAR obstacle avoidance.
- **Tang G. et al. (2020)**, IROS, arXiv 2003.01157 -- spiking DDPG LiDAR mapless nav on Loihi, 75× vs TX2.
- **Paredes-Vallés et al. (2024)**, Sci. Robot., arXiv 2303.08778 -- neuromorphic drone, Loihi.
- **LENS** -- Hines et al. (2025), Sci. Robot., arXiv 2408.16754 -- Speck on a hexapod, 2.7 mW.
- **Hashemkhani et al. (2025)**, Front. Neurosci., doi:10.3389/fnins.2025.1492436 -- spiking CPG on a real Petoi Bittle.
- No spiking locomotion policy on a real Go2/A1/ANYmal was found.

## 5. FPGA SNN accelerators with on-chip learning
| work | board | resources | power | latency | rule / task |
|---|---|---|---|---|---|
| FireFly-P 2026 (2601.21222) | Cmod A7-35T | 10.9k LUT, 47 DSP | 0.713 W (not stated as measured) | 8 µs | meta-learned ABCD, Brax |
| Spiker-LL 2026 (Caviglia et al., 2605.18003) | **PYNQ-Z2 (Zynq-7020)** | 13.3k LUT, 92 BRAM, 0 DSP | 509 mW (Vivado estimate) | 0.121 ms | three-factor STSF, MNIST |
| ReckOn on Zynq-7020 2026 (Barocci et al., 2605.12217) | PYNQ-Z2 | 41.3k LUT (78%), 120.5 BRAM (86%) | n/r | n/r | e-prop, navigation 96.4% val |
| ReckOn on Pynq-ZU 2024 (Linares-Barranco, 2405.12849) | XCZU5EG | 36% LUT | n/m | -- | e-prop, robot-arm data (offline) |
| ReckOn ASIC 2022 (Frenkel & Indiveri, 2208.09759) | 28 nm | 0.45 mm² | <150 µW | -- | e-prop; open RTL github.com/ChFrenkel/ReckOn |
| MorphBungee-Tiny 2025 (TCAS-II, doi:10.1109/TCSII.2025.3623997) [U] | Zynq-7010 | -- | 139 mW | 0.25 ms | integer e-prop |
| Quintana et al. 2022 (NCA, doi:10.1007/s00521-022-07220-6) | -- | 14-bit fixed | -- | -- | R-STDP obstacle avoidance |
| Loihi 2 CLP-SNN 2025 (Hajizada, 2511.01553) | Loihi 2 | -- | 0.05 mJ/step | 0.33 ms | three-factor metaplasticity (classification) |
- Every recent design keeps **forward pass and learning together in PL**; the ARM only
  configures, streams I/O and logs.
- PYNQ-Z1/Z2 and Arty Z7 have **no on-board power sensing** (PS+PL share the 1 V rail):
  measure at the DC input with an INA226/INA228 at ≥1 kHz, back-to-back decisions, subtract
  idle. Most FPGA SNN papers only report Vivado estimates.
- **unitree_sdk2 ships aarch64/x86_64 binaries only** -- a Zynq-7000 (ARMv7, 32-bit) cannot
  run it; bridge through the Go2 EDU Jetson over UDP, or use a Zynq UltraScale+ (aarch64).
- **Patras precedent:** Petropoulos, …, Antonakopoulos (2020), ISCAS, arXiv 2004.03073 --
  FPGA emulator of PCM drift/1/f noise validated on chip measurements; follow-up Bougioukou
  … Antonakopoulos (2025), arXiv 2510.08257. A local group with device-fitted FPGA synapse models.
- BrainScaleS-2 closed-loop motor control over GbE, doi:10.3389/fnins.2024.1360122; no
  MuJoCo-to-FPGA SNN HIL paper was found.
- FINN RTL vs HLS (arXiv 2201.11409): RTL 45-80% faster, HLS more resources on small designs.

## 6. Energy accounting
- **Lemaire et al. (2022)**, ICONIP, arXiv 2210.13107 -- E = E_mem + E_ops + E_addr; memory ~99%.
- **Dampfhoffer et al. (2023)**, IEEE TETCI 7(3):731, doi:10.1109/TETCI.2022.3214509 -- SNN
  only matches a data-reusing ANN at ~0.15-1.38 spikes/synapse/inference.
- **NeuroBench** -- Yik et al. (2025), Nat. Commun. 16:1545, doi:10.1038/s41467-025-56739-4 --
  footprint, connection/activation sparsity, Dense/Eff_MACs/Eff_ACs; no single energy number.
- **Yan et al. (2024)**, arXiv 2409.08290 (IEEE TCAD) -- vs a QNN, SNN needs ≲5-7% per-tick spike rate at T≥5.
- **STEP** -- Shen et al. (2025), NeurIPS, arXiv 2505.11151 -- with memory included, quantised ANNs match spiking transformers.
- **Höfflin & Wassner (2025)**, arXiv 2508.19654 -- hardware-aware estimates erase most savings.
- **Horowitz (2014)**, ISSCC, doi:10.1109/ISSCC.2014.6757323 -- SRAM 64-bit: 8 KB 10 pJ, 32 KB
  20 pJ, 1 MB 100 pJ; DRAM ~1.3-2.6 nJ; int8 ADD 0.03 / MUL 0.2 pJ. [U: values read via Lemaire/Han reproductions]
- **Han et al. (2015)**, arXiv 1506.02626 -- 32-bit SRAM 5 pJ, DRAM 640 pJ.

## 7. Statistics for RL evaluation
- **Agarwal et al. (2021)**, NeurIPS, arXiv 2108.13264 -- rliable: IQM, stratified bootstrap
  CIs, probability of improvement, performance profiles.
- **Patterson et al. (2024)**, JMLR, arXiv 2304.01315 -- empirical design in RL.
- **Colas et al. (2018/2019)**, arXiv 1806.08295 / 1904.06979 -- seed counts and tests.
- **Jordan et al. (2024)**, ICML, arXiv 2406.16241.
- **Lakens (2017)**, SPPS, doi:10.1177/1948550617697177 -- TOST equivalence testing.
- **Kruschke (2018)**, AMPPS, doi:10.1177/2515245918771304 -- HDI + ROPE.
- **Bolker et al. (2009)**, TREE, doi:10.1016/j.tree.2008.10.008 -- GLMMs. [U: not fetched]


## Update 2026-11-25 (R2; full annotated list in `archive/R2_literature_2026-11-25/README.md`)

**User-supplied paper.**
- **Wang, Zhang, Chai, ..., Tang, Xu & Yu (2026)**, Nat Commun, doi:10.1038/s41467-026-72428-2.
  - MoS2/graphene plateau-gate + threshold-switch neuron.
  - Antagonistic 2(PG-TS) CPG drives 8 Go2 joints (hips fixed) via Gaussian-filtered spikes -> PD.
  - 141.37 pJ/spike (device only); 0.15-0.4 m/s.
  - Code (github.com/chaiqingao/go2_control) is open-loop table playback: no feedback, no neuron model, no data, no licence.
  - Use: CPG prior for L7, related work with caveats. Not an energy comparator.

**Teachers / imitation gap / dynamic navigation / faults.**
- Trevisan et al. (2025) IROS, arXiv 2506.21205 -- DRA-MPPI among crowds.
- Samavi et al. SICNav, arXiv 2310.10982 [venue U]; Xie & Dames DRL-VO, T-RO 2023, arXiv 2301.06512.
- Qiu, Ciftci, Bansal (2025) MPC-SafeGIL, arXiv 2508.03129; Han et al. DR-MPC, RA-L 2025, arXiv 2410.10646;
  Ghani et al. Dyna-LfLH, arXiv 2403.17231 [venue U].
- Imitation gap / asymmetric teacher-student:
  - Warrington et al. (2021) A2D, ICML, arXiv 2012.15566;
  - Weihs et al. ADVISOR, NeurIPS 2021, arXiv 2007.12173;
  - Swamy et al. (2022) NeurIPS, arXiv 2208.02225;
  - Shenfeld et al. TGRL, ICML 2023, arXiv 2307.03186;
  - Hu et al. Scaffolder, ICLR 2024, arXiv 2405.14853;
  - Messikommer et al. Student-Informed Teacher, ICLR 2025, arXiv 2412.09149;
  - Kim et al. (2025) arXiv 2505.09546;
  - Li, Xie, Lu GPO, arXiv 2505.15418;
  - Wang et al. CTS, arXiv 2405.10830 [venue U];
  - Rusu et al. 2016 / Czarnecki et al. 2019 (arXiv 1902.02186) -- soft-label distillation.
- Liu et al. Sensor Dropout, CoRL 2017, arXiv 1705.10422; Mahzarnia & Jamshidi (2026) arXiv 2611.03897
  (32-ray LiDAR, DAgger vs VFH*).
- Hart, Waltz, Okhrin, arXiv 2112.12465 (missing velocity); Gong et al. Falcon, ICRA 2025, arXiv 2409.13244;
  Wang, Dong et al. EEM-SAN, ACM MM 2023, arXiv 2310.02361; Tang et al. SDDPG, IROS 2020, arXiv 2003.01157.
- Recent legged / teacher-student navigation:
  - Zhang et al. TAME-Nav (2026) arXiv 2610.12877;
  - Wang, Liang et al. Omni-Perception, CoRL 2025, arXiv 2505.19214;
  - Yuan et al. REASAN, arXiv 2512.09537;
  - Fan et al. E2DRL, arXiv 2610.19627;
  - Cai et al. NavDP, arXiv 2505.08712;
  - He et al. ABS, RSS 2024, arXiv 2401.17583;
  - Chen et al. SEA-Nav, arXiv 2603.09460.

**Spiking control / plasticity / hardware / energy.**
- CPG locomotion:
  - Han & Sengupta (2026) arXiv 2605.09595 (EqProp PPO + CPG, A1 in MuJoCo);
  - Bellegarda et al. AllGaits, arXiv 2411.04787 [venue U];
  - Visual CPG-RL, ICRA 2024, arXiv 2212.14400;
  - Zhang et al. online CPG optimisation, arXiv 2410.16417;
  - Cao et al. GLSVLSI 2025, doi:10.1145/3716368.3735250 [partly U].
- Spiking RL / control:
  - Xu et al. Proxy Target, NeurIPS 2025, arXiv 2505.24161 (T=5 TD3);
  - Xu et al. CRPI, ICML 2026 (openreview goVeG3ui1Y);
  - Xiao et al. OT-SAN, IEEE TIP 2026 (T=1);
  - Zhang et al. ES-Parkour, arXiv 2503.09985;
  - Huebotter et al., arXiv 2509.05356;
  - Stewart et al. Loihi 2 Astrobee, arXiv 2512.03911 (0.013 vs 0.217 J/inference, with an accuracy cost).
- Plasticity and test-time adaptation:
  - Ambrosini et al. (2026) arXiv 2601.21548 (readout-only e-prop on DYNAP-SE);
  - Plastic Transformers, arXiv 2510.21908 [authors U];
  - Maoutsa, NeurIPS 2025 WiML;
  - SPACE, NeurIPS 2025, arXiv 2504.02298;
  - threshold-modulation TTA, IJCNN 2025, arXiv 2505.05375;
  - Nallani & Shah, arXiv 2509.14447;
  - EvoPlaSNN, GECCO'26, doi:10.1145/3795101.3805324 [U];
  - three-factor survey, arXiv 2504.05341.
- Neuromorphic hardware:
  - Caviglia et al. Spiker-LL, arXiv 2605.18003;
  - Nesbit et al., arXiv 2609.32317;
  - Arfa et al., ICONS 2025, arXiv 2507.23562;
  - Hines et al. LENS, Sci Robot 2025, eads3968;
  - Portner et al., Nat Mach Intell 2025, doi:10.1038/s42256-025-01149-w.
- **Yan et al. (2026) IEEE TCAD, arXiv 2409.08290 v6** -- QNN twin with ceil(log2(T+1))-bit activations; break-even
  spike rate 5.7% at T=5. Supersedes "Yan 2024" above.
- Kranzlmuller et al., arXiv 2608.29869.
