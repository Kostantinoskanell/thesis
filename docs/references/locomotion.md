# Quadruped Locomotion (Go2 Platform Track)

The SNN outputs high-level velocity commands `[vx, vy, omega]`; a low-level locomotion
layer realizes them. This file collects the options for that layer. **The layers are
decoupled** — the locomotion policy is for realistic sim visuals + a final integrated
demo; the plasticity science (M2–M8) runs on the fast kinematic model.

## Key architectural fact
The **real Unitree Go2 walks itself**: its onboard SDK "sport/high-level mode" accepts
`Move(vx, vy, vyaw)`. So on hardware we send velocity commands and never deploy a custom
gait. (unitree_sdk2 / unitree_sdk2_python.)

**Alternative (deferred, see [sota_decisions.md](sota_decisions.md) D6):** the same SDK
also exposes a **low-level** interface — `LowState_`/`LowCmd_` DDS topics (pub/sub, like
ROS topics) — giving direct IMU + per-joint encoder readout and direct per-motor
torque/position commands, bypassing the onboard gait firmware entirely. This is what
would be needed to deploy *our own* trained MJX policy (D2's `Go2JoystickFlatTerrain`)
onto real hardware, instead of Unitree's built-in walk. Not pursued now — it needs a
state estimator (real IMU has no body-frame velocity, unlike our policy's `local_linvel`
observation), safety watchdogs, and sim2real robustness tuning, i.e. real engineering
scope. Logged as an end-of-thesis stretch goal for a closed-loop hardware demo, not part
of the core deliverable.

## Sim locomotion — PyBullet-native (recommended, keeps our stack)
- **yxyang/fast_and_efficient** — A1 in PyBullet + **convex MPC**, velocity-command
  interface. Best drop-in for our PyBullet env. https://github.com/yxyang/fast_and_efficient
- **ShuoYangRobotics/A1-QP-MPC-Controller** — MIT-Cheetah-style QP/MPC stack for A1.
  https://github.com/ShuoYangRobotics/A1-QP-MPC-Controller
- **silvery107/rl-mpc-locomotion** — MPC in Python with open sensor/motor interfaces,
  designed to port across simulators. https://github.com/silvery107/rl-mpc-locomotion
- **Built-in URDF:** `pybullet_data` ships `a1/a1.urdf` (Go2's predecessor) and
  `laikago/laikago.urdf` — prototype now, swap the Go2 URDF (Unitree public repos) later.

## Sim locomotion — Go2-specific / SOTA RL (if we want learned gaits or best sim2real)
- **go2-convex-mpc** — convex MPC for Go2 in MuJoCo (Raibert foot planning, swing paths).
  https://github.com/elijah-waichong-chan/go2-convex-mpc
- **unitree_rl_gym / Isaac Lab Go2** — PPO velocity-command policies with pretrained
  weights and 80–95% sim2real; the SOTA learned-locomotion path (heavier GPU stack).
  https://github.com/BrandoUlissi/isaaclab-go2-locomotion
- **Isaac Lab (2025)**, arXiv:2511.04831 — GPU sim framework, RSL-RL integration.

## Recommendation
Sim: **PyBullet + convex MPC** on the A1/Go2 URDF (single simulator, keeps M1/M1b).
Real: **Go2 SDK sport mode**. Only reach for Isaac/unitree_rl_gym if we specifically
want to *contribute* a learned locomotion policy — which is out of scope for a
neuromorphic *navigation* thesis.

## R6 sweep (2026-11-27) — spiking / CPG locomotion (see `archive/R6_literature_2026-11-28/README.md` §5)
- **Atwi, Roux, Bergaud & Stasse (2026)**, IEEE-RAS Humanoids 2026, arXiv 2611.26074 — a spiking
  network controls Unitree H1-2 walking in simulation: e-prop 100 % survival (= BPTT), frozen
  reservoir 43.7 %, R-STDP ≈ 11 %. Brief stepping on the real robot. *Why relevant:* the same
  e-prop ≫ R-STDP ordering as ours, but for *training*, not test-time adaptation.
  https://arxiv.org/abs/2611.26074
- **Zhang, Xiao, Zhang & Pan (2024)**, SYNLOCO, IEEE CDC 2024 pp. 2640–2645,
  doi:10.1109/CDC56724.2024.10886438 — CPG + RL feedback for quadruped locomotion (non-spiking).
  *Why relevant:* the precedent to cite for L-A's CPG + residual design.

## R7 sweep (2026-12-03) — spiking locomotion and energy accounting (see `archive/R7_literature_2026-12-03/README.md` Q4)
- **Zanatta, Barchi, Manoni, Tolu, Bartolini & Acquaviva (2024)**, *Sci Rep* 14,
  doi:10.1038/s41598-024-77779-8 — PPO + SNN framework in Isaac Gym (skrl). The best SNN topologies are
  shallower than ANNs. *Why relevant:* context for our L-track finding that direct PPO of spiking actors
  failed.
- **Han & Sengupta**, arXiv 2312.15805 (v4 2025) — astrocyte-regulated R-STDP spiking CPG, trot on flat
  ground in simulation, op-count energy claim. *Why relevant:* the precursor of 2605.09595 (cited), with
  the same estimate-only caveat.
- **Peri, Perincherry, Pandit & Lee (2025)**, CoRL 2025, arXiv 2509.01765 — energy gradient projected so
  it never conflicts with the task gradient. −64 % actuator energy, sim-to-real on a Go2. *Why relevant:*
  principled replacement for a hand-tuned CoT penalty (L9b PPO). Actuator energy dwarfs compute energy.
- **Liu, Viswanadha, Li, Lojo & Pister (2025)**, arXiv 2512.24740 — DR-trained int8 MLP gait policy on a
  5 MHz Cortex-M0; power budget → update rate → gait. *Why relevant:* state HL energy gains as the
  control rate or budget they buy.
- **Liu, Pathak & Agarwal (2025)**, CoRL 2025, arXiv 2509.23745 — LocoFormer: long-context (cross-episode)
  in-context adaptation to new bodies and motor failures, with no weight updates. *Why relevant:* the
  memory-based competitor to plastic adaptation (H1) on locomotion.
- **Bao, Li, As, Krause & Hutter (2025)**, arXiv 2502.01521 — memory-based context inference for joint
  failures and payloads, real quadruped. *Why relevant:* memory-as-adaptation on our walker shifts.

## T1 sweep (2026-12-13) — rough-terrain / stairs locomotion, spiking terrain walkers, distillation (see `archive/T1_terrain_walker/PLAN.md` §1)
Every entry was checked against arXiv / PMLR / RSS / publisher records on 2026-12-13; venues marked UNVERIFIED could not be confirmed.
- **Rudin, Hoeller, Reist & Hutter (2022)**, CoRL 2021, PMLR 164:91–100, arXiv 2109.11978 — massively parallel PPO + game-inspired terrain curriculum (legged_gym). *Why relevant:* the T1 teacher recipe (Isaac Lab rough Go2 task, 187-point height scan) descends directly from it.
- **Lee, Hwangbo, Wellhausen, Koltun & Hutter (2020)**, Sci. Robot. 5(47) eabc5986, arXiv 2010.11251 — privileged teacher → blind proprioceptive-history (TCN) student. *Why relevant:* canonical blind teacher–student; the template for T1's blind students.
- **Miki, Lee, Hwangbo, Wellhausen, Koltun & Hutter (2022)**, Sci. Robot. 7(62) eabk2822, arXiv 2201.08117 — height-sample teacher distilled into a recurrent belief-encoder student fusing noisy scans + proprioception. *Why relevant:* reference perceptive student (same scan + proprio input as T1's perceptive students).
- **Kumar, Fu, Pathak & Malik (2021)**, RMA, RSS 2021, arXiv 2107.04034 — extrinsics latent regressed from state-action history. *Why relevant:* history-encoder alternative for blind students.
- **Nahrendra, Yu & Myung (2023)**, DreamWaQ, ICRA 2023, arXiv 2301.10602 — one-stage blind asymmetric actor-critic with a context-aided estimator. *Why relevant:* single-stage blind baseline.
- **Long et al. (2024)**, HIMLoco, ICLR 2024, arXiv 2312.11460 — contrastive hybrid internal model, blind, ~1 h on one RTX 4090. *Why relevant:* strongest cheap blind baseline (not run in T1; noted as a reference point).
- **Zhuang et al. (2023)**, Robot Parkour Learning, CoRL 2023, PMLR 229:73–92, arXiv 2309.05665 — skill policies DAgger-distilled into one depth policy. *Why relevant:* DAgger distillation precedent for perceptive locomotion.
- **Cheng, Shi, Agarwal & Pathak (2024)**, Extreme Parkour with Legged Robots, ICRA 2024, arXiv 2309.14341 — scandot teacher → depth student on a low-cost robot. *Why relevant:* scandot-to-student pipeline.
- **Agarwal, Kumar, Malik & Pathak (2022)**, CoRL 2022, PMLR 205:403–415, arXiv 2211.07638 — scandot RL then recurrent depth student; stairs, curbs, gaps. *Why relevant:* closest structural analogue to T1's two-phase plan.
- **Siekmann, Green, Warila, Fern & Hurst (2021)**, Blind Bipedal Stair Traversal, RSS 2021, arXiv 2105.08328 — Cassie climbs stairs blind; memory is required. *Why relevant:* motivates giving T1's blind students a history / recurrence.
- **Chamorro et al. (2024)**, RL for Blind Stair Climbing with Legged and Wheeled-Legged Robots, arXiv 2402.06143 (ICRA 2024 venue UNVERIFIED) — privileged teacher → proprioceptive student, incl. Go1. *Why relevant:* quadruped blind-stairs reference.
- **Mittal et al. (2023)**, ORBIT, IEEE RA-L 8(6), arXiv 2301.04195; **Mittal et al. (2025)**, Isaac Lab, arXiv 2511.04831 — the simulator/framework. *Why relevant:* T1's training stack.
- **Hoeller, Rudin, Sako & Hutter (2024)**, ANYmal Parkour, Sci. Robot. 9(88), arXiv 2306.14874; **Jenelten, He, Farshidian & Hutter (2024)**, DTC, Sci. Robot. 9(86), arXiv 2309.15462 — 2024 SOTA context (modular parkour; RL tracking of optimised footholds). *Why relevant:* context; out of scope for one laptop GPU.
- **Chane-Sane et al. (2025)**, SoloParkour, CoRL 2024, PMLR 270:4268–4285, arXiv 2409.13678; **Luo et al. (2024)**, PIE, arXiv 2408.13740 (IEEE RA-L per arXiv comment) — privileged-experience off-policy visual RL; one-stage implicit/explicit estimation. *Why relevant:* alternatives to DAgger students.
- **He, Zhang, Jenelten, Grandia, Bächer & Hutter (2025)**, Attention-Based Map Encoding for Learning Generalized Legged Locomotion, Sci. Robot., doi:10.1126/scirobotics.adv3604, arXiv 2506.09588 (follow-up AME-2, arXiv 2601.08485) — attention over point-wise map features conditioned on proprioception. *Why relevant:* current SOTA height-map encoder; the upgrade path from an MLP over the scan (not used in T1, see PLAN trade-offs).
- **Rudin, He, Aurand & Hutter (2025)**, Parkour in the Wild, arXiv 2505.11164 — terrain experts merged by DAgger then RL-fine-tuned; DAgger alone stays below the experts on hard terrain. *Why relevant:* expect a distillation gap at the hardest levels.
- **Jiang, Zhang, Sun, Cao, Ma & Xu (2023/2024)**, Fully Spiking Neural Network for Legged Robots, arXiv 2310.05022 (venue UNVERIFIED) — PopSAN-style SNN trained with PPO (+RMA) in Isaac Gym, evaluated on legged_gym terrains incl. pyramid stairs. *Why relevant:* closest prior spiking terrain walker; T1 cannot claim "first SNN on stairs".
- **Zhang et al. (2025)**, ES-Parkour, arXiv 2503.09985 — ANN scandot teacher distilled into an SNN student on event-camera input (T = 4), Isaac Gym only, Horowitz-based energy estimate. *Why relevant:* closest prior on teacher→SNN distillation for terrain (event images, not a population-coded height scan).
- **Jaisankar et al. (2025)**, Population-Coded SNNs for High-Dimensional Robotic Control, arXiv 2510.10516 — PopSAN on Franka tasks. *Why relevant:* PopSAN on high-dimensional inputs.
- **Han & Sengupta (2026)**, arXiv 2605.09595 — neuromorphic-learning CPG + residual on uneven terrain (no height map). *Why relevant:* distinguish T1 from it.
- **Chen, Zhou, Koltun & Krähenbühl (2019)**, Learning by Cheating, CoRL 2019, arXiv 1912.12294; **Ross, Gordon & Bagnell (2011)**, DAgger, AISTATS 2011, PMLR 15:627–635, arXiv 1011.0686 — privileged teacher–student; DAgger. *Why relevant:* T1's distillation method.
- **Schwarke, Mittal, Rudin, Hoeller & Hutter (2025)**, RSL-RL, arXiv 2509.10771 — the library (PPO + a built-in student-driven Distillation algorithm). *Why relevant:* T1 uses its PPO; the students use a custom DAgger loop (aggregation buffer, firing penalty, carried spiking state).
- **Dampfhoffer et al. (2023)**, IEEE TETCI 7(3):731–741, doi:10.1109/TETCI.2022.3214509; **Yan, Bai, Tang & Wong (2024)**, arXiv 2409.08290; **Lemaire et al. (2022)**, arXiv 2210.13107 — SNN energy only wins at low spike rates/T once memory traffic is counted. *Why relevant:* T1 energy uses the repo's E1-v2 accounting (memory included) and reports spike rates.
- **Search result (not a citation):** in our 2026-12-13 search we found no prior SNN controller that takes a population-coded exteroceptive height scan, and none that distils a height-scan PPO teacher into perceptive and blind spiking students with per-terrain/per-level evaluation and a sim-to-sim check.

## Damaged / dead-leg (fault-tolerant) locomotion — added 2026-12-14 for I3 (`archive/I3_dead_leg/`)
_Each entry was checked against its arXiv abstract page. The venue is as stated by the authors (arXiv comments) or by
the conference site; "venue UNVERIFIED" means preprint only._
- **Cully, Clune, Tarapore & Mouret (2015)**, Robots that can adapt like animals, Nature 521:503–507, DOI 10.1038/nature14422, arXiv 1407.3501. Intelligent Trial and Error: an offline MAP-Elites behaviour map plus online Bayesian optimisation. A damaged hexapod recovers in under 2 min, with no diagnosis. *Why relevant:* the classic "broken leg" adaptation, done by online search rather than a learned estimator.
- **Nagabandi, Clavera, Liu, Fearing, Abbeel, Levine & Finn (2019)**, Learning to adapt in dynamic, real-world environments through meta-RL, ICLR 2019, arXiv 1803.11347. Meta-learned dynamics prior with online adaptation. Crippled-leg experiments in sim, and a real millirobot missing a leg.
- **Kim, Shin & Kim (2024)**, Learning quadrupedal locomotion with impaired joints using random joint masking, ICRA 2024, arXiv 2403.00398. Zero-torque / locked joints are simulated by random masking. Adds a joint-status estimator and a curriculum, deployed on a real Go1. *Why relevant:* closest analogue to a dead leg, using fault randomisation and an estimator.
- **Hou, Tu, Gao, Dong, Zhai & Zhang (2024)**, Multi-task learning of active fault-tolerant controller for leg failures in quadruped robots, ICRA 2024, arXiv 2402.08996. Skill policies for healthy / power-loss / locked joints with hierarchical switching, on a SOLO8.
- **Wu, Dong, Lai, Yu & Wen (2023)**, ADAPT: Adaptive control strategy for quadruped robots in actuator degradation scenarios, DAI '23 (ACM), DOI 10.1145/3627676.3627686, arXiv 2312.17606. Teacher-student RL with a proprioceptive transformer student, on an A1. *Why relevant:* actuator degradation is the torque-saturated-leg case.
- **Xu, Cheng, Shen & Zhao (2025)**, AcL: Action Learner for fault-tolerant quadruped locomotion control, arXiv 2503.21401 (venue UNVERIFIED). Per-fault teachers distilled into one student. Up to 4 unpowered joints, real **Go2**.
- **Qiu, Lin, Wang, Li, Qi & Yang (2025)**, UMC: Unified resilient controller for legged robots with joint malfunctions, arXiv 2502.03035 (venue UNVERIFIED). Joint-masking two-stage training that needs no knowledge of which joint failed.
- **Zhong et al. (2026)**, FT-WBC: Learning fault-tolerant whole-body control for legged loco-manipulation, arXiv 2606.24466 (venue UNVERIFIED). A fault estimator from proprioceptive history plus a base-posture adaptation module. *Why relevant:* the same "estimator → posture shift" structure as I3's cross-leg adapter.
- **Gravina, Rossini, Rizzardo, Laurenzi & Tsagarakis (2026)**, Learning fault-tolerant locomotion with adaptive gait timing, IROS 2026, arXiv 2608.07328. Privileged critic, a latent-reconstructing actor and a learnable gait frequency, for actuator power loss.
- **Liu, Zhang, Yin & See (2022)**, Saving the limping: fault-tolerant quadruped locomotion via RL, arXiv 2210.00474 (venue UNVERIFIED). Teacher-student training with locked-joint faults.
- **Ji, Mun, Kim & Hwangbo (2022)**, Concurrent training of a control policy and a state estimator, IEEE RA-L 7(2), DOI 10.1109/LRA.2022.3151396, arXiv 2202.05481. Single-stage alternative to RMA's two phases.
- **Fu, Cheng & Pathak (2022)**, Deep whole-body control (Regularized Online Adaptation, ROA), CoRL 2022, arXiv 2210.10044. Teacher and adapter are trained jointly, which closes the RMA realizability gap.
- **Nahrendra, Yu & Myung (2023)**, DreamWaQ, ICRA 2023, arXiv 2301.10602. Asymmetric actor-critic with a context estimator (proprioceptive).
- **Long, Wang, Li, Gao, Cao & Pang (2024)**, Hybrid Internal Model, ICLR 2024, arXiv 2312.11460. Disturbance estimation from the robot's response via contrastive learning.

## T1-S sweep (2026-12-14): making the spiking terrain walker work (see `archive/T1_terrain_walker/PLAN.md` §8)
Each entry was checked on 2026-12-14 against arXiv / PMLR. "Our use" says what T1-S takes from it and where it departs.
- **Jiang, Zhang, Sun, Cao, Ma & Xu (2023/2024)**, Fully Spiking Neural Network for Legged Robots, arXiv 2310.05022 (v3 Sep 2024; venue UNVERIFIED).
  - What it does: a PopSAN actor (population encoder, current-based two-decay LIF with hard reset, rectangular surrogate) is trained **from scratch with PPO** next to a deep (ANN) critic in Isaac Gym, on A1 / Cassie / MIT Humanoid.
  - Terrains include pyramid stairs, slopes, discrete obstacles and stepping stones.
  - It uses multi-stage temporal shrinking with auxiliary losses, and RMA / AMP variants.
  - **No success rates per terrain, stair heights, hidden sizes or T are reported.** The SNN converges more slowly than the ANN to a comparable reward.
  - *Our use:* the evidence that a PPO-trained spiking actor with an ANN critic can walk on stairs, and the from-scratch comparison arm. The paper does not show that DAgger alone suffices; our gates A/B show it does not.
- **Tang, Kumar, Yoo & Michmizos (2020)**, PopSAN, CoRL 2020, PMLR 155:2016–2029, arXiv 2010.09635.
  - Population-coded spiking actor plus a deep critic. Loihi inference 140× less energy than a TX2 deep actor at equal performance (MuJoCo gym tasks).
  - *Our use:* the base actor (as in L9). T1-S replaces its deterministic rate encoder and spike-count decoder (see the next two entries).
- **Rathi & Roy (2020/2023)**, DIET-SNN, IEEE TNNLS 34(6):3174–3182, arXiv 2008.03658.
  - **Direct input encoding:** the first layer takes analog inputs as input current, so there is no separate spike encoder. Leak and threshold are trained per layer. Low-T (5) ImageNet accuracy.
  - *Our use:* the direct-current input candidate, and learnable leak / threshold.
- **Chen, Peng, Huang & Tian (2024)**, ILC-SAN, arXiv 2401.05444.
  - Fully spiking actor with **membrane-voltage coding** of actions: non-spiking output neurons, whose membrane potential is the action.
  - Intra-layer self / lateral connections in the output populations.
  - Reaches mainstream DRL performance on MuJoCo gym.
  - *Our use:* the membrane-potential (leaky-integrator) readout candidate instead of spike counts.
- **Shenfeld, Hong, Tamar & Agrawal (2023)**, TGRL, ICML 2023, PMLR 202:31077–31093, arXiv 2307.03186.
  - RL reward objective plus a teacher-imitation term. Its coefficient is adapted by comparing the main policy against an auxiliary reward-only policy: imitation weight goes up when following the teacher pays, down otherwise.
  - *Our use:* the closed-loop stage is PPO (asymmetric privileged critic) plus an MSE term toward the teacher's action on **student-visited** states.
  - The coefficient is balanced TGRL-style.
  - Deviation: the balance signal is the student's own return / fall statistics, not a separately trained auxiliary policy, which would double GPU cost on one 8 GB GPU. This is stated wherever results are reported.
- **Fu, Cheng & Pathak (2022)**, Deep Whole-Body Control, CoRL 2022 (oral), PMLR 205:138–149, arXiv 2210.10044.
  - **Regularized Online Adaptation (ROA):** the adaptation module (history → latent) is trained *jointly* with the base policy.
  - A regulariser pulls the privileged-encoder latent toward the adaptation estimate, and the estimate toward the latent, which closes RMA's two-phase realizability gap.
  - *Our use:* spiking RMA in T1-S is ROA-style. The adaptation module is ReS-RMA-like (bipolar ALIF over proprio / reafference history).
- **Seo et al. (2025)**, FastTD3, arXiv 2505.22642.
  - Massively parallel off-policy TD3: large batches, distributional critic. Beats PPO on wall-clock for humanoid and rough-terrain tasks in Isaac Lab / MuJoCo Playground on one GPU.
  - Follow-up: Seo et al., arXiv 2512.01996 (FastSAC, 15-minute humanoid sim-to-real).
  - *Our use:* optional exploratory off-policy arm with the SNN actor, only if GPU budget remains. Never on the critical path.
- **Kumar, Fu, Pathak & Malik (2021)**, RMA, RSS 2021, arXiv 2107.04034. Already in the T1 sweep. *Our use:* the two-phase baseline that ROA replaces.
- **Rudin, He, Aurand & Hutter (2025)**, arXiv 2505.11164. Already in the T1 sweep: DAgger-merged experts stay below the experts on hard terrain until RL fine-tuning. *Our use:* independent support for "DAgger alone is not enough on hard terrain", consistent with our gates A/B.
- Checked and not adopted: Hunter, Shuvo & Roy (2026), SANSAC, arXiv 2608.22729 (ICLR 2026 workshop). A spiking actor in SAC; the abstract names no tasks, so there is no legged / terrain evidence. Our search found no newer, better-supported SNN legged-locomotion method than Jiang et al. 2023.
