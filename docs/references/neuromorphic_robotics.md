# Neuromorphic Robotics: Navigation & Online Adaptation

## Most directly relevant to our thesis (adaptation under change)
- **Rapid-Adapting & Continual-Learning SNN Path Planning for Mobile Robots (2024)**,
  arXiv:2404.15524 — SNN that adapts/continual-learns for mobile-robot path planning.
  **Nearest neighbour to our "recover after a mid-episode shift" claim** — read for the
  adaptation protocol and metrics. https://arxiv.org/abs/2404.15524
- **Lobov et al. (2020)**, *Front. Neuroscience* — STDP-controlled mobile robot with
  memristive devices. (In proposal — nearest predecessor.)
- **Juarez-Lora et al. (2022)** — R-STDP arm control under changing friction. (In proposal.)

## SNN + RL and continuous control (the L-track core — spiking locomotion policy)
- **PopSAN — Tang et al. (2020)**, CoRL, arXiv:2010.09635 — **the L-track foundation.**
  Population-coded spiking actor + deep critic; learnable Gaussian input populations +
  learnable population output decoder; integrates with PPO/TD3/SAC/DDPG; 140× less energy on
  Loihi. Its RateSAN ablation = why we can't use a plain rate readout. Code:
  https://github.com/combra-lab/pop-spiking-deep-rl · https://arxiv.org/abs/2010.09635
- **Fully Spiking NN for Legged Robots — Jiang, Zhang, Sun, Cao, Ma & Xu (2023)**, arXiv:2310.05022 — PopSAN on
  A1/Cassie/MIT-Humanoid in Isaac Gym (RMA+AMP); nearest prior work to the L-track; SNN ≈ ANN
  across terrains. https://arxiv.org/abs/2310.05022
- **MDC-SAN (AAAI 2022)** — population coding + 2nd-order dynamic neurons; SOTA upgrade option
  (L6). https://ojs.aaai.org/index.php/AAAI/article/view/19879
- **ILC-SAN — Chen et al. (2024)** — first *fully* spiking actor (membrane-voltage action decode
  + intralayer connections) matching deep RL; SOTA upgrade option (L6).
- **Noisy Spiking Actor Network (2024)**, arXiv:2403.04162 — spiking exploration; option if PPO
  exploration is weak. https://arxiv.org/abs/2403.04162
- **Exploring SNNs for deep RL in robotic tasks (2024)**, *Scientific Reports* — framing.
  https://www.nature.com/articles/s41598-024-77779-8
- **SNNs for Continuous Control via end-to-end training (2025)**, arXiv:2509.05356.
  https://arxiv.org/abs/2509.05356

## LiDAR-specific (our exact sensor)
- **On the Importance of Neural Membrane Potential Leakage for LiDAR-Based Robot
  Obstacle Avoidance Using SNNs (2025)** — directly about LIF leak (our τ_m / H4 low-pass
  robustness claim) with LiDAR input. https://elmi.hbku.edu.qa/en/publications/on-the-importance-of-neural-membrane-potential-leakage-for-lidar-/

## Dynamic obstacles / event sensing (future extension, not core)
- **Event-Enhanced Multi-Modal SNN for Dynamic Obstacle Avoidance**, arXiv:2310.02361 —
  if a physical demo with an event camera is ever added. https://arxiv.org/abs/2310.02361

## R6 sweep (2026-11-27) — see `archive/R6_literature_2026-11-28/README.md`
- **Barbier, Teulière & Triesch (2025)**, *Front. Robot. AI* 11, doi:10.3389/frobt.2024.1435197 —
  a fully spiking active-efficient-coding agent: threshold homeostasis in the sensory layer, R-STDP
  actor-critic driven by an intrinsic reward. *Why relevant:* puts homeostasis on the
  encoding stage, not the decision layers (a candidate ThreshAdapt restriction).
- **Alfarra, Mazzaglia, Peschl, Dijkman & Louizos (2026)**, NeurIPS, arXiv 2610.20318 — TEMPO:
  reward-free test-time adaptation of robot policies (frozen critic as surrogate, entropy
  regulariser, hard-state memory). Go1/Go2/G1 in MuJoCo Playground, real Go2 with payload.
  *Why relevant:* the nearest 2026 legged-robot TTA comparator, and it also needed explicit
  stabilisers. https://arxiv.org/abs/2610.20318
- **Chen, Chada, Smith, Sharma, Fu, Levine & Finn (2023, rev. 2025)**, arXiv 2311.01059 — ROAM:
  within-episode value-based selection among pretrained behaviours on a Go1. *Why relevant:*
  adaptation by selecting robust behaviours rather than changing weights.
  https://arxiv.org/abs/2311.01059
- **Jaisankar, Jiang, Liao & Amuthan (2025)**, arXiv 2510.10516 — PopSAN for high-dimensional
  control (Franka, Isaac Gym), "up to 96 %" estimated energy saving. *Why relevant:* recent
  PopSAN data point; it uses an op-count energy estimate, unlike our memory-aware model.
  https://arxiv.org/abs/2510.10516
- **El Filali, Feng, Gao & Gu (2026)**, arXiv 2605.19430 — imitation-trained SNNs + CPG fully
  onboard an ESP32, flapping-wing flight. *Measured* −36 % latency and −18 % power vs ANN. *Why
  relevant:* realistic size of measured SNN savings; an SNN-modulated CPG.
  https://arxiv.org/abs/2605.19430
- **Mangalore, Fonseca Guerra, Risbud, Stratmann & Wild (2024)**, IEEE Robotics & Automation
  Magazine (accepted), arXiv 2401.14885 — QP-based MPC for ANYmal on Loihi 2, >100× lower
  energy-delay product than OSQP on edge CPU/GPU. *Why relevant:* a neuromorphic route for
  MPC-style control (our teacher is an MPC). https://arxiv.org/abs/2401.14885

### Event / sigma-delta encoders (Topic 7)
- **Wang S., Zhang D., Belatreche, Xiao, Qing, We, Zhang M. & Yang Y. (2024)**, arXiv 2407.05310 —
  threshold-adaptive ternary delta encoding: the threshold multiplies by a after an event and
  divides by a otherwise. *Why relevant:* a concrete, shift-friendly rule for the S4
  adaptive-threshold sigma-delta LiDAR arm. https://arxiv.org/abs/2407.05310
- **Shyam, Ghosh & Indiveri (2026)**, arXiv 2607.12901 (NeuroPHY 2026 workshop) — 32-channel 180 nm
  front-end with an adaptive delta modulator that scales the event rate to the input envelope.
  *Why relevant:* silicon precedent for adaptive-threshold delta encoding (event-rate control).
  https://arxiv.org/abs/2607.12901
- (Already cited, mechanism detailed in R6 §7: Guo … Prodromakis … Wang, arXiv 2512.05701.) Still
  no closed-loop SNN policy with sigma-delta LiDAR input was found, so the R3 novelty claim stands.

## R7 sweep (2026-12-03) — full-stack neuromorphic systems and robot TTA (see `archive/R7_literature_2026-12-03/README.md`)
- **Eames, Kannan, Sangouard, Plank, Hajizada et al. (2026)**, *Neuromorph. Comput. Eng.* 6(2):024001,
  doi:10.1088/2634-4386/ae4a47, arXiv 2602.13747 — several networks orchestrated on Loihi 2 by an on-chip
  spiking state machine, mW regime, robot arm. *Why relevant:* an orchestration pattern for navigator +
  walker on one device.
- **Amaya et al. (2024)**, IROS 2024 pp. 717–724, doi:10.1109/IROS58592.2024.10802430, arXiv 2403.08928 —
  RL-trained SNN on Loihi driving a real KUKA insertion task, about 10× less energy than an edge device.
  (First-name mismatch between arXiv and Crossref; check before citing.) *Why relevant:* HIL energy
  methodology template for H3.
- **Sanyal, Joshi, Kosta & Roy (2025)**, arXiv 2503.09636 — reconfigurable neuromorphic perception–
  planning–control stack (Turtlebot, Bebop2). *Why relevant:* full-navigation-stack framing.
- **Yu, Xiang, Xie et al. (2025)**, arXiv 2512.00427 — photonic spiking TD3 for continuous control
  (marginal; estimated energies only).
- **Green, Xing, Messikommer, Romero & Scaramuzza (2026)**, arXiv 2606.27348 — the performance vs
  generalisation trade-off of broadly trained policies (drone racing). *Why relevant:* why DR-frozen
  gains are small.
- **Hansen, Jangir, Sun, Alenyà, Abbeel, Efros, Pinto & Wang (2021)**, ICLR, arXiv 2007.04309 — PAD:
  self-supervised policy adaptation during deployment. *Why relevant:* classic RL TTA baseline
  (software-only).
- **Song, Yang, Choromanski, Caluwaerts, Gao, Finn & Tan (2020)**, IROS, arXiv 2003.01239 — ES
  meta-learning plus batch hill-climbing adaptation on a real quadruped. *Why relevant:* the legged ES
  test-time-operator precedent.
- **Li, Geng, Mao, Li & Held (2026)**, CoRL 2026, arXiv 2609.36107 — SCOUT: test-time belief update from
  action-outcome prediction error. *Why relevant:* prediction error on own actions as the plasticity
  drive (cf. our efference/reafference gates).
- **Pan, Xing, Reiter, Zhai, Aljalbout & Scaramuzza (2026)**, *IEEE RA-L*, arXiv 2508.21065 — on-line
  residual dynamics plus policy updates through a differentiable simulator, real quadrotor in 5 s.
  *Why relevant:* model-based software ceiling for on-line adaptation (discussion).
