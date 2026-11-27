# SNN Training & Online Learning Rules

## Foundational / already in the proposal
- **Maass (1997)**, *Neural Networks* — spiking neurons as the "third generation." Framing.
- **Bi & Poo (1998)**, *J. Neuroscience* — original STDP measurement. The rule in Eq. (5).
- **Eshraghian et al. (2023)**, *Proc. IEEE* — snnTorch; our primary SNN framework.
  https://arxiv.org/abs/2109.12894

## Surrogate-gradient pretraining (our SNN init)
- **Neftci, Mostafa & Zenke (2019)**, *IEEE Signal Processing Magazine* — "Surrogate
  Gradient Learning in SNNs." The canonical reference for the pretraining step.
  https://arxiv.org/abs/1901.09948

## Online learning — the SOTA axis (READ THESE)
- **Bellec et al. (2020)**, *Nature Communications* — **e-prop** ("A solution to the
  learning dilemma for recurrent networks of spiking neurons"). Three-factor,
  eligibility-trace, online approximation of BPTT. The SOTA alternative/upgrade to
  classic R-STDP. https://www.nature.com/articles/s41467-020-17236-y
- **Frenkel — eprop-PyTorch** — clean reference implementation we can build on.
  https://github.com/ChFrenkel/eprop-PyTorch
- **Including STDP in eligibility propagation (2022)**, arXiv:2201.07602 — explicitly
  bridges STDP and e-prop; the theoretical link that lets us treat R-STDP and e-prop
  as two instances of one three-factor rule on the *same* FPGA datapath.
  https://arxiv.org/abs/2201.07602
- **Juarez-Lora et al. (2022)**, *Front. Neurorobotics* — R-STDP for a changing-friction
  robot arm; the closest prior R-STDP-for-adaptation result. (In proposal.)

## Key insight for us
R-STDP and e-prop share the structure **eligibility trace (per synapse) × scalar
learning/​reward signal**. That is exactly the FPGA datapath we already scoped
(eligibility register + broadcast multiply), so upgrading the rule does not change the
hardware architecture — see [sota_decisions.md](sota_decisions.md).

## Lit-check findings (2026-07-18) — where our M4 logic sits vs the field
- **Reward-prediction-error modulation is standard, not exotic.** Multiple R-STDP-nav
  papers use dopamine-style reinforcement; baseline subtraction (our D8 RPE) is the
  mainstream three-factor formulation. Our approach is aligned.
- **Stability-plasticity dilemma is THE named risk** for online STDP: STDP *is*
  forgetting-prone (STDP susceptible to catastrophic forgetting under non-stationary
  input). Standard mitigations: data reinforcement/replay, controlled forgetting via
  dopaminergic modulation (Allred & Roy, *Front. Neurosci.* 2020), consolidation. Our
  guardrail (does plasticity destroy the policy?) IS a stability test; M4 now also
  measures **retention** (base-task success after shift-adaptation) — the "stability"
  half. Frame H1 explicitly in stability-plasticity terms.
- **Online test-time adaptation (TTA) for SNNs via *threshold* modulation**
  (arXiv:2505.05375) — a recent alternative mechanism for distribution-shift recovery
  that adapts neuron thresholds, not weights. Connects to our ALIF adaptive threshold;
  candidate extra baseline/ablation for M5.
- **Astrocyte-gated multi-timescale plasticity (AGMP, 2025)** — augments eligibility
  traces with a broadcast teaching signal; essentially the e-prop direction we deferred
  (D1). Confirms our framing is current.
- **Task-difficulty caveat:** canonical R-STDP-nav demos report ~95% but on *reactive*
  obstacle avoidance (turn away from near obstacle). Ours is goal-directed nav + A*
  teacher + mid-episode shift + full Go2 dynamics — a materially harder problem, so
  absolute success is not comparable; the *relative* R-STDP-vs-baseline gap is the claim.

Sources: R-STDP nav — [autonomous learning R-STDP robot](https://www.sciencedirect.com/science/article/abs/pii/S0925231221009310),
[R-STDP target-reaching vehicle (Frontiers 2019)](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2019.00018/full);
stability-plasticity — [Controlled Forgetting (Front. Neurosci. 2020)](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00007/full),
[loss of plasticity in continual RL](https://arxiv.org/pdf/2303.07507);
SNN TTA — [threshold modulation](https://arxiv.org/pdf/2505.05375);
online continual SNN — [AGMP](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2025.1768235/full).

## R6 sweep (2026-11-27) — homeostatic gating, test-time adaptation headroom, meta-plasticity
Full notes, equations and proposed decisions: `archive/R6_literature_2026-11-28/README.md`.
BDETT (2206.04426) and Threshold Modulation (2505.05375) were already cited; their equations are
now written out in R6 §1.1.

**Threshold / intrinsic / homeostatic plasticity (gated)**
- **Zhou, Dong, Li, Wang, Yin, Wang & Yang (2026)**, AAAI 40(34):29089–29097, arXiv 2511.17563 —
  "Dynamic Weight Adaptation in SNNs Inspired by Biological Homeostasis" (DWAM). A BCM-type weight
  homeostasis with a firing-rate-CV gate. Without the gate it oscillates and does worse than no
  homeostasis. Tested on LiDAR obstacle avoidance and PopSAN control under faults.
  *Why relevant:* the closest published gated-homeostasis rule. It shows ungated homeostasis can
  hurt, which is our steer_bias −25.8. https://arxiv.org/abs/2511.17563
- **Liang, Wu, Liu, Zhou, Tan, Yin & Sun (2025)**, *Neural Networks* 184:107054,
  doi:10.1016/j.neunet.2024.107054 — IP-SAN, an intrinsic-plasticity-coded spiking actor for
  continuous-control RL. *Why relevant:* intrinsic plasticity trained into a spiking actor, an
  alternative to our test-time ThreshAdapt.
- **Calle-Ortiz, Guan, Ganesan & Nguyen (2025)**, arXiv 2508.11689 — ASPEN: training with threshold
  perturbations makes SNNs tolerant to threshold shifts at inference. *Why relevant:* a fallback
  that makes SNN v2 robust to ThreshAdapt drift. https://arxiv.org/abs/2508.11689
- **Hengen, Torrado Pacheco, McGregor, Van Hooser & Turrigiano (2016)**, *Cell* 165(1):180–191,
  doi:10.1016/j.cell.2016.01.046; **Torrado Pacheco, Bottorff, Gao & Turrigiano (2021)**, *Neuron*,
  doi:10.1016/j.neuron.2020.11.001. Firing-rate homeostasis is gated by behavioural state, and
  upward and downward compensation are gated *separately* (wake vs sleep). *Why relevant:*
  biological precedent for a direction-specific (sign-split) homeostatic gate.
- **Laborieux, Ernoult, Hirtzlin & Querlioz (2021)**, *Nat Commun*, doi:10.1038/s41467-021-22768-y,
  arXiv 2101.07592 — metaplasticity: state-dependent, direction-asymmetric attenuation of updates
  (1 − tanh² rule). *Why relevant:* hardware-cheap template for softly saturating threshold drift.

**Test-time adaptation: stability and why gains vanish on strong nets**
- **Zhao, Liu, Alahi & Lin (2023)**, ICML, arXiv 2306.03536 — "On Pitfalls of Test-Time
  Adaptation" (TTAB). TTA gains depend on source-model quality, and robustness training can make
  them marginal or negative. *Why relevant:* explains e-prop +10.1 on the P1 nets vs ≡ on SNN v2.
  https://arxiv.org/abs/2306.03536
- **Majumdar & Saha (2026)**, arXiv 2608.22233 — TTA hurts mainly where the source model is near
  ceiling, and a filtered method (EATA) becomes inactive. *Why relevant:* the headroom effect, in
  numbers. https://arxiv.org/abs/2608.22233
- **Press, Schneider, Kümmerer & Bethge (2023)**, NeurIPS, arXiv 2306.05401 — RDumb: a periodic reset
  to pretrained weights beats most continual-TTA methods, and most of them eventually fall below
  the frozen model. *Why relevant:* mandatory reset baseline for the S4′ gate.
  https://arxiv.org/abs/2306.05401
- **Hoang, Vo & Do (2024)**, NeurIPS, arXiv 2311.18193 — PeTTA: senses drift toward collapse and
  scales adaptation down. *Why relevant:* divergence-scaled η for ThreshAdapt.
  https://arxiv.org/abs/2311.18193
- **Niu et al. (2023)**, ICLR (oral), arXiv 2302.12400 — SAR: reliable-sample filter, sharpness-aware
  update, model recovery (reset) on collapse. *Why relevant:* "freeze, then reverse" recovery
  template. https://arxiv.org/abs/2302.12400
- **Niu et al. (2022)**, ICML (PMLR 162:16888), arXiv 2204.02610 — EATA: entropy-filtered TTA + Fisher
  anchor against forgetting. *Why relevant:* reliability-filter gate and anchor; thresholds
  currently lack an anchor. https://arxiv.org/abs/2204.02610
- **Chen, Hu, Jin, Li & Wang (2022)**, ICLR, arXiv 2110.03239 — "Understanding Domain Randomization
  for Sim-to-real Transfer": a DR policy *with memory* adapts implicitly and has a small gap.
  *Why relevant:* theory behind the DR-frozen control and why a stateful ALIF net leaves little
  for plasticity. https://arxiv.org/abs/2110.03239
- **Klein, Luther, McAuliffe, Miklautz, Plant & Tschiatschek (2024, v3 2026)**, arXiv 2411.04832 —
  survey of plasticity loss in deep RL. *Why relevant:* the second explanation (reduced
  trainability) for the null on long-trained SNN v2. https://arxiv.org/abs/2411.04832
- **Lyle et al. (2024)**, CoLLAs / PMLR 274 (2025), arXiv 2402.18762 — plasticity loss has several
  independent causes (dead/linearised units, preactivation shift). Layer norm + weight decay help.
  *Why relevant:* cheap diagnostics (silent units, surrogate-gradient magnitude) for SNN v2 vs the
  P1 nets. https://arxiv.org/abs/2402.18762

**Meta-learned plasticity (new 2025 items; core set already in sota_review §1)**
- **van Diggelen, Karagüzel, Garcia Rincon, Eiben, Floreano & Ferrante (2025)**, arXiv 2507.11566 —
  one evolved Hebbian rule yields heterogeneous swarm control. *Why relevant:* more evidence that
  small shared rule parameterisations (the M10 design) generalise. https://arxiv.org/abs/2507.11566
- **Hammami et al. (2025)**, arXiv 2508.03600 — GA-evolved weights + online Hebbian adaptation
  (e-puck). *Why relevant:* the "pretrained + plastic" structure, but only shown on a toy task.
  https://arxiv.org/abs/2508.03600
