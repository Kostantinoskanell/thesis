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

## R7 sweep (2026-12-03) — headroom vs reachability, protective + adaptive homeostasis, TTA baselines
Full notes and proposed decisions (D25 amendment, D33–D36): `archive/R7_literature_2026-12-03/README.md`.
Verified against arXiv API records / Crossref on 2026-12-03.

**Why plasticity gains vanish on strong / DR nets (Q1)**
- **Wang, Luo, Zheng, Chen, Wang & Huang (2025)**, *IJCV* 133(3):1106–1139,
  doi:10.1007/s11263-024-02213-5, arXiv 2310.20199 — online-TTA survey and re-benchmark with a ViT. At
  batch size 1, stability matters more than adaptation power. *Why relevant:* our regime is batch-1
  on-line with a strong source net.
- **Kirk, Zhang, Grefenstette & Rocktäschel (2023)**, *JAIR* 76:201–264, arXiv 2111.09794 — survey of
  zero-shot generalisation in deep RL. *Why relevant:* vocabulary for DR-frozen vs adaptive arms.
- **Ni, Eysenbach & Salakhutdinov (2022)**, ICML, arXiv 2110.05038 — well-tuned recurrent model-free RL
  matches specialised meta-/robust-RL on 18/21 tasks. *Why relevant:* the memory in ALIF already does
  implicit adaptation.
- **Tiboni, Klink, Peters, Tommasi, D'Eramo & Chalvatzaki (2024)**, ICLR, arXiv 2311.01885 — DORAEMON:
  widen the DR distribution only while success stays high. *Why relevant:* explains our weak fixed-DR
  control (D32) and is the recipe for a stronger one.
- **Lee, Cho, Kim, Kim, Min, Choo & Lyle (2024)**, ICML, arXiv 2406.02596 — Hare & Tortoise: a fast net
  periodically reset to a slow consolidating copy. It keeps plasticity after warm-starting. *Why
  relevant:* a plasticity-loss explanation for SNN v2, and a fast/slow template for Δθ.
- **Capone & Falorsi (2026)**, *Neural Networks* 194:108082, doi:10.1016/j.neunet.2025.108082, arXiv
  2404.07150 — in-context adaptation through gain modulation with fixed synapses (incl. MuJoCo ant).
  *Why relevant:* fast adaptation as dynamics, not plasticity.
- (Re-read, already cited) TEMPO 2610.20318, App. B.2: still improves a **DR-trained** Go2 policy.
  Together with P4's ceilings (+7 to +50 pts), this means our nulls are not "no headroom" but "headroom
  not reachable by local rules" (R7 D25 amendment).

**Protective *and* adaptive homeostasis (Q2)**
- **Marsden, Döbler & Yang (2024)**, WACV, arXiv 2306.00650 — ROID: continual weight averaging with the
  source model. *Why relevant:* our Δθ leak is this anchor. Tune the leak, not only the gate.
- **Lim, Hwang & Lee (2026)**, ICLR, arXiv 2603.03796 — ASR: reset when and where collapse risk is high,
  then restore useful knowledge. *Why relevant:* template for a neuron-selective D30 gate.
- **Mishra (2026)**, arXiv 2601.15544 — RDumb++: drift-triggered adaptive resets. *Why relevant:* a
  statistics-triggered soft reset, a cheaper alternative to the efference gate.
- **Singh, Ganguly, Chen et al. (2026)**, arXiv 2605.14063 — RMemSafe: anchor strength gated by the
  source model's reliability. *Why relevant:* the pull back to Frozen should depend on how bad Frozen is.
- **Choi, Yang, Choi & Yun (2022)**, ECCV, arXiv 2207.11707 — shift-sensitive parameters update a lot,
  insensitive ones barely. *Why relevant:* per-neuron learning-rate masks as a selective gate.
- **Stroobants, De Wagter & de Croon (2023)**, ICONS, doi:10.1145/3589737.3605963, arXiv 2304.08778 —
  Input-Weighted Threshold Adaptation: trained threshold drift as the integral path of a neuromorphic
  PID, flown on a Crazyflie. *Why relevant:* threshold drift as task-signed integral action, which can
  *reject* a constant bias instead of fighting it (R7 D33).
- **Geng & Li**, HoSNN, TMLR (per arXiv), arXiv 2308.10373 — trained-in homeostatic adaptive thresholds
  with BIBO-stability analysis. *Why relevant:* the train-time alternative to bolted-on ThreshAdapt.
- **Yu, Jin, Hao et al. (2025)**, arXiv 2501.14539 — IP²-RSNN: slow meta-level picks which intrinsic
  parameters adapt, fast level adapts them. *Why relevant:* principled choice of which neurons may drift.
- **Lee, Chottananurak, Kim, Shin, Gong & Lee (2025)**, ICML, arXiv 2505.18514 — BiTTA: TTA steered by
  sparse binary correct/incorrect feedback. *Why relevant:* collision / no-collision as a *sign* for
  adaptation, not only a reset trigger.
- **Iftee et al. (2025)**, arXiv 2511.18468 — SloMo-Fast: slow + fast teachers for continual TTA.
  *Why relevant:* two-time-scale state, which our Δθ lacks (E5: the trace relaxes within 1–2 episodes).

**Test-time adaptation baselines (Q6)**
- **Wang, Shelhamer, Liu, Olshausen & Darrell (2021)**, ICLR, arXiv 2006.10726 — Tent (entropy
  minimisation on normalisation parameters). *Why relevant:* canonical TTA baseline; its SNN form is
  Threshold Modulation.
- **Wang, Fink, Van Gool & Dai (2022)**, CVPR, arXiv 2203.13591 — CoTTA: averaged teacher plus
  stochastic restore of source weights. *Why relevant:* LFSR-cheap anti-drift control for Δθ.
- **Niu, Miao, Chen, Wu & Zhao (2024)**, ICML, arXiv 2404.01650 — FOA: forward-only TTA for quantised,
  hard-coded models (FPGA): CMA-ES on an input prompt plus activation re-centring. *Why relevant:* the
  hardware-feasible ES baseline (R7 D36); its re-centring is ThreshAdapt's mechanism.
- **García Fernández, Ahmad & van Gerven (2025)**, arXiv 2503.23972 — noise-based reward-modulated
  learning (node perturbation + RPE + eligibility). *Why relevant:* a stronger local rule than R-STDP
  and the principled form of R6's G-corr.
