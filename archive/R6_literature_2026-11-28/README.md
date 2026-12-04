# R6 — Literature sweep 2024–2026 for the weekend tracks (2026-11-27/28)

**Track F of `WEEKEND_PROMPT_2026-11-28.md`.** Seven topics, swept on 2026-11-27 with web search.
Every paper listed below was checked on its arXiv abstract page, its publisher page, or a
proceedings/index page: title, authors, year, venue/ID. Where a field could not be confirmed it is
stated (e.g. "arXiv only, no venue listed"). Papers already in `docs/references/*.md`,
`sota_review_2026-11.md`, R2, R3 or R5 are **not** repeated as new entries. They are only
referenced when this sweep adds something, such as equations. New entries were appended to the topic
files (see "Files touched" at the end).

Context that the literature has to explain (from `archive/P3_adaptation/README.md` §6–7 and the
weekend prompt §3):
* On SNN v2 (a strong, fault-aware DAgger-trained net), e-prop and R-STDP are equivalent to frozen
  or harmful under every shift (P2, P3). On the older, weaker nets (P1), e-prop gave +10.1 under
  dropout.
* ThreshAdapt (homeostatic per-neuron threshold drift toward clean-data firing statistics) is the
  only mechanism with effects, and its sign depends on the shift: trap maps +19.9, cmd_latency +3.5,
  lidar_yaw ≡, **steer_bias −25.8** (static collisions 26 → 50 % from episode 1).
* DR-frozen and the offline-retrain ceiling are still missing (Track B).
* D-A: realistic 16-level memristive e-prop keeps +8.8 (pilot) *(superseded 2026-11-28: +2.4 [+0.4, +4.5] ≈ 24 % of the ideal gain at 120 units, D-A tier 1)*. Harsh 8-level devices break
  learning (−10). *(Lead's note 2026-11-28: the 120-unit grid corrects this — L16 keeps only
  ≈ 24 % (+2.4), L32 keeps 91–101 %. The accumulate-then-write implication below is strengthened.)*

---

## Topic 1 — Threshold / intrinsic / homeostatic plasticity, incl. gated homeostasis (extra depth)

### 1.1 Concrete formulations (equation level)

Notation: `v` membrane potential, `θ` threshold, `r` firing rate, `l` layer, `i/j` neuron.

| # | Source | Update rule (own summary, condensed) | What it gates / how it is made safe | Relevance to S4′ gate |
|---|---|---|---|---|
| F0 | **Our ThreshAdapt** (`src/nmc/controllers/thresh_adapt.py`; Triesch 2005 / Zhang & Li 2019 lineage) | r̄ ← r̄ + α(r − r̄); z = clip((r̄ − r*)/σ*, ±3); Δθ ← (1−λ)Δθ + η·m(n)·z; clip ±Δmax | m = 1, or a TD-surprise magnitude gate (|δ|/2⟨|δ|⟩). **The gate has no sign**, so it cannot tell helpful drift from harmful drift. | baseline |
| F1 | **BDETT**, Ding et al., NeurIPS 2022, arXiv 2206.04426 (already cited; equations added here) | Θ_i(t+1) = ½[E_i(t) + T_i(t+1)]. Energy part E_i = η(v_i − V_m) + V_θ + softplus((v_i − V_m)/ψ), where V_m and V_θ are layer statistics (mean − 0.2·range of v and of Θ). Temporal part T_i = a + exp(−(v_i(t+1) − v_i(t))/C), with a = −exp(−\|mean Θ\|). Values: η = 0.01, ψ = 4, C = 3, T = 5. | No gate. It is a *fast* (per-timestep) layer-normalising threshold, trained in from the start, not a slow test-time drift. LiDAR obstacle avoidance under 3 rays stuck at 0.2 m: SAN 78.5 → 90 % (LIF). | Shows that layer-relative thresholds give fault robustness *when trained with them*. Our ThreshAdapt is bolted on at test time, so this is a stronger, train-time alternative (fallback idea, not the gate). |
| F2 | **Threshold Modulation (TM)**, Zhao et al., arXiv 2505.05375 v3 (already cited; equations added) | EMA statistics of the membrane potential: μ̂ ← (1−ρ_t)μ̂ + ρ_t·mean(h_t), σ̂² likewise, with a decaying momentum ρ_t = ω·ρ_{t−1} (ω = 0.94). Threshold Ṽ_th = (V_th − β)·σ̂/γ + μ̂ (a BN-like re-normalisation folded into the threshold). | The **decaying momentum** is itself a stability device: adaptation freezes over time. An optional entropy-minimisation of γ, β needs backprop, and the authors report it as costly and fragile. | Supports a *decaying* η (adapt early, then freeze). That alone would not stop harm that starts in episode 1 (steer_bias). |
| F3 | **DWAM**, Zhou, Dong, Li, Wang, Yin, Wang, Yang, AAAI 2026 (40(34):29089–97), arXiv 2511.17563 — BDETT's group | BCM-type weight homeostasis: w ← w + φ·c_pre·\|w\|·ψ, φ = c_post(c_post − θ). Sliding θ_M ← (1−α)θ_M + α·c_post². **Stabilised threshold** θ = θ_M·ζ·CV + c_post·(1 − ζ·CV), where CV = σ/μ of the neuron's recent rate (n = 5 steps). | **CV gate.** When the neuron's firing is stable (low CV), θ → c_post, so φ → 0 and adaptation switches itself off. The plain BCM version (no CV gate) oscillates and is *much* worse than baseline (BDETT-BioDWAM 38 % vs 98 %). Tested on LiDAR (18-ray) obstacle avoidance and PopSAN HalfCheetah/Ant under input and weight faults. | The closest published "gate on homeostasis". Its lesson: **ungated homeostasis can be harmful**, and an activity-variability gate fixes it. Its gate only looks at the neuron's own activity, though, not at task consequences. Under steer_bias the rates are stably *wrong* (low CV), so a CV gate would not stop the drift. |
| F4 | **EATA**, Niu et al., ICML 2022, arXiv 2204.02610 | Entropy-minimisation TTA, updates only from samples with entropy < E₀ and non-redundant; Fisher-weighted anchor λ·Σ F_k(θ_k − θ_k⁰)². | **Reliability filter + anchor.** | Gate idea G3: adapt only on decisions where the 4-way readout is confident. The anchor is already in our e-prop arms; it is missing for thresholds (Δθ is only leaky). |
| F5 | **SAR**, Niu et al., ICLR 2023 (oral), arXiv 2302.12400 | Reliable-entropy filter + sharpness-aware update + **model recovery**: reset to source weights when a moving average of the loss signals collapse. | **Collapse detector → reset.** | Gate idea G4: reset Δθ to 0 when a hazard statistic crosses a threshold. |
| F6 | **PeTTA**, Hoang, Vo, Do, NeurIPS 2024, arXiv 2311.18193 | Monitors divergence of the adapted model (feature-statistics distance to the source) and scales the adaptation rate / anchor strength with it. | **Divergence-scaled adaptation rate** (soft version of F5). | G4 soft form: η_eff = η·(1 − D/D_max), with D the distance of r̄ from r* in z-units. A built-in "do not drift too far" that is smoother than our hard clip. |
| F7 | **RDumb**, Press, Schneider, Kümmerer, Bethge, NeurIPS 2023, arXiv 2306.05401 | Periodically reset to pretrained weights. | **Periodic reset** beats almost all continual-TTA methods over long streams (CCC benchmark): most methods eventually fall *below* the non-adapting model. | A mandatory baseline for any gate: "ThreshAdapt + reset every K episodes". Our per-episode-reset control is the K = 1 case. It keeps the latency gain and ⅓ of the trap gain. |
| F8 | **Direction-specific gating in biology**: Hengen, Torrado Pacheco, McGregor, Van Hooser, Turrigiano, *Cell* 165:180 (2016); Torrado Pacheco, Bottorff, Gao, Turrigiano, *Neuron* (online Nov 2020, print 2021), doi:10.1016/j.neuron.2020.11.001 | Firing-rate homeostasis toward a cell-specific set point. | **Upward** compensation happens in wake, **downward** compensation in sleep. The two directions are gated by *different* behavioural states, which the authors suggest prevents interference with learning. | Biological precedent for a **sign-split gate**: Δθ⁺ (raise thresholds, silence) and Δθ⁻ (lower thresholds, excite) get separate gates. Under steer_bias we can log which direction carries the harm, then gate that direction only. |
| F9 | **Metaplasticity**, Laborieux, Ernoult, Hirtzlin, Querlioz, *Nat Commun* 12 (2021), doi:10.1038/s41467-021-22768-y, arXiv 2101.07592 | Updates that push a hidden weight toward zero are attenuated by f_meta = 1 − tanh²(m·W_h). Updates that push it away are not. | **Asymmetric, state-dependent consolidation.** | Formal template, used *inverted* (our adaptation, not the paper's use): to freeze drift once it is large, apply f = 1 − tanh²(m·Δθ/Δmax) only to updates that *increase* \|Δθ\|, so drift saturates softly while decay back to 0 stays free. Pure hardware arithmetic (LUT). |
| F10 | **IP-SAN**, Liang, Wu, Liu, Zhou, Tan, Yin, Sun, *Neural Networks* 184:107054 (2025), doi:10.1016/j.neunet.2024.107054 | Intrinsic-plasticity-coded spiking actor (adaptive population coding + dynamic neuron coding) for TD3/PopSAN-style continuous control. | Trained in, no gate. The rule is not given in the abstract (full text not checked). | Shows intrinsic plasticity is used in current spiking actors. Not a test-time mechanism. |
| F11 | **Active Efficient Coding SNN**, Barbier, Teulière, Triesch, *Front. Robot. AI* 11 (2025), doi:10.3389/frobt.2024.1435197 | Per-cell threshold adaptation toward uniform spike rates in the sensory layer, with an R-STDP actor-critic driven by an intrinsic (coding-efficiency) reward. | Homeostasis is confined to the *sensory coding* layer, and the control layer learns by R-STDP. | Architectural hint: homeostasis is safest on the **input/encoding stage** (where it fixes statistics) rather than on decision layers (where it can change the policy). This supports restricting ThreshAdapt to layer 0, or to the encoder (S4 sigma-delta), as one gate variant. |
| F12 | **ASPEN**, Calle-Ortiz, Guan, Ganesan, Nguyen, arXiv 2508.11689 (2025, no venue listed) | Stochastic threshold perturbation during training, so that thresholds can be shifted at inference (energy knob) without accuracy loss. | Robustness to threshold change is *trained in*. | Fallback idea: if gating fails, train SNN v2 with threshold noise so that ThreshAdapt drift does less harm. |

### 1.2 What this implies

1. **Nobody gates threshold homeostasis on task consequences.** Every published gate looks at the
   network's own statistics: CV (DWAM), entropy (EATA, SAR), feature divergence (PeTTA), or a
   decaying schedule (TM). None uses an external "this hurts" signal. A consequence-gated homeostatic
   threshold rule in a closed-loop SNN controller is therefore **novel**. It is also untested, so it
   must be pre-registered (Track C rules).
2. **The steer_bias failure is the expected failure of ungated homeostasis.** DWAM shows plain BCM
   is worse than no homeostasis, and RDumb / PeTTA show unchecked adaptation drifting below the
   frozen model. Under steer_bias the *input statistics* shift because the robot's trajectories
   change. Pulling rates back to clean statistics then fights a legitimate change in the input (the
   same point we made for the readout, which we already exclude from adaptation).
3. **Statistics-only gates cannot separate our good and bad cases.** In traps (helpful) and under
   steer_bias (harmful), the robot is near walls and the rates are shifted *stably* (low CV,
   confident readout). A CV or entropy gate would pass or block both. The gate needs a
   **consequence signal**. The cheapest discriminating candidates available on chip are:
   * **looming / closing rate**, i.e. negative time-to-collision from the sigma-delta nearness
     events we already compute. Trap failures are stalls (timeouts 26.5 % → 4.2 %), with low
     closing speed. Steer-bias failures are static collisions, with high closing speed.
   * **drift–cost correlation** (a sign-learning gate, below);
   * **collision events** (episode outcome) for the cross-episode carry.
   * Proximity alone is a poor signal: both failure modes happen near walls.

### 1.3 Recommended gate family for S4′ (to pre-register; tune on screening only)

* **G-TTC (within-episode, consequence-gated):** m(n) = 1 − clip(L̄(n)/L_ref, 0, 1), where L̄ is
  an EMA of positive looming (Σ of ON events of the nearest sector, or −d(min nearness)/dt) and
  L_ref is set on screening. Add a **reverse** term when L̄ > L_ref: Δθ ← (1 − λ_r)Δθ (fast leak
  toward 0, λ_r ≫ λ). This is the "freeze, then reverse" behaviour of SAR / PeTTA, triggered by a
  local signal.
* **G-corr (sign-learning, three-factor on thresholds):** keep the drift trace e_j = EMA(ΔΔθ_j)
  and the local cost c(n) = looming + |steering error|. Gate with the sign of their covariance:
  Δθ_j += η z_j·m − η_c·e_j·(c − c̄). This is node perturbation on the drift direction. It is
  more general, but has more parameters and is noisier. It is the "SOTA-leaning" option.
* **G-reset (cross-episode):** after an episode that ends in a collision, halve or zero the carried
  Δθ (RDumb / SAR recovery). Trap failures end in a timeout, so their carry is kept.
* Variants to include as controls: sign-split gate (F8), metaplastic attenuation (F9),
  layer-0-only ThreshAdapt (F11), and RDumb periodic reset (F7).
* **Honesty flag:** every one of these was designed *after* seeing P3 (steer_bias −25.8 from
  episode 1; trap gain = stalls → progress). They are exploratory in that sense. The S4′ evaluation
  must use the four phase-1 shifts on held-out units, with screening-only tuning. Success =
  trap/latency gains kept **and** steer_bias TOST-equivalent to frozen (weekend prompt Track C).
  * Predicted failure mode: G-TTC also blocks part of the trap gain if trap escapes require
    approaching walls. Report the trap gain retained, not only steer_bias.

---

## Topic 2 — Why online-plasticity gains vanish on strong pretrained nets

**Key papers (new).**
* **Zhao, Liu, Alahi, Lin, "On Pitfalls of Test-Time Adaptation" (TTAB), ICML 2023, arXiv
  2306.03536.** How well TTA works depends on the source model's quality and features. Training
  for OOD robustness (augmentation) can make TTA gains marginal or negative.
* **Majumdar & Saha, arXiv 2608.22233 (2026).** On CIFAR-10-C, TTA hurts in 8–9 % of
  conditions. These cluster where the source model is already near ceiling (mild corruptions).
  EATA's filtering makes it nearly inactive (≈ BN-adapt).
* **RDumb** (NeurIPS 2023), **PeTTA** (NeurIPS 2024), **SAR** (ICLR 2023), **EATA** (ICML 2022):
  long-horizon test-time adaptation collapses unless filtered, anchored or reset.
* **Chen, Hu, Jin, Li, Wang, "Understanding Domain Randomization for Sim-to-real Transfer", ICLR
  2022, arXiv 2110.03239.** Theory: a domain-randomised **history-dependent** (memory) policy has a
  small sim-to-real gap. With memory, a DR policy already performs implicit online adaptation.
* **Klein et al., "Plasticity Loss in Deep RL: A Survey", arXiv 2411.04832 (v3 2026)** and
  **Lyle et al., "Disentangling the Causes of Plasticity Loss", CoLLAs 2024 / PMLR 274 (2025),
  arXiv 2402.18762.** Long training reduces a network's ability to fit new targets: dead or
  linearised units, preactivation shift, sharpness. Layer norm + weight decay mitigate it.
* **TEMPO — Alfarra, Mazzaglia, Peschl, Dijkman, Louizos, "Efficient Test-Time Adaptation for
  Robot Policies", NeurIPS 2026, arXiv 2610.20318.** Reward-free actor adaptation using a frozen
  critic as a surrogate, with an entropy regulariser against over-confident critic extrapolation
  and a memory that prioritises low-value states. Go1/Go2/G1 in MuJoCo Playground, plus a real Go2
  with a calf payload. **The nearest 2026 legged-robot TTA comparator.** Note that it also needed
  explicit stabilisers.
* **ROAM — Chen, Chada, Smith, Sharma, Fu, Levine, Finn, arXiv 2311.01059 (rev. 2025).**
  Within-episode selection or modulation of pretrained behaviours by perceived value on a Go1.
  Adaptation by *selecting among* robust behaviours rather than by changing weights.

**Implications for the thesis.**
1. The P1 → P2 pattern (+10.1 on weaker nets, ≡ on SNN v2) is the documented "headroom" effect:
   TTA gains shrink, and can turn negative, as the source model gets stronger and more robust.
   SNN v2 was *trained under the fault mix with on-policy DAgger*, which is exactly the
   "robustness training reduces adaptability" condition of TTAB.
2. **ALIF + DAgger + fault mix ≈ a DR policy with memory** (Chen et al. 2022; Subramoney et al.
   2024 is already cited). The frozen ALIF net already does part of the adaptation that plasticity
   would add. Expected for Track B: DR-frozen will absorb the cmd_latency ThreshAdapt gain (+3.5)
   more readily than the trap gain. This is a pre-statable prediction (see D25).
3. Plasticity loss (Lyle; Klein; Dohare 2024, already cited) is a second reason. A long-trained
   net with saturated ALIF adaptation and many silent units has little gradient flow for e-prop.
   This can be checked cheaply: fraction of units silent on clean data, and mean |surrogate
   derivative| per layer for SNN v2 vs the P1 nets.
4. TEMPO and ROAM show that the 2026 legged-robot TTA that *works* is (a) critic-guided with
   explicit stabilisers, or (b) selection among robust behaviours. Neither is a local
   three-factor rule. This supports the current framing (D21) and calls for a headroom analysis
   (gain vs per-unit frozen success) in the thesis text.

---

## Topic 3 — Meta-learned plasticity (ABCD, ES) for robots

R1 (`sota_review_2026-11.md` §1) already covers this well: FireFly-P, Hebbian Attractor Networks on
Go1 (2603.22512), Najarro & Risi, Pedersen & Risi, Leung et al. 2025, SpikePropamine,
Meta-SpikePropamine, SMA, Confavreux 2025, Jordan 2021, Lu 2022, Shen 2023. The 2025–2026 sweep
found only two genuinely new and relevant items:
* **van Diggelen, Karagüzel, Garcia Rincon, Eiben, Floreano, Ferrante, "Emergent Heterogeneous Swarm
  Control Through Hebbian Learning", arXiv 2507.11566 (2025).** One shared, evolved ABCD-type rule
  produces heterogeneous behaviour in a swarm. Further evidence for small, shared rule
  parameterisations (cf. Pedersen & Risi).
* **Hammami et al., "Why Evolve When You Can Adapt? Post-Evolution Adaptation of Genetic Memory for
  On-the-Fly Control", arXiv 2508.03600 (2025).** GA-evolved weights plus online Hebbian adaptation
  on an e-puck T-maze with changed lights and obstacles. It is the "pretrained weights + plastic
  layer" structure we use, but on a toy task.

**Implication.** Nothing new contradicts D21. Meta-learned rules still win only when meta-trained
across the perturbation family. No 2025–2026 paper shows a meta-learned rule on top of a *strong,
fault-robust* pretrained net. That is our P2/P3 situation, and the Topic 2 literature predicts small
headroom there too. M10 (meta-ES) therefore stays lower priority, as in the weekend plan backlog. If
it runs, it must be compared against DR-frozen, not only frozen.

---

## Topic 4 — Memristive on-chip learning with device non-idealities

**Key papers (new).**
* **Demirag, Frenkel, Payvand, Indiveri, "Online Training of Spiking Recurrent Neural Networks with
  Phase-Change Memory Synapses", arXiv 2108.01804 (2021).** The direct precedent for D-A: e-prop on
  a simulated differential PCM crossbar. Naive per-step writes fail under PCM non-idealities.
  **Accumulating the gradient digitally and writing only when it exceeds a device step** restores
  online learning. (Pre-2024, but missing from our references and directly on point.)
* **Rasch, Carta, Fagbohungbe, Gokmen, "Fast and robust analog in-memory deep neural network
  training", *Nat Commun* 15:7133 (2024), doi:10.1038/s41467-024-51221-z.** Tiki-taka-family
  in-memory training (incl. AGAD), which removes the need for a precisely programmed reference
  ("zero point") conductance, with limits mapped for noise, asymmetry, retention and endurance.
* **Song et al. (J. J. Yang, Q. Xia groups), "Programming memristor arrays with arbitrarily high
  precision for analog computing", *Science* 383:903 (2024), doi:10.1126/science.adi9405.** Each
  weight is a weighted sum of several devices, and later devices correct the programming error of
  earlier ones.
* **Renaudineau, …, Querlioz, "Forward-only learning in memristor arrays with month-scale
  stability", arXiv 2601.09903 (2026).** On-chip learning on real HfOx arrays (up to 8,064
  devices) with sub-1 V, reset-only, single-pulse updates and no program-and-verify (460× less
  update energy). Accuracy close to backprop; stable for a month.
* **Read, Lee, Huang, Luo, Lu, Yu, "NeuroSim V1.5", arXiv 2505.02314 (2025, rev. 2026).** The
  current NeuroSim: device-physics or measured-noise modes (variation, stuck-at, drift), 6.5×
  faster. Our D-A device model follows the NeuroSim conventions, so cite V1.5 as the current
  version.
* **Prodromakis group:** Tsiamis, Stathopoulos, Prodromakis, "A Rapid-prototyping CMOS-RRAM
  Integration Strategy", arXiv 2512.09791 (2025). A route to back-end RRAM on foundry CMOS, which
  is the hardware path behind the adaptive encoder (R5).
* **Antonakopoulos group (Patras):**
  * Petropoulos & Antonakopoulos, "A Scalable FPGA Architecture With Adaptive Memory Utilization
    for GEMM-Based Operations", IEEE TVLSI 33(8):2334 (2025), arXiv 2510.08137. Includes an
    extension path to emulate analog IMC device noise.
  * Bougioukou & Antonakopoulos, "Efficient Deployment of CNN Models on Multiple In-Memory
    Computing Units", MOCAST 2025, arXiv 2511.04682.
  * Venue now confirmed for the already-cited Bougioukou et al. arXiv 2510.08257: **IEEE I2MTC
    2025**, doi:10.1109/I2MTC62753.2025.11078997. The emulator is a single-FPGA In-Memory Computing
    Emulator for the NeuroSoC IC.
* **Shaban, Bezugam, Suri, "An adaptive threshold neuron for recurrent spiking neural networks with
  nanodevice hardware implementation" (DEXAT), *Nat Commun* 12:4234 (2021).** An ALIF-type
  double-exponential adaptive threshold realised with RRAM. It gives a device path for *threshold*
  state, which matters if ThreshAdapt is the mechanism the thesis keeps.
* Khan & Sabuj, arXiv 2611.00119 (2026, under review): device-informed state-dependent STDP with
  asymmetry, variation, write noise and stuck-at sweeps. Minor (MNIST). It confirms that our D-A
  non-ideality set is the standard one.

**Implications.**
1. Our D-A result (16 levels OK — *superseded by D-A tier 1: 16 levels keep only ≈ 24 % of the gain, ≥ 32 needed; the Demirag match now holds for 16 as well as 8 levels* — 8 levels harsh → −10) matches Demirag 2021: per-step writes of
   small e-prop updates fail on coarse devices. The **standard fix is accumulate-then-write**
   (digital eligibility × learning signal accumulated per synapse, one pulse when |acc| > ΔG/2).
   This is cheap on the FPGA, since the eligibility register already exists. It is the obvious
   tier-2 arm (D26).
2. Our weight map W = Wr(2g − 1) assumes an *exact* mid-scale reference. Rasch et al. 2024 show the
   reference precision is a first-order problem in real arrays. Add a reference-offset sensitivity
   (g_ref ~ 0.5 + N(0, σ_ref)) to the device model before the powered grid's conclusions are
   written.
3. Program-and-verify is expensive (Renaudineau: 460× vs single pulse). The thesis should not count
   write-verify as part of the *online* learning loop. Our D-A uses it only for initial
   programming, which is correct; say so explicitly.
4. The Patras group has a working FPGA IMC emulator line (2020 → 2025). A short local
   collaboration (device-fitted noise models, or running the D-A model on their emulator) is
   plausible and would be a strong H3 / D-A link. This is for the student to raise with the
   supervisor (no action taken).

---

## Topic 5 — SNN quadruped/legged locomotion and energy

**Key papers (new).**
* **Atwi, Roux, Bergaud, Stasse, "Controlling the Humanoid Robot H1-2 With a Simulated Biologically
  Plausible Network", Humanoids 2026, arXiv 2611.26074.** One spiking network trained four ways on
  H1-2 walking in simulation: e-prop reaches 100 % survival (= BPTT), frozen reservoir + readout
  43.7 %, R-STDP ≈ 11 %. Brief stepping on the real robot.
* **SYNLOCO — Zhang, Xiao, Zhang, Pan, CDC 2024, pp. 2640–2645,
  doi:10.1109/CDC56724.2024.10886438.** CPG + RL feedback for quadruped locomotion (non-spiking).
  Precedent for L-A's CPG + residual design.
* **Mangalore, Fonseca Guerra, Risbud, Stratmann, Wild, "Neuromorphic quadratic programming for
  efficient and scalable MPC", IEEE Robotics & Automation Magazine (accepted 2024), arXiv
  2401.14885.** QP-based MPC for ANYmal solved on Loihi 2, with >100× lower energy-delay product
  than OSQP on edge CPU/GPU. A neuromorphic legged-control route that is *not* a spiking policy.
* **Jaisankar, Jiang, Liao, Amuthan, "Population-Coded SNNs for High-Dimensional Robotic Control",
  arXiv 2510.10516 (2025).** PopSAN on a Franka arm in Isaac Gym, "up to 96 %" energy saving. This
  is an op-count estimate, so treat it with the same caution as Jiang 2023.
* **El Filali, Feng, Gao, Gu, "SNN Control of a Flapping-Wing Robot on Resource-Constrained
  Hardware", arXiv 2605.19430 (2026).** Two small SNNs (state estimation + CPG modulation) trained
  by imitation, fully onboard an ESP32. Measured −36 % latency and −18 % power vs an ANN. An example
  of *measured* rather than estimated SNN savings, and an SNN-modulated CPG.

**Implications.**
1. Atwi 2026 matches our ordering (e-prop ≫ R-STDP) in a *from-scratch training* setting. It does
   not contradict our null for *online adaptation of a pretrained net*. The thesis should keep the
   distinction explicit: e-prop as a training rule works, while e-prop as test-time adaptation on a
   strong net has no headroom.
2. Still no spiking locomotion policy is demonstrated on a real quadruped (R1's conclusion stands).
   Atwi is humanoid-only and brief. Our L-A claim stays a sim claim.
3. Measured savings in the literature are modest (ESP32: −18 % power), and estimated savings are
   huge (96 %). This supports our memory-aware, measured-where-possible energy model and the
   "sparse event-driven computation, not spikes vs QNN" claim.
4. No design change for Track E. SYNLOCO is the citation for CPG + RL residual.

PopSAN, ILC-SAN, Jiang 2023, ES-Parkour, Van den Berghe 2025, Steffen 2026 and Wang 2026 (Nat
Commun) are already cited.

---

## Topic 6 — FPGA SNN accelerators

**Key papers (new).**
| work | platform | numbers (as reported) | note |
|---|---|---|---|
| **FireFly** — Li J., Shen, Zhao, Zhang, Zeng, IEEE TVLSI 2023 (doi 10.1109/TVLSI.2023.3279349), arXiv 2301.01905 | Xilinx UltraScale(+) edge parts | 5.53 TOP/s @ 300 MHz | maps synaptic ops onto **DSP48E2** |
| **FireFly v2** — same authors, arXiv 2309.16158 (2023, no venue on arXiv) | UltraScale+ | 500–600 MHz systolic; 1.33× DSP eff., 1.42× power eff. vs DeepFire2 | spatiotemporal dataflow, non-spike ops |
| **FireFly-S** — Li T., Li J., Shen, Zhao, Zhang, Zeng, arXiv 2408.15578 (v3 2026) | **Kria KV260** | 85–95 % weight sparsity, 4-bit; 10,047 FPS/W MNIST | dual-side (weight + spike) sparsity, bitmap decode |
| **Spiker+** — Carpegna, Savino, Di Carlo, IEEE TETC 13(3):784 (2025), arXiv 2401.01141 | Artix-7 class | ~10–18k LUT, 16–51 BRAM, 290–430 mW (estimated) | Python→VHDL generator; base of Spiker-LL (already cited) |
| **hls4ml SNN** — Dillon, arXiv 2606.10008 (2026) | Zynq UltraScale+ | ~34 µs latency (SHD) | clock-driven HLS, ap_fixed; recurrent LIF listed as future work |
| **FeNN** — Aizaz, Knight, Nowotny, NICE 2025 (doi 10.1109/NICE65350.2025.11065891), arXiv 2506.11760 | FPGA soft RISC-V vector core | faster than embedded GPU and Loihi on a classifier | **stochastic rounding + saturation** for low-precision SNN state |
| Ansari & Wielgosz, arXiv 2608.00595 (2026) | Artix-7 XC7A200T | 82 µs/image, 0.336 W (Vivado estimate) | time-multiplexed, inference only. *A search summary called this Zynq-7020; the abstract says Artix-7.* |
| Lee, Chakraborty, Alam, Park, ICONS 2026 pp. 124–127, arXiv 2604.22179 | low-cost FPGA (board not on abstract) | 31.6 nJ/image (estimate), bit-exact vs software on 10k images | single exported artefact shared by software reference and board (our golden-model idea) |
| Harmeling, De Geeter, Drion, arXiv 2605.10679 (2026) | FPGA | — | spiking recurrent cells, exp/tanh replaced by piecewise fixed-point |

**Implications for Track D.**
1. **Numerics.** FeNN's result and our η = 2⁻¹⁰ threshold step together say the plasticity state
   cannot be int8. A Δθ increment of 2⁻¹⁰ underflows in int8, and e-prop updates are smaller still.
   Keep Δθ, r̄ and eligibility in ≥ 16-bit fixed point (e.g. Q4.12), *or* use stochastic rounding
   with an int8 state. The golden model must decide this explicitly and test both against float
   (closed loop, not offline).
2. **Board.** The FireFly family relies on DSP48E2 (UltraScale+). FireFly-S and hls4ml SNN run on
   Zynq UltraScale+ (KV260 class). A Zynq UltraScale+ part also runs aarch64 Linux, which removes
   the `unitree_sdk2` ARMv7 blocker noted in R1. If the board is not yet bought, KV260 / Pynq-ZU
   dominates PYNQ-Z2/Arty Z7 for this thesis (D28). The Zynq-7020 stays the fallback: the int8
   forward pass fits, and Spiker-LL / ReckOn-on-Zynq-7020 (already cited) are the peers.
3. **Golden model as single artefact.** Lee et al. 2026 and hls4ml both use one exported artefact
   (weights + thresholds + encoder parameters) consumed by the software reference and the HLS
   testbench, with bit-exactness checked on the full test set. Adopt the same for F1.
4. Nearly all of these report **Vivado estimates**. Our INA228 measurement plan (R1 §5) stays a
   differentiator.

---

## Topic 7 — Sigma-delta / event encoders for LiDAR or range data; adaptive-threshold delta encoders

**Formulations.**
* **Fixed sigma-delta (ours, R3 S3):** per ray k, emit s = ±1 when |x_k − b_k| ≥ θ, then b_k ←
  b_k + s·θ, with θ = 0.01.
* **Threshold-adaptive encoding (TAE)** — Wang S., Zhang D., Belatreche, Xiao, Qing, We, Zhang M.,
  Yang Y., "Ternary Spike-based Neuromorphic Signal Processing System", arXiv 2407.05310 (2024,
  no venue listed). Ternary events s ∈ {−1, 0, +1} with baseline b ← b + s·θ. **θ ← a·θ after an
  event, θ ← θ/a otherwise** (a ≈ 1.1, no bounds stated). The threshold grows during fast change
  and shrinks during quiet periods, a multiplicative, shift-friendly rule (a = 2^{1/8} ≈ 1.09 is
  shift-and-add).
* **Volatile-memristor adaptive delta modulation** — Guo, Yadav, Foster, Stathopoulos, Chen,
  Prodromakis, Wang, arXiv 2512.05701 (already cited in R5; mechanism added here). θ = θ₀ + Δ_mem.
  When the event count in a 10 ms window exceeds a limit, a programming pulse raises Δ_mem. The
  device's volatility then relaxes Δ_mem bi-exponentially (fast ms-scale + slower component). This
  is an **event-rate-triggered rise with passive decay**.
* **Shyam, Ghosh, Indiveri, "A 32-channel event-based bio-signal analog front-end with adaptive delta
  and pulse frequency encoding", arXiv 2607.12901 (2026, NeuroPHY workshop).** A 180 nm adaptive
  ADM that scales the event rate with the input envelope (rule not given on the abstract page).
* Stewart et al. 2025 (Loihi 2 sigma-delta RL, arXiv 2512.03911) and the LiDAR leak study (Ali et
  al. 2025) are already cited.

**Implications.**
1. Still **no closed-loop SNN policy with sigma-delta LiDAR input** in the 2024–2026 literature (the
   LiDAR-SNN papers use frames, voxels or direct range input). The R3 novelty claim stands.
2. An adaptive θ mainly controls **event rate under noise**. A sigma-delta encoder already
   cancels a *static* range bias after the first events (it encodes changes). Mount yaw is a
   rotation of which ray sees what, and no per-ray threshold can undo it. Prediction for the S4
   adaptive-θ arm: ≈ frozen on lidar_yaw and on constant sensor bias; possible gain on range_noise
   and in event count. It should be evaluated where it can matter (range_noise; events per decision
   as a secondary metric), and the yaw/bias null pre-stated (D27).
3. Formulation choice: TAE's multiplicative rule with bounds θ ∈ [θ₀/4, 4θ₀], plus a slow decay
   toward θ₀ (the volatile-memristor behaviour). It is digital, shift-only, and maps 1:1 to the
   Prodromakis device for the hardware discussion.

---

## Proposed decision entries (draft — for the lead to merge into `sota_decisions.md`)

### D24. S4′ homeostatic gate: consequence-gated threshold adaptation (PROPOSED)
* **Context.** ThreshAdapt is the only P3 mechanism with effects: traps +19.9, cmd_latency +3.5,
  but steer_bias −25.8 from episode 1. Its current gate (TD-surprise magnitude) has no sign.
  Published homeostasis gates (DWAM CV gate, TM decaying momentum, EATA/SAR entropy filters,
  PeTTA divergence scaling, RDumb reset) all look at the network's *own* statistics. None uses
  task consequences.
* **Options.**
  * (a) statistics gate: CV (DWAM) or readout entropy (EATA);
  * (b) consequence gate on looming / time-to-collision from the sigma-delta events, with fast leak
    toward 0 when it fires (G-TTC);
  * (c) sign-learning gate: drift trace × local cost covariance (G-corr, node perturbation on Δθ);
  * (d) collision-triggered reset of the cross-episode carry (G-reset);
  * (e) sign-split gate (Torrado Pacheco 2021) / metaplastic attenuation (Laborieux 2021);
  * (f) layer-0-only ThreshAdapt.
* **Choice.** Primary = **(b) + (d)**: G-TTC within the episode, G-reset across episodes. (c) is
  the SOTA-leaning secondary arm. Controls: (a), RDumb periodic reset, ungated ThreshAdapt, and the
  per-episode-reset ThreshAdapt already run.
* **Why.**
  * Statistics gates cannot separate traps from steer_bias: in both the rates are stably shifted
    near walls.
  * Looming separates stalls (trap failures, timeouts) from approach collisions (steer_bias
    failures).
  * (b) and (d) need only signals the chip already has (event counts, a contact flag). They add a
    few registers and no per-synapse state.
  * The "freeze, then reverse" form follows SAR / PeTTA recovery.
* **Fallback.** If no gate meets the pre-registered criteria: report ThreshAdapt as shift-specific
  (helps traps/latency, harms steer_bias), recommend per-episode-reset ThreshAdapt (keeps the
  latency gain, ⅓ of the trap gain), and state the open problem. All gates were designed after P3,
  so label them exploratory relative to P3. Tune on screening units only.

### D25. Frame the plasticity nulls as a headroom effect; pre-state predictions for DR-frozen (PROPOSED)
* **Context.** e-prop gave +10.1 on the P1 nets but ≡ on SNN v2. TTA literature (TTAB 2023;
  Majumdar & Saha 2026; RDumb) shows TTA gains shrink, or turn negative, as the source model gets
  stronger and more OOD-robust. DR theory (Chen et al. ICLR 2022) says a DR policy *with memory*
  already adapts implicitly. Plasticity-loss work (Lyle 2024; Klein 2024; Dohare 2024) adds
  reduced trainability of long-trained nets.
* **Options.** (a) report the nulls as-is; (b) add a headroom analysis and pre-stated predictions
  before Track B results arrive.
* **Choice.** (b), as follows.
  * Regress the per-unit Δ(plastic − frozen) on per-unit frozen success (P1 + P2 + P3 pooled,
    net as a random effect).
  * Measure trainability of SNN v2 vs P1 nets: fraction of units silent on clean data, and mean
    surrogate derivative.
  * Pre-state: DR-frozen absorbs most of the cmd_latency ThreshAdapt gain, and less of the trap
    gain.
* **Why.** This turns a list of nulls into a mechanism-backed result consistent with the 2023–2026
  literature. The predictions are falsifiable by Track B.
* **Fallback.** If the headroom regression is flat, say so: the null is then not explained by
  headroom, and plasticity loss / credit assignment stay the candidate explanations.

### D26. D-A tier 2: accumulate-then-write arm + reference-offset sensitivity (PROPOSED)
* **Context.** The D-A pilot shows that harsh 8-level devices break e-prop (−10). Demirag et al.
  2021 found the same for e-prop on PCM and fixed it by digitally accumulating updates and writing
  only above one device step. Rasch et al. 2024 identify reference ("zero point") conductance
  precision as a first-order issue; our model assumes an exact mid reference.
* **Options.** (a) keep per-step writes only; (b) add an accumulate-then-write arm (per-synapse
  accumulator, write ±1 pulse when |acc| ≥ ΔG/2); (c) add a multi-device weighted-sum weight (Song
  et al. 2024); (d) add a g_ref offset/noise sensitivity.
* **Choice.** (b) + (d) for tier 2 (after the tier-1 grid). (c) is mentioned in the discussion
  only.
* **Why.** (b) is the standard, hardware-cheap fix: the eligibility register already exists, so
  only a 16-bit accumulator is added. It directly tests whether the harsh-device failure is a
  write-granularity problem. (d) prevents over-claiming from an idealised reference.
* **Fallback.** Report the tier-1 retention curve, with the harsh-device failure as a limit and
  the mixed-precision fix as future work.

### D27. Adaptive-threshold sigma-delta encoder (S4 arm): TAE-style bounded multiplicative rule; pre-state the yaw/bias null (PROPOSED)
* **Context.** R5 proposed an adaptive-threshold sigma-delta arm (Prodromakis volatile-memristor
  ADM). The literature offers two concrete rules: TAE (θ ×a on event, ÷a otherwise) and
  volatile-device ADM (event-rate-triggered rise, passive bi-exponential decay).
* **Options.** (a) TAE multiplicative; (b) volatile-style additive rise + exponential decay;
  (c) keep fixed θ = 0.01.
* **Choice.** (a) with bounds [θ₀/4, 4θ₀] and a slow decay to θ₀ (a hybrid that maps onto the
  device), with a = 2^{1/8} (shift-only).
  * Evaluate on lidar_yaw and sensor bias (as planned), **plus range_noise**.
  * Report events per decision as a secondary metric.
  * Pre-state: ≈ frozen on yaw and on constant bias.
* **Why.** A delta encoder already removes static bias after onset, and a rotation is not
  per-ray-threshold fixable. An adaptive θ can only plausibly help where noise drives spurious
  events. Testing only yaw/bias would set up a predictable null.
* **Fallback.** Fixed θ = 0.01 (R3 S3), with the adaptive encoder argued as the hardware
  realisation (event-rate control) rather than an accuracy gain.

### D28. FPGA numerics and board: ≥16-bit plasticity state; prefer Zynq UltraScale+ if procurable (PROPOSED)
* **Context.**
  * The ThreshAdapt step is η = 2⁻¹⁰, and e-prop steps are smaller still. Both underflow in int8.
  * FeNN (NICE 2025) uses stochastic rounding + saturation for low-precision SNN state.
  * The FireFly family (DSP48E2), FireFly-S (KV260) and hls4ml SNN target UltraScale+.
  * `unitree_sdk2` is aarch64/x86_64 only (R1).
* **Options.** (a) int8 everything on Zynq-7020; (b) int8 weights + ≥16-bit plasticity state
  (Q4.12) on Zynq-7020; (c) the same numerics on a Zynq UltraScale+ (KV260 / Pynq-ZU); (d) int8 state
  with stochastic rounding.
* **Choice.** Numerics (b), with (d) as a tested variant in the golden model. Board (c) if not
  yet bought, else the Zynq-7020 with (b).
* **Why.**
  * (b) avoids silent learning-rate underflow, a bug class like `learn="Frozen"` that would make a
    "plastic" FPGA arm frozen.
  * UltraScale+ gives DSP48E2 / URAM headroom, is comparable with FireFly-S and hls4ml, and runs
    aarch64 Linux, so the robot SDK can run on the same board.
* **Fallback.** Zynq-7020 with int8 weights in BRAM and 16-bit state in distributed RAM/registers
  (1024 neurons × 3 × 16 bit ≈ 6 KB, fits). PS–Jetson UDP bridge as in R1.

---

## Citations checked and excluded (or not added) because a detail could not be confirmed

* "Hierarchical motion control of quadruped robot based on spiking reinforcement learning and CPG",
  *Control and Decision* 40(7):2070–2078 (2025). Venue and pages confirmed (BUAA listing), **authors
  not confirmed**. Not added.
* Chen Y. et al., "Hardware implementation of photonic neuromorphic autonomous navigation", arXiv
  2602.01079. The arXiv page says "under review at Laser & Photonics Reviews", while a nature.com
  page (s44335-026-…) also appeared, so the venue is unclear. Marginal relevance. Not added.
* **Le Gallo et al., Nat Electron 6:680 (2023)**, the 64-core PCM chip. A search summary listed
  Antonakopoulos/Petropoulos as authors. **They are not** among the confirmed authors, so it was
  not attributed to the Patras group and not added.
* Ansari & Wielgosz 2608.00595 was summarised by search as "Zynq-7020". The abstract says Artix-7
  XC7A200T, and it was added with the abstract's board.
* ExSpike (arXiv 2606.20414), Sleep-based homeostatic regularisation (arXiv 2601.08447),
  error-modulated plasticity (arXiv 2510.14382), the medRxiv iEEG adaptive-ADM paper, and an ICANN
  2025 spiking-CPG chapter (Springer page not fetchable) appeared only as snippets or reference-list
  items and were not opened. Not added.
* The open-source PYNQ-Z2 event-driven SNN repository (github metr0jw/…) is a repository, not a
  paper. Not added.
* IP-SAN (Neural Networks 2025): citation verified, but the intrinsic-plasticity rule itself was not
  visible in the abstract. It is listed without equations.

## Files touched
* `docs/references/snn_learning.md` — new section "R6 sweep (2026-11-27)": Topics 1–3.
* `docs/references/neuromorphic_robotics.md` — Topic 1 robot items, Topic 5 control/nav items,
  Topic 7 encoders.
* `docs/references/memristors_hardware.md` — Topic 4.
* `docs/references/fpga_acceleration.md` — Topic 6.
* `docs/references/locomotion.md` — Topic 5 locomotion items.
* This README. `sota_decisions.md` was **not** edited (D24–D28 above are drafts).
