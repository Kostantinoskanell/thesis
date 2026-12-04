# R7 — Follow-up literature sweep: what R6 did not cover, and what the W1 results ask (2026-12-03)

> *Numbering note (lead, 2026-12-03): the proposed decisions were drafted as D33–D36; D33 was taken the same day by the L-C execution entry, so they are renumbered **D34–D37** throughout this file.*

**Track F, second pass.** R6 (`archive/R6_literature_2026-11-28/README.md`, 46 papers, D24–D28)
was written *before* the W1 results. This sweep starts from what those results now ask:

| W1 result (verified, `docs/references/sota_decisions.md` D29–D32) | question for the literature |
|---|---|
| P4 / D32: the offline ceilings still had large headroom on SNN v2 (trap +50.4, steer_bias +23.5, lidar_yaw +13.6, cmd_latency +7.2 pts vs Frozen). e-prop / R-STDP got ≈ 0 of it in P3. ThreshAdapt got 50 % of the latency gap and harmed steer_bias. | Q1. Is "the net is too strong, there is no headroom" (D25) really why on-line plasticity does nothing? What do the DR and test-time adaptation (TTA) papers from 2023–2026 say? |
| D30 + S4b + E5/E6: the efference-copy gate stops ThreshAdapt from doing harm, but keeps only 15–40 % of its latency gain. It is protective, not adaptive. | Q2. Is there a homeostatic or gated rule that is protective *and* adaptive? |
| D-A tier 1: e-prop on 16-level devices keeps ≈ 24 % of its gain. L9b: device-aware fine-tuning makes 16-level devices usable for the walker (falls 69 → 7 %). | Q3. What is the state of device-aware / hardware-in-the-loop training for deploying control policies on memristive or low-bit hardware? |
| D31 / L9: MuJoCo spiking walker, 26 nJ/step (analytical, int8), not real-robot. | Q4. Spiking quadruped locomotion 2025–2026, energy accounting, full navigation + locomotion neuromorphic stacks. |
| D28 / D29 / F1: FPGA not started; int8 core plus 24-bit plasticity state. | Q5. FPGA on-chip learning engines 2025–2026, measured power, HIL methodology. |
| — | Q6. Which TTA baselines should the plasticity results be compared against? |

**Method and verification.** Candidates were found with web search and the arXiv search API.
Every paper listed was then checked against a primary record:
* arXiv papers: the arXiv API record (`export.arxiv.org`, the same metadata as the abstract page). This
  gives title, authors, dates, abstract, and the author-supplied comment/journal-ref.
* DOIs: the Crossref record (title, authors, container, volume, pages, date).

Where a venue is only stated in the arXiv comment ("accepted at …") this is said. Where it could not be
confirmed, the entry says "arXiv only". Summaries are my own paraphrase of the abstract, plus, where
marked, a section of the full text. Papers already cited in `docs/references/*.md`,
`sota_review_2026-11.md`, R1, R2, R3, R5 or R6 are not counted as new. I checked this by arXiv ID and
by author/title grep. Two (TEMPO, Portner 2025) are re-used below because the new reading changes
something.

**Count: 55 new verified papers** (Q1 9, Q2 10, Q3 11, Q4 8, Q5 9, Q6 8). One paper is cross-listed in
Q1/Q2, and two more in Q3/Q5 and Q1/Q4.

---

## Q1 — Why plasticity gains vanish on strong pretrained / domain-randomised nets

### Papers (new)

1. **Wang Z., Luo, Zheng, Chen Z., Wang S., Huang (2025)**, "In Search of Lost Online Test-time
   Adaptation: A Survey", *IJCV* 133(3):1106–1139 (online 2024), doi:10.1007/s11263-024-02213-5,
   arXiv 2310.20199.
   * Re-benchmarks online TTA on a modern backbone (ViT) with consistent hyper-parameters.
   * The stronger backbone is already more shift-robust, many methods depend on large batches, and at
     batch size 1 the method's stability matters more than its adaptation power.
   * *Why relevant:* our setting is batch-1, on-line, with a strong source model, which is the regime
     where they find gains are smallest and stability matters most.
2. **Kirk, Zhang A., Grefenstette, Rocktäschel (2023)**, "A Survey of Zero-shot Generalisation in Deep
   RL", *JAIR* 76:201–264, doi:10.1613/jair.1.14174, arXiv 2111.09794.
   * Formalises zero-shot policy transfer (a robust policy trained on a family of contexts) vs adaptation
     at test time.
   * *Why relevant:* gives the vocabulary for "DR-frozen vs adaptive" in the thesis background chapter.
3. **Ni, Eysenbach, Salakhutdinov (2022)**, "Recurrent Model-Free RL Can Be a Strong Baseline for Many
   POMDPs", ICML 2022, arXiv 2110.05038.
   * A carefully tuned recurrent policy matches or beats specialised meta-RL and robust-RL methods on
     18/21 environments. Memory alone performs implicit task inference.
   * *Why relevant:* SNN v2 is a recurrent-state ALIF net trained across the fault mix. Part of what
     plasticity would add, its memory already does. This is the same argument as Chen et al. 2022 (R6),
     here with empirical support.
4. **Tiboni, Klink, Peters, Tommasi, D'Eramo, Chalvatzaki (2024)**, "Domain Randomization via Entropy
   Maximization" (DORAEMON), ICLR 2024, arXiv 2311.01885.
   * DR distributions that are too wide make policies over-conservative. DORAEMON widens the
     distribution only while the current policy's success probability stays high.
   * *Why relevant:* explains why our DR-frozen arm was weak (D32: ≤ +1.4 pts). A fixed DR
     distribution is a weak control. A success-constrained curriculum is the SOTA way to build the
     stronger DR control D32 lists as its fallback.
5. **Liu M., Pathak, Agarwal (2025)**, "LocoFormer: Generalist Locomotion via Long-context
   Adaptation", CoRL 2025, arXiv 2509.23745.
   * Massive-scale RL with aggressive DR, plus a context that spans *episode boundaries*. The policy
     adapts to new robots, weight changes and motor failures, and "learns from falls in early episodes".
     All of this happens without any weight update.
   * *Why relevant:* the strongest 2025 evidence that cross-episode adaptation (our E1 ThreshAdapt carry)
     can live in network state instead of plasticity. It is the conceptual competitor for H1.
6. **Bao, Li C., As, Krause, Hutter (2025)**, "Symmetry-Guided Memory Augmentation for Efficient
   Locomotion Learning", arXiv 2502.01521 (rev. 2026; no venue listed).
   * Memory-based context inference for quadruped and humanoid joint failures and payloads, with a real
     quadruped.
   * *Why relevant:* more memory-as-adaptation evidence on exactly our walker shifts (weak leg, payload).
7. **Capone & Falorsi (2026)**, "Adaptive behavior with stable synapses", *Neural Networks*
   194:108082, doi:10.1016/j.neunet.2025.108082, arXiv 2404.07150.
   * Gain-modulated recurrent networks learn in context without synaptic change, including a MuJoCo ant
     navigation task.
   * *Why relevant:* a neuroscience-side argument that fast behavioural adaptation is dynamics, not
     plasticity. It supports reading ThreshAdapt (a gain/threshold change) as the right *kind* of
     mechanism, and reading e-prop's null as expected on short time-scales.
8. **Green, Xing, Messikommer, Romero, Scaramuzza (2026)**, "Bridging Performance and Generalization in
   RL for Agile Flight", arXiv 2606.27348 (no venue listed).
   * In drone racing, policies made robust by broad training lose speed. They fix this with
     learning-progress-based task switching and procedural tracks, without test-time adaptation.
   * *Why relevant:* the explicit performance–robustness trade-off of DR. It is the mirror image of our
     "DR-frozen helps little" result.
9. **Lee H., Cho, Kim H., Kim D., Min, Choo, Lyle (2024)**, "Slow and Steady Wins the Race: Maintaining
   Plasticity with Hare and Tortoise Networks", ICML 2024, arXiv 2406.02596. *(also Q2)*
   * Long-trained nets lose generalisation when warm-started, and trainability fixes do not restore it.
   * A fast "hare" net is periodically reset to a slowly integrating "tortoise" copy.
   * *Why relevant:* (i) a warm-start / plasticity-loss mechanism for why a long-trained SNN v2 resists
     e-prop; (ii) a template for a fast/slow two-time-scale threshold state (Q2).

**Re-read (not new): TEMPO, Alfarra et al., NeurIPS 2026, arXiv 2610.20318.**
* Appendix B.2 (full text checked) evaluates a Fast-TD3 Go2 policy *trained with domain randomization*.
  TEMPO still gives "consistent improvements" there. No number is given in the text.
* Correction to R6: TEMPO's own entropy regulariser and memory are its stabilisers. The paper says no
  extra module was needed for the DR case.

### What this implies

1. **Headroom alone does not explain our nulls. D25's framing needs an amendment.**
   * D25 (from R6) explained the P1 → P2 drop by "strong nets leave nothing to fix".
   * P4 has since measured the headroom directly. Offline ceilings beat Frozen by +7 to +50 pts on all
     four phase-1 shifts, yet e-prop and R-STDP recovered ≈ 0 of it.
   * TEMPO shows a critic-guided TTA *does* improve a DR-trained Go2 policy.
   * So the room existed and a stronger learning signal can use it. Our local rules did not.
   * The defensible statement becomes: the **reachable** headroom for local, reward-free or sparse-reward
     rules on a fault-trained recurrent net is ≈ 0. The **offline** headroom is large.
   * Candidate reasons, each with literature support:
     * credit assignment through a recurrent state that already absorbs the shift (Ni 2022; LocoFormer;
       Capone 2026);
     * warm-start plasticity loss (Lee 2024; Lyle 2024 in R6);
     * learning signals too weak or noisy at batch size 1 (Wang IJCV 2025).
2. **The adaptation that works in 2025–2026 legged robotics lives in state, not in synapses.**
   * LocoFormer, SGMA and RMA-style policies (R1) adapt through memory or context. TEMPO adapts weights,
     but with a critic and a replay memory.
   * For H1 this means the honest comparator for "plastic SNN" is a *recurrent / in-context* policy, not
     only frozen and DR-frozen. SNN v2 already is a weak version of this (ALIF state, reset per
     decision). Its per-decision reset removes most of that memory, which is a design choice the thesis
     should state and justify.
3. **DR-frozen was weak because the DR distribution was fixed (DORAEMON).** If a stronger DR control is
   run (D32 fallback (c)), use a success-constrained widening schedule and label it exploratory.

---

## Q2 — Homeostatic / gated intrinsic plasticity that is protective *and* adaptive

### Papers (new)

1. **Marsden, Döbler, Yang (2024)**, "Universal Test-time Adaptation through Weight Ensembling,
   Diversity Weighting, and Prior Correction" (ROID), WACV 2024, arXiv 2306.00650.
   * The adapted weights are continually averaged with the frozen source weights (θ ← αθ + (1−α)θ₀).
     Adaptation therefore never runs far, but keeps a fraction of what it learned.
   * *Why relevant:* our Δθ leak (1−λ) is exactly this anchor with θ₀ = 0. ROID's results suggest
     tuning the leak, not a gate, to set the protect/adapt balance.
2. **Lim, Hwang, Lee K. (2026)**, "When and Where to Reset Matters for Long-Term Test-Time Adaptation"
   (ASR), ICLR 2026, arXiv 2603.03796.
   * Periodic full resets (RDumb) erase useful knowledge.
   * ASR resets only when collapse risk is high, and only the affected parameters. An importance-aware
     regulariser restores useful knowledge after a reset, and the adaptation rate is raised under hard
     shifts.
   * *Why relevant:* the closest published "protective and adaptive" design. Our gate is
     all-or-nothing over all neurons. ASR suggests a **neuron-selective** closure: only the neurons whose
     Δθ correlates with the steering asymmetry (D30 diagnosis: r = +0.55 with heading-error-OFF input
     weight).
3. **Mishra (2026)**, "RDumb++: Drift-Aware Continual Test-Time Adaptation", arXiv 2601.15544 (no venue).
   * Entropy- and KL-based drift scores trigger *adaptive* resets instead of periodic ones, giving about
     3 pts over RDumb on CCC.
   * *Why relevant:* a statistics-triggered soft reset. It is a cheaper alternative to our efference
     gate, but subject to R6's warning that statistics cannot tell traps from steer_bias.
4. **Singh, Ganguly, Chen W., et al. (2026)**, "Reliability-Gated Source Anchoring for Continual
   Test-Time Adaptation" (RMemSafe), arXiv 2605.14063 (no venue).
   * The source anchor is itself gated by the *source* model's reliability (normalised entropy). When the
     source is useless, the anchor switches off and adaptation runs free.
   * *Why relevant:* the inverse of our problem, and a useful idea. The *strength of the pull back to
     frozen* should depend on how bad frozen is. Under cmd_latency, frozen is mildly bad, so the anchor
     should be weaker. Under steer_bias, frozen is the safe option, so the anchor should be strong.
5. **Choi S., Yang S., Choi S., Yun (2022)**, "Improving Test-Time Adaptation via Shift-agnostic Weight
   Regularization and Nearest Source Prototypes", ECCV 2022, arXiv 2207.11707.
   * Parameters sensitive to the distribution shift get large updates, and insensitive ones barely move,
     so a high learning rate becomes safe.
   * *Why relevant:* per-neuron learning-rate masks for ThreshAdapt (calibrated on screening shifts) are
     the parameter-selective form of a gate.
6. **Stroobants, De Wagter, de Croon (2023)**, "Neuromorphic Control using Input-Weighted Threshold
   Adaptation" (IWTA), ICONS 2023, doi:10.1145/3589737.3605963, arXiv 2304.08778.
   * A *trained* per-synapse weight drives the post-synaptic threshold. This gives a spiking network the
     integral pathway of a PID controller. It flies a Crazyflie under disturbances on a microcontroller.
   * *Why relevant:* the key new idea for Q2.
     * ThreshAdapt drifts thresholds toward *clean firing statistics*. That is exactly wrong under a
       constant bias, where the correct response is persistent asymmetric firing (D30 diagnosis).
     * IWTA uses threshold drift as an **integrator of the task-relevant input**. That is the
       textbook way to *reject* a constant bias.
     * A threshold integrator that is signed by the task and fed from the efference-copy asymmetry (the
       D30 signal) is a candidate rule that is protective *and* adaptive under one-sided pulls (D34
       below).
7. **Geng & Li P. (TMLR; arXiv 2308.10373, v4 2025)**, "HoSNN: Adversarially-Robust Homeostatic Spiking
   Neural Networks with Adaptive Firing Thresholds". Venue from the arXiv comment ("Accepted by TMLR").
   The year of the TMLR version was not confirmed.
   * A threshold-adapting LIF neuron whose threshold dynamics are designed for bounded-input
     bounded-output stability and *trained in*, giving robustness to much stronger perturbations than
     trained on.
   * *Why relevant:* the train-time alternative. Homeostatic thresholds present during training, so that
     the policy expects them, cannot desensitise a correction channel the way bolted-on ThreshAdapt
     did.
8. **Yu Y., Jin Y., Hao K., et al. (2025)**, "IP²-RSNN: Bi-level Intrinsic Plasticity Enables
   Learning-to-learn in Recurrent SNNs", arXiv 2501.14539 (no venue).
   * A slow meta-level picks *which* intrinsic properties may adapt. A fast level adapts them within a
     task.
   * *Why relevant:* a principled form of "choose which neurons may drift" (cf. ASR, Choi 2022), here
     meta-learned for spiking nets.
9. **Lee T., Chottananurak, Kim J., Shin, Gong, Lee S.-J. (2025)**, "Test-Time Adaptation with Binary
   Feedback" (BiTTA), ICML 2025, arXiv 2505.18514.
   * A few binary correct/incorrect signals steer adaptation on uncertain samples, combined with
     self-training on confident ones.
   * *Why relevant:* collision / no-collision is a binary consequence signal we have for free. BiTTA is
     the ML precedent for using it to sign the adaptation, not only to reset it.
10. **Iftee et al. (2025)**, "SloMo-Fast: Slow-Momentum and Fast-Adaptive Teachers for Source-Free
    Continual TTA", arXiv 2511.18468 (no venue).
    * Two teachers, slow (keeps long-term knowledge) and fast (adapts quickly to a new domain).
    * *Why relevant:* two-time-scale state. Same pattern as Hare & Tortoise (Q1-9), with a fast Δθ and
      a slow consolidated Δθ.

### What this implies

1. **No paper solves "protective and adaptive" for a closed-loop homeostatic rule.**
   * The ML side, in the order of R6 → R7, has moved from "gate it off" (EATA, SAR) to:
     * "pull back with a strength that depends on how good the source is" (ROID, RMemSafe);
     * "reset only where needed" (ASR);
     * "sign it with feedback" (BiTTA).
   * Our D30 gate is in the first generation: it only switches off.
2. **The most promising concrete rule is not a better gate but a different drive**: IWTA-style integral
   action. ThreshAdapt pulls rates toward clean statistics. It helps when the shift corrupts *inputs*
   (traps, latency) and hurts when the shift demands a *persistent output change* (steer_bias,
   actuator_asym, weak leg). An integrator driven by the controller's own sustained output asymmetry
   pushes in the compensating direction exactly where ThreshAdapt pushes the wrong way.
   * Prediction to pre-register: gain under steer_bias / actuator_asym, ≈ 0 under no shift.
   * Caveat: an integrator can wind up. It needs a leak (ROID-style anchor) and a clamp, which we
     already have.
3. **Cheaper refinements of D30**, in order of cost:
   * a per-neuron closure (ASR / Choi), only on neurons whose Δθ loads on the steering channel;
   * an anchor strength scaled by a frozen-reliability proxy (RMemSafe);
   * a fast + slow Δθ pair (Hare & Tortoise / SloMo-Fast), with the slow part carried across episodes.
     E5 found the threshold trace relaxes within 1–2 episodes, so a slow component is what is missing
     for transfer.
4. All of these are post-hoc relative to E5/E6. Each needs fresh screening units and a held-out test
   (same protocol as S4′/S4b).

---

## Q3 — Device-aware / hardware-in-the-loop training for memristive deployment of control policies

### Papers (new)

1. **Rasch, Mackin, Le Gallo, Chen A., Fasoli, Odermatt, Li N., Nandakumar, … (2023)**,
   "Hardware-aware training for large-scale and diverse deep learning inference workloads using
   in-memory computing-based accelerators", *Nat Commun* 14 (Aug 2023), doi:10.1038/s41467-023-40770-4,
   arXiv 2302.08469.
   * Retraining with a realistic crossbar model (noise and non-idealities injected in the forward pass)
     brings CNNs, RNNs and transformers to float-equivalent accuracy on analog in-memory hardware.
   * *Why relevant:* the reference method behind L9b's device-aware fine-tuning (programming in the
     forward pass + straight-through gradients). Cite it as the established technique, with our
     contribution being its use for a closed-loop spiking walker.
2. **Le Gallo, Lammie, Büchel, Carta, Fagbohungbe, Mackin, Tsai, Narayanan, Sebastian, El Maghraoui, …
   (2023)**, "Using the IBM Analog In-Memory Hardware Acceleration Kit for Neural Network Training and
   Inference", *APL Machine Learning* 1(4):041102, doi:10.1063/5.0168089, arXiv 2307.09357.
   * Tutorial on AIHWKit: device presets, noise and drift models, hardware-aware training, and in-memory
     training algorithms.
   * *Why relevant:* the open tool to cross-check our hand-written D-A device model (PCM drift and
     read-noise presets), at least for the frozen-weight case.
3. **Li C., Ferro, Lammie, Le Gallo, Boybat, Rajendran (2026)**, "Efficient transformer adaptation for
   analog in-memory computing via low-rank adapters" (AHWA-LoRA), *Neuromorph. Comput. Eng.*
   6(1):014011, doi:10.1088/2634-4386/ae405e, arXiv 2411.17367.
   * The analog weights stay **fixed** after programming. Adaptation to the hardware and to new tasks
     goes into small **digital** low-rank adapters, with about 4 % per-layer overhead. RL fine-tuning is
     included.
   * *Why relevant:* the architecture our results point to.
     * The D-A grid shows writing e-prop updates into 16-level devices keeps ≈ 24 %.
     * L9b shows device-aware *training* of fixed weights works.
     * ThreshAdapt lives in digital registers anyway.
     * "Frozen device-programmed weights + digital plastic state" is the SOTA-consistent hardware story
       (D35).
4. **Kresse & Lampert (2025)**, "Learning Quantized Continuous Controllers for Integer Hardware", arXiv
   2511.07046 (rev. 2026; no venue). *(also Q5)*
   * Quantisation-aware training of MuJoCo continuous-control policies. Many tasks keep FP32 quality at
     **2–3 bits** per weight and activation if input precision is chosen carefully. The policies are
     synthesised automatically to an Artix-7, giving µs latency and µJ per action. The quantised
     policies are *more* robust to input noise.
   * *Why relevant:* the direct precedent for D29 (int8 → int6 equivalent; int4 loses 10 pts without
     QAT). It says int4 with QAT is likely enough, which would fit a Zynq-7010 and makes the "≥ 64
     levels" walker constraint (D31) a property of post-training quantisation, not a hard limit.
5. **Wang X., Borras, Klein B., Fröning (2025)**, "Variance-Aware Noisy Training: Hardening DNNs against
   Unstable Analog Computations", arXiv 2503.16183 (no venue).
   * Noisy training with a fixed noise level fails when the deployment noise drifts. Training on a
     *schedule* of noise levels that spans the expected deployment range fixes most of this.
   * *Why relevant:* L9b's noisy-L32 case (falls 51 → 14 %, still not float-equivalent). A noise
     schedule over programming-error σ, rather than a single σ, is the obvious next arm.
6. **Feng Y., Zhou W., Lyu, Zhang Y., Liu Z., Wong, Kang (2025)**, "Extending Straight-Through
   Estimation for Robust Neural Networks on Analog CIM Hardware", arXiv 2508.11940 (4-page conference
   paper; venue not named).
   * Separates the forward noise simulation (can be non-differentiable and realistic) from the backward
     gradient (STE). More accurate and cheaper than differentiable noise models.
   * *Why relevant:* the justification for L9b's design choice (realistic programming in the forward
     pass, STE backward). Cite it for the method.
7. **Yan Z., Hu X. S., Shi Y. (2023)**, "U-SWIM: Universal Selective Write-Verify for Computing-in-Memory
   Neural Accelerators", arXiv 2401.05357 (arXiv only; the earlier SWIM is DAC 2022).
   * Only a small, sensitivity-ranked fraction of weights needs write-verify, which cuts programming time
     greatly at equal accuracy.
   * *Why relevant:* D-A uses full write-verify for initial programming. Selective write-verify is the
     cheap realistic variant, and sensitivity can be taken from the same STE gradients L9b already
     computes.
8. **Qin Y., Zheng J., Yan Z., Wen W., Hu X. S., Shi Y. (2026)**, "When Small Variations Become Big
   Failures: Reliability Challenges in Compute-in-Memory Neural Accelerators", VLSI-TSA 2026 (talk),
   arXiv 2603.03491.
   * Average-case accuracy hides rare catastrophic failures under device variation. Worst-case-aware
     training and selective write-verify are needed for safety-critical use.
   * *Why relevant:* our walker metric is falls, a tail event. Report the fall rate per device draw
     (the worst decile), not only the mean.
9. **Lammie, Büchel, Vasilopoulos, Le Gallo, Sebastian (2025)**, "The inherent adversarial robustness of
   analog in-memory computing", *Nat Commun* 16, doi:10.1038/s41467-025-56595-2, arXiv 2411.07023.
   * Measured on a PCM chip: the stochastic analog substrate makes inference more robust to adversarial
     perturbations.
   * *Why relevant:* the measured counterpart of Kresse & Lampert's noise-robustness finding. Device
     noise is not only a cost, so discuss it in the D-A chapter.
10. **Tyagi & Sahay (2024)**, "Efficient Reinforcement Learning On Passive RRAM Crossbar Array", arXiv
    2407.08242 (no venue).
    * Monte-Carlo (episode-end) RL updates on a passive crossbar to respect RRAM endurance. Robust to
      spatial and temporal variation in a cart-pole study.
    * *Why relevant:* the same "write less often" principle as Demirag 2021 / D26 accumulate-then-write.
      Episode-level writes match our cross-episode carry.
11. **Rudge, Izzo, Fieback, Gebregiorgis, Hamdioui, Dold (2025)**, "Guidance and Control Neural Network
    Acceleration using Memristors", SPAICE 2024 (4 pp.), arXiv 2509.02369.
    * A memristor-accelerated (PCM and RRAM, simulated) imitation-learned G&C policy. Noise and drift
      degrade it, and re-training after degradation restores nominal performance.
    * *Why relevant:* a control-policy (not classifier) memristor study with drift, the closest
      application-side peer to D-A. Its "re-train after drift" is the periodic recalibration our
      discussion should mention.

**Re-read (already cited): Portner et al. 2025**, *Nat Mach Intell* 7(12):1939–1953 (Crossref; the
repo had only the DOI). Actor-critic TD learning on analogue valence-change memristors for T-maze and
water-maze navigation. The authors argue TD learning outperforms reward-modulated STDP for navigation.
This is consistent with our R-STDP null.

### What this implies

1. **The field has converged on "train with the device in the forward pass, then keep the analog weights
   fixed".** On-chip weight updates are reserved for rare, coarse writes. Our results line up with it:
   * D-A on-device e-prop at L16 keeps ≈ 24 % of its gain.
   * L9b device-aware fine-tuning makes L16 usable for the walker.
   * The thesis should present that alignment as the main D-A conclusion, not as a failure of
     on-device learning.
2. **For PPO with device noise in the loop, no published control-policy paper does it on a legged
   robot.** The closest are QAT for MuJoCo (Kresse & Lampert), G&C nets (Rudge) and memristor
   actor-critic on toy navigation (Portner).
   * L9b's pre-registered PPO fine-tune was done on the float walker. A device-in-the-loop PPO
     (noise schedule per Wang X. 2025, STE per Feng 2025) would be novel, but is a stretch item.
3. **Two cheap upgrades to the D-A device model:**
   * a noise schedule (variance-aware), not a single σ;
   * selective write-verify (U-SWIM).
   * Report tail metrics (Qin 2026).

---

## Q4 — Spiking quadruped locomotion 2025–2026; full navigation + locomotion neuromorphic stacks

### Papers (new)

1. **Zanatta, Barchi, Manoni, Tolu, Bartolini, Acquaviva (2024)**, "Exploring spiking neural networks
   for deep reinforcement learning in robotic tasks", *Sci Rep* 14, doi:10.1038/s41598-024-77779-8
   (abstract via Europe PMC).
   * A PPO + SNN framework in Isaac Gym (skrl) that trains fast enough to sweep architectures. The best
     SNN topologies are shallower than the best ANNs.
   * *Why relevant:* direct PPO of spiking actors in Isaac Gym is possible with heavy architecture
     search. It is context for our L-track finding that direct PPO crouched and distillation was needed.
2. **Han Z. & Sengupta (arXiv 2312.15805, v4 2025)**, "Astrocyte Regulated Neuromorphic Central Pattern
   Generator Control of Legged Robotic Locomotion" (no venue on arXiv).
   * An R-STDP-trained spiking CPG with astrocyte-mediated inhibition. A trot emerges on flat ground in
     simulation, with a claimed 23.3× computational saving vs an RL controller.
   * *Why relevant:* the earlier paper by the group behind 2605.09595 (already cited). Same caveat:
     savings are op-count estimates, flat ground only.
3. **Eames, Kannan, Sangouard, Plank, Hajizada, Palinauskas, Amaya L., Neumeier, Sharma, Toth, … (2026)**,
   "The more the merrier: running multiple neuromorphic components on-chip for robotic control",
   *Neuromorph. Comput. Eng.* 6(2):024001, doi:10.1088/2634-4386/ae4a47, arXiv 2602.13747.
   * Several networks (vision, control) run concurrently on Loihi 2, coordinated by an on-chip spiking
     state machine. This runs in the mW regime, with plug insertion in simulation and core parts on a
     real arm.
   * *Why relevant:* the closest 2026 "full-stack on chip" paper. It is an orchestration pattern for
     putting navigator and walker on one device (our L-C on the FPGA).
4. **Amaya et al. (2024)**, "Neuromorphic force-control in an industrial task: validating energy and
   latency benefits", IROS 2024 pp. 717–724, doi:10.1109/IROS58592.2024.10802430, arXiv 2403.08928.
   *Note:* arXiv lists the first author as "Camilo Amaya", Crossref as "Lana Amaya". Cite as "Amaya et
   al." and check the proceedings before final citation.
   * An RL-trained SNN on Loihi interfaced with a real KUKA arm for insertion. Latency is competitive and
     energy is about an order of magnitude below a low-power edge device.
   * *Why relevant:* a methodology template for our HIL energy claim, comparing measured chip energy
     against a named edge baseline in a closed loop.
5. **Sanyal, Joshi, Kosta, Roy (2025)**, "Real-Time Neuromorphic Navigation: Guiding Physical Robots with
   Event-Based Sensing and Task-Specific Reconfigurable Autonomy Stack", arXiv 2503.09636 (no venue).
   * A modular neuromorphic perception–planning–control stack on a Turtlebot and a Bebop2.
   * *Why relevant:* a full navigation-stack framing (not locomotion) to position our two-layer
     navigator + walker against.
6. **Peri, Perincherry, Pandit, Lee S. (2025)**, "Non-conflicting Energy Minimization in Reinforcement
   Learning based Robot Control", CoRL 2025 (oral, per arXiv), arXiv 2509.01765.
   * Projects the energy gradient so it never conflicts with the task gradient, cutting actuator energy
     by 64 % on DM-Control / HumanoidBench at equal task performance, with sim-to-real on a Go2.
   * *Why relevant:* the hyper-parameter-free alternative to our hand-tuned CoT penalty. It is the
     principled way to get L9b's PPO CoT gain (−9 %) without trading falls, and it reminds us that
     actuator energy dwarfs compute energy on a Go2.
7. **Liu Y., Viswanadha, Li Zhongyu, Lojo, Pister (2025)**, "Control of Microrobots with Reinforcement
   Learning under On-Device Compute Constraints", arXiv 2512.24740 (no venue).
   * A DR-trained [128, 64] MLP gait policy, quantised to int8, on a 5 MHz Cortex-M0. Power budget →
     update rate → gait choice.
   * *Why relevant:* explicit coupling of compute budget to control rate. That is the right way to state
     H2/HL energy gains: what control rate the saved energy buys.
8. **Yu M., Xiang S., Xie C., et al. (2025)**, "Hardware-Software Collaborative Computing of Photonic
   Spiking Reinforcement Learning for Robotic Continuous Control", arXiv 2512.00427 (no venue).
   * TD3 + SNN with a silicon-photonic layer for continuous control.
   * *Why relevant:* marginal. It shows the spiking-RL-on-exotic-substrate genre, all estimated energies.
   Listed for completeness.

Cross-listed: LocoFormer (Q1-5), Kresse & Lampert (Q3-4).

### What this implies

1. **Still no spiking locomotion policy demonstrated on a real quadruped with measured energy** (R1, R6
   conclusions stand). Steffen 2026 (already cited) gives an A1 energy figure, but its main platform is
   the H1 humanoid. Our L9 walker remains a sim result, and the thesis can say this is the field's
   state, not a gap specific to us.
2. **The only real-robot neuromorphic energy numbers are on Loihi with arms** (Amaya 2024; Eames 2026),
   measured against an edge device. Our FPGA + INA228 plan is the comparable method for H3.
3. **Energy accounting:** report compute energy next to actuator energy (Peri 2025: actuator savings are
   tens of percent), and translate compute savings into control rate or battery (Liu 2025). The
   26 nJ/step walker is negligible against Go2 actuator power. The thesis must say so explicitly, so the
   HL claim is about compute budgets on small or embedded platforms, not Go2 battery life.

---

## Q5 — FPGA on-chip learning engines / SNN accelerators 2025–2026; power; HIL

### Papers (new)

1. **Jin J., Ma Y., Zhang Z., Qiu Q. (2026)**, "An FPGA-Based Spiking Neural Network for Spatiotemporal
   Pattern Learning and Classification", arXiv 2610.17463 (6 pp., no venue).
   * Multilayer SNN with **inference and forward-only training on the same FPGA**, mixed precision.
   * They identify and resolve hazards when learning and inference share memory: port conflicts and
     read-after-write on potential accumulation. Energy per sample is about an order of magnitude below
     CPU/GPU.
   * *Why relevant:* the exact hazard class our plasticity engine will hit (ThreshAdapt / e-prop writing
     state the forward pass is reading). Design rule: apply plasticity updates at the decision boundary
     from a double-buffered copy (D36).
2. **Sekertzis & Dimitrakopoulos (2026)**, "Trading BRAM for LUTs: Hybrid Bit-Level Weight Storage for
   FPGA-Based Spiking Neural Networks", DATE 2027 (accepted, per arXiv), arXiv 2611.32288.
   * Some weight bits live in LUTs, the rest in BRAM, cutting BRAM use by over 26 % without changing
     weights. Power figures are from post-implementation simulation.
   * *Why relevant:* D29 says the shadow-register e-prop variant needs 102 % of a 7020's BRAM. Moving
     a few bits to LUTs is a direct way to fit it.
3. **Sekertzis & Dimitrakopoulos (2026)**, "VQ4SNN: Vector Quantization for Memory-Efficient FPGA
   Spiking Neural Networks", arXiv 2606.20675 (no venue).
   * Weight sharing through a vector-quantised codebook in a spatial-dataflow SNN accelerator.
   * *Why relevant:* a second memory-reduction route if int6/int8 does not fit. Also, a Greek
     (Democritus University of Thrace) FPGA-SNN group, so a possible local contact alongside the
     Patras Antonakopoulos group.
4. **Pedersen J. E., Abreu, Jobst, Lenz, Fra, Bauer, Muir, Zhou P., Vogginger, Heckel, … (2024)**,
   "Neuromorphic intermediate representation: A unified instruction set for interoperable
   brain-inspired computing", *Nat Commun* 15:8122, doi:10.1038/s41467-024-52259-9, arXiv 2311.14641.
   * A platform-independent graph of neuron/synapse primitives (LIF, CuBa-LIF, affine, …) exported by
     snnTorch/Norse/etc. and consumed by Loihi 2, SpiNNaker 2, Speck, Xylo and others.
   * *Why relevant:* the standard format for R6/D28's "single golden artefact". Exporting SNN v2 to NIR
     makes the FPGA core comparable to other back-ends.
5. **Rontionov, Ayala Le Brun, Beladel, Thomas, Frenkel, Pedersen (2026)**, "NIR2FPGA: Compiling Dataflow
   Accelerators from the Neuromorphic Intermediate Representation", arXiv 2612.04296 (posted
   2026-12-02, no venue).
   * Lowers a NIR graph to a streaming dataflow FPGA accelerator **on a PYNQ-Z2**, with primitive-level
     verification of discretisation and quantisation effects.
   * *Why relevant:* the most directly reusable 2026 artefact for Track D. It is a baseline FPGA build of
     SNN v2 (inference) on our exact candidate board, against which the hand-written HLS core and its
     plasticity engine can be checked. Caveat: one day old, so check whether ALIF adaptation and
     recurrence are supported before relying on it.
6. **Al Hafiz, Ravichandran, Lansner, Herman, Podobas (2025)**, "Embedded FPGA Acceleration of
   Brain-Like Neural Networks: Online Learning to Scalable Inference", arXiv 2506.18530 (no venue).
   * BCPNN with on-line learning and inference kernels in Vitis HLS on a **Zynq UltraScale+**, mixed
     precision. Reports up to 17.5× latency and 94 % energy savings vs the on-board ARM.
   * *Why relevant:* a 2025 HLS on-line-learning engine on our candidate board family. "vs the ARM on
     the same SoC" is a cheap, honest baseline we can also report.
7. **Xia H., Zhao X., Wang X., Goodenough, Abhayaratne, Panagiotou, Song C., Deng T. (2026)**, "ITP-STDP:
   A Hardware-Efficient Intrinsic-Timing Power-of-Two Synaptic Learning Engine for On-Chip SNNs", arXiv
   2606.06159 (submitted to IEEE).
   * STDP with power-of-two (shift-only) updates and a mean-field synaptic-drift analysis, on ASIC and
     FPGA.
   * *Why relevant:* shift-only update arithmetic matches our η = 2⁻¹⁰ ThreshAdapt step. Their drift
     analysis is a template for showing the fixed-point plasticity state does not drift with no shift.
8. **Gautam, Date, Kulkarni, Patton, Potok (2025)**, "NeuroCoreX: An Open-Source FPGA-Based Spiking
   Neural Network Emulator with On-Chip Learning", arXiv 2506.14138 (no venue).
   * Open-source VHDL LIF + STDP emulator with all-to-all connectivity and UART configuration.
   * *Why relevant:* an open reference design for an on-chip learning loop, smaller in scope than our
     plan.
9. **Pachideh, Nitzsche, Neher, Krausse, Weigelt, Knobloch, Pazmino Betancourt, Becker (2026)**, "YANA:
   Bridging the Neuromorphic Simulation-to-Hardware Gap", Brain Informatics 2025 (accepted, per arXiv),
   arXiv 2604.03432.
   * An event-driven FPGA SNN pipeline whose run time scales near-linearly with spatial and temporal
     sparsity, with LUT-based leak.
   * *Why relevant:* evidence for the "sparse event-driven computation" claim on FPGA. Their sparsity
     scaling plot is the measurement we should replicate for SNN v2's 881 nJ figure.

Cross-listed: Kresse & Lampert (Q3-4), with QAT policies synthesised to an Artix-7 at µs/µJ per action.

### What this implies

1. **Measured board power is still rare.** Of the 2025–2026 FPGA papers above, the power numbers are
   post-implementation estimates (Sekertzis), energy per sample vs CPU/GPU (Jin), or savings vs the
   on-chip ARM (Al Hafiz). FireFly-P's 0.713 W (already cited) is also not clearly a measurement. An
   INA228 rail measurement in a HIL loop remains a genuine differentiator (R1 §5, R6).
2. **Toolflow:** NIR export + NIR2FPGA on a PYNQ-Z2 gives an independent inference baseline and a
   verification oracle within days, if it supports our neuron model. The custom HLS core is then
   justified by the plasticity engine and the int8 + 24-bit numerics (D29), which no compiler provides.
3. **Plasticity-engine hazards (Jin 2026)** argue for updating thresholds and eligibility once per
   decision (once per T-tick window) from a shadow copy, not inside the time-step loop. That matches how
   `thresh_adapt.py` already updates (per decision).

---

## Q6 — Test-time adaptation baselines we could compare against

### Papers (new)

1. **Wang D., Shelhamer, Liu S., Olshausen, Darrell (2021)**, "Tent: Fully Test-time Adaptation by
   Entropy Minimization", ICLR 2021 (spotlight), arXiv 2006.10726.
   * Updates only normalisation scale/shift parameters to minimise prediction entropy on test batches.
   * *Why relevant:* the canonical TTA baseline. The SNN analogue is the readout-entropy-minimising
     threshold/bias update (Threshold Modulation 2505.05375, already cited, is its SNN form). A
     "Tent-on-thresholds" arm is the obvious ML baseline for ThreshAdapt.
2. **Hansen, Jangir, Sun Y., Alenyà, Abbeel, Efros, Pinto, Wang X. (2021)**, "Self-Supervised Policy
   Adaptation during Deployment" (PAD), ICLR 2021, arXiv 2007.04309.
   * A policy keeps training a self-supervised auxiliary head (inverse dynamics) during deployment,
     without reward, and the shared encoder adapts.
   * *Why relevant:* the classic RL TTA baseline. An inverse-dynamics loss on LiDAR events + commands is
     available to our navigator, but needs backprop through the encoder, so it is a software-only
     comparator.
3. **Wang Q., Fink, Van Gool, Dai (2022)**, "Continual Test-Time Domain Adaptation" (CoTTA), CVPR 2022,
   arXiv 2203.13591.
   * Weight-averaged teacher plus **stochastic restoration** of a small random fraction of weights to
     their source values at every step.
   * *Why relevant:* stochastic restore is the cheapest hardware-friendly anti-drift device (an LFSR
     picks the neurons whose Δθ is zeroed each decision). A control for the D30 gate.
4. **Niu S., Miao, Chen G., Wu P., Zhao P. (2024)**, "Test-Time Model Adaptation with Only Forward
   Passes" (FOA), ICML 2024, arXiv 2404.01650.
   * Explicitly for **quantised, hard-coded models (e.g. on FPGAs)**. No backprop and no weight change.
   * CMA-ES learns a small input prompt, with fitness = test-vs-source activation-statistics discrepancy
     + prediction entropy. An activation-shifting step re-centres features on source statistics.
   * The 8-bit model beats gradient-based Tent on the 32-bit model.
   * *Why relevant:* the closest ML analogue of what our hardware can do.
     * Its activation shifting is ThreshAdapt's "pull toward clean statistics".
     * Its CMA-ES on an input offset (e.g. a 41-dim bias on the direct inputs) is a derivative-free,
       FPGA-compatible baseline: the ES (D37) arm the brief asks for.
5. **Song X., Yang Y., Choromanski, Caluwaerts, Gao W., Finn, Tan J. (2020)**, "Rapidly Adaptable Legged
   Robots via Evolutionary Meta-Learning", IROS 2020, arXiv 2003.01239.
   * ES-based meta-training plus a noise-tolerant batch hill-climbing adaptation operator. A real
     quadruped adapts to dynamics changes within a few episodes.
   * *Why relevant:* the legged-robot precedent for an ES/hill-climbing *test-time* operator. Its
     few-episode budget matches our 30-episode E1 protocol.
6. **Li Yishu, Geng, Mao, Li A., Held (2026)**, "Scouting the Dynamics Gap: Test-Time Policy Adaptation
   via Action-Outcome Feedback" (SCOUT), CoRL 2026 (accepted, per arXiv), arXiv 2609.36107.
   * Meta-learned shared belief latent that is updated at test time by forward-model prediction error
     (action-outcome mismatch), then conditions the policy (manipulation).
   * *Why relevant:* adaptation driven by **prediction error on own actions**, i.e. a learned version of
     our efference/reafference signals (D30, L9b). It suggests using prediction error as the plasticity
     *drive*, not only as a gate.
7. **Pan J., Xing, Reiter, Zhai, Aljalbout, Scaramuzza (2026)**, "Learning on the Fly: Rapid Policy
   Adaptation via Differentiable Simulation", *IEEE RA-L* 2026 (per arXiv journal-ref), arXiv 2508.21065.
   * On-line residual-dynamics learning plus policy updates through a differentiable simulator. A real
     quadrotor adapts to payload/wind within 5 s and beats L1-MPC and DATT.
   * *Why relevant:* the "model-based software ceiling" for on-line adaptation, an upper reference that a
     local on-chip rule should be compared with in the discussion (not run).
8. **García Fernández, Ahmad, van Gerven (2025)**, "Noise-based reward-modulated learning" (NRL), arXiv
   2503.23972 (rev. 2026; no venue).
   * Node-perturbation-style local rule. Stochastic activity estimates the gradient, RPE as the third
     factor, eligibility traces for delay. Close to backprop on simple RL tasks, and far better than
     reward-modulated Hebbian learning in multi-layer nets.
   * *Why relevant:* the principled version of R6's G-corr (drift × cost covariance) and a stronger
     local rule than R-STDP for the "is it the rule or the headroom?" question (Q1). Device noise could
     be the perturbation.

### What this implies

Recommended comparator set for the plasticity chapter (discussion-level unless an arm is pre-registered):

| class | baseline | hardware-feasible? | status |
|---|---|---|---|
| none | Frozen, DR-frozen, offline ceiling | — | done (P4) |
| reset | RDumb periodic, per-episode reset | yes | done (P3 per-episode reset) |
| statistics-only | Tent-on-thresholds / Threshold Modulation | partly (needs entropy grad) | not run |
| anti-drift | CoTTA stochastic restore | yes (LFSR) | not run, cheap |
| derivative-free | FOA-style CMA-ES on an input offset | yes | not run, D37 |
| memory | recurrent / in-context policy (LocoFormer-type) | n/a | discuss only |
| model-based ceiling | Learning on the Fly, TEMPO | no | discuss only |

---

## Proposed decision entries (draft text for the lead; `sota_decisions.md` NOT edited)

### Amendment to D25 (headroom framing), proposed 2026-12-03
* **Context.** D25 explained the e-prop / R-STDP nulls on SNN v2 by headroom. P4 (D32) has since
  measured the offline headroom: +50.4 (E1), +23.5 (steer_bias), +13.6 (lidar_yaw), +7.2 (cmd_latency)
  pts vs Frozen, all Holm p < 1e-4. TEMPO (NeurIPS 2026, App. B.2) improves a DR-trained Go2 policy.
* **Change.** Replace "no headroom" with: "large offline headroom, ≈ 0 headroom *reachable by local
  reward-free / sparse-reward rules* on a fault-trained recurrent net". The pre-registered headroom
  regression (D25 (b)) stays, but is reinterpreted. A flat slope is now the expected result and supports
  the reachability reading.
* **Add.** Two cheap diagnostics, both exploratory:
  * the plasticity-loss probe already listed in D25 (silent fraction, mean surrogate derivative, SNN v2
    vs P1 nets);
  * one e-prop run on the *offline-ceiling* data stream with the ceiling's labels as the learning
    signal. This asks whether the rule can follow a good signal at all. If yes, the bottleneck is the
    on-line signal, not the rule.
* **Why.** Keeps the thesis consistent with its own P4 numbers and with TEMPO / LocoFormer / Ni 2022.
* **Fallback.** If the diagnostics are inconclusive, state both explanations (signal vs rule) as open.

### D34 (NEW, PROPOSED). Task-signed integral threshold adaptation (IWTA-style) as the "protective + adaptive" arm
* **Context.** The D30 gate prevents ThreshAdapt harm by switching it off (closed 70 % under steer_bias)
  and keeps only 15–40 % of the latency gain (E6). ThreshAdapt's drive (toward clean firing statistics)
  is wrong in sign whenever a shift needs a persistent output change (steer_bias, actuator_asym, weak
  leg).
* **Options.**
  * (a) keep D30 as is (protective only);
  * (b) D30 + per-neuron closure on neurons loading on the steering channel (ASR / Choi 2022);
  * (c) anchor strength scaled by a frozen-reliability proxy (RMemSafe);
  * (d) fast + slow Δθ (Hare & Tortoise / SloMo-Fast);
  * (e) **integral drive.** Add a signed offset term to the steering-correction neurons:
    Δθ_j ← Δθ_j − η_I · k_j · s, where s is the D30 efference asymmetry EMA (already computed), k_j is
    the neuron's steering loading (from the D30 diagnosis, fixed on screening units), with a leak and
    clamp. This is IWTA's idea (Stroobants 2023), without trained per-synapse weights.
  * (f) train thresholds in (HoSNN / BDETT; requires retraining SNN v2).
* **Choice.** (e) as a pre-registered exploratory arm, with (b) as its cheaper control and D30 as the
  reference. (f) is future work.
* **Why.** It is the only option that can turn steer_bias / actuator_asym from "equivalent to Frozen"
  into a *gain*. The offline ceiling shows +23.5 pts exist under steer_bias. It costs one multiply per
  neuron per decision, using signals already on chip. Integral action is the textbook rejection of a
  constant bias.
* **Risks.** Integrator wind-up and oscillation, and harm on no-shift (s ≈ 0 there, so this is
  predicted ≈ 0). It was designed after E5/E6, so it needs fresh screening units, then held-out shifts
  (S4b set), and TOST non-harm on no-shift.
* **Fallback.** D30 (protective only), with (b) if it closes less often at equal safety.

### D35 (NEW, PROPOSED). D-A conclusion and deployment story: frozen device-programmed weights + digital plastic state
* **Context.** On-device e-prop writes at 16 levels keep ≈ 24 % (D-A tier 1). Device-aware training of
  fixed weights makes 16 levels usable for the walker (L9b). The literature has converged on
  hardware-aware training with fixed analog weights (Rasch 2023; AIHWKit) and on adaptation in small
  digital side-modules (AHWA-LoRA 2026).
* **Options.**
  * (a) present on-device e-prop as the D-A headline;
  * (b) present "device-aware training + frozen analog weights + digital ThreshAdapt / readout
    plasticity" as the deployment architecture, with on-device e-prop as the measured limit;
  * (c) add device-in-the-loop PPO.
* **Choice.** (b). For tier 2 (D26):
  * add a variance-aware noise schedule (Wang X. 2025) and selective write-verify (U-SWIM);
  * report the worst-decile fall rate per device draw (Qin 2026).
  * (c) is a stretch item only.
* **Why.** Matches our numbers and the 2023–2026 consensus. It keeps writes rare (endurance, energy;
  Renaudineau 2026 in R6), and plasticity stays in ≥ 24-bit digital registers (D29).
* **Fallback.** If accumulate-then-write (D26) recovers most of the L16 gain, present (a) and (b) side by
  side.

### D36 (NEW, PROPOSED). FPGA toolflow: NIR as the golden artefact, NIR2FPGA as an inference baseline, double-buffered plasticity state
* **Context.** D28/D29 call for a single exported artefact and a bit-exact HLS core. NIR (Nat Commun
  2024) is the cross-platform SNN format. NIR2FPGA (2026-12-02) compiles NIR to a PYNQ-Z2. Jin 2026
  documents read/write hazards when learning and inference share memory.
* **Options.** (a) own export format only; (b) NIR export + own HLS core; (c) (b) + a NIR2FPGA build as an
  independent inference baseline.
* **Choice.** (c) if NIR2FPGA supports ALIF + recurrence (check first), else (b). Plasticity state is
  updated once per decision from a shadow copy.
* **Why.** Comparability, an independent verification oracle, and avoiding a known hazard class. It also
  makes the H3 comparison "custom core with plasticity vs compiled inference-only core on the same board"
  possible.
* **Fallback.** (a), as already planned in F1.

### D37 (NEW, PROPOSED, low priority). Add a forward-only ES baseline (FOA-style) to the plasticity comparison
* **Context.** The brief asks for TTA baselines. FOA (ICML 2024) is designed for quantised, hard-coded
  models and uses CMA-ES on an input prompt, plus activation re-centring (≈ ThreshAdapt).
* **Choice.** One exploratory arm: CMA-ES (population 8–16, one candidate per episode) on a 41-dim input
  offset of the direct inputs. Fitness = −(clean-statistics discrepancy) − readout entropy (reward-free
  like FOA), or episode success (reward-based). Evaluate on the P4 shifts against Frozen, DR-frozen,
  ceiling, ThreshAdapt, D30.
* **Why.** It is the derivative-free, hardware-feasible comparator. It tells whether a *non-local* but
  on-chip-feasible search can reach the headroom local rules miss (Amendment to D25).
* **Fallback.** Discussion-only comparison table (Q6).

### Note on D31 (walker), no decision change
* The literature still has no real-robot spiking quadruped with measured energy.
* State compute energy next to actuator energy, and frame HL as a compute-budget claim (Peri 2025, Liu
  2025).
* Peri 2025's gradient projection is the principled replacement for the hand-tuned CoT penalty if the
  PPO fine-tune is revisited.

---

## Excluded or not added (with reason)

* **ESRL** (Hao et al., arXiv 2610.24137, "Continual Test-Time Learning with Evolution Strategies"). It
  is verified, but targets LLMs. The population-anchor idea is noted, but it is not added as a robotics
  baseline.
* **Mandi, Abbeel, James**, arXiv 2206.03271 (fine-tuning vs meta-RL). Verified, but no venue on the
  record and vision benchmarks only. Not added.
* **METTA** (2610.31656), **TRUER** (2611.13714), **Lyapunov self-alignment** (2604.26516). Verified
  titles, but these are offline/meta-RL settings far from ours. Not added.
* **Miki & Takigasaki, Sci Rep 2026** (SNN-RL on a simulated SMA starfish robot). It appeared only in a
  search summary, and the authors/DOI were not confirmed from a primary record. Not added.
* **"Spiking CPG smooth transitions", Biomimetics 2025** (doi 10.3390/biomimetics10060381). Seen in
  search only, authors not checked. Not added.
* **SpikeFlowVLA** (2612.00997), **FLASCHE** (2612.02491), **TriSpark** (2612.01314). Verified, but not
  relevant enough to control or plasticity. Not added.
* The PMC page for Zanatta 2024 returned a bot-check. Its record was taken from Crossref + Europe PMC
  instead. The nature.com page for Portner 2025 redirected to a login, so Crossref was used.

## Files touched

* `archive/R7_literature_2026-12-03/README.md` (this file, new).
* `docs/references/snn_learning.md`: appended "R7 sweep (2026-12-03)" (Q1, Q2, Q6).
* `docs/references/memristors_hardware.md`: appended R7 (Q3).
* `docs/references/locomotion.md`: appended R7 (Q4 locomotion items).
* `docs/references/neuromorphic_robotics.md`: appended R7 (Q4 full-stack / robot TTA items).
* `docs/references/fpga_acceleration.md`: appended R7 (Q5).
* `sota_decisions.md` was **not** edited. The D25 amendment and D34–D37 above are drafts.
