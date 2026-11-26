# R3 — Why the spiking student lags, and our proposal: the EfCo-LiDAR spiking navigator

**Date:** 2026-11-25 · **Part of:** T2 (student v2) · **Status:** literature done, plan adopted
(D23). **S1 done (54% → ≈ 73% at all T); S2 carry failed closed loop** (`archive/T2_student_v2/carry/`)

![EfCo-LiDAR toy illustration](efco_lidar.gif)

*Toy illustration of the proposed input stage (`scripts/r3_efco_figure.py`). The robot drives
forward past static discs (grey) while one disc moves (red). Middle panel:*
* *raw range-change events fire on every obstacle the robot approaches;*
* *ego-motion-cancelled events fire almost only on the moving disc. Static-only scene: 18.6 →
  0.7 events/frame (−96%).*

*Right panel: 8 LGMD looming sectors.*

## 1. The problem

Same MPC-teacher data (10 DAgger rounds, 348k labelled steps, fault-aware, soft labels), same
150 paired faulted evaluation episodes (`archive/T2_student_v2/README.md`):

| student | success under faults | offline action accuracy |
|---|---|---|
| old SNN (A* teacher) | 40% | ≈ 0.60 |
| **new SNN (ALIF T = 20, rate + TTFS input, reset per decision)** | **54%** | 0.63 |
| new SNN + rate-coded ON/OFF motion channels | 51% | 0.60 |
| **new MLP (same data)** | **81%** | ≈ 0.76 |

* **Fewer timesteps make it worse** (`archive/M13_tsweep/README.md`). T = 10 loses **6.6 pts**
  and T = 5 loses **13.6 pts** closed-loop (P1 protocol), although offline accuracy drops by
  only ~1 / 6 pts.
* **Motion channels:** they help the MLP (+5 pts) but not the SNN.

## 2. Diagnosis

Two independent literature reviews reached the same diagnosis.

1. **Input quantisation noise (Bernoulli rate code).**
   * Each ray's nearness is rate-coded at p ≤ 0.2 spikes/tick (`MAX_RATE_P`). In T = 20 ticks
     a ray delivers **at most ~4 spikes per decision**.
   * For mid-range nearness (p ≈ 0.1, ~2 expected spikes), the binomial relative SD is
     √(np(1−p))/np ≈ √1.8 / 2 ≈ **0.67**, i.e. ~50–70% noise on the distance reading.
   * At **T = 5**, the expected count is **< 1 spike** per ray, so most rays carry no
     information in a given decision. This matches the collapse to 4% success.
   * The MLP sees the exact value. The single TTFS spike per ray is exact, but it is fragile to
     bias faults and spurious spikes (Bian et al. 2024: −20.7 pts at a 1% noisy-spike rate).
2. **Why the rate-coded motion channel cannot help.** A small change signal (Δnearness ≈ 0.01–0.05
   per 0.16 s), rate-coded at ≤ 0.2 spikes/tick, is buried under the Bernoulli noise of the
   absolute channels. The MLP reads the same signal noise-free and gains +5 pts.
3. **Coarse readout.**
   * Actions are read as spike counts of 16 neurons × T ticks per action. The logits are
     quantised integers, so the soft-label KL gets a poor gradient, and near-ties between
     actions (exactly the cases soft labels encode) are unresolvable.
   * Recent strong control SNNs read the membrane potential of non-spiking output neurons
     (ILC-SAN; Proxy Target; Van den Berghe 2025).
4. **Per-decision reset → correlated drift.**
   * CRPI (Xu et al. ICML 2026) shows that an ANN's per-step action errors are negatively
     autocorrelated (they self-correct; Hopper −0.256).
   * A reset SNN's errors are positively correlated ("Consistency" 0.10–0.48), so they compound
     into state-distribution shift.
   * This explains why offline accuracy hides the closed-loop loss, and why carrying state
     rescued T = 1–3 in our walker (L8).

## 3. Literature (organised)

[U] = detail not verified from a primary page. [2025]/[2026] = recent.

### 3.1 Knowledge distillation into SNNs

* **Yu et al., "Efficient Logit-based KD of Deep SNNs for Full-Range Timestep Deployment," ICML 2025** [2025]
  ([arXiv:2501.15925](https://arxiv.org/abs/2501.15925)).
  * Per-timestep KD plus self-distillation from the time-averaged ("voting") logits, so one
    network works at any T.
  * Claims SOTA on CIFAR / DVS / ImageNet (no numbers on the abstract page).
* **Sun et al., "SeAl-KD," IJCAI 2026** [2026]. Selective per-timestep alignment.
  * ResNet-19 T = 4 CIFAR-100: 83.04 vs 82.47 (logit-KD).
  * ImageNet ResNet-34: 72.11 vs 71.04 (tables partly garbled [U]).
* **Xu et al., "BKDSNN," ECCV 2024** ([arXiv:2407.09083](https://arxiv.org/abs/2407.09083)).
  * Blurred feature distillation from ANN penultimate features: ImageNet +4.51% (CNN).
  * Best combined with logit KD.
* **Liu et al., "A Closer Look at KD in SNN Training," AAAI 2026** [2026]
  ([arXiv:2511.06902](https://arxiv.org/abs/2511.06902)). Saliency-scaled activation
  distillation; noise-smoothed logit distillation (NLD) for sparse spike logits.
* **Lee et al., "MD-SNN," DATE 2026** [2026] ([arXiv:2512.04443](https://arxiv.org/abs/2512.04443)).
  * Membrane-potential KD from a full-precision SNN into a quantised SNN: 14.85× lower EDAP.
  * This is the int8 FPGA step. Related: S²NN ([arXiv:2509.24266](https://arxiv.org/abs/2509.24266)).
* **Self-distillation:**
  * TSSD (Zuo 2024, [arXiv:2406.07862](https://arxiv.org/abs/2406.07862)): longer T as an
    implicit teacher.
  * Ding et al., "SNNs are Inherently Self-Distillers," NeurIPS 2025 [2025]
    ([arXiv:2510.07924](https://arxiv.org/abs/2510.07924)).

### 3.2 ANN→SNN conversion for control

* **Xu et al., "Error Amplification Limits ANN-to-SNN Conversion in Continuous Control" (CRPI), ICML 2026** [2026]
  ([arXiv:2601.21778](https://arxiv.org/abs/2601.21778)).
  * Fix: start each decision's membrane at θ/2 + α·residual, clipped; α grid-searched.
  * Average performance ratio vs the ANN:

    | setting | before | after CRPI |
    |---|---|---|
    | IF, T = 8, DDPG (MuJoCo) | 78.0% | 87.8% |
    | multi-threshold, T = 2 | 68.7% | 86.7% |
    | DMC, IF, T = 32 | 40.8% | 74.2% |

  * Discrete actions are not tested.
* **Bu et al., QCFS, ICLR 2022** ([arXiv:2303.04347](https://arxiv.org/abs/2303.04347)).
  Quantisation-clip-floor-shift ANN activation gives near-lossless low-T conversion.
* **Rathi et al., hybrid conversion + STDB fine-tune, ICLR 2020**
  ([arXiv:2005.01807](https://arxiv.org/abs/2005.01807)). 10–25× fewer timesteps than pure
  conversion.

### 3.3 Training

* **TET** (Deng ICLR 2022, [arXiv:2202.11946](https://arxiv.org/abs/2202.11946)). Loss at every
  timestep; better low-T robustness.
* **PLIF** (Fang ICCV 2021, [arXiv:2007.05785](https://arxiv.org/abs/2007.05785)). Learnable τ.
* **Huebotter et al. 2025** [2025] ([arXiv:2509.05356](https://arxiv.org/abs/2509.05356)).
  Learnable τ, adaptive thresholds and initialisation are key for control SNNs.
* **CaRe-BN, ICLR 2026** [2026] ([arXiv:2509.23791](https://arxiv.org/abs/2509.23791)).
  * BN for RL-trained SNNs: up to +22.6%; SNNs beat their ANN counterparts by 5.9%.
  * Folds into the weights at inference.
* **TEBN** (Duan NeurIPS 2022). Temporal effective BN.
* **Membrane readout:** ILC-SAN ([arXiv:2401.05444](https://arxiv.org/abs/2401.05444)); Yin,
  Corradi & Bohté NMI 2021 ([arXiv:2103.12593](https://arxiv.org/abs/2103.12593)).
  No clean count-vs-membrane ablation was found.

### 3.4 On-policy / teacher-guided spiking policies; stateful vs reset

* **Van den Berghe et al., NeurIPS 2025 (oral)** [2025] ([arXiv:2510.24461](https://arxiv.org/abs/2510.24461)).
  * Stateful LIF controller, membranes persist across 100 Hz steps, warm-up-masked sequences.
  * Privileged TD3 guide + decaying BC term.
  * Real Crazyflie hover error: stateful SNN 0.04 m without action history, vs ANN 0.10 m
    with history and 0.25 m without.
* **Proxy Target, NeurIPS 2025** [2025] ([arXiv:2505.24161](https://arxiv.org/abs/2505.24161)).
  T = 5 LIF actor with population encoder + membrane decoder: +5.84% vs ANN
  (vanilla LIF −10.5%).
* **GRSN, AAAI 2025** [2025] ([arXiv:2404.15597](https://arxiv.org/abs/2404.15597)).
  One SNN step per decision with state carried; RNN-level results at ~50% energy.
* **ES-Parkour 2025** [2025] ([arXiv:2503.09985](https://arxiv.org/abs/2503.09985)).
  ANN teacher → SNN student (T = 4), offline then on student rollouts.
* **SpikeOPD, Aug 2026** [2026] ([arXiv:2608.27857](https://arxiv.org/abs/2608.27857)).
  * On-policy distillation can collapse.
  * Fix: frozen-reference anchor + layerwise firing-rate regularisation; +0.8–2.9 pts over
    offline KD.
* **Proximal Policy Distillation** ([arXiv:2407.15134](https://arxiv.org/abs/2407.15134)).
  Distil then RL; the student can surpass the teacher.
* **Stateful-carry risks:** runaway voltage, stale state at episode boundaries [U].
* **Gap:** no spiking SSM has been used for robot control; parallel training without reset:
  Huang et al. 2026 ([arXiv:2602.01133](https://arxiv.org/abs/2602.01133)).

### 3.5 Input encodings

* **Sigma-delta:**
  * O'Connor & Welling, "Sigma-Delta Quantized Networks" 2017
    ([arXiv:1611.02024](https://arxiv.org/abs/1611.02024)): ~11× less compute on static video,
    ~4× on high motion.
  * O'Connor et al., ICLR 2018 ([arXiv:1706.04159](https://arxiv.org/abs/1706.04159)).
* **Loihi 2 SDNN:** Shrestha et al. 2023 ([arXiv:2310.03251](https://arxiv.org/abs/2310.03251))
  [energy figures U].
* **Stewart et al., Loihi 2 RL robot control, 2025** [2025] ([arXiv:2512.03911](https://arxiv.org/abs/2512.03911)).
  Delta input layer + sigma-delta ReLU hidden layers in a closed-loop Astrobee policy.
* **Brehove et al. 2025** [2025] ([arXiv:2505.06417](https://arxiv.org/abs/2505.06417)).
  Converted SDNNs are less sparse than trained ones, so train with the encoding in the loop.
* **Bian, Donati, Magno 2024** ([arXiv:2407.09260](https://arxiv.org/abs/2407.09260)),
  IMU HAR on Loihi 2:

  | encoding | firing rate | accuracy | drop at 1% / 10% noisy spikes | energy |
  |---|---|---|---|---|
  | rate | 49.9% | ≤ 91.7% | — | 250–437 mJ |
  | TTFS | 2% | 89.1% | −20.7 / −37.3 pts | — |
  | 5-threshold delta modulation | 38.5% | 89.8% | **−0.2 / −0.7 pts** | **24.5 mJ** |

* **Send-on-delta** front end ([arXiv:1911.10124](https://arxiv.org/abs/1911.10124)) [authors U].
* **Cornwall & Budge 2021**, SPIE 11748. LiDAR frame-differencing events (no closed loop)
  [details U].
* **Ali, Al-Amir, Safa 2025** [2025] ([arXiv:2507.09538](https://arxiv.org/abs/2507.09538)).
  Membrane leak is first-order for LiDAR SNN obstacle avoidance.
* **EEM-SAN, ACM MM 2023** ([arXiv:2310.02361](https://arxiv.org/abs/2310.02361)).
  Event channel helps on dynamic obstacles [numbers U].
* **PopSAN, CoRL 2020** ([arXiv:2010.09635](https://arxiv.org/abs/2010.09635)).
  Deterministic population encoding; 140× energy vs TX2 on Loihi.
* **SDDPG, IROS 2020** ([arXiv:2003.01157](https://arxiv.org/abs/2003.01157)).
  LiDAR mapless navigation on Loihi: 75× energy, +1–4.2% success.
* **MDC-SAN, AAAI 2022** ([arXiv:2106.07854](https://arxiv.org/abs/2106.07854)).
* **ACSF, IJCAI 2023** ([arXiv:2211.11760](https://arxiv.org/abs/2211.11760)).
  Learnable encoders/decoders; latency down to 0.8%.
* **DIET-SNN, TNNLS 2023** ([arXiv:2008.03658](https://arxiv.org/abs/2008.03658)).
  * Direct analog input + learnable leak/threshold: 69% ImageNet at T = 5.
  * Poisson → direct input cut T [ablation figures U].
* **Jiang et al., fully spiking legged** ([arXiv:2310.05022](https://arxiv.org/abs/2310.05022)).
  PopSAN-style input [numbers U].

### 3.6 Temporal codes

* **Göltz et al.**, Nat Mach Intell 2021 ([arXiv:1912.11443](https://arxiv.org/abs/1912.11443)).
  Exact TTFS gradients.
* **DelGrad**, Nat Commun 2025 [2025]. Exact weight + delay gradients.
* **Stanojevic et al.**, Nat Commun 2024. < 0.3 spikes/neuron, feedforward classification.
* **Burst / phase codes:** Park 2018; Guo 2021. TTFS gives the best performance;
  burst is the most robust.
* **Verdict for us:** TTFS only for scalar inputs; deterministic / delta codes for LiDAR.

### 3.7 Motion inside SNNs

* **Learnable delays:**
  * DCLS delays, ICLR 2024 ([arXiv:2306.17670](https://arxiv.org/abs/2306.17670)):
    SHD 95.07%. *Fixed random delays already help; that is the fair control.*
  * Mészáros et al. 2024 (delays + pruning).
  * DelRec 2026 [2026] ([arXiv:2604.15997](https://arxiv.org/abs/2604.15997)) [U].
* **Adaptation-based memory:**
  * LSNN, NeurIPS 2018 ([arXiv:1803.09574](https://arxiv.org/abs/1803.09574)).
  * EGRU, ICLR 2023.
  * **Baronig et al., Nat Commun 2025** [2025] ([arXiv:2408.07517](https://arxiv.org/abs/2408.07517)):
    SE-adLIF. Adaptive neurons detect changes in input density and are robust to mean-rate
    shifts, i.e. bias faults.
* **Spiking looming detectors:**
  * Salt et al. TNNLS 2020 ([arXiv:1910.07960](https://arxiv.org/abs/1910.07960)): spiking
    LGMD on a UAV.
  * SLoN, Front Neurosci 2024 (doi:10.3389/fnins.2024.1291053): ON/OFF channels;
    **zero inhibition delay → no response**; 16/16 real collisions.
  * Ndiangang & Liu, Biomimetics 2026 [2026]: the LGMD is a collision detector, the EMD a
    direction detector [U partly].
* **Yepes & Raviv, looming from LiDAR, 2022** ([arXiv:2202.10972](https://arxiv.org/abs/2202.10972)).
  τ⁻¹ = −ṙ/r from raw LiDAR [formula details U].
* **Neuromorphic motion vision in closed loop:**
  * Schoepe et al., Nat Commun 2024: spiking EMDs steer through clutter.
  * Paredes-Vallés et al., Sci Robotics 2024: neuromorphic flight on Loihi, 7–12 mW.

### 3.8 Fault robustness

* **BDETT, NeurIPS 2022** ([arXiv:2206.04426](https://arxiv.org/abs/2206.04426)).
  Homeostatic dynamic threshold on an 18-beam LiDAR SNN; 200 trials per condition:

  | condition | static threshold | BDETT |
  |---|---|---|
  | blinded lasers | 70% | **84.5%** |
  | false near readings | 80% | 90% |
  | Gaussian noise | 72% | 84.5% |
  | weight noise | 52.5% | 87.7% |

* **Johnson et al., TCAS-I 2018.** FPGA homeostatic fault tolerance: stable within ±10% with up
  to 75% of inputs lost.
* **CMCI / ModDrop, ICONIP 2023** [U]. Robustness to missing modalities.
* **Dynamic Gated Neurons, ICLR 2026** [2026] ([arXiv:2509.03281](https://arxiv.org/abs/2509.03281)).
  Classification only.

**Gaps found by both reviews:**
* no sigma-delta / event LiDAR input for a closed-loop SNN policy;
* no LiDAR-driven LGMD;
* no SNN navigator combining ray faults with event input;
* CRPI never tested on discrete actions or learned end-to-end;
* no stateful SNN trained with fault-injected DAgger.

## 4. Our proposal — the EfCo-LiDAR spiking navigator (efference-copy event LiDAR)

Five pieces, each FPGA-cheap and each closing one diagnosed gap:

| # | piece | what it is | why it is new | FPGA cost |
|---|---|---|---|---|
| **S1** | fidelity block | **direct analog current input** for absolute nearness + goal/heading/velocity (DIET-SNN / PopSAN deterministic first layer); **non-spiking membrane readout** (4 leaky integrators); **per-timestep KL** (TET / Yu 2025); **hidden-feature distillation** from the 81% MLP student (BKDSNN-style MSE between SNN layer rates and MLP hidden activations) | combination applied to a fault-aware DAgger control SNN | int8 MAC over the analog inputs; readout = 4 accumulators + argmax; KD is training-only |
| **S2** | learned carry | ALIF membrane + adaptation **carried across decisions**, with a **learnable per-layer carry gain α = 2⁻ᵏ** trained end-to-end inside fault-injected DAgger (truncated BPTT over K ≈ 16 decisions with warm-up mask, Van den Berghe 2025) | generalises CRPI: learned instead of grid-searched, discrete actions, under faults; the carried state doubles as a **fault-bridging memory** | removes reset logic; α is a shift |
| **S3** | efference-copy event LiDAR + LGMD | per ray, a persistent sigma-delta residual encodes only **unexplained** range change. The previous scan is warped by the robot's own **commanded** displacement and yaw (efference copy) to predict the static-world scan; silhouette-edge rays are masked; 3-threshold delta modulation emits ON/OFF events. **8 LGMD looming sectors** take 1/r-weighted ON events with delayed lateral inhibition and spike-frequency adaptation. Both feed the SNN. | event LiDAR for a closed-loop SNN policy, ego-motion cancellation for LiDAR, and a LiDAR-driven LGMD were all absent from the literature. Moving obstacles (the dominant failure, 36–41% dynamic collisions in P1) **and** faults become sparse, explicit spikes. | per ray: one warp lookup, adder, comparator; LGMD = 8 integer neurons |
| **S4** | homeostatic input gate | per-ray, shift-based intrinsic plasticity: a slow event-rate / statistics tracker silences rays whose stream becomes constant (dead → reads 1.0 forever) or offset (bias), and renormalises the rest (BDETT / Johnson 2018 applied to *inputs*, online, gradient-free) | on-chip adaptation **without weight plasticity**: a direct, testable answer to the thesis question "can on-chip adaptation recover from sensor faults?" | one counter + shift per ray |
| **S5** | two-stage on-policy distillation | MPC teacher → MLP student (81%, ~1000× cheaper to query) → **SNN DAgger on the SNN's own rollouts**, MLP labels + MPC spot-checks; optional short RL fine-tune with decaying KL + frozen-reference anchor + firing-rate regulariser (SpikeOPD) | first "spiking DAgger" with a cheap distilled labeller; attacks the SNN's own covariate shift | training only |

**How it ties to the thesis:**
* **Neuromorphic-native.** Events only on unexplained change gives sparse input, hence lower
  energy (the E1c verdict needs this).
* **Fault robustness.**
  * S3 makes a fault visible as a contiguous burst of unexplained events.
  * S4 adapts to it on-chip.
  * S2's carried state bridges the transient.
* **The plasticity story.** The S4 gate and S2 carry are adaptation mechanisms that need no
  synaptic plasticity. They sit naturally next to the P1 e-prop result and the M10/M14 arms:
  *which on-chip adaptation mechanism recovers what?*
* **FPGA.** Every piece is integer / shift / comparator logic.

**Toy check of S3** (`scripts/r3_efco_figure.py`, straight-line driving):
* Static-world events drop from 18.6 to 0.7 per frame (−96%).
* With a crossing obstacle the cancelled stream carries 2.3 events/frame.
* **Trade-off:** edge masking at 11.25° spacing also hides the mover in 36 of the 63 frames
  where it is visible (detected in 27/63), because a small obstacle covers only 1–2 rays, which
  are all edges.
* So S3 must tune the edge rule, e.g. mask only when the *predicted* scan has an edge. That
  tuning is part of the experiment.

## 5. Experiment plan

**Common protocol** (unless stated):
* Paired closed-loop success on the **150 faulted seeds** of `archive/T2_student_v2` (30000+),
  split by fault family and by moving-obstacle involvement (dynamic-collision rate).
* Also reported: input events/decision, hidden rate, energy (`src/nmc/eval/energy_v2.py`,
  incl. the QNN twin), and CRPI consistency/drift autocorrelation of action errors.
* Script: `scripts/t2_eval_students.py`.

| step | arms | success criterion | compute (RTX 4060 + ≤ 3 CPU workers) |
|---|---|---|---|
| **S1** | current SNN (rate + count) · direct input · direct + membrane readout · + per-timestep KL · + MLP-feature KD | offline ≥ 0.72 **and** closed-loop ≥ 70% | ~1 h GPU per arm; eval ~1 h per arm |
| **S2** | reset · post-hoc CRPI (α grid) · learned carry · full carry, at T ∈ {1, 3, 5, 10, 20} | T = 5/10 within 5 pts of T = 20 | 2–4 h GPU per T |
| **S3** | S1+S2 net + {none · rate-coded Δ · raw delta events · ego-cancelled events · ego-cancelled + LGMD} | dynamic-collision rate −25% relative; input spikes ≤ ½ of rate-coded Δ | encoder + retrain ~2 h per arm |
| **S4** | {no gate · offline ModDrop only · online gate · both}, mid-episode faults | dropout & bias families +10 pts; recovery time after the fault | eval-only arms + 1 retrain |
| **S5** | offline DAgger data only · + 3 rounds SNN-rollout DAgger with MLP labels · + RL fine-tune with anchor | +5 pts over the best S1–S4 net | ~100 SNN episodes/round on 3 workers ≈ 30 min + labels |

**Overall goal:** the SNN student **≥ the MLP's 81%** at **T ≤ 10**, with energy per decision
**below the sparse QNN twin** (E1c).

**Ablation logic.**
* Each step is added on top of the best previous net and also removed from the final net
  (leave-one-out), so every piece gets a paired marginal effect.
* Fixed random delays, the plain rate-coded Δ, and post-hoc CRPI are the "not-new" controls
  each novel piece must beat.

**Outcome of S1/S2** (`archive/T2_student_v2/carry/README.md`):
* S1 (direct input + membrane readout) took the SNN student from 54% to ≈ 73% at every T from
  20 to 1 (3 training seeds each; ≈ −8 pts vs the 81% MLP). MLP-feature KD did not help
  (`archive/T2_student_v2/seeds_energy/`).
* TET did not help.
* S2's carry hurt closed loop at every T (copycat). Carry will be retried only inside S5,
  with a learned α initialised at 0 and DAgger data collected by the carry student itself.

**Outcome of S5 / S3** (`archive/T2_student_v2/s5_dagger/`, `s3_events/`):
* S5, SNN-driven DAgger: 73.6 → 77.3%, and the seed SD shrinks from 9.5 to 2.4.
* S3: plain sigma-delta events +4.7. Our ego-cancelled events (+0.9) and LGMD sectors (−1.1)
  did **not** help on real 32-ray scans, because occlusion edges are unpredictable at 11.25°
  spacing (honest negative result).
* Sigma-delta + 2 S5 rounds = **80.9% (3 seeds), −0.4 [−5.8, +5.1] vs the MLP**.
* S4 (homeostatic gate) remains. It is now motivated by sensor bias, where the motion arms and
  e-prop all lose.

## Files

* `README.md` (this), `efco_lidar.gif`, `efco_lidar.png`
* Generator: `scripts/r3_efco_figure.py`
* Decision: `docs/references/sota_decisions.md` D23 · plan row in `ROADMAP.md` (R3)
